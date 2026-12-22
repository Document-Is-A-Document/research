"""Q1b (worker q1): the compute/quality curve of a two-exit model: bits/byte, top-1 and multiply-adds per token against
the fraction of tokens that take the full exit, for several gates.

  python experiments/q1b_curves.py NAME [ref=PLAIN_NAME] [fracs=0,0.02,...] [thetas=...] [seed=0] [held=novel|all]
In : results/q1_<NAME>.json, data/q1/<NAME>_{held,eval}.npz (written by q1a_train.py); for kv=mix / summ also the checkpoint.
Out: results/q1_curve_<NAME>.json; data/q1/<NAME>_gates.npz (the fitted gates, for the decoding experiment).

Gates (all deterministic functions of cheap, context-only features; none looks at the target):
  top      threshold on the cheap head's top probability (full exit iff P_cheap(best candidate) < theta)
  ent      threshold on the entropy of the cheap head
  count    learned on count-index features only (share and order of the first candidates): needs no cheap head
  lin      linear regression of the full exit's gain (log P_full(y) - log P_cheap(y)) on all scalar features
  mlp      one hidden layer (32 units) on the same features
  mlptok   mlp + a learned bias per current token
  mlph     analysis only (not in the engine): one hidden layer (64) on the scalar features and the cheap hidden state
  oracle   the realised gain itself: NOT a valid gate (it looks at the target); the lower bound of every curve
Models whose exits depend on the gate pattern (kv=mix, summ) are re-scored with the gate in the loop for a fixed,
a-priori grid of thresholds of the top-probability gate (thetas=...); nothing is fitted for them.
Protocol: the held-out slice of the TRAIN stream is cut into its 100k-token chunks; even chunks fit the learned gates,
odd chunks give the threshold for each target fraction. The evaluation set is only scored. Nothing is tuned on it.

Data contamination notice (experiments/tasks/COMMON.md): every point is computed on three sets of evaluation stories:
  clean   stories that are not in the train file (dup = 0)                         <- HEADLINE
  strict  clean stories that also share no 120-character prefix with a train story
  all     all 1,891 stories: CONTAMINATED (602 are verbatim in train), kept beside the others for the record
and, with held=novel (default), gates are fitted and thresholds chosen only on held-out stories that do not occur in
the index slice (data/q1/held_flags_*.npy from experiments/q1f_dups.py), so that they are calibrated for unseen text.
"""
import json, math, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import gated_tools as gt  # noqa: E402

NAME = sys.argv[1]
A = dict(ref="", fracs="0,0.02,0.05,0.1,0.15,0.2,0.25,0.3,0.35,0.4,0.45,0.5,0.55,0.6,0.65,0.7,0.75,0.8,0.85,0.9,0.95,1", seed=0, threads=4,
         thetas="0,0.05,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,0.95,0.99,1.01", held="novel", tag="")
for kv_ in sys.argv[2:]:
    k, v = kv_.split("=", 1)
    A[k] = type(A[k])(float(v)) if isinstance(A[k], (int, float)) else v
torch.set_num_threads(int(A["threads"]))
torch.manual_seed(int(A["seed"])); np.random.seed(int(A["seed"]))
meta = json.load(open(os.path.join(ROOT, "results", f"q1_{NAME}.json")))
MA = meta["args"]
assert int(MA["exits"]) == 2
TS = MA.get("data", "ts") == "ts"
d, L, m, V, KV, EL = int(MA["d"]), int(MA["L"]), int(MA["m"]), meta["vocab"], MA["kv"], int(MA["exit_layer"])
ld = lambda s: dict(np.load(os.path.join(ROOT, "data", "q1", f"{NAME}_{s}.npz")))
H, E = ld("held"), ld("eval")
LN2 = math.log(2)
SUMM = int(MA.get("summ", 0))
PAT = KV == "mix" or SUMM
COST = gt.madds(d, L, m, V, KV if KV != "mix" else "static", EL, 2, int(MA.get("cmlp", 0)), int(MA.get("cema", 0)) + int(MA.get("fema", 0)))
if KV == "mix":
    COST["full"] = 10 * d * d + 12 * d * d + (m + 1) * d          # layer 1 static (q only), layer 2 standard q, k, v
if SUMM:
    COST["full"] += d * d                                       # U hf, once per full position
OUT = os.path.join(ROOT, "results", f"q1_curve_{NAME}{A['tag']}.json")

# ---- evaluation subsets ---------------------------------------------------------------------------------------------
if TS:
    import tinystories_common as tc
    SEP = tc.info()["sep_id"]
    EVSETS = gt.eval_subsets(E, SEP)                            # all / clean / strict: (mask, story bytes)
    HEAD = "clean"
    key = "bits_per_byte_excl_first_token"
    ref_block = {"all": "eval", "clean": "eval_clean", "strict": "eval_strict"}
else:
    info = json.load(open(os.path.join(ROOT, "results", "exp04a_tokenize_bpe8k.json")))
    SEP = -1
    bpt = info["splits"]["test"]["bytes_per_token"]
    EVSETS = {"all": (np.ones(len(E["y"]), dtype=bool), len(E["y"]) * bpt)}
    op = os.path.join(ROOT, "data", "q1", "wt103_test_outside_overlap.npy")       # test targets outside 32-token spans that are verbatim in train
    if os.path.exists(op):
        om = np.load(op)[:len(E["y"])]
        EVSETS["outside"] = (om, float(om.sum()) * bpt)
    HEAD = "all"
    key = "bits_per_byte_incl_end_of_story"
    ref_block = {"all": "eval", "outside": "eval_outside"}


def conv(S):
    """(content tokens, story tokens 2..) of a score dump."""
    if TS:
        return gt.conv_masks(S, SEP)
    one = np.ones(len(S["y"]), dtype=bool)
    return one, one


def point(S, g, mask=None, nbytes=0):
    """metrics of the gated model on the targets `mask` of a scored stream S when the positions in g take the full exit."""
    if mask is not None:
        S, g = gt.sub(S, mask), g[mask]
    bits = -np.where(g, S["lp"][:, 1], S["lp"][:, 0]).astype(np.float64) / LN2
    cont, rest = conv(S)
    need = np.where(g, S["need_tail"][:, 1], S["need_tail"][:, 0])
    ok = np.where(g, S["ok_exact"][:, 1], S["ok_exact"][:, 0]); okh = np.where(g, S["ok_head"][:, 1], S["ok_head"][:, 0])
    f = float(g.mean()); r = float(need.mean())
    core = COST["always"] + (1 - f) * COST["skip"] + f * COST["full"]
    P = {"frac_full": f, "bits_per_token_all": float(bits.mean()), "bits_per_token_excl_first_token": float(bits[rest].mean()),
         "top1_exact_greedy_content": float(ok[cont].mean()), "top1_head_only_content": float(okh[cont].mean()),
         "tail_rate_exact_greedy": r, "tail_rate_at_full_positions": float(need[g].mean()) if g.any() else 0.0,
         "tail_rate_at_cheap_positions": float(need[~g].mean()) if (~g).any() else 0.0,
         "madds_per_token_head_only": core, "madds_per_token_exact_greedy": core + r * COST["tail"]}
    if nbytes:
        P.update(bits_per_byte_excl_first_token=float(bits[rest].sum() / nbytes), bits_per_byte_content=float(bits[cont].sum() / nbytes),
                 bits_per_byte_incl_end_of_story=float(bits.sum() / nbytes))
    return P


def eval_points(S, g):
    return {sn: point(S, g, mk, nb) for sn, (mk, nb) in EVSETS.items()}


# ---- reference: the plain model of the same size, and the speed-up at equal / near-equal bits per byte --------------
def cost_at(rows, sn, target, ckey):
    """smallest cost on the measured curve (subset sn) whose bits/byte is <= target; linear interpolation between the
    two neighbouring measured points (flagged). rows sorted by fraction."""
    pts = [(r["eval"][sn][key], r["eval"][sn][ckey], r["eval"][sn]["frac_full"]) for r in rows]
    for i, (b, c, f) in enumerate(pts):
        if b <= target:
            if i == 0:
                return {"cost": c, "frac_full": f, "interpolated": False}
            b0, c0, f0 = pts[i - 1]
            w = (b0 - target) / (b0 - b) if b0 != b else 1.0
            return {"cost": c0 + w * (c - c0), "frac_full": f0 + w * (f - f0), "interpolated": True, "between_fracs": [f0, f],
                    "measured_upper_point": {"cost": c, "frac_full": f, "bits_per_byte": b}}
    return None


def add_reference(R):
    if not A["ref"]:
        return
    ref = json.load(open(os.path.join(ROOT, "results", f"q1_{A['ref']}.json")))
    R["reference"] = {"name": A["ref"]}; R["speedup_vs_reference_madds"] = {}
    for sn in EVSETS:
        if ref_block[sn] not in ref:
            continue
        e = ref[ref_block[sn]]["full"]
        rb = e[key if TS else "bits_per_byte"]
        rc = ref["madds_per_token"]["always"]
        rtail = e["frac_positions_greedy_needs_tail"] * ref["madds_per_token"]["tail"]
        R["reference"][sn] = {"bits_per_byte": rb, "madds_per_token_head_only": rc, "madds_per_token_exact_greedy": rc + rtail,
                              "top1_exact_greedy_content": e.get("top1_acc_exact_greedy_content"), "tail_rate": e["frac_positions_greedy_needs_tail"]}
        R["speedup_vs_reference_madds"][sn] = {}
        for gname, rows in R["gates"].items():
            out = {}
            for tag, delta in (("equal_bits_per_byte", 0.0), ("loss_0.005", 0.005), ("loss_0.01", 0.01), ("loss_0.02", 0.02)):
                o = {}
                for ckey, refc in (("madds_per_token_head_only", rc), ("madds_per_token_exact_greedy", rc + rtail)):
                    c = cost_at(rows, sn, rb + delta, ckey)
                    o[ckey] = None if c is None else dict(c, speedup=refc / c["cost"])
                out[tag] = o
            R["speedup_vs_reference_madds"][sn][gname] = out


def show(R, gates):
    labs = [r.get("theta") if r.get("theta") is not None else r["target_frac"] for r in R["gates"][gates[0]]]
    for sn in EVSETS:
        print(f"\n[{sn}{' = HEADLINE' if sn == HEAD else ''}{' (CONTAMINATED)' if TS and sn == 'all' else ''}] bits/byte by gate (in brackets: fraction of full-exit tokens)")
        print("label  " + "  ".join(f"{g:>15s}" for g in gates))
        for i, lab in enumerate(labs):
            print(f"{lab:5.2f}  " + "  ".join(f"{R['gates'][g][i]['eval'][sn][key]:8.4f} ({R['gates'][g][i]['eval'][sn]['frac_full']:.2f})" for g in gates))
        if A["ref"] and sn in R["reference"]:
            print("reference", A["ref"], {k: (round(v, 4) if isinstance(v, float) else v) for k, v in R["reference"][sn].items()})
            for g in gates:
                print(f"  {g:7s}", {t: (None if v["madds_per_token_head_only"] is None else
                                       f"{v['madds_per_token_head_only']['speedup']:.2f}x/{v['madds_per_token_exact_greedy']['speedup']:.2f}x at f={v['madds_per_token_head_only']['frac_full']:.2f}")
                                   for t, v in R["speedup_vs_reference_madds"][sn][g].items()})


if PAT:
    # ---- exits depend on the gate pattern: score the evaluation set with the gate in the loop, per threshold ---------
    assert TS
    model, _ = gt.load_model(NAME)
    ev = tc.load_eval().astype(np.int64)
    R = {"name": NAME, "args": A, "model_args": MA, "cost_madds": COST, "eval_tokens": int(len(E["y"])), "headline_subset": HEAD,
         "subsets": {sn: {"tokens": int(mk.sum()), "bytes": nb, "note": gt.SUBSET_NOTE.get(sn, "")} for sn, (mk, nb) in EVSETS.items()},
         "note": "exits depend on the gate pattern: each row is a separate scoring pass of the evaluation set with the top-probability gate "
                 "at a fixed threshold theta (a-priori grid, nothing fitted or tuned)", "gates": {"top": []}}
    for th in [float(v) for v in A["thetas"].split(",")]:
        gate = gt.Gate("never") if th <= 0 else (gt.Gate("always") if th > 1 else gt.Gate("top", math.log(th)))
        S = gt.score_stream(model, ev, int(MA["T"]), mask_fn=gate.mask_fn(), hidden=False)
        row = {"theta": th, "target_frac": None, "eval": eval_points(S, S["full"])}
        R["gates"]["top"].append(row)
        e = row["eval"][HEAD]
        print(f"theta {th:5.2f}  [{HEAD}] frac_full {e['frac_full']:.3f}  {key} {e[key]:.4f}  top1 {e['top1_exact_greedy_content']:.4f}"
              f"  madds {e['madds_per_token_head_only']:.0f} / {e['madds_per_token_exact_greedy']:.0f}   [all] {row['eval']['all'][key]:.4f}", flush=True)
        json.dump(R, open(OUT, "w"), indent=1)
    add_reference(R)
    json.dump(R, open(OUT, "w"), indent=1)
    show(R, ["top"])
    sys.exit(0)

# ---- split of the held-out slice into gate-fitting and threshold parts (alternate 100k chunks) -------------
n_h = len(H["y"])
chunk = np.arange(n_h) // 100_000
fit, thr_part = chunk % 2 == 0, chunk % 2 == 1
if thr_part.sum() == 0:
    fit = np.arange(n_h) < n_h // 2; thr_part = ~fit
held_note = "all held-out targets"
if TS and A["held"] == "novel":
    fp = os.path.join(ROOT, "data", "q1", f"held_flags_{int(MA['n_index'])}_{int(MA['n_grad'])}_{int(MA['n_held'])}.npy")
    if os.path.exists(fp):
        novel = np.load(fp)[:n_h] == 0
        fit, thr_part = fit & novel, thr_part & novel
        held_note = f"held-out targets in stories that do not occur in the index slice ({novel.mean():.3f} of the held-out slice)"
HF, HT = gt.sub(H, fit), gt.sub(H, thr_part)
gain = lambda S: (S["lp"][:, 1] - S["lp"][:, 0]).astype(np.float64)          # nats; > 0: the full exit is better


# ---- learned gates ------------------------------------------------------------------------------------------
def fit_net(cols, hidden, tokbias, epochs=12, lr=2e-3, wd_tok=1e-4):
    """least-squares regression of the gain (nats) on the selected feature columns; returns the net dict of gt.Gate."""
    F_ = gt.gate_features(HF, 0)
    mu, sd = F_.mean(0), F_.std(0) + 1e-6
    sel = np.zeros(F_.shape[1], dtype=bool); sel[cols] = True
    X = torch.from_numpy(((F_ - mu) / sd) * sel).float()
    tok = torch.from_numpy(HF["x"].astype(np.int64))
    y = torch.from_numpy(gain(HF)).float()
    g = torch.Generator().manual_seed(int(A["seed"]))
    l1 = torch.nn.Linear(F_.shape[1], hidden); l2 = torch.nn.Linear(hidden, 1) if hidden > 1 else None
    tb = torch.nn.Embedding(V, 1) if tokbias else None
    if tb is not None:
        torch.nn.init.zeros_(tb.weight)
    params = [{"params": list(l1.parameters()) + (list(l2.parameters()) if l2 is not None else []), "weight_decay": 0.0}]
    if tb is not None:
        params.append({"params": tb.parameters(), "weight_decay": wd_tok})
    opt = torch.optim.AdamW(params, lr=lr)
    n = len(X); bs = 4096; steps = epochs * (n // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)

    def f(Xb, tokb):
        z = l1(Xb)
        s = l2(torch.relu(z))[:, 0] if l2 is not None else z[:, 0]
        return s + (tb(tokb)[:, 0] if tb is not None else 0.0)
    for _ in range(steps):
        ix = torch.randint(0, n, (bs,), generator=g)
        loss = ((f(X[ix], tok[ix]) - y[ix]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    with torch.no_grad():
        W1 = (l1.weight * torch.from_numpy(sel).float()[None]).numpy().astype(np.float64)
        net = {"W1": W1, "b1": l1.bias.numpy().astype(np.float64),
               "w2": (l2.weight[0].numpy().astype(np.float64) if l2 is not None else np.ones(1)),
               "b2": float(l2.bias.item()) if l2 is not None else 0.0, "mu": mu.astype(np.float64), "sd": sd.astype(np.float64),
               "tokbias": tb.weight[:, 0].numpy().astype(np.float64) if tb is not None else None}
    return net


def fit_hidden_gate(hidden=64, epochs=10, lr=2e-3):
    """analysis-only gate: one hidden layer on the scalar features AND the cheap exit's hidden state (d more inputs;
    (NF + d) * hidden multiply-adds per token). Returns its scores on the threshold part and on the evaluation set."""
    F_ = gt.gate_features(HF, 0)
    mu, sd = F_.mean(0), F_.std(0) + 1e-6
    feats = lambda S: torch.cat([torch.from_numpy((gt.gate_features(S, 0) - mu) / sd).float(), torch.from_numpy(S["hc"].astype(np.float32))], 1)
    X, y = feats(HF), torch.from_numpy(gain(HF)).float()
    g = torch.Generator().manual_seed(int(A["seed"]))
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    n = len(X); bs = 4096; steps = epochs * (n // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
    for _ in range(steps):
        ix = torch.randint(0, n, (bs,), generator=g)
        loss = ((net(X[ix])[:, 0] - y[ix]) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    with torch.no_grad():
        return net(feats(HT))[:, 0].numpy().astype(np.float64), net(feats(E))[:, 0].numpy().astype(np.float64)


NFE = len(gt.SCALAR_FEATURES)
COUNT_COLS = [gt.SCALAR_FEATURES.index(k) for k in ("feat0", "feat1", "share0", "lev0_0", "lev0_1", "lev0_2", "lev0_3", "n3", "n2", "n1")]
ENT_NET = {"W1": np.eye(NFE)[[gt.SCALAR_FEATURES.index("ent")]], "b1": np.zeros(1), "w2": np.ones(1), "b2": 0.0, "mu": np.zeros(NFE),
           "sd": np.ones(NFE), "tokbias": None}
t0 = time.time()
GATES = {"top": gt.Gate("top"), "ent": gt.Gate("net", 0.0, ENT_NET),
         "count": gt.Gate("net", 0.0, fit_net(COUNT_COLS, 32, False)),
         "lin": gt.Gate("net", 0.0, fit_net(list(range(NFE)), 1, False)),
         "mlp": gt.Gate("net", 0.0, fit_net(list(range(NFE)), 32, False)),
         "mlptok": gt.Gate("net", 0.0, fit_net(list(range(NFE)), 32, True))}
EXTRA = {}
if "hc" in HF:
    EXTRA["mlph"] = fit_hidden_gate()
fit_seconds = time.time() - t0
np.savez(os.path.join(ROOT, "data", "q1", f"{NAME}{A['tag']}_gates.npz"),
         **{f"{g}__{k}": (np.zeros(0) if v is None else np.asarray(v)) for g, G in GATES.items() if G.net is not None for k, v in G.net.items()})

fracs = [float(v) for v in A["fracs"].split(",")]
R = {"name": NAME, "args": A, "model_args": MA, "cost_madds": COST, "held_fit_tokens": int(fit.sum()), "held_threshold_tokens": int(thr_part.sum()),
     "held_out_used": held_note, "eval_tokens": int(len(E["y"])), "headline_subset": HEAD,
     "subsets": {sn: {"tokens": int(mk.sum()), "bytes": nb, "note": gt.SUBSET_NOTE.get(sn, "")} for sn, (mk, nb) in EVSETS.items()},
     "gate_fit_seconds": fit_seconds, "gates": {}}
sc_eval, sc_thr = {}, {}
for gname, G in GATES.items():
    sc_thr[gname], sc_eval[gname] = G.scores(HT), G.scores(E)
for gname, (a_, b_) in EXTRA.items():
    sc_thr[gname], sc_eval[gname] = a_, b_
sc_thr["oracle"], sc_eval["oracle"] = gain(HT), gain(E)
for gname in list(GATES) + list(EXTRA) + ["oracle"]:
    rows = []
    for f in fracs:
        th = np.inf if f <= 0 else (-np.inf if f >= 1 else float(np.quantile(sc_thr[gname], 1 - f)))
        rows.append({"target_frac": f, "threshold_on_score": th if np.isfinite(th) else None, "eval": eval_points(E, sc_eval[gname] > th),
                     "held": point(HT, sc_thr[gname] > th)})
    R["gates"][gname] = rows
    if gname != "oracle":
        # how well the gate ranks positions by the gain of the full exit (held-out threshold part)
        R.setdefault("gate_rank_correlation_with_gain_held", {})[gname] = float(np.corrcoef(np.argsort(np.argsort(sc_thr[gname])), np.argsort(np.argsort(sc_thr["oracle"])))[0, 1])

# ---- where the core is needed: distribution of the per-token gain of the full exit (headline evaluation subset) ------
EH = gt.sub(E, EVSETS[HEAD][0])
gb = gain(EH) / LN2
order = np.sort(gb)[::-1]
pos_total = order[order > 0].sum()
R["gain_distribution_eval_bits"] = {
    "subset": HEAD, "mean_gain": float(gb.mean()), "mean_positive_part": float(np.maximum(gb, 0).mean()), "mean_negative_part": float(np.minimum(gb, 0).mean()),
    "frac_tokens_full_better_by_more_than": {str(t): float((gb > t).mean()) for t in (0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0)},
    "frac_tokens_cheap_better_by_more_than": {str(t): float((gb < -t).mean()) for t in (0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0)},
    "share_of_positive_gain_in_top_fraction_of_tokens": {str(q): float(order[:int(q * len(order))].clip(min=0).sum() / pos_total) for q in (0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5)},
    "cheap_top_prob_quantiles": {str(q): float(np.quantile(np.exp(EH["lp1"][:, 0]), q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
    "same_greedy_token_overall": float((EH["tok_exact"][:, 0] == EH["tok_exact"][:, 1]).mean()) if "tok_exact" in EH else None,
    "by_cheap_top_prob_bin": []}
p1 = np.exp(EH["lp1"][:, 0])
edges = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 1.0001]
for lo, hi in zip(edges[:-1], edges[1:]):
    s_ = (p1 >= lo) & (p1 < hi)
    if s_.any():
        R["gain_distribution_eval_bits"]["by_cheap_top_prob_bin"].append(
            {"p_lo": lo, "p_hi": min(hi, 1.0), "frac_tokens": float(s_.mean()), "bits_cheap": float(-EH["lp"][s_, 0].mean() / LN2),
             "bits_full": float(-EH["lp"][s_, 1].mean() / LN2), "top1_cheap": float(EH["ok_exact"][s_, 0].mean()), "top1_full": float(EH["ok_exact"][s_, 1].mean()),
             "same_greedy_token": float((EH["tok_exact"][s_, 0] == EH["tok_exact"][s_, 1]).mean()) if "tok_exact" in EH else None})

add_reference(R)
json.dump(R, open(OUT, "w"), indent=1)
print(NAME, "cost", COST, "| held-out used:", held_note)
print("rank correlation of gate score with realised gain (held):", {k: round(v, 3) for k, v in R["gate_rank_correlation_with_gain_held"].items()})
show(R, ["top", "mlptok", "oracle"])
