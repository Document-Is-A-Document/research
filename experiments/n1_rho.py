"""EXP-n1e (worker n1): rho(K), the share of the heavy model's advantage that the fast lane keeps when the heavy
state is K tokens late, from the finished runs of experiments/n1_train.py.

  python experiments/n1_rho.py [teacher=28M fast=fast_s0 d=128 tokens=4e7 n_grad=2e7 tag=main boot=2000]

  rho = (b_fast - b_K) / (b_fast - b_teacher)        b = bits per byte, story tokens 2.. charged (the convention
                                                     under which the published model's number is known)
reported on all evaluation stories and on the strict subset (no near-duplicate flag), with a 95% interval from a
paired bootstrap over evaluation stories (the same resampled stories for the three models), and the seed noise.
From the per-token files in data/n1 (when present): bits by staleness, on identical tokens for the lagged model,
the fast lane alone and the heavy model; the same split into tokens with / without a heavy state; rho on the
validation slice of the train stream (bits per token; the heavy model scored through its stored states).
Out: results/n1_rho_<tag>.json, results/n1_rho_<tag>.md
"""
import glob, json, math, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import n1_common as nc  # noqa: E402

A = dict(teacher="28M", fast="fast_s0", d=128, tokens=4e7, n_grad=2e7, tag="main", boot=2000, state="", adapter="")
for kv in sys.argv[1:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(float(v)) if isinstance(A[k], (int, float)) else v
ev = nc.load_eval().astype(np.int64)
nb, strict = nc.eval_meta()
tgt, prev = ev[1:], ev[:-1]
rest = (tgt != nc.SEP) & (prev != nc.SEP)                         # story tokens 2..
sid = nc.story_ids(ev)[1:]
NST = len(nb)

# ---- heavy model --------------------------------------------------------------------------------------------------
TB = np.load(os.path.join(nc.N1, f"bits_{A['teacher']}_eval.npy"))[:, 0].astype(np.float64)
assert not np.isnan(TB[rest]).any()
TB = np.where(rest, TB, 0.0)
t_story = np.bincount(sid[rest], weights=TB[rest], minlength=NST)
T_json = json.load(open(os.path.join(ROOT, "results", f"n1_teacher_{A['teacher']}_eval.json")))


def bpb(story_bits, mask=None):
    m = np.ones(NST, dtype=bool) if mask is None else mask
    return float(story_bits[m].sum() / nb[m].sum())


assert abs(bpb(t_story) - T_json["from_float32_state"]["all_eval_stories"]["bits_per_byte_excl_first_token"]) < 1e-9

# ---- runs ---------------------------------------------------------------------------------------------------------
runs = {}
for p in sorted(glob.glob(os.path.join(ROOT, "results", "n1_*.json"))):
    try:
        R = json.load(open(p))
    except Exception:
        continue
    if not isinstance(R, dict) or "eval" not in R or "args" not in R or "per_story_bits_tokens_2_onward" not in R.get("eval", {}):
        continue
    a = R["args"]
    if int(a["d"]) != int(A["d"]) or float(a["tokens"]) != float(A["tokens"]) or float(a["n_grad"]) != float(A["n_grad"]):
        continue
    if a["fam"] != "none" and a["teacher"] != A["teacher"]:
        continue
    runs[R["name"]] = R
fast = {n: R for n, R in runs.items() if R["args"]["fam"] == "none"}
assert A["fast"] in fast, f"baseline {A['fast']} not finished"
lag = {n: R for n, R in runs.items() if R["args"]["fam"] != "none"}
story = {n: np.array(R["eval"]["per_story_bits_tokens_2_onward"]) for n, R in runs.items()}
f0 = story[A["fast"]]
rng = np.random.default_rng(0)
BOOT = rng.integers(0, NST, size=(int(A["boot"]), NST))


def rho_of(fs, ks, ts, mask=None):
    b_f, b_k, b_t = bpb(fs, mask), bpb(ks, mask), bpb(ts, mask)
    return (b_f - b_k) / (b_f - b_t)


def boot_ci(fs, ks, ts, mask=None):
    m = np.ones(NST, dtype=bool) if mask is None else mask
    w = m.astype(np.float64)
    out = []
    for ix in BOOT:
        ww = w[ix]
        den = (nb[ix] * ww).sum()
        b_f, b_k, b_t = (fs[ix] * ww).sum() / den, (ks[ix] * ww).sum() / den, (ts[ix] * ww).sum() / den
        out.append((b_f - b_k) / (b_f - b_t))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


OUT = {"teacher": f"roneneldan/TinyStories-{A['teacher']}", "convention": "bits per byte, story tokens 2.. charged, all story bytes in the denominator",
       "eval_stories": NST, "strict_subset_stories": int(strict.sum()),
       "teacher_bits_per_byte": {"all": bpb(t_story), "strict": bpb(t_story, strict)},
       "fast_lane_alone": {n: {"seed": int(R["args"]["seed"]), "all": bpb(story[n]), "strict": bpb(story[n], strict),
                               "validation_bits_per_token": R.get("validation_slice_eval", {}).get("bits_per_token_tokens_2_onward"),
                               "top1": R["eval"]["top1_exact_greedy_tokens_2_onward"], "train_seconds": R.get("train_seconds")}
                           for n, R in fast.items()},
       "baseline_used_for_rho": A["fast"], "runs": {}}
fl = list(fast)
if len(fl) > 1:
    v = [bpb(story[n]) for n in fl]
    OUT["seed_noise_fast_lane_alone_bits_per_byte"] = {"values": dict(zip(fl, v)), "max_minus_min": float(max(v) - min(v))}
for n, R in sorted(lag.items(), key=lambda kv: (kv[1]["args"]["fam"], int(kv[1]["args"]["K"]), kv[0])):
    a = R["args"]
    variant = a.get("state", "final") + ("" if a["adapter"] == "linear" else " " + a["adapter"]) \
        + ("" if a.get("inject", "in") == "in" else " inject=" + a["inject"]) + (" memory" if int(a.get("mem", 0)) else "") \
        + (f" state_drop={a['state_drop']}" if float(a.get("state_drop", 0)) > 0 else "")
    e = {"family": a["fam"], "K": int(a["K"]), "seed": int(a["seed"]), "state": a.get("state", "final"), "adapter": a["adapter"], "variant": variant,
         "staleness_range": [1, int(a["K"])] if a["fam"] == "S" else ([int(a["K"])] * 2 if a["fam"] == "F" else [int(a["K"]) + 1, 2 * int(a["K"])]),
         "bits_per_byte": {"all": bpb(story[n]), "strict": bpb(story[n], strict)},
         "rho": {"all": rho_of(f0, story[n], t_story), "strict": rho_of(f0, story[n], t_story, strict)},
         "rho_95ci_story_bootstrap": {"all": boot_ci(f0, story[n], t_story), "strict": boot_ci(f0, story[n], t_story, strict)},
         "gain_over_fast_bits_per_byte": {"all": bpb(f0) - bpb(story[n]), "strict": bpb(f0, strict) - bpb(story[n], strict)},
         "frac_tokens_without_heavy_state": R["eval"].get("frac_tokens_2_onward_without_heavy_state"),
         "top1": R["eval"]["top1_exact_greedy_tokens_2_onward"], "true_token_in_shortlist": R["eval"]["true_token_in_shortlist"],
         "validation_bits_per_token": R.get("validation_slice_eval", {}).get("bits_per_token_tokens_2_onward"),
         "train_seconds": R.get("train_seconds")}
    if len(fl) > 1:                                             # the same rho against every baseline seed
        e["rho_all_by_baseline_seed"] = {b: rho_of(story[b], story[n], t_story) for b in fl}
    OUT["runs"][n] = e

# ---- per-token analyses (need data/n1/lp_<run>.npy) ---------------------------------------------------------------
lp_path = lambda n: os.path.join(nc.N1, f"lp_{n}.npy")
if os.path.exists(lp_path(A["fast"])):
    FB = -np.load(lp_path(A["fast"])).astype(np.float64) / math.log(2)
    q = np.arange(1, len(ev)) - nc.story_start_index(ev)[1:]     # index of the target inside its story (0 = first token)
    for n, R in lag.items():
        if not os.path.exists(lp_path(n)):
            continue
        a = R["args"]
        KB = -np.load(lp_path(n)).astype(np.float64) / math.log(2)
        _, st = nc.lag_sources(ev, int(a["K"]), a["fam"])
        st = st[:len(KB)]
        rows = {}
        for v in np.unique(st[rest]):
            m = rest & (st == v)
            bf, bk, bt = FB[m].mean(), KB[m].mean(), TB[m].mean()
            rows[int(v)] = {"tokens": int(m.sum()), "bits_fast": float(bf), "bits_lagged": float(bk), "bits_teacher": float(bt),
                            "rho": float((bf - bk) / (bf - bt))}
        m1, m0 = rest & (st > 0), rest & (st == 0)
        e = OUT["runs"][n]
        e["by_staleness_bits_per_token"] = rows
        e["tokens_with_heavy_state"] = {"tokens": int(m1.sum()), "share": float(m1.sum() / rest.sum()), "bits_fast": float(FB[m1].mean()),
                                        "bits_lagged": float(KB[m1].mean()), "bits_teacher": float(TB[m1].mean()),
                                        "rho": float((FB[m1].mean() - KB[m1].mean()) / (FB[m1].mean() - TB[m1].mean()))}
        if m0.any():
            e["tokens_without_heavy_state"] = {"tokens": int(m0.sum()), "bits_fast": float(FB[m0].mean()), "bits_lagged": float(KB[m0].mean()),
                                               "bits_teacher": float(TB[m0].mean())}
    # where the heavy model's advantage sits: by position of the token inside its story
    edges = [1, 2, 4, 8, 16, 32, 64, 128, 256, 100000]
    OUT["advantage_by_position_in_story"] = {f"{lo}-{hi - 1}": {"tokens": int((rest & (q >= lo) & (q < hi)).sum()),
                                                                "bits_fast": float(FB[rest & (q >= lo) & (q < hi)].mean()),
                                                                "bits_teacher": float(TB[rest & (q >= lo) & (q < hi)].mean())}
                                             for lo, hi in zip(edges[:-1], edges[1:]) if (rest & (q >= lo) & (q < hi)).any()}

# ---- validation slice (bits per token; heavy model through its stored states) --------------------------------------
vb_path = os.path.join(nc.N1, f"bits_{A['teacher']}_val.npy")
vmeta_p = os.path.join(nc.N1, f"h_{A['teacher']}_val.json")
if os.path.exists(vmeta_p) and all(R.get("validation_slice_eval") for R in runs.values()):
    vm = json.load(open(vmeta_p))
    val = np.asarray(nc.load_train()[vm["lo"]:vm["hi"]]).astype(np.int64)
    vrest = (val[1:] != nc.SEP) & (val[:-1] != nc.SEP)
    if not os.path.exists(vb_path):
        import torch
        from heavy_lane import load_published
        model, _ = load_published(A["teacher"], ROOT)
        W = model.lm_head.weight.detach()
        G = np.load(os.path.join(nc.N1, f"h_{A['teacher']}_val.npy"), mmap_mode="r")
        cmap = nc.load_map()
        vb = np.zeros(len(val) - 1, dtype=np.float32)
        pos = np.flatnonzero(vrest)                              # target at val[i+1], state at val[i]
        with torch.no_grad():
            for i in range(0, len(pos), 2048):
                pp = pos[i:i + 2048]
                lg = torch.from_numpy(np.asarray(G[pp]).astype(np.float32)) @ W.t()
                lpv = torch.log_softmax(lg, -1).gather(1, torch.from_numpy(cmap[val[pp + 1]].astype(np.int64))[:, None])[:, 0]
                vb[pp] = (-lpv / math.log(2)).numpy()
        np.save(vb_path, vb)
    vb = np.load(vb_path).astype(np.float64)
    bt = float(vb[vrest].mean())
    bfv = fast[A["fast"]]["validation_slice_eval"]["bits_per_token_tokens_2_onward"]
    OUT["validation_slice"] = {"tokens_2_onward": int(vrest.sum()), "teacher_bits_per_token": bt, "fast_bits_per_token": bfv,
                               "rho": {n: (bfv - R["validation_slice_eval"]["bits_per_token_tokens_2_onward"]) / (bfv - bt) for n, R in lag.items()}}
    for n in lag:
        OUT["runs"][n]["rho_validation_slice"] = OUT["validation_slice"]["rho"][n]

json.dump(OUT, open(os.path.join(ROOT, "results", f"n1_rho_{A['tag']}.json"), "w"), indent=1)

# ---- markdown -----------------------------------------------------------------------------------------------------
L = []
L.append(f"Heavy lane TinyStories-{A['teacher']}: {OUT['teacher_bits_per_byte']['all']:.4f} bits/byte (strict subset {OUT['teacher_bits_per_byte']['strict']:.4f}). "
         f"Fast lane alone ({A['fast']}): {bpb(f0):.4f} (strict {bpb(f0, strict):.4f}).")
if len(fl) > 1:
    L.append("Fast lane alone, all seeds: " + ", ".join(f"{n} {OUT['fast_lane_alone'][n]['all']:.4f}" for n in fl) + ".")
L.append("")
L.append("| run | family | K | staleness | state | bits/byte all | strict | rho all [95% CI] | rho strict [95% CI] | rho, tokens that have a heavy state | rho validation slice | tokens without heavy state |")
L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
for n, e in OUT["runs"].items():
    ws = e.get("tokens_with_heavy_state", {}).get("rho")
    L.append(f"| {n} | {e['family']} | {e['K']} | {e['staleness_range'][0]}-{e['staleness_range'][1]} | {e['variant']} | "
             f"{e['bits_per_byte']['all']:.4f} | {e['bits_per_byte']['strict']:.4f} | "
             f"{e['rho']['all']:.3f} [{e['rho_95ci_story_bootstrap']['all'][0]:.3f}, {e['rho_95ci_story_bootstrap']['all'][1]:.3f}] | "
             f"{e['rho']['strict']:.3f} [{e['rho_95ci_story_bootstrap']['strict'][0]:.3f}, {e['rho_95ci_story_bootstrap']['strict'][1]:.3f}] | "
             f"{'-' if ws is None else format(ws, '.3f')} | {'-' if 'rho_validation_slice' not in e else format(e['rho_validation_slice'], '.3f')} | "
             f"{'-' if e['frac_tokens_without_heavy_state'] is None else format(100 * e['frac_tokens_without_heavy_state'], '.1f') + '%'} |")
open(os.path.join(ROOT, "results", f"n1_rho_{A['tag']}.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
