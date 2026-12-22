"""Task n2 (IDEAS_ROUND3 N2): sparse-stream core against dense cores at equal multiply-adds, TinyStories (CLEAN data),
8k BPE, two-level short-list head on every arm. One script for every arm, so that data, split, optimiser, schedule
and evaluation are shared.

  python experiments/n2_train.py NAME arm=dense  d=128 L=2 tokens=4e7 n_grad=6e7 [...]
  python experiments/n2_train.py NAME arm=sparse d=1024 k=16 L=2 tokens=4e7 n_grad=6e7 [head=direct strict=0 anneal=4 anneal_frac=0.3 ...]

arm=dense : escape_lm.Head (unchanged), the model of experiments/06d_tinystories_escape.py; with the same arguments
            and thread count this script follows 06d's training trajectory (same seeds, same sampling).
arm=sparse: implementations/sparse_stream_lm.py::SparseHead.
Split of the CLEAN train stream (386,421,480 tokens), no overlap (M17):
    index    = train[:n_index]                    successor lists of the head (count statistics)
    gradient = train[n_index : n_index+n_grad]    windows for gradient training (n_index + n_grad <= 380,000,000)
    dev      = train[380,000,000 : 380,400,000]   held out; the ONLY data used to choose between variants
Evaluation set: the fixed evaluation stories; never used for a choice. Every evaluation is reported on all stories
and on the strict subset without near-duplicates (data/tinystories/valid_clean_neardup_flags.json).
Full evaluations every eval_every tokens (so a run cut by a deadline leaves a curve); resumable (resume=1).
Out: results/n2_<NAME>.json, data/ckpt/n2_<NAME>.pt (+ .state.pt for resuming).
"""
import json, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))

NAME = sys.argv[1]
A = dict(arm="dense", d=128, L=2, m=64, prior=1, tokens=2e7, seed=0, lr=3e-3, bs=64, T=128, n_index=2e8, n_grad=6e7,
         threads=3, eval_every=2e7, eval_only=0, resume=1, machine="unlabelled", wd=0.01,
         # sparse arm
         k=16, H=4, da=128, dff=0, kh=0, ka=0, strict=0, head="direct", de=128, pos_std=0.0,
         st_read=1.0, st_out=1.0, st_final=1.0, mix_affine=0, out_bias=0, kf=0, relb_scale=1.0,
         anneal=1.0, anneal_frac=0.3, dev_tokens=400000, progress_every=1000, max_seconds=0.0, fused=-1, pilot=0,
         quant_eval=0, fast_loss=0)
for kv in sys.argv[2:]:
    k_, v_ = kv.split("=", 1)
    A[k_] = type(A[k_])(float(v_)) if isinstance(A[k_], (int, float)) else v_
os.environ.setdefault("NUMBA_NUM_THREADS", str(int(A["threads"])))
import numba  # noqa: E402
numba.set_num_threads(int(A["threads"]))
import tinystories_common as tc  # noqa: E402
from escape_lm import Head  # noqa: E402
import sparse_stream_lm as ssl  # noqa: E402

d, L, T, BS, M_ = int(A["d"]), int(A["L"]), int(A["T"]), int(A["bs"]), int(A["m"])
SPARSE = A["arm"] == "sparse"
torch.set_num_threads(int(A["threads"]))
torch.manual_seed(int(A["seed"])); np.random.seed(int(A["seed"]))
inf = tc.info()
V, SEP, NBYTES = inf["vocab"], inf["sep_id"], inf["eval"]["utf8_bytes_story_text"]
n_index, n_grad = int(A["n_index"]), int(A["n_grad"])
DEV0 = 380_000_000
assert n_index + n_grad <= DEV0, "gradient slice would overlap the dev slice"
assert inf["train"]["tokens_incl_separators"] == 386421480, "not the clean TinyStories stream"
_, train = tc.load_train(n_index, n_grad)
ev = tc.load_eval().astype(np.int64)
dev = np.ascontiguousarray(np.load(os.path.join(tc.TOK, "ts_bpe8k_train.npy"), mmap_mode="r")[DEV0:DEV0 + int(A["dev_tokens"])]).astype(np.int64)
# ---- strict subset of the evaluation set (stories that do not share their first 120 normalised characters with train)
flags = np.asarray(json.load(open(os.path.join(ROOT, "data", "tinystories", "valid_clean_neardup_flags.json"))))[:inf["eval"]["stories"]]
story_bytes = np.asarray([len(s.encode("utf-8")) for s in json.load(open(os.path.join(ROOT, "data", "tinystories", "eval_stories.json")))])
assert len(story_bytes) == inf["eval"]["stories"] == len(flags) and int(story_bytes.sum()) == NBYTES
story_of_target = np.cumsum(ev[:-1] == SEP) - 1                     # story index of every target ev[1:]
assert story_of_target.max() == len(flags) - 1
strict_mask = flags[story_of_target] == 0
STRICT_BYTES = int(story_bytes[flags == 0].sum())

IDX = tc.cached_index(n_index, V)
index_bytes = sum(a.nbytes for a in IDX)
if SPARSE:
    kw = dict(H=int(A["H"]), da=int(A["da"]), strict=bool(int(A["strict"])), pos_std=float(A["pos_std"]),
              st_read=float(A["st_read"]), st_out=float(A["st_out"]), st_final=float(A["st_final"]),
              mix_affine=bool(int(A["mix_affine"])), out_bias=bool(int(A["out_bias"])), relb_scale=float(A["relb_scale"]))
    for nm in ("dff", "kh", "ka", "kf"):
        if int(A[nm]):
            kw[nm] = int(A[nm])
    model = ssl.SparseHead(V, d, L, T, M_, IDX, int(A["k"]), bool(int(A["prior"])), head=A["head"], de=int(A["de"]), **kw)
    core = model.core
    core_named = [(n, p) for n, p in model.named_parameters() if n.startswith("core.") and n not in ("core.emb", "core.pos")]
    madds_core = core.madds_per_token()
else:
    model = Head(V, d, L, T, M_, IDX, 0, bool(int(A["prior"])))
    core_named = [(n, p) for n, p in model.named_parameters() if ".blocks." in n or ".nf." in n]
    madds_core = L * 12 * d * d
params = [p for p in model.parameters() if p.requires_grad]
# fused AdamW (one pass per tensor; same update rule) for the sparse arm, whose 15-43 M parameters make the plain
# implementation a quarter of the step; the dense arm keeps the plain one so that it follows 06d exactly.
FUSED = SPARSE if int(A["fused"]) < 0 else bool(int(A["fused"]))
opt = torch.optim.AdamW(params, lr=A["lr"], betas=(0.9, 0.98), weight_decay=A["wd"], fused=FUSED)
steps = int(A["tokens"] / (BS * T)); warm = min(500, steps // 10)
lr_at = lambda s: A["lr"] * (s + 1) / warm if s < warm else A["lr"] * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
a_steps = int(A["anneal_frac"] * steps)


def k_scale_at(s):
    """every k is multiplied by this: geometric decay from `anneal` to 1 over the first anneal_frac of the steps."""
    if not SPARSE or A["anneal"] <= 1.0 or s >= a_steps:
        return 1.0
    return float(A["anneal"]) ** (1.0 - s / a_steps)


train_t = torch.from_numpy(train.astype(np.int64))


def logp(x, y):
    lp, in_sl, pesc, ht, et, need = model.logp(x, y)
    return lp, et, ht, in_sl.float(), pesc, need.float()


def dense_train_logp(model, x, y):
    """Training loss of the dense two-level model (escape_lm.Head), same values and gradients as model.logp(x, y)[0],
    without the V-wide product where it cannot matter (fast_loss=1; implementations/dense_fast_loss.py)."""
    from dense_fast_loss import head_train_logp
    return head_train_logp(model, x, y)


@torch.no_grad()
def evaluate(arr_np, limit=0, split=True):
    """every token after the first is scored once (windows of T, stride T/2, second half scored; a final window
    covers the tail). Returns the dict of 06d plus, with split, the same numbers on the strict subset."""
    model.eval()
    arr = torch.from_numpy(arr_np)
    if limit:
        arr = arr[:limit]
    n = len(arr) - 1
    half = T // 2
    starts = list(range(0, n - T + 1, half))
    covered = starts[-1] + T
    lo_of = {s: (0 if s == 0 else half) for s in starts}
    if covered < n:
        starts.append(n - T); lo_of[n - T] = covered - (n - T)
    outs = [np.zeros(n) for _ in range(6)]
    for b in range(0, len(starts), 128):
        st = starts[b:b + 128]
        x = torch.stack([arr[s:s + T] for s in st]); y = torch.stack([arr[s + 1:s + T + 1] for s in st])
        res = logp(x, y)
        res = (res[0].double(), (res[1] == y).double(), (res[2] == y).double(), res[3].double(), res[4].double(), res[5].double())
        for i, s in enumerate(st):
            lo = lo_of[s]
            for o, r in zip(outs, res):
                o[s + lo:s + T] = r[i, lo:].numpy()
    model.train()
    tg = arr[1:].numpy(); prev = arr[:-1].numpy()
    if not split:
        return {"bits_per_token_all": float(-outs[0].mean() / math.log(2)), "tokens_scored": int(n),
                "top1_acc_exact_greedy_all": float(outs[1].mean()), "true_token_in_shortlist": float(outs[3].mean()),
                "frac_positions_greedy_needs_tail": float(outs[5].mean())}

    def part(mask, nbytes):
        R_ = tc.split_bits(outs[0][mask], tg[mask], SEP, nbytes, prev[mask])
        cont = tg[mask] != SEP
        R_.update(top1_acc_exact_greedy_all=float(outs[1][mask].mean()), top1_acc_exact_greedy_content=float(outs[1][mask][cont].mean()),
                  top1_acc_head_only_greedy_content=float(outs[2][mask][cont].mean()),
                  true_token_in_shortlist=float(outs[3][mask].mean()), mean_p_escape=float(outs[4][mask].mean()),
                  frac_positions_greedy_needs_tail=float(outs[5][mask].mean()))
        return R_
    E = part(np.ones(n, dtype=bool), NBYTES)
    E["strict_subset"] = part(strict_mask, STRICT_BYTES)
    E["strict_subset"]["stories"] = int((flags == 0).sum())
    return E


def usage_report():
    """fraction of units selected at least once, and the effective number of units exp(entropy), per selection site,
    over whatever was forwarded since tracking was switched on."""
    out = {}
    for name, c in core.usage.items():
        c = np.asarray(c, dtype=np.float64)
        if name.startswith("attn"):
            c = c.reshape(core.H, -1)
            out[name] = {"units_per_head": int(c.shape[1]), "frac_ever_active_by_head": [float((r > 0).mean()) for r in c],
                         "effective_units_by_head": [float(np.exp(-(r[r > 0] / r.sum() * np.log(r[r > 0] / r.sum())).sum())) for r in c]}
        else:
            p = c[c > 0] / c.sum()
            out[name] = {"units": int(len(c)), "frac_ever_active": float((c > 0).mean()),
                         "effective_units": float(np.exp(-(p * np.log(p)).sum())),
                         "frac_active_above_tenth_of_uniform": float((c > 0.1 * c.sum() / len(c)).mean())}
    return out


def full_eval(tag):
    t1 = time.time()
    if SPARSE:
        core.usage = {}; core.track = True
    E = evaluate(ev)
    if SPARSE:
        core.track = False
        E["unit_usage_on_eval_set"] = usage_report()
    E["bytes_per_content_token"] = NBYTES / E["content_tokens"]
    D_ = evaluate(dev, split=False)
    E["dev_bits_per_token"] = D_["bits_per_token_all"]
    E["seconds"] = time.time() - t1
    print("EVAL", tag, {"bpb_excl_first": round(E["bits_per_byte_excl_first_token"], 4), "bpb_content": round(E["bits_per_byte_content"], 4),
                        "strict_bpb_excl_first": round(E["strict_subset"]["bits_per_byte_excl_first_token"], 4),
                        "strict_bpb_content": round(E["strict_subset"]["bits_per_byte_content"], 4),
                        "bits/token": round(E["bits_per_token_all"], 4), "dev bits/token": round(E["dev_bits_per_token"], 4),
                        "top1": round(E["top1_acc_exact_greedy_content"], 4), "in_list": round(E["true_token_in_shortlist"], 4),
                        "tail": round(E["frac_positions_greedy_needs_tail"], 4), "s": round(E["seconds"])}, flush=True)
    return E


n_core = sum(p.numel() for _, p in core_named)
n_total = sum(p.numel() for p in params)
R = {"name": NAME, "args": A, "vocab": V, "core_params": int(n_core), "total_trainable_params": int(n_total),
     "shortlist_index_bytes": int(index_bytes), "index_tokens": n_index, "gradient_train_tokens_available": int(len(train)),
     "dev_slice": [DEV0, DEV0 + int(A["dev_tokens"])], "steps": steps, "threads": torch.get_num_threads(),
     "madds_per_token_core": int(madds_core), "eval_stories": int(len(flags)), "eval_stories_strict": int((flags == 0).sum()),
     "eval_bytes": NBYTES, "eval_bytes_strict": STRICT_BYTES, "curve": [], "evals": []}
if SPARSE:
    R["sparse"] = {"k": core.k, "ka_per_head": core.ka, "kh": core.kh, "dff": core.dff, "H": core.H, "da": core.da,
                   "madds_breakdown_per_layer": {"qk": 2 * core.da * core.k, "attention_out": core.H * core.ka * core.d,
                                                 "ffn_in": core.k * core.dff, "ffn_out": core.kh * core.d},
                   "kf_final_read": core.kf,
                   # head per token: direct/hybrid (m+1)*kf scalar products; lowrank kf*de + (m+1)*de
                   "head_madds_candidates": (M_ + 1) * core.kf if A["head"] in ("direct", "hybrid") else core.kf * int(A["de"]) + (M_ + 1) * int(A["de"]),
                   # per tail evaluation: direct kf rows of V; lowrank V*de; hybrid kf*de (projection, only then) + V*de
                   "tail_madds": {"direct": core.kf * V, "lowrank": V * int(A["de"]), "hybrid": core.kf * int(A["de"]) + V * int(A["de"])}[A["head"]]}
out_path = os.path.join(ROOT, "results", f"n2_{NAME}.json")
ckpt = os.path.join(ROOT, "data", "ckpt", f"n2_{NAME}.pt")
state_path = os.path.join(ROOT, "data", "ckpt", f"n2_{NAME}.state.pt")
os.makedirs(os.path.dirname(ckpt), exist_ok=True)
print(NAME, A["arm"], "core params", n_core, "total", n_total, "steps", steps, "core madds/token", madds_core, flush=True)
g = torch.Generator().manual_seed(int(A["seed"])); run = 0.0; s0 = 0; elapsed0 = 0.0
if int(A["eval_only"]):
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    if os.path.exists(out_path):
        old = json.load(open(out_path)); R["curve"] = old.get("curve", []); R["evals"] = old.get("evals", [])
    R["note"] = "final metrics recomputed from the saved checkpoint with eval_only=1"
    if int(A["quant_eval"]):
        # quality of the int8-row model of the decoding engine: every row-gathered matrix replaced by scale * int8
        import sparse_stream_infer as SI
        model.load_state_dict(SI.dequantised_state(model))
        out_path = os.path.join(ROOT, "results", f"n2_{NAME}_int8rows.json")
        R["note"] = ("eval_only=1 quant_eval=1: the checkpoint with the rows of Wqk, Wo, W1, W2 and ET rounded to int8 with one "
                     "float32 scale per row (what sparse_stream_infer.load_sparse(quant='int8') decodes with)")
        R["curve"], R["evals"] = [], []
    s0 = steps
elif int(A["resume"]) and os.path.exists(state_path):
    st = torch.load(state_path, map_location="cpu", weights_only=False)
    model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); g.set_state(st["gen"])
    run, s0, elapsed0 = st["run"], st["step"], st["elapsed"]
    R["curve"], R["evals"] = st["curve"], st["evals"]
    if st.get("step0"):
        R["step0"] = st["step0"]
    R.setdefault("resumed_at_steps", []).append(s0)
    print("resumed at step", s0, flush=True)


def save_state(s_next, elapsed):
    torch.save(model.state_dict(), ckpt)
    tmp = state_path + ".tmp"
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "gen": g.get_state(), "run": run, "step": s_next,
                "elapsed": elapsed, "curve": R["curve"], "evals": R["evals"], "step0": R.get("step0")}, tmp)
    os.replace(tmp, state_path)


eval_steps = max(1, int(A["eval_every"] / (BS * T)))
PE = int(A["progress_every"])
t0 = time.time(); last_save = time.time(); stopped_early = False
if s0 == 0 and steps:
    if SPARSE:
        core.set_k_scale(k_scale_at(0))
    i0 = evaluate(ev, 40000, split=False)["bits_per_token_all"] if not int(A["pilot"]) else float("nan")
    d0 = evaluate(dev, 40000, split=False)["bits_per_token_all"]
    g0 = evaluate(train[:40000].astype(np.int64), split=False)["bits_per_token_all"]   # same protocol on gradient data
    R["step0"] = {"eval_first40k_bits": i0, "dev_first40k_bits": d0, "gradient_slice_first40k_bits": g0,
                  "note": "leak check (M17): before any update, loss on the gradient slice, on the dev slice and on the "
                          "evaluation set under the same windowed protocol"}
    print("before training: eval_first40k", round(i0, 4), "dev_first40k", round(d0, 4), "gradient_first40k", round(g0, 4), flush=True)
for s in range(s0, steps):
    for gr in opt.param_groups:
        gr["lr"] = lr_at(s)
    if SPARSE:
        core.set_k_scale(k_scale_at(s))
    ix = torch.randint(0, len(train_t) - T - 1, (BS,), generator=g)
    x = torch.stack([train_t[i:i + T] for i in ix]); y = torch.stack([train_t[i + 1:i + T + 1] for i in ix])
    # sparse arm: train_logp (same values and gradients as logp; the hybrid head computes its V-wide tail only at the
    # positions whose target is outside the short list)
    if SPARSE:
        loss = -model.train_logp(x, y).mean()
    elif int(A["fast_loss"]):
        loss = -dense_train_logp(model, x, y).mean()
    else:
        loss = -logp(x, y)[0].mean()                     # exactly the computation of 06d (stage-1 reference)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    run = loss.item() if s == 0 else 0.98 * run + 0.02 * loss.item()
    if s == 0:
        R["step0"]["train_bits_first_batch"] = run / math.log(2)   # loss of the first batch before any update
    if s % 250 == 0 or s == steps - 1:
        el = elapsed0 + time.time() - t0
        row = {"step": s, "tokens": (s + 1) * BS * T, "train_bits": run / math.log(2), "seconds": el}
        if SPARSE:
            row["k_scale"] = core.k_scale
        if s % PE == 0 or s == steps - 1:
            if SPARSE:
                core.set_k_scale(1.0)                       # progress numbers are always at the final sparsity
            if not int(A["pilot"]):
                row["eval_first40k_bits"] = evaluate(ev, 40000, split=False)["bits_per_token_all"]     # progress only
            row["dev_first40k_bits"] = evaluate(dev, 40000, split=False)["bits_per_token_all"]
        R["curve"].append(row)
        print(row, f"{(s + 1 - s0) * BS * T / max(time.time() - t0, 1e-9):.0f} tok/s", flush=True)
        json.dump(R, open(out_path, "w"), indent=1)
    if (s + 1) % eval_steps == 0 and s + 1 < steps:
        if SPARSE:
            core.set_k_scale(1.0)
        E = full_eval(f"step {s + 1}")
        E.update(step=s + 1, tokens=(s + 1) * BS * T, train_seconds=elapsed0 + time.time() - t0, k_scale_in_training=k_scale_at(s))
        R["evals"].append(E)
        json.dump(R, open(out_path, "w"), indent=1)
        save_state(s + 1, elapsed0 + time.time() - t0); last_save = time.time()
    elif time.time() - last_save > 600:
        save_state(s + 1, elapsed0 + time.time() - t0); last_save = time.time()
    if A["max_seconds"] and time.time() - t0 > A["max_seconds"]:
        save_state(s + 1, elapsed0 + time.time() - t0)
        R["stopped_early_at_step"] = s + 1; stopped_early = True
        print("max_seconds reached at step", s + 1, flush=True)
        break
if steps and s0 < steps:
    R["train_seconds"] = elapsed0 + time.time() - t0
    torch.save(model.state_dict(), ckpt)
    if not stopped_early:
        save_state(steps, R["train_seconds"])
R["machine"] = A["machine"]
R["prior_scale_a"] = float(model.a.item()); R["prior_offsets_by_context_order_0_to_3"] = model.off.tolist()
if SPARSE:
    core.set_k_scale(1.0)
if int(A["pilot"]):
    # pilot runs (choice of variant): scored on the dev slice only; the evaluation set is not touched
    if SPARSE:
        core.usage = {}; core.track = True
    D_ = evaluate(dev, split=False)
    if SPARSE:
        core.track = False
        D_["unit_usage_on_dev_slice"] = usage_report()
    R["dev"] = D_
    print("DEV", NAME, {k_: (round(v_, 4) if isinstance(v_, float) else v_) for k_, v_ in D_.items() if k_ != "unit_usage_on_dev_slice"}, flush=True)
    if SPARSE:
        print("USAGE", NAME, json.dumps({k_: (v_.get("frac_ever_active", v_.get("frac_ever_active_by_head"))) for k_, v_ in D_["unit_usage_on_dev_slice"].items()}), flush=True)
    json.dump(R, open(out_path, "w"), indent=1)
    sys.exit(0)
E = full_eval("final")
if not SPARSE:
    E["expected_output_madds_exact_greedy"] = (M_ + 1) * d + E["frac_positions_greedy_needs_tail"] * V * d
else:
    E["expected_output_madds_exact_greedy"] = R["sparse"]["head_madds_candidates"] + E["frac_positions_greedy_needs_tail"] * R["sparse"]["tail_madds"]
E["tokens"] = (R.get("stopped_early_at_step") or steps) * BS * T
R["eval"] = E
json.dump(R, open(out_path, "w"), indent=1)
