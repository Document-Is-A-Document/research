"""EXP-06j (worker p2): the best output head for the tiny two-level model on TinyStories at a fixed core and budget.

06d_tinystories_escape.py (training / evaluation on TinyStories, unchanged) ported to the cache head of
implementations/escape_cache_lm.py (unchanged), with one switch per ingredient so each is measured against the
reference (d=128 L=2 m=64 T=128 prior=1 c=0 feats=0, tokens=4e7 -> 0.701 bits/byte in w7's run):

  python experiments/06j_tinystories_cache.py NAME d=128 L=2 m=64 T=128 prior=1 c=0 feats=0 recent=0 tokens=4e7 \
         n_index=2e8 n_grad=6e7 seed=0 threads=2 machine=...
     prior   0 none, 1 raw log share (escape_lm.build_index), 2 Kneser-Ney smoothed feature (escape_lm.build_index_kn;
             same candidate lists, the stored per-candidate value differs)
     c       head slots reserved for context-cache candidates (0 = none)
     feats   1 = the 5 cache features + 3 source offsets are learned (also meaningful with c=0)
     recent  1 = cache source 3 (most recent distinct tokens)
     T       context length. tokens per step = bs*T; give bs=32 with T=256 to keep steps and tokens per step.
     c=0 feats=0 uses escape_lm.Head: exactly the model and code path of 06d (reference re-run).
  resume=1 (default): a state file data/ckpt/ts06j_<NAME>.resume.pt (model, optimiser, sampler state, curve) is written
     every 250 steps and picked up if the run is started again (containers get restarted); the JSON records each resume.
  eval_only=1: reload data/ckpt/ts06j_<NAME>.pt and recompute the final metrics.

Leak safety (M17): count statistics (index, either prior) come from train[:n_index]; gradient windows are sampled
from train[n_index : n_index+n_grad]; cache candidates and features of position t read window tokens <= t only
(tests/test_escape_cache.py, tests/test_tiny_infer_cache.py); nothing is tuned on the evaluation set. The script
records the loss of the untrained model on the first training batch and on the first 40k evaluation tokens.

Out: results/exp06j_<NAME>.json, data/ckpt/ts06j_<NAME>.pt.   Evaluation as in 06d: every token after the leading
separator scored once, windows of T, stride T/2, second half scored.
SMALL SCALE, CPU-trained. Quality numbers are hardware-independent; training speed is of the machine it ran on.
"""
import json, math, os, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
NAME = sys.argv[1]
A = dict(d=128, L=2, m=64, prior=1, tokens=4e7, seed=0, lr=3e-3, bs=64, T=128, n_index=2e8, n_grad=6e7, threads=2,
         c=0, feats=0, recent=0, eval_only=0, resume=1, save_every=250, machine="unlabelled")
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(float(v)) if isinstance(A[k], (int, float)) else v
os.environ.setdefault("NUMBA_NUM_THREADS", str(int(A["threads"])))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import tinystories_common as tc  # noqa: E402
from escape_lm import Head, batch_shortlists  # noqa: E402
from escape_cache_lm import CacheHead  # noqa: E402

d, L, T, BS, M_ = int(A["d"]), int(A["L"]), int(A["T"]), int(A["bs"]), int(A["m"])
C_, FEATS, RECENT, PRIOR = int(A["c"]), bool(int(A["feats"])), bool(int(A["recent"])), int(A["prior"])
CACHE = C_ > 0 or FEATS
torch.set_num_threads(int(A["threads"]))
torch.manual_seed(int(A["seed"])); np.random.seed(int(A["seed"]))
inf = tc.info()
V, SEP, NBYTES = inf["vocab"], inf["sep_id"], inf["eval"]["utf8_bytes_story_text"]
n_index, n_grad = int(A["n_index"]), int(A["n_grad"])


def cached_index_kn(n_index, V):
    """escape_lm.build_index_kn over train[:n_index], cached in data/idx/ (git-ignored). Build it ALONE (memory)."""
    from escape_lm import build_index_kn
    p = os.path.join(ROOT, "data", "idx", f"ts_bpe8k_succ4kn_{n_index}.npz")
    if os.path.exists(p):
        z = np.load(p)
        return [z[f"a{i}"] for i in range(len(z.files))]
    t0 = time.time()
    idx, _ = tc.load_train(n_index)
    IDX = build_index_kn(idx, V)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    np.savez(p, **{f"a{i}": a for i, a in enumerate(IDX)})
    print("KN index built", n_index, "tokens", round(time.time() - t0), "s", round(sum(a.nbytes for a in IDX) / 1e9, 3), "GB", flush=True)
    return IDX


IDX = cached_index_kn(n_index, V) if PRIOR == 2 else tc.cached_index(n_index, V)
if NAME == "build_index_only":
    import resource
    print("peak_rss_gb", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, flush=True)
    sys.exit(0)
index_bytes = sum(a.nbytes for a in IDX)
_, train = tc.load_train(n_index, n_grad)
ev = tc.load_eval().astype(np.int64)
if CACHE:
    model = CacheHead(V, d, L, T, M_, IDX, c=C_, feats=FEATS, recent=RECENT, mem_in=0, prior=bool(PRIOR))
else:
    model = Head(V, d, L, T, M_, IDX, 0, bool(PRIOR))
core_named = [(n, p) for n, p in model.named_parameters() if ".blocks." in n or ".nf." in n]
dense = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(dense, lr=A["lr"], betas=(0.9, 0.98), weight_decay=0.01)
steps = int(A["tokens"] / (BS * T)); warm = min(500, steps // 10)
lr_at = lambda s: A["lr"] * (s + 1) / warm if s < warm else A["lr"] * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
train_t = torch.from_numpy(train.astype(np.int64))


def logp(x, y, diag=False):
    """log P(y), exact-greedy token, head-only-greedy token, in-shortlist, P(esc), needs-tail, [true token in a cache
    slot, cache slots used, true token in the plain index shortlist of the same m]."""
    if not CACHE:
        lp, in_sl, pesc, ht, et, need = model.logp(x, y)
        z = torch.zeros_like(lp)
        return lp, et, ht, in_sl.float(), pesc, need.float(), z, z, in_sl.float()
    lp, in_sl, pesc, ht, et, need, cand, src = model.logp(x, y)
    if not diag:
        return (lp,)
    in_cache = ((cand == y[..., None]) & (src > 0)).any(-1).float()
    in_base = (torch.from_numpy(batch_shortlists(x.numpy(), M_, V, *IDX)[0]) == y[..., None]).any(-1).float()
    return lp, et, ht, in_sl.float(), pesc, need.float(), in_cache, (src > 0).sum(-1).float(), in_base


@torch.no_grad()
def evaluate(arr, limit=0):
    model.eval()
    arr = torch.from_numpy(arr)
    if limit:
        arr = arr[:limit]
    n = len(arr) - 1                                        # targets arr[1:], n of them
    half = T // 2
    starts = list(range(0, n - T + 1, half))
    covered = starts[-1] + T
    lo_of = {s: (0 if s == 0 else half) for s in starts}
    if covered < n:                                         # tail: one more window, only the uncovered positions scored
        starts.append(n - T); lo_of[n - T] = covered - (n - T)
    outs = [np.zeros(n) for _ in range(9)]
    EB = max(1, (32 * 128) // T)                           # 32 windows of 128: less memory than a training batch
    for b in range(0, len(starts), EB):
        st = starts[b:b + EB]
        x = torch.stack([arr[s:s + T] for s in st]); y = torch.stack([arr[s + 1:s + T + 1] for s in st])
        res = logp(x, y, diag=True)
        res = (res[0].double(), (res[1] == y).double(), (res[2] == y).double()) + tuple(r.double() for r in res[3:])
        for i, s in enumerate(st):
            lo = lo_of[s]
            for o, r in zip(outs, res):
                o[s + lo:s + T] = r[i, lo:].numpy()
    model.train()
    if limit:
        return {"bits_per_token_all": float(-outs[0].mean() / math.log(2))}
    tg, pv = arr[1:].numpy(), arr[:-1].numpy()
    story = np.cumsum(pv == SEP) - 1                        # evaluation story of every target (its end separator included)
    np.save(os.path.join(ROOT, "data", "ckpt", f"ts06j_{NAME}_eval_lp.npy"), outs[0].astype(np.float32))   # per-token log P (not in git)
    return {key: subset_metrics(outs, tg, pv, keep[story], nb) for key, (keep, nb) in SUBSETS.items()}


def subset_metrics(outs, tg, pv, mk, nbytes):
    """the metrics of 06d restricted to the tokens of the evaluation stories selected by mk; bits/byte divides by the
    UTF-8 bytes of exactly those stories."""
    o = [a[mk] for a in outs]
    tg, pv = tg[mk], pv[mk]
    R_ = tc.split_bits(o[0], tg, SEP, nbytes, pv)
    cont = tg != SEP
    R_.update(top1_acc_exact_greedy_all=float(o[1].mean()), top1_acc_exact_greedy_content=float(o[1][cont].mean()),
              top1_acc_head_only_greedy_content=float(o[2][cont].mean()),
              true_token_in_shortlist=float(o[3].mean()), mean_p_escape=float(o[4].mean()),
              frac_positions_greedy_needs_tail=float(o[5].mean()))
    if CACHE:
        ic, ib = o[6], o[8]
        bits = -o[0] / math.log(2)
        R_.update(true_token_in_cache_slot=float(ic.mean()), mean_cache_slots_used=float(o[7].mean()),
                  true_token_in_index_only_shortlist=float(ib.mean()),
                  bits_where_true_in_cache_slot=float((bits * ic).sum() / max(1.0, ic.sum())),
                  bits_where_true_in_index_only_shortlist=float((bits * ib).sum() / max(1.0, ib.sum())),
                  bits_where_true_not_in_index_only_shortlist=float((bits * (1 - ib)).sum() / max(1.0, (1 - ib).sum())))
    R_["bytes_per_content_token"] = nbytes / R_["content_tokens"]
    R_["expected_output_madds_exact_greedy"] = (M_ + 1) * d + R_["frac_positions_greedy_needs_tail"] * V * d
    R_["expected_output_madds_sampling"] = (M_ + 1) * d + R_["mean_p_escape"] * V * d
    R_["full_softmax_madds"] = V * d
    return R_


# Evaluation subsets (DATA CONTAMINATION NOTICE, experiments/tasks/COMMON.md on main-io9rgj): 602 of the 1,891 evaluation
# stories are verbatim in the raw train file, hence in the index. clean = not verbatim in train (headline);
# strict = clean and not sharing the first 120 normalised characters with a train story; all = contaminated, for the record.
_fl = json.load(open(os.path.join(ROOT, "results", "tinystories_eval_v1_flags.json")))
_texts = json.load(open(os.path.join(ROOT, "data", "tinystories", "eval_stories.json")))
_nb = np.array([len(t.encode("utf-8")) for t in _texts]); _dup = np.array(_fl["dup"]) == 1; _near = np.array(_fl["near"]) == 1
assert len(_nb) == len(_dup) == int((ev == SEP).sum()) - 1 and int(_nb.sum()) == NBYTES
SUBSETS = {"all": (np.ones(len(_nb), dtype=bool), NBYTES), "clean": (~_dup, int(_nb[~_dup].sum())), "strict": (~_dup & ~_near, int(_nb[~_dup & ~_near].sum()))}
assert SUBSETS["clean"][1] == _fl["bytes_clean"] and SUBSETS["strict"][1] == _fl["bytes_strict"]


def scalars():
    S = {"prior_scale_a": float(model.a.item()), "prior_offsets_by_context_order_0_to_3": model.off.tolist()[:4]}
    if CACHE:
        S["offset_not_index_candidate"] = float(model.off[4].item())
        S["cache_feature_weights"] = dict(zip(["log1p_n_bigram_succ", "log1p_n_token_succ", "log1p_n_in_window", "in_window", "0.2*log1p_distance"], model.wc.tolist()))
        S["cache_source_offsets_1_2_3"] = model.soff.tolist()
    return S


n_core = sum(p.numel() for _, p in core_named)
n_total = sum(p.numel() for p in model.parameters() if p.requires_grad)
R = {"name": NAME, "args": A, "vocab": V, "core_params": int(n_core), "total_trainable_params": int(n_total),
     "embedding_params": int(V * d + T * d), "shortlist_index_bytes": int(index_bytes), "index_tokens": n_index,
     "index_prior_feature": {0: "none", 1: "raw log share", 2: "Kneser-Ney smoothed log probability"}[PRIOR],
     "gradient_train_tokens_available": int(len(train)), "steps": steps, "threads": torch.get_num_threads(),
     "model_class": "escape_cache_lm.CacheHead" if CACHE else "escape_lm.Head", "ld_preload": os.environ.get("LD_PRELOAD", ""),
     "madds_per_token_core": int(L * 12 * d * d), "madds_per_token_full_softmax": int(V * d),
     "madds_per_token_head": int((M_ + 1) * d), "curve": []}
out_path = os.path.join(ROOT, "results", f"exp06j_{NAME}.json")
ckpt = os.path.join(ROOT, "data", "ckpt", f"ts06j_{NAME}.pt")
print(NAME, "core", n_core, "total", n_total, "steps", steps, "class", R["model_class"], flush=True)
if int(A["eval_only"]):
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    if os.path.exists(out_path):
        old = json.load(open(out_path))
        for k in ("curve", "step0", "train_seconds", "train_tokens_per_s"):
            if k in old:
                R[k] = old[k]
    R["note"] = "final metrics recomputed from the saved checkpoint with eval_only=1"
    steps = 0
t0 = time.time(); g = torch.Generator().manual_seed(int(A["seed"])); run = 0.0; t_eval = 0.0
rpath = ckpt.replace(".pt", ".resume.pt"); s_start = 0
if steps and int(A["resume"]) and os.path.exists(rpath):
    S_ = torch.load(rpath, map_location="cpu", weights_only=False)
    model.load_state_dict(S_["model"]); opt.load_state_dict(S_["opt"]); g.set_state(S_["gen"])
    s_start, run, t_eval = S_["next_step"], S_["run"], S_["t_eval"]
    R["curve"], R["step0"] = S_["curve"], S_["step0"]
    R["resumed_at_steps"] = S_.get("resumed_at_steps", []) + [s_start]
    t0 = time.time() - S_["elapsed"]                         # 'seconds' = training time summed over the pieces
    print("resumed at step", s_start, flush=True)
for s in range(s_start, steps):
    for gr in opt.param_groups:
        gr["lr"] = lr_at(s)
    ix = torch.randint(0, len(train_t) - T - 1, (BS,), generator=g)
    x = torch.stack([train_t[i:i + T] for i in ix]); y = torch.stack([train_t[i + 1:i + T + 1] for i in ix])
    if s == 0:                                              # leak check: untrained model, training batch vs held-out
        te = time.time()
        with torch.no_grad():
            lp0 = logp(x, y)[0]
        R["step0"] = {"train_batch_bits_all_positions": float(-lp0.mean() / math.log(2)),
                      "train_batch_bits_second_half_of_window": float(-lp0[:, T // 2:].mean() / math.log(2)),
                      "eval_first40k_bits": evaluate(ev, 40000)["bits_per_token_all"]}
        print("step0", R["step0"], flush=True)
        t_eval += time.time() - te
    loss = -logp(x, y)[0].mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(dense, 1.0)
    opt.step()
    run = loss.item() if s == 0 else 0.98 * run + 0.02 * loss.item()
    if s % 250 == 0 or s == steps - 1:
        row = {"step": s, "tokens": (s + 1) * BS * T, "train_bits": run / math.log(2), "seconds": time.time() - t0}
        if s % 1000 == 0 or s == steps - 1:
            te = time.time()
            row["eval_first40k_bits"] = evaluate(ev, 40000)["bits_per_token_all"]     # progress only, not used for any choice
            t_eval += time.time() - te
        el = time.time() - t0
        row["train_tokens_per_s_excl_progress_evals"] = (s + 1) * BS * T / max(el - t_eval, 1e-9)
        R["curve"].append(row)
        print(row, flush=True)
        json.dump(R, open(out_path, "w"), indent=1)
    if (s + 1) % int(A["save_every"]) == 0:
        os.makedirs(os.path.dirname(ckpt), exist_ok=True)
        torch.save(model.state_dict(), ckpt)                # so a run cut short by the deadline can still be evaluated
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "gen": g.get_state(), "next_step": s + 1, "run": run,
                    "t_eval": t_eval, "elapsed": time.time() - t0, "curve": R["curve"], "step0": R["step0"],
                    "resumed_at_steps": R.get("resumed_at_steps", [])}, rpath + ".tmp")
        os.replace(rpath + ".tmp", rpath)
if steps:
    R["train_seconds"] = time.time() - t0
    R["train_tokens_per_s"] = steps * BS * T / max(R["train_seconds"] - t_eval, 1e-9)
    os.makedirs(os.path.dirname(ckpt), exist_ok=True)
    torch.save(model.state_dict(), ckpt)
R["machine"] = A["machine"]
R.update(scalars())
t1 = time.time()
ES = evaluate(ev)
E = ES["all"]
R["eval_clean"], R["eval_strict"] = ES["clean"], ES["strict"]
R["eval_note"] = ("eval = all 1,891 evaluation stories: CONTAMINATED (602 are verbatim in the train file and in the index). "
                  "eval_clean = the 1,289 stories not verbatim in train (headline). eval_strict = the 1,133 of those that do not "
                  "share their first 120 normalised characters with a train story.")
R["eval"] = E; R["eval_seconds"] = time.time() - t1
print("eval_clean", ES["clean"], flush=True); print("eval_strict", ES["strict"], flush=True)
print("eval", E, flush=True)
json.dump(R, open(out_path, "w"), indent=1)
