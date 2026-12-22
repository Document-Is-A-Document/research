"""n7b (IDEAS_ROUND3 N7, form A): train and evaluate the context-mixing head (implementations/cm_head.py).

  python experiments/n7b_cm_train.py NAME data=wt103 N=5 m=64 tokens=2e7 [cache=0 cc1=0 cc2=0 cpol=0 skip=0
         use=tok,h2,tu,ntr,candw layers=1 h2bits=16 h3bits=18 bias_tok=1 bias_rank=1 lr=0.02 acc0=1 seed=0
         index_frac=0.8 grad_from=<index_frac> n_index=2e8 n_grad=6e7 eval_only=0 machine=...]
The index (experiments/n7a_cm_index.py) is built from the first part of the train stream; the mixer is trained in ONE
sequential pass over disjoint later tokens (M17) by the compiled online trainer (implementations/cm_train.py:
an Adagrad update after every scored position): windows of T tokens, stride T/2, second half scored, each gradient
token used at most once as a target, `tokens` targets in all, window order shuffled. Nothing is tuned on the test split.
Evaluation: the windows of 04g (WikiText) / 06d (TinyStories), i.e. the same scored tokens and the same amount of
context as the two-level models. bits/token of the proper distribution (head + count tail).
Out: results/n7_cm_<NAME>.json, data/ckpt/n7_cm_<NAME>.npz, data/n7_lp/<NAME>_<split>.npy (per-token log P; not in git)
Quality numbers are hardware-independent; seconds are of the machine it ran on (one thread).
"""
import json, math, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import cm_data  # noqa: E402
import cm_index as ci  # noqa: E402
import cm_head as ch  # noqa: E402
import cm_train as cmt  # noqa: E402
from cm_infer_fast import round_weights32  # noqa: E402

NAME = sys.argv[1]
A = dict(data="wt103", N=5, m=64, tokens=2e7, index_frac=0.8, grad_from=-1.0, n_index=2e8, n_grad=6e7, T=128, cache=0, cc1=0, cc2=0,
         cpol=0, cthr=0, cmin=1, tail=1, lean=0, skip=0, use="tok,h2,tu,ntr,candw", layers=1, h2bits=16, h3bits=18, bias_tok=1, bias_rank=1, lr=0.02, acc0=1.0,
         lr_final=1.0, seed=0, eval_only=0, valid_every=20, chunk=1024, machine="cloud CPU child container, not target hardware")
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(float(v)) if isinstance(A[k], (int, float)) else v
N, M_, T = int(A["N"]), int(A["m"]), int(A["T"])
half = T // 2
rng = np.random.default_rng(int(A["seed"]))
D = cm_data.load(A["data"], index_frac=float(A["index_frac"]), grad_from=float(A["grad_from"]), n_index=int(A["n_index"]),
                 n_grad=int(A["n_grad"]), need_index=False)
V = D["V"]
t0 = time.time()
idx = ci.load_cm_index(cm_data.index_dir(D["tag"], N), mmap=True)
assert idx["index_tokens"] == D["n_index"] and D["grad_start"] >= idx["index_tokens"], "index and gradient data must be disjoint"
skip = None
if int(A["skip"]):
    import cm_skip
    skip = cm_skip.load_skip(cm_skip.skip_dir(D["tag"]))
cfg = ch.make_cfg(m=M_, N=N, cc1=int(A["cc1"]), cc2=int(A["cc2"]), cache=int(A["cache"]), skip=int(A["skip"]),
                  h2bits=int(A["h2bits"]), h3bits=int(A["h3bits"]), cpol=int(A["cpol"]), cthr=int(A["cthr"]), cmin=int(A["cmin"]), tail=int(A["tail"]), lean=int(A["lean"]))
feat = ch.Features(idx, cfg, skip)
USE = tuple(u for u in A["use"].split(",") if u)
fl = cmt.make_flags(use=USE, layers=int(A["layers"]), skip=bool(int(A["skip"])), bias_tok=bool(int(A["bias_tok"])),
                    bias_rank=bool(int(A["bias_rank"])), cache=bool(int(A["cache"])), lean=bool(int(A["lean"])))
W = cmt.init_weights(V, M_, N, int(A["h2bits"]), int(A["h3bits"]))
AC = cmt.init_acc(W, float(A["acc0"]))
print("index loaded", round(time.time() - t0), "s", round(ci.index_bytes(idx) / 1e9, 2), "GB", flush=True)
BITS = 1.0 / math.log(2)
SKEYS = ("lp", "in_head", "pesc", "head_ok", "exact_ok", "need_tail", "tail_emitted", "ntr", "ttype")


def eval_groups(name, n_tok):
    """(starts, score_from) groups; the concatenated scored positions are the targets arr[1], arr[2], ... in order."""
    if A["data"] == "wt103":                                 # 04g: range(0, len - T - 1, half), no tail window
        starts = np.arange(0, n_tok - T - 1, half, dtype=np.int64)
        return [(starts[:1], 0), (starts[1:], half)]
    n = n_tok - 1                                            # 06d: every target arr[1:], a last window for the tail
    starts = np.arange(0, n - T + 1, half, dtype=np.int64)
    g = [(starts[:1], 0), (starts[1:], half)]
    covered = int(starts[-1]) + T
    if covered < n:
        g.append((np.array([n - T], dtype=np.int64), covered - (n - T)))
    return g


def evaluate(arr, name, limit=0):
    """per-target arrays (in stream order): lp (nat), in_head, pesc, head_ok, exact_ok, need_tail, tail_emitted, n_tr."""
    if limit:
        arr = arr[:limit]
    st = np.concatenate([cmt.run_pass(0, arr, starts, T, sf, feat, W, fl) for starts, sf in eval_groups(name, len(arr))])
    c = {k: st[:, i] for i, k in enumerate(SKEYS)}
    for k in ("in_head", "head_ok", "exact_ok", "need_tail", "tail_emitted"):
        c[k] = c[k] > 0.5
    return c


def summarise(c, sel=None):
    s = slice(None) if sel is None else sel
    lp = c["lp"][s]
    ih = c["in_head"][s]
    R_ = {"bits_per_token": float(-lp.mean() * BITS), "tokens_scored": int(len(lp)),
          "true_token_in_head": float(ih.mean()), "mean_p_escape": float(c["pesc"][s].mean()),
          "top1_acc_exact_greedy": float(c["exact_ok"][s].mean()), "top1_acc_head_only_greedy": float(c["head_ok"][s].mean()),
          "frac_positions_tail_compared": float(c["need_tail"][s].mean()), "frac_positions_tail_token_is_argmax": float(c["tail_emitted"][s].mean()),
          "bits_per_position_true_token_in_head": float(-lp[ih].mean() * BITS) if ih.any() else None,
          "bits_per_position_true_token_in_tail": float(-lp[~ih].mean() * BITS) if (~ih).any() else None,
          "frac_positions_with_order_N_tail": float(c["ttype"][s].mean())}
    return R_


def full_report(arr, name):
    c = evaluate(arr, name)
    R_ = summarise(c)
    R_["perplexity"] = 2 ** R_["bits_per_token"]
    R_["frac_positions_by_n_tr_1_to_N"] = [float((c["ntr"] == k).mean()) for k in range(1, N + 1)]
    n = len(c["lp"])
    R_["first_half"] = summarise(c, slice(0, n // 2)); R_["second_half"] = summarise(c, slice(n // 2, n))
    os.makedirs(os.path.join(ROOT, "data", "n7_lp"), exist_ok=True)
    np.save(os.path.join(ROOT, "data", "n7_lp", f"{NAME}_{name}.npy"), c["lp"].astype(np.float32))
    if A["data"] == "wt103":
        R_["bits_per_byte"] = R_["bits_per_token"] / D["bytes_per_token"][name]
        if name == "test":                                   # M20 item 5: also outside the verbatim train/test overlap spans
            mp = os.path.join(ROOT, "data", "n7_overlap_mask_wt103_test_n32.npy")
            if not os.path.exists(mp):
                from overlap_mask import overlap_mask
                train = np.load(os.path.join(ROOT, "data", "tok", "wt103_bpe8k_train.npy"), mmap_mode="r")
                np.save(mp, overlap_mask(train, arr, n=32))
            mask = np.load(mp)[1:1 + n]
            R_["frac_scored_tokens_inside_verbatim_overlap_spans_n32"] = float(mask.mean())
            R_["outside_overlap_spans"] = summarise(c, ~mask)
            R_["inside_overlap_spans"] = summarise(c, mask)
    else:
        import tinystories_common as tc
        import cm_ts
        inf = D["info"]
        sep = inf["sep_id"]
        tg, prev = arr[1:1 + n], arr[:n]
        R_["all_eval_stories_split_bits"] = tc.split_bits(c["lp"], tg, sep, inf["eval"]["utf8_bytes_story_text"], prev)
        R_["groups"] = cm_ts.groups(c, arr, n, sep, BITS)       # all / strict (no near-duplicates), p0's conventions
    return R_


grad = D["grad"]
avail = (len(grad) - T - 1) // half - 1
n_win = min(int(A["tokens"] / half), avail)
order = (1 + rng.permutation(avail)[:n_win]).astype(np.int64) * half      # window starts; every target used at most once
CH = int(A["chunk"])
n_chunks = max(1, int(math.ceil(n_win / CH)))
F, NC, NS, FE = ch.dims(N)
f_on = (1 if int(A["lean"]) else N) + (3 if int(A["cache"]) else 0) + (ch.NSKIP if int(A["skip"]) else 0)
R = {"name": NAME, "args": A, "vocab": V, "index_tokens": int(idx["index_tokens"]), "index_bytes": ci.index_bytes(idx),
     "index_bytes_levels_only": ci.index_bytes(idx, levels_only=True),
     "skip_lists_bytes": 0 if skip is None else int(sum(a.nbytes for part in skip for a in part)),
     "gradient_tokens_available": int(len(grad)), "gradient_targets_used": int(n_win * half),
     "mixer_params": cmt.n_params(W, fl, N, bool(int(A["cache"])), bool(int(A["skip"]))),
     "inputs_per_candidate": f_on, "madds_per_token_scoring": int(M_ * f_on + FE), "threads": 1, "curve": []}
out_path = os.path.join(ROOT, "results", f"n7_cm_{NAME}.json")
ckpt = os.path.join(ROOT, "data", "ckpt", f"n7_cm_{NAME}.npz")
os.makedirs(os.path.dirname(ckpt), exist_ok=True)
vname = "validation" if A["data"] == "wt103" else "eval"
print(NAME, "params", R["mixer_params"], "windows", n_win, flush=True)

if int(A["eval_only"]):
    z = np.load(ckpt)
    W = {k: z[k] for k in cmt.WKEYS}
    if os.path.exists(out_path):
        R["curve"] = json.load(open(out_path)).get("curve", [])
    n_chunks = 0
else:
    # leak check (M17): the untrained mixer is the count model; its loss on gradient windows and held-out text must be close
    R["step0_train_bits"] = float(-cmt.run_pass(0, grad, order[:640], T, half, feat, W, fl)[:, 0].mean() * BITS)
    R["step0_heldout_bits_first40k"] = summarise(evaluate(D["evals"][vname], vname, 40000))["bits_per_token"]
    print("step 0: train", R["step0_train_bits"], "held-out", R["step0_heldout_bits_first40k"], flush=True)
    # integrity checks on real data (both were violated silently by a stale compiled cache, see the notes):
    # (1) the compiled evaluator equals the PyTorch reference model; (2) without cache candidates the untrained mixer is
    # the Kneser-Ney model of the index (per-token values saved by n7a for target positions 5..end).
    import torch
    ev0 = D["evals"][vname]
    st_chk = np.arange(2, 8, dtype=np.int64) * 1000
    ref = ch.from_arrays(W, fl, V, M_, N, int(A["h2bits"]), int(A["h3bits"]), bool(int(A["cache"])), bool(int(A["skip"])))
    with torch.no_grad():
        lp_ref = ref.logp(feat.batch(ev0, st_chk, T, half))["lp"].numpy()
    lp_cmp = cmt.run_pass(0, ev0, st_chk, T, half, feat, W, fl)[:, 0]
    R["check_compiled_vs_pytorch_max_abs_diff_nat"] = float(np.abs(lp_ref - lp_cmp).max())
    assert R["check_compiled_vs_pytorch_max_abs_diff_nat"] < 1e-6, "compiled evaluation differs from the PyTorch reference"
    del ref
    kp = os.path.join(ROOT, "data", f"n7_kn{N}_{D['tag']}_{vname}_lp.npy")
    if os.path.exists(kp):
        kn = np.load(kp)
        tpos = (st_chk[:, None] + half + np.arange(half)[None, :] + 1).reshape(-1)
        R["check_untrained_mixer_bits"] = float(-lp_cmp.mean() * BITS)
        R["check_kneser_ney_bits_same_tokens"] = float(-kn[tpos - 5].mean() * BITS)
        print("untrained mixer", R["check_untrained_mixer_bits"], "Kneser-Ney on the same tokens", R["check_kneser_ney_bits_same_tokens"], flush=True)
        if not int(A["cache"]):
            assert abs(R["check_untrained_mixer_bits"] - R["check_kneser_ney_bits_same_tokens"]) < 0.01, "untrained mixer is not the count model"

t0 = time.time()
for ci_ in range(n_chunks):
    frac = ci_ / max(1, n_chunks - 1)
    lr = float(A["lr"]) * (1.0 + (float(A["lr_final"]) - 1.0) * frac)
    st = cmt.run_pass(1, grad, order[ci_ * CH:(ci_ + 1) * CH], T, half, feat, W, fl, AC, lr)
    row = {"chunk": ci_, "tokens": int(min((ci_ + 1) * CH, n_win) * half), "online_train_bits": float(-st[:, 0].mean() * BITS),
           "seconds": time.time() - t0}
    if ci_ % int(A["valid_every"]) == 0 or ci_ == n_chunks - 1:
        row["heldout_first40k_bits"] = summarise(evaluate(D["evals"][vname], vname, 40000))["bits_per_token"]   # progress only
        print(row, f"{row['tokens'] / max(row['seconds'], 1e-9):.0f} tok/s", flush=True)
    R["curve"].append(row)
    if ci_ % 20 == 0:
        json.dump(R, open(out_path, "w"), indent=1)
if n_chunks:
    R["train_seconds"] = time.time() - t0
    round_weights32(W)                 # the model is defined with float32 weights (evaluated and decoded as such)
    np.savez(ckpt, fl=fl, cfg=cfg, **W)
R["weights_w0"] = W["w0"].tolist(); R["weights_u0"] = W["u0"].tolist()
for name, arr in D["evals"].items():
    R[name] = full_report(arr, name)
    print(name, {k: v for k, v in R[name].items() if not isinstance(v, dict)}, flush=True)
    json.dump(R, open(out_path, "w"), indent=1)
