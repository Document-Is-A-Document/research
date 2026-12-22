"""n7i (IDEAS_ROUND3 N7, form B): train and evaluate the bitwise context-mixing model (implementations/cm_bit.py).

  python experiments/n7i_bit_train.py NAME data=wt103 N=5 tokens=2e7 [cache=0 use=node,st,tu,top,cu,cf,cf2,tok[,cls,cls1] cb=6 cd=6
         lam0=1 lam1=3 lam2=6 lr=0.01 acc0=1 seed=0 code=id eval_only=0 machine=...]
Same protocol as experiments/n7b_cm_train.py (form A): the index is built from the first part of the train stream, the
mixer is trained in ONE sequential pass over disjoint later tokens (M17) by a compiled online trainer (an Adagrad
step after every scored position), windows of T tokens, stride T/2, second half scored, each gradient token at most
once as a target, window order shuffled; nothing is tuned on the test split. Evaluation: the windows of 04g / 06d.
Out: results/n7_bit_<NAME>.json, data/ckpt/n7_bit_<NAME>.npz, data/n7_lp/<NAME>_<split>.npy (not in git)
Quality numbers are hardware-independent; seconds are of the machine it ran on (one thread).
"""
import json, math, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import cm_data  # noqa: E402
import cm_index as ci  # noqa: E402
import cm_bit as cb  # noqa: E402

NAME = sys.argv[1]
A = dict(data="wt103", N=5, tokens=2e7, index_frac=0.8, grad_from=-1.0, n_index=2e8, n_grad=6e7, T=128, cache=0,
         use="node,st,tu,top,cu,cf,cf2,tok", cb=6, cd=6, lam0=1.0, lam1=3.0, lam2=6.0, lr=0.01, acc0=1.0, lr_final=1.0, seed=0, code="id",
         eval_only=0, valid_every=20, chunk=1024, limit_eval=0, machine="cloud CPU child container, not target hardware")
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(float(v)) if isinstance(A[k], (int, float)) else v
N, T = int(A["N"]), int(A["T"])
half = T // 2
rng = np.random.default_rng(int(A["seed"]))
D = cm_data.load(A["data"], index_frac=float(A["index_frac"]), grad_from=float(A["grad_from"]), n_index=int(A["n_index"]),
                 n_grad=int(A["n_grad"]), need_index=False)
V = D["V"]
t0 = time.time()
idx = ci.load_cm_index(cm_data.index_dir(D["tag"], N), mmap=True)
assert idx["index_tokens"] == D["n_index"] and D["grad_start"] >= idx["index_tokens"], "index and gradient data must be disjoint"
suffix = "" if A["code"] == "id" else "_" + A["code"]
bidx = cb.load_bit_index(os.path.join(ROOT, "data", f"cm_bit_{D['tag']}_N{N}{suffix}"), mmap=True)
USE = tuple(u for u in A["use"].split(",") if u)
M = cb.BitModel(idx, bidx, cache=int(A["cache"]), use=USE, lam=(float(A["lam0"]), float(A["lam1"]), float(A["lam2"])),
                CB=int(A["cb"]), CD=int(A["cd"]))
AC = np.full_like(M.Wt, float(A["acc0"]))
ctx_bytes = int(sum(idx["levels"][n][k].nbytes for n in idx["levels"] for k in ("keys", "meta", "dr")))
print("index loaded", round(time.time() - t0), "s; bit lists", round(cb.bit_index_bytes(bidx) / 1e9, 2), "GB + context tables",
      round(ctx_bytes / 1e9, 2), "GB", flush=True)
BITS = 1.0 / math.log(2)
SKEYS = ("lp", "head_ok", "exact_ok", "need_tail", "top")     # head_ok = descent token correct, need_tail = search nodes


def eval_groups(name, n_tok):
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


def evaluate(arr, name, limit=0, mode=2):
    if limit:
        arr = arr[:limit]
    st = np.concatenate([M.run_pass(mode, arr, starts, T, sf) for starts, sf in eval_groups(name, len(arr))])
    c = {k: st[:, i] for i, k in enumerate(SKEYS)}
    for k in ("head_ok", "exact_ok"):
        c[k] = c[k] > 0.5
    c["in_head"] = np.ones(len(st), dtype=bool)
    return c


def summarise(c, sel=None):
    s = slice(None) if sel is None else sel
    lp = c["lp"][s]
    return {"bits_per_token": float(-lp.mean() * BITS), "tokens_scored": int(len(lp)),
            "top1_acc_exact_greedy": float(c["exact_ok"][s].mean()), "top1_acc_descent": float(c["head_ok"][s].mean()),
            "search_nodes_per_token_real_text": float(c["need_tail"][s].mean())}


def full_report(arr, name):
    c = evaluate(arr, name, int(A["limit_eval"]))
    R_ = summarise(c)
    R_["perplexity"] = 2 ** R_["bits_per_token"]
    R_["frac_positions_by_top_order_1_to_N"] = [float((c["top"] == k).mean()) for k in range(1, N + 1)]
    q = np.percentile(c["need_tail"], [50, 90, 99, 100])
    R_["search_nodes_percentiles_50_90_99_max"] = [float(x) for x in q]
    n = len(c["lp"])
    R_["first_half"] = summarise(c, slice(0, n // 2)); R_["second_half"] = summarise(c, slice(n // 2, n))
    os.makedirs(os.path.join(ROOT, "data", "n7_lp"), exist_ok=True)
    np.save(os.path.join(ROOT, "data", "n7_lp", f"{NAME}_{name}.npy"), c["lp"].astype(np.float32))
    if int(A["limit_eval"]):
        return R_
    if A["data"] == "wt103":
        R_["bits_per_byte"] = R_["bits_per_token"] / D["bytes_per_token"][name]
        if name == "test":                                   # also outside the verbatim train/test overlap spans
            mask = np.load(os.path.join(ROOT, "data", "n7_overlap_mask_wt103_test_n32.npy"))[1:1 + n]
            R_["frac_scored_tokens_inside_verbatim_overlap_spans_n32"] = float(mask.mean())
            R_["outside_overlap_spans"] = summarise(c, ~mask)
            R_["inside_overlap_spans"] = summarise(c, mask)
    else:
        import cm_ts
        g = cm_ts.groups(c, arr, n, D["info"]["sep_id"], BITS)
        for v in g.values():                                 # names that fit this model
            v["top1_acc_descent_tokens_2on"] = v.pop("top1_acc_head_only_tokens_2on")
            v["search_nodes_per_token_tokens_2on"] = v.pop("frac_positions_tail_compared_tokens_2on")
            v.pop("true_token_in_head_tokens_2on")
        R_["groups"] = g
    return R_


grad = D["grad"]
avail = (len(grad) - T - 1) // half - 1
n_win = min(int(A["tokens"] / half), avail)
order = (1 + rng.permutation(avail)[:n_win]).astype(np.int64) * half      # window starts; every target used at most once
CH = int(A["chunk"])
n_chunks = max(1, int(math.ceil(n_win / CH)))
R = {"name": NAME, "args": A, "vocab": V, "tree_depth": M.B, "index_tokens": int(idx["index_tokens"]),
     "bit_lists_bytes": cb.bit_index_bytes(bidx), "context_tables_bytes": ctx_bytes,
     "gradient_tokens_available": int(len(grad)), "gradient_targets_used": int(n_win * half),
     "mixer_params": M.n_params(), "weight_table_rows": int(M.R), "inputs_per_node": int(N + (3 if int(A["cache"]) else 0)),
     "weight_rows_per_node_at_most": int((M.off[[0, 1, 2, 5, 6, 7, 8, 9]] >= 0).sum() + (N - 1) * int((M.off[[3, 4]] >= 0).sum())),
     "threads": 1, "curve": []}
out_path = os.path.join(ROOT, "results", f"n7_bit_{NAME}.json")
ckpt = os.path.join(ROOT, "data", "ckpt", f"n7_bit_{NAME}.npz")
os.makedirs(os.path.dirname(ckpt), exist_ok=True)
vname = "validation" if A["data"] == "wt103" else "eval"
print(NAME, "params", R["mixer_params"], "windows", n_win, flush=True)

if int(A["eval_only"]):
    M.Wt[:] = np.load(ckpt)["Wt"]
    if os.path.exists(out_path):
        R["curve"] = json.load(open(out_path)).get("curve", [])
    n_chunks = 0
else:
    # leak check (M17): the untrained model is the count model; its loss on gradient windows and held-out text must be close
    R["step0_train_bits"] = float(-M.run_pass(0, grad, order[:640], T, half)[:, 0].mean() * BITS)
    R["step0_heldout_bits_first40k"] = summarise(evaluate(D["evals"][vname], vname, 40000, mode=0))["bits_per_token"]
    print("step 0: train", R["step0_train_bits"], "held-out", R["step0_heldout_bits_first40k"], flush=True)
    # integrity checks on real data: (1) the untrained model is the Kneser-Ney model of the index (per-token values saved
    # by n7a for target positions 5..end), with and without the cache inputs (their weights start at 0);
    # (2) the compiled functions equal the dense PyTorch reference at a few positions, with random weights.
    ev0 = D["evals"][vname]
    st_chk = np.arange(2, 8, dtype=np.int64) * 1000
    lp_cmp = M.run_pass(0, ev0, st_chk, T, half)[:, 0]
    kp = os.path.join(ROOT, "data", f"n7_kn{N}_{D['tag']}_{vname}_lp.npy")
    if os.path.exists(kp):
        kn = np.load(kp)
        tpos = (st_chk[:, None] + half + np.arange(half)[None, :] + 1).reshape(-1)
        R["check_untrained_model_bits"] = float(-lp_cmp.mean() * BITS)
        R["check_kneser_ney_bits_same_tokens"] = float(-kn[tpos - 5].mean() * BITS)
        R["check_untrained_vs_kneser_ney_max_abs_diff_nat"] = float(np.abs(lp_cmp - kn[tpos - 5]).max())
        print("untrained model", R["check_untrained_model_bits"], "Kneser-Ney on the same tokens", R["check_kneser_ney_bits_same_tokens"],
              "max |diff| nat", R["check_untrained_vs_kneser_ney_max_abs_diff_nat"], flush=True)
        assert R["check_untrained_vs_kneser_ney_max_abs_diff_nat"] < 1e-6, "the untrained model is not the count model"
    keep = M.Wt.copy()
    M.Wt += 0.2 * np.random.default_rng(1).standard_normal(M.Wt.shape)
    ref = cb.BitRef(M)
    worst = 0.0; s1 = 0.0
    e64 = np.asarray(ev0[:9000]).astype(np.int64)
    for t_, w_ in ((2100, 2000), (4127, 4000), (8002, 8000)):
        a_ = M.logps(e64, t_, w_); b_ = ref.logp(e64, t_, w_).numpy()
        worst = max(worst, float(np.abs(a_ - b_).max())); s1 = max(s1, abs(float(np.exp(a_).sum()) - 1.0))
        assert M.argmax(e64, t_, w_)[0] == int(np.argmax(b_))
    R["check_compiled_vs_dense_reference_max_abs_diff_nat_random_weights"] = worst
    R["check_sum_of_probabilities_minus_1_max_abs"] = s1
    print("compiled vs dense reference", worst, "sum - 1", s1, flush=True)
    assert worst < 1e-8 and s1 < 1e-9
    M.Wt[:] = keep
    del ref, keep

t0 = time.time()
for ci_ in range(n_chunks):
    frac = ci_ / max(1, n_chunks - 1)
    lr = float(A["lr"]) * (1.0 + (float(A["lr_final"]) - 1.0) * frac)
    st = M.run_pass(1, grad, order[ci_ * CH:(ci_ + 1) * CH], T, half, AC=AC, lr=lr)
    row = {"chunk": ci_, "tokens": int(min((ci_ + 1) * CH, n_win) * half), "online_train_bits": float(-st[:, 0].mean() * BITS),
           "seconds": time.time() - t0}
    if ci_ % int(A["valid_every"]) == 0 or ci_ == n_chunks - 1:
        row["heldout_first40k_bits"] = summarise(evaluate(D["evals"][vname], vname, 40000, mode=0))["bits_per_token"]   # progress only
        print(row, f"{row['tokens'] / max(row['seconds'], 1e-9):.0f} tok/s", flush=True)
    R["curve"].append(row)
    if ci_ % 20 == 0:
        json.dump(R, open(out_path, "w"), indent=1)
if n_chunks:
    R["train_seconds"] = time.time() - t0
    np.savez(ckpt, Wt=M.Wt, cfg=M.cfg, off=M.off, lam=M.lam, use=np.array(M.use))
R["weights_const_row"] = M.Wt[M.off[0]].tolist()
for name, arr in D["evals"].items():
    t1 = time.time()
    R[name] = full_report(arr, name)
    R[name]["eval_seconds_with_exact_search"] = time.time() - t1
    print(name, {k: v for k, v in R[name].items() if not isinstance(v, dict)}, flush=True)
    json.dump(R, open(out_path, "w"), indent=1)
