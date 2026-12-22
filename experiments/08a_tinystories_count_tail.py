"""EXP-08a (worker p8): the count-tail two-level model of EXP-04j (implementations/escape_tail_lm.py, unchanged) on the
TinyStories stream of EXP-06; a port of experiments/04j_count_tail.py to the data, split, schedule and evaluation of
experiments/06d_tinystories_escape.py.

  python experiments/08a_tinystories_count_tail.py NAME tail=bigram d=128 L=2 m=64 prior=1 tokens=4e7 n_index=2e8 n_grad=6e7
         [seed=0 threads=2 eval_only=0 ckpt=NAME out=NAME machine=...]
     tail=bigram  : interpolated Kneser-Ney bigram of train[:n_index]   (no full-vocabulary product in training/decoding)
     tail=unigram : add-1/2 unigram of train[:n_index]
     tail=neural  : escape_lm.Head (the model of 06d); meant for eval_only=1 on a checkpoint trained by 06d, to get the
                    in-list / tail split of its bits with exactly the same code path as the count-tail rows.
     eval_only=1  : no training; load data/ckpt/ts_<ckpt>.pt and evaluate with the tail given here. Because the head
                    network does not depend on a fixed tail distribution (w9, caveat 2), this also measures a
                    count tail SWAPPED INTO a checkpoint trained with another tail (e.g. the neural one).
Leak safety (M17): successor index and tail counts from train[:n_index]; gradient windows from
train[n_index : n_index + n_grad]; nothing is tuned on the evaluation set.
Out: results/exp08_ts_<out>.json, data/ckpt/ts_<NAME>.pt (training runs only).
Evaluation and bits/byte conventions: exactly those of 06d (tinystories_common.split_bits).
SMALL SCALE, CPU-trained. Quality numbers are hardware-independent; training speed is of the machine it ran on.
"""
import json, math, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tinystories_common as tc  # noqa: E402
from escape_lm import Head  # noqa: E402
from escape_tail_lm import TailHead, build_tail_table, tail_q  # noqa: E402

NAME = sys.argv[1]
A = dict(d=128, L=2, m=64, prior=1, tokens=4e7, seed=0, lr=3e-3, bs=64, T=128, n_index=2e8, n_grad=6e7, tail="bigram",
         threads=2, eval_only=0, kn_check=1, ckpt="", out="", machine="unlabelled")
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(float(v)) if isinstance(A[k], (int, float)) else v
d, L, T, BS, M_ = int(A["d"]), int(A["L"]), int(A["T"]), int(A["bs"]), int(A["m"])
CK, OUT = A["ckpt"] or NAME, A["out"] or NAME
torch.set_num_threads(int(A["threads"]))
torch.manual_seed(int(A["seed"])); np.random.seed(int(A["seed"]))
inf = tc.info()
V, SEP, NBYTES = inf["vocab"], inf["sep_id"], inf["eval"]["utf8_bytes_story_text"]
n_index, n_grad = int(A["n_index"]), int(A["n_grad"])
ev = tc.load_eval().astype(np.int64)


def cached_tail_table(kind, K):
    """build_tail_table over train[:n_index], cached in data/idx/ (git-ignored); the check against
    ngram.KneserNey(order 2) on the same data is run when the table is built and stored beside it."""
    p = os.path.join(ROOT, "data", "idx", f"ts_bpe8k_tail_{kind}_{n_index}_K{K}.npz")
    pj = p[:-4] + ".json"
    if os.path.exists(p) and os.path.exists(pj):
        z = np.load(p)
        return tuple(z[f"a{i}"] for i in range(6)), json.load(open(pj))
    t0 = time.time()
    idx, _ = tc.load_train(n_index)
    TAB = build_tail_table(idx, V, kind, K)
    X = {"tail_table_seconds": time.time() - t0, "tail_table_bytes": int(sum(a.nbytes for a in TAB)),
         "tail_table_bigram_entries": int(len(TAB[1])), "tail_table_top_list_length": int(K)}
    if kind == "bigram" and int(A["kn_check"]):
        from ngram import KneserNey
        kn = KneserNey(idx, 2, V)
        pos = np.random.default_rng(123).integers(1, len(ev), 20000)
        ref, _ = kn.logprob(ev, pos)
        got = np.log(np.array([tail_q(int(ev[q - 1]), int(ev[q]), *TAB[:5]) for q in pos]))
        X["kn_check_max_abs_logprob_diff"] = float(np.abs(ref - got).max())
        X["kn_check_positions"] = int(len(pos))
        X["kn_bigram_bits_per_token_on_those_eval_positions"] = float(-ref.mean() / math.log(2))
        del kn
        assert X["kn_check_max_abs_logprob_diff"] < 1e-9, X
    del idx
    os.makedirs(os.path.dirname(p), exist_ok=True)
    np.savez(p, **{f"a{i}": a for i, a in enumerate(TAB)})
    json.dump(X, open(pj, "w"))
    return TAB, X


extra = {}
TAB = None
if A["tail"] != "neural":
    TAB, extra = cached_tail_table(A["tail"], M_ + 1)
    print("tail table", A["tail"], extra, flush=True)
IDX = tc.cached_index(n_index, V)
index_bytes = sum(a.nbytes for a in IDX)
if A["tail"] == "neural":
    model = Head(V, d, L, T, M_, IDX, 0, bool(int(A["prior"])))

    def logp(x, y):
        lp, in_sl, pesc, ht, et, need = model.logp(x, y)
        return {"lp": lp, "in_sl": in_sl, "pesc": pesc, "head_tok": ht, "exact_tok": et, "tail_wins": et != ht, "need": need}
else:
    model = TailHead(V, d, L, T, M_, IDX, TAB, 0, bool(int(A["prior"])), False)

    def logp(x, y):
        r = model.logp(x, y)
        r["need"] = r["lesc"] > r["lc"].max(-1)[0]
        return r
dense = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(dense, lr=A["lr"], betas=(0.9, 0.98), weight_decay=0.01)
steps = int(A["tokens"] / (BS * T)); warm = min(500, steps // 10)
lr_at = lambda s: A["lr"] * (s + 1) / warm if s < warm else A["lr"] * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))


@torch.no_grad()
def evaluate(arr, limit=0):
    """same windows as 06d: every token after the leading separator scored once, >= T/2 tokens of context."""
    model.eval()
    arr = torch.from_numpy(arr)
    if limit:
        arr = arr[:limit]
    n = len(arr) - 1
    half = T // 2
    starts = list(range(0, n - T + 1, half))
    covered = starts[-1] + T
    lo_of = {s: (0 if s == 0 else half) for s in starts}
    if covered < n:
        starts.append(n - T); lo_of[n - T] = covered - (n - T)
    keys = ("lp", "exact_ok", "head_ok", "in_sl", "pesc", "need", "tail_wins")
    outs = {k: np.zeros(n) for k in keys}
    for b in range(0, len(starts), 128):
        st = starts[b:b + 128]
        x = torch.stack([arr[s:s + T] for s in st]); y = torch.stack([arr[s + 1:s + T + 1] for s in st])
        r = logp(x, y)
        res = {"lp": r["lp"].double(), "exact_ok": (r["exact_tok"] == y).double(), "head_ok": (r["head_tok"] == y).double(),
               "in_sl": r["in_sl"].double(), "pesc": r["pesc"].double(), "need": r["need"].double(), "tail_wins": r["tail_wins"].double()}
        for i, s in enumerate(st):
            lo = lo_of[s]
            for k in keys:
                outs[k][s + lo:s + T] = res[k][i, lo:].numpy()
    model.train()
    tg = arr[1:].numpy()
    ln2 = math.log(2)
    if limit:
        return {"bits_per_token_all": float(-outs["lp"].mean() / ln2)}
    R_ = tc.split_bits(outs["lp"], tg, SEP, NBYTES, arr[:-1].numpy())
    cont = tg != SEP
    inm = outs["in_sl"] > 0.5
    R_.update(top1_acc_exact_greedy_all=float(outs["exact_ok"].mean()), top1_acc_exact_greedy_content=float(outs["exact_ok"][cont].mean()),
              top1_acc_head_only_greedy_content=float(outs["head_ok"][cont].mean()),
              true_token_in_shortlist=float(outs["in_sl"].mean()), mean_p_escape=float(outs["pesc"].mean()),
              frac_positions_p_escape_exceeds_best_candidate=float(outs["need"].mean()),
              frac_positions_exact_greedy_token_is_tail_token=float(outs["tail_wins"].mean()),
              bits_per_position_when_true_token_in_list=float(-outs["lp"][inm].mean() / ln2),
              bits_per_position_when_true_token_in_tail=float(-outs["lp"][~inm].mean() / ln2),
              bits_per_token_all_contributed_by_in_list_positions=float(-outs["lp"][inm].sum() / n / ln2),
              bits_per_token_all_contributed_by_tail_positions=float(-outs["lp"][~inm].sum() / n / ln2),
              bits_per_byte_content_contributed_by_tail_positions=float(-outs["lp"][~inm & cont].sum() / ln2 / NBYTES))
    return R_


n_core = sum(p.numel() for n, p in model.named_parameters() if ".blocks." in n or ".nf." in n)
n_total = sum(p.numel() for p in model.parameters() if p.requires_grad)
R = {"name": OUT, "checkpoint": CK, "args": A, "vocab": V, "core_params": int(n_core), "total_trainable_params": int(n_total),
     "shortlist_index_bytes": int(index_bytes), "index_tokens": n_index, "steps": steps, "threads": torch.get_num_threads(),
     "madds_per_token_core": int(L * 12 * d * d), "madds_per_token_head": int((M_ + 1) * d), **extra, "curve": []}
out_path = os.path.join(ROOT, "results", f"exp08_ts_{OUT}.json")
ckpt = os.path.join(ROOT, "data", "ckpt", f"ts_{CK}.pt")
print(OUT, "core", n_core, "total", n_total, "steps", steps, flush=True)
if int(A["eval_only"]):
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    R["note"] = f"eval_only=1: checkpoint ts_{CK}.pt evaluated with tail={A['tail']}; no training in this run"
    steps = 0
else:
    _, train = tc.load_train(n_index, n_grad)
    train_t = torch.from_numpy(train.astype(np.int64))
    R["gradient_train_tokens_available"] = int(len(train))
t0 = time.time(); g = torch.Generator().manual_seed(int(A["seed"])); run = 0.0
for s in range(steps):
    for gr in opt.param_groups:
        gr["lr"] = lr_at(s)
    ix = torch.randint(0, len(train_t) - T - 1, (BS,), generator=g)
    x = torch.stack([train_t[i:i + T] for i in ix]); y = torch.stack([train_t[i + 1:i + T + 1] for i in ix])
    loss = -logp(x, y)["lp"].mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(dense, 1.0)
    opt.step()
    run = loss.item() if s == 0 else 0.98 * run + 0.02 * loss.item()
    if s % 250 == 0 or s == steps - 1:
        el = time.time() - t0
        row = {"step": s, "tokens": (s + 1) * BS * T, "train_bits": run / math.log(2), "seconds": el}
        if s % 1000 == 0 or s == steps - 1:
            row["eval_first40k_bits"] = evaluate(ev, 40000)["bits_per_token_all"]     # progress only, not used for any choice
        R["curve"].append(row)
        print(row, f"{(s + 1) * BS * T / max(el, 1e-9):.0f} tok/s", flush=True)
        json.dump(R, open(out_path, "w"), indent=1)
    if s % 1000 == 999:
        os.makedirs(os.path.dirname(ckpt), exist_ok=True)
        torch.save(model.state_dict(), ckpt)
if steps:
    R["train_seconds"] = time.time() - t0
    os.makedirs(os.path.dirname(ckpt), exist_ok=True)
    torch.save(model.state_dict(), ckpt)
R["machine"] = A["machine"]
R["prior_scale_a"] = float(model.a.item()); R["prior_offsets_by_context_order_0_to_3"] = model.off.tolist()
t1 = time.time()
E = evaluate(ev)
E["bytes_per_content_token"] = NBYTES / E["content_tokens"]
R["eval"] = E; R["eval_seconds"] = time.time() - t1
print("eval", E, flush=True)
json.dump(R, open(out_path, "w"), indent=1)
