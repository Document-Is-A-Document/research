"""EXP-04j: the two-level shortlist output layer of EXP-04g (M17) with a COUNT tail instead of the neural tail,
so that no full-vocabulary matrix product is needed in training or in decoding.

  head : softmax over the m n-gram-successor candidates S(c) plus one ESCAPE unit (unchanged from 04g)
  tail : P(w) = P(ESC) * q(w | c) / (1 - sum_{s in S(c)} q(s | c)),  q a fixed count distribution:
           tail=unigram : add-1/2 smoothed unigram distribution of the index data
           tail=bigram  : interpolated Kneser-Ney bigram P(w | x_t) of the index data (= ngram.KneserNey order 2)
           tail=neural  : the original model of 04g (escape_lm.Head), re-run here only to get the same diagnostics
  fixed_mass=1 : Bengio-style ablation, P(w in S(c)) = sum_S q (not learned), the network only ranks inside the list.

  python experiments/04j_count_tail.py NAME tail=unigram d=128 L=2 m=64 prior=1 tokens=2e7 index_frac=0.8 grad_from=0.8 seed=0 [fixed_mass=1]
Same data split, optimiser, schedule and evaluation as experiments/04g_escape_softmax.py.
Leak safety: index, unigram and bigram statistics come from the first index_frac of the training split only;
gradient training uses the split from grad_from on; nothing is tuned on the test split.
Out: results/exp04j_<NAME>.json, data/ckpt/<NAME>.pt
SMALL SCALE, CPU-trained. Quality numbers are hardware-independent; training speed is of the machine it ran on.
"""
import json, math, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from escape_lm import Head, build_index  # noqa: E402
from escape_tail_lm import TailHead, build_tail_table, tail_q  # noqa: E402

NAME = sys.argv[1]
A = dict(d=128, L=2, m=64, prior=1, mem_in=0, tokens=2e7, seed=0, lr=3e-3, bs=64, T=128, tok="bpe8k", index_frac=0.8,
         grad_from=-1.0, tail="unigram", fixed_mass=0, kn_check=1, machine="unlabelled")
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(float(v)) if isinstance(A[k], (int, float)) else v
d, L, T, BS, M_ = int(A["d"]), int(A["L"]), int(A["T"]), int(A["bs"]), int(A["m"])
torch.manual_seed(int(A["seed"])); np.random.seed(int(A["seed"]))
info = json.load(open(os.path.join(ROOT, "results", f"exp04a_tokenize_{A['tok']}.json")))
V = info["vocab"]
ld = lambda s: np.load(os.path.join(ROOT, "data", "tok", f"wt103_{A['tok']}_{s}.npy"))
train, valid, test = ld("train"), ld("validation"), ld("test")

n_index = int(len(train) * float(A["index_frac"]))
n_grad = int(len(train) * (float(A["grad_from"]) if float(A["grad_from"]) >= 0 else float(A["index_frac"])))
assert n_grad >= n_index, "gradient data must not overlap the index"
extra = {}
TAB = None
t0 = time.time()
if A["tail"] != "neural":
    TAB = build_tail_table(train[:n_index], V, A["tail"], M_ + 1)
    extra["tail_table_seconds"] = time.time() - t0
    extra["tail_table_bytes"] = int(sum(a.nbytes for a in TAB))
    extra["tail_table_bigram_entries"] = int(len(TAB[1]))
    if A["tail"] == "bigram" and int(A["kn_check"]):
        # the table must equal ngram.KneserNey(order 2) built on the same index data: check on random validation positions
        from ngram import KneserNey
        kn = KneserNey(train[:n_index], 2, V)
        pos = np.random.default_rng(123).integers(1, len(valid), 20000)
        ref, _ = kn.logprob(valid, pos)
        got = np.log(np.array([tail_q(int(valid[p - 1]), int(valid[p]), *TAB[:5]) for p in pos]))
        extra["kn_check_max_abs_logprob_diff"] = float(np.abs(ref - got).max())
        extra["kn_check_positions"] = int(len(pos))
        extra["kn_bigram_bits_per_token_on_those_positions"] = float(-ref.mean() / math.log(2))
        del kn
        assert extra["kn_check_max_abs_logprob_diff"] < 1e-9, extra
    print("tail table", A["tail"], extra, flush=True)
t0 = time.time()
IDX = build_index(train[:n_index], V)
train = train[n_grad:]
index_bytes = sum(a.nbytes for a in IDX)
print("index", round(time.time() - t0), "s", round(index_bytes / 1e9, 2), "GB", flush=True)

if A["tail"] == "neural":
    model = Head(V, d, L, T, M_, IDX, int(A["mem_in"]), bool(int(A["prior"])))

    def logp(x, y):
        lp, in_sl, pesc, ht, et, need = model.logp(x, y)
        return {"lp": lp, "in_sl": in_sl, "pesc": pesc, "head_tok": ht, "exact_tok": et, "tail_wins": et != ht, "need": need}
else:
    model = TailHead(V, d, L, T, M_, IDX, TAB, int(A["mem_in"]), bool(int(A["prior"])), bool(int(A["fixed_mass"])))
    if int(A["fixed_mass"]):
        for p in model.esc.parameters():
            p.requires_grad_(False)

    def logp(x, y):
        r = model.logp(x, y)
        r["need"] = torch.ones_like(r["in_sl"]) if model.fixed_mass else r["lesc"] > r["lc"].max(-1)[0]
        return r
sparse = [p for n, p in model.named_parameters() if ".min." in n]
dense = [p for n, p in model.named_parameters() if ".min." not in n and p.requires_grad]
opt = torch.optim.AdamW(dense, lr=A["lr"], betas=(0.9, 0.98), weight_decay=0.01)
opt_s = torch.optim.SparseAdam(sparse, lr=A["lr"]) if sparse else None
steps = int(A["tokens"] / (BS * T)); warm = min(500, steps // 10)
lr_at = lambda s: A["lr"] * (s + 1) / warm if s < warm else A["lr"] * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
train_t = torch.from_numpy(train.astype(np.int64))


@torch.no_grad()
def evaluate(arr, limit=0):
    model.eval()
    arr = torch.from_numpy(arr.astype(np.int64))
    if limit:
        arr = arr[:limit]
    half = T // 2
    starts = list(range(0, len(arr) - T - 1, half))
    acc = {k: [] for k in ("lp", "in", "pesc", "head_ok", "exact_ok", "need", "tailtok")}
    for b in range(0, len(starts), 128):
        st = starts[b:b + 128]
        x = torch.stack([arr[s:s + T] for s in st]); y = torch.stack([arr[s + 1:s + T + 1] for s in st])
        r = logp(x, y)
        for i, s in enumerate(st):
            sl = slice(0 if s == 0 else half, T)
            acc["lp"].append(r["lp"][i, sl].double()); acc["in"].append(r["in_sl"][i, sl].float()); acc["pesc"].append(r["pesc"][i, sl])
            acc["head_ok"].append((r["head_tok"][i, sl] == y[i, sl]).float()); acc["exact_ok"].append((r["exact_tok"][i, sl] == y[i, sl]).float())
            acc["need"].append(r["need"][i, sl].float()); acc["tailtok"].append(r["tail_wins"][i, sl].float())
    model.train()
    c = {k: torch.cat(v) for k, v in acc.items()}
    ln2 = math.log(2)
    bits = float(-c["lp"].mean() / ln2)
    inm = c["in"] > 0.5
    return {"bits_per_token": bits, "perplexity": 2 ** bits, "tokens_scored": int(len(c["lp"])),
            "true_token_in_shortlist": float(c["in"].mean()), "mean_p_escape": float(c["pesc"].mean()),
            "top1_acc_exact_greedy": float(c["exact_ok"].mean()), "top1_acc_head_only_greedy": float(c["head_ok"].mean()),
            "frac_positions_p_escape_exceeds_best_candidate": float(c["need"].mean()),
            "frac_positions_exact_greedy_token_is_tail_token": float(c["tailtok"].mean()),
            "bits_per_position_when_true_token_in_list": float(-c["lp"][inm].mean() / ln2),
            "bits_per_position_when_true_token_in_tail": float(-c["lp"][~inm].mean() / ln2),
            "bits_per_token_contributed_by_in_list_positions": float(-c["lp"][inm].sum() / len(c["lp"]) / ln2),
            "bits_per_token_contributed_by_tail_positions": float(-c["lp"][~inm].sum() / len(c["lp"]) / ln2)}


n_core = sum(p.numel() for n, p in model.named_parameters() if ".blocks." in n or ".nf." in n)
R = {"name": NAME, "args": A, "vocab": V, "core_params": int(n_core), "memory_params": int(sum(p.numel() for p in sparse)),
     "shortlist_index_bytes": int(index_bytes), "index_tokens": int(n_index), "gradient_train_tokens_available": int(len(train)),
     "steps": steps, "threads": torch.get_num_threads(), **extra, "curve": []}
out_path = os.path.join(ROOT, "results", f"exp04j_{NAME}.json")
print(NAME, "core", n_core, "steps", steps, flush=True)
t0 = time.time(); g = torch.Generator().manual_seed(int(A["seed"])); run = 0.0
for s in range(steps):
    for gr in opt.param_groups:
        gr["lr"] = lr_at(s)
    if opt_s:
        for gr in opt_s.param_groups:
            gr["lr"] = lr_at(s)
    ix = torch.randint(0, len(train_t) - T - 1, (BS,), generator=g)
    x = torch.stack([train_t[i:i + T] for i in ix]); y = torch.stack([train_t[i + 1:i + T + 1] for i in ix])
    loss = -logp(x, y)["lp"].mean()
    opt.zero_grad(set_to_none=True)
    if opt_s:
        opt_s.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(dense, 1.0)
    opt.step()
    if opt_s:
        opt_s.step()
    run = loss.item() if s == 0 else 0.98 * run + 0.02 * loss.item()
    if s % 500 == 0 or s == steps - 1:
        el = time.time() - t0
        row = {"step": s, "tokens": (s + 1) * BS * T, "train_bits": run / math.log(2), "seconds": el}
        if s % 2500 == 0 or s == steps - 1:
            row["valid_bits"] = evaluate(valid, 40000)["bits_per_token"]
        R["curve"].append(row)
        print(row, f"{(s + 1) * BS * T / max(el, 1e-9):.0f} tok/s", flush=True)
        json.dump(R, open(out_path, "w"), indent=1)
R["train_seconds"] = time.time() - t0
R["machine"] = A["machine"]
os.makedirs(os.path.join(ROOT, "data", "ckpt"), exist_ok=True)
torch.save(model.state_dict(), os.path.join(ROOT, "data", "ckpt", f"{NAME}.pt"))
R["prior_scale_a"] = float(model.a.item()); R["prior_offsets_by_context_order_0_to_3"] = model.off.tolist()
for sname, arr in (("valid", valid), ("test", test)):
    R[sname] = evaluate(arr)
    R[sname]["bits_per_byte"] = R[sname]["bits_per_token"] / info["splits"]["test" if sname == "test" else "validation"]["bytes_per_token"]
    print(sname, R[sname], flush=True)
    json.dump(R, open(out_path, "w"), indent=1)
