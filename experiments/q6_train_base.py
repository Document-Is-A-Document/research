"""Task q6: two more base models on TinyStories, trained exactly like the two-level model of 06d (same split,
optimiser, schedule, evaluation: successor index from train[:2e8], gradient windows from train[2e8 : 2.6e8], disjoint).

  python experiments/q6_train_base.py NAME model=tail  [tokens=4e7 seed=0 lr=3e-3 bs=64 threads=4]
     the network's own softmax over the rest of the vocabulary is replaced by a Kneser-Ney bigram COUNT tail
     (escape_tail_lm.TailHead, EXP-04j): every part of the output except the ranking of the 64 candidates is read from
     counts and can be written
  python experiments/q6_train_base.py NAME model=cache
     context cache in the head (escape_cache_lm.CacheHead, EXP-04h: up to 16 of the 64 slots come from the current
     128-token window, 5 cache features), neural tail: the model can copy a token sequence it has never seen in training
  python experiments/q6_train_base.py NAME model=two grad=clean
     the two-level model of 06d itself, but gradient windows only from gradient-part stories that are not copies of an
     earlier train story (experiments/q6_clean_split.py): the standard split has 11% of them verbatim in the index
Out: results/q6_train_<NAME>.json, data/ckpt/ts_<NAME>.pt
"""
import json, math, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import q6_common as qc  # noqa: E402
from q6_common import mw, tc, ROOT, V  # noqa: E402

NAME = sys.argv[1]
A = dict(model="tail", tokens=4e7, d=128, L=2, m=64, seed=0, lr=3e-3, bs=64, T=128, threads=4, n_grad=6e7, grad="standard")
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(float(v)) if isinstance(A[k], (int, float)) else v
d, L, T, BS, M_ = int(A["d"]), int(A["L"]), int(A["T"]), int(A["bs"]), int(A["m"])
assert (d, L, T, M_) == (qc.D_, qc.L_, qc.T_, qc.M_)
torch.set_num_threads(int(os.environ.get("Q6_THREADS", A["threads"])))
torch.manual_seed(int(A["seed"])); np.random.seed(int(A["seed"]))
IDX, _ = qc.main_index()
t0 = time.time()
TAB = mw.tail_table_from_pairs(qc.main_pairs(), M_ + 1) if A["model"] == "tail" else None
tab_s = time.time() - t0
if A["grad"] == "clean":                                      # gradient-part stories that are not copies of an earlier story
    train = np.load(os.path.join(qc.Q6, "ts_grad_clean.npy"))
else:
    _, train = tc.load_train(qc.N_INDEX, int(A["n_grad"]))
train_t = torch.from_numpy(train.astype(np.int64))
ev = tc.load_eval().astype(np.int64)
if A["model"] == "tail":
    model = mw.TailHeadMW(V, d, L, T, M_, IDX, TAB, 0, True)
elif A["model"] == "two":                                     # the model of 06d itself (for grad=clean)
    model = mw.HeadMW(V, d, L, T, M_, IDX, 0, True)
else:
    from escape_cache_lm import CacheHead
    model = CacheHead(V, d, L, T, M_, IDX, c=16, feats=True, recent=True)
f = qc.logp_fn(model)
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=A["lr"], betas=(0.9, 0.98), weight_decay=0.01)
steps = int(A["tokens"] / (BS * T)); warm = min(500, steps // 10)
lr_at = lambda s: A["lr"] * (s + 1) / warm if s < warm else A["lr"] * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
R = {"name": NAME, "args": A, "machine": qc.MACHINE, "tail": "Kneser-Ney bigram of train[:2e8]" if TAB else "neural",
     "tail_table_seconds": tab_s, "tail_table_bytes": int(sum(a.nbytes for a in TAB)) if TAB else 0,
     "total_trainable_params": int(sum(p.numel() for p in params)),
     "steps": steps, "curve": []}
out_path = os.path.join(ROOT, "results", f"q6_train_{NAME}.json")
ckpt = os.path.join(ROOT, "data", "ckpt", f"ts_{NAME}.pt")
os.makedirs(os.path.dirname(ckpt), exist_ok=True)
print(NAME, "steps", steps, "tail table", round(tab_s, 1), "s", flush=True)
t0 = time.time(); g = torch.Generator().manual_seed(int(A["seed"])); run = 0.0
for s in range(steps):
    for gr in opt.param_groups:
        gr["lr"] = lr_at(s)
    ix = torch.randint(0, len(train_t) - T - 1, (BS,), generator=g)
    x = torch.stack([train_t[i:i + T] for i in ix]); y = torch.stack([train_t[i + 1:i + T + 1] for i in ix])
    loss = -f(x, y)[0].mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    run = loss.item() if s == 0 else 0.98 * run + 0.02 * loss.item()
    if s % 250 == 0 or s == steps - 1:
        el = time.time() - t0
        row = {"step": s, "tokens": (s + 1) * BS * T, "train_bits": run / math.log(2), "seconds": el}
        if s % 1000 == 0 or s == steps - 1:
            row["eval_first40k_bits"] = float(-qc.evaluate(model, ev, 40000)["lp"].mean() / qc.LN2)   # progress only
            model.train()
        R["curve"].append(row)
        print(row, f"{(s + 1) * BS * T / max(el, 1e-9):.0f} tok/s", flush=True)
        json.dump(R, open(out_path, "w"), indent=1)
    if s % 1000 == 999:
        torch.save(model.state_dict(), ckpt)
R["train_seconds"] = time.time() - t0
torch.save(model.state_dict(), ckpt)
R["prior_scale_a"] = float(model.a.item()); R["prior_offsets_by_context_order_0_to_3"] = model.off.tolist()
R["eval"] = qc.summarize(qc.evaluate(model, ev), qc.load_domain("ts"))
print("eval", R["eval"], flush=True)
json.dump(R, open(out_path, "w"), indent=1)
