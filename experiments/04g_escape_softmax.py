"""EXP-04g (nodes E3, G3, M9): a two-level output layer whose first level is the n-gram successor shortlist.

  head : softmax over the m shortlist candidates of the current context plus one ESCAPE unit
  tail : ordinary softmax over the rest of the vocabulary, evaluated only after an escape
  P(w) = P_head(w)                         if w is in the shortlist
       = P_head(ESC) * P_tail(w)           otherwise
This is a proper distribution over the whole vocabulary, so bits/token is comparable with a full softmax
(it is an adaptive softmax whose head cluster depends on the context). Optionally each candidate logit gets a
count prior: a * log(successor share) + offset[context order]  (a, offsets learned; 5 scalars).
Greedy decoding is exact for this model with the head alone whenever the best candidate's probability is at
least P(ESC); the tail (V*d multiply-adds) is needed only otherwise.

  python experiments/04g_escape_softmax.py NAME d=128 L=2 m=64 prior=1 mem_in=0 tokens=2e7 [seed=0 lr=3e-3 index_frac=0.8 grad_from=0.8]
     index_frac: the index is built from the first index_frac of the corpus; grad_from: gradient training uses the
     corpus from that fraction on (default = index_frac). They must not overlap (see M17).
     dump=1 (worker a1): also write the per-position quantities of the final validation and test evaluation to
       data/dump/exp04g_<NAME>_<valid|test>.npz: lp (natural-log probability of the scored token; element i belongs to
       token arr[i+1] of the split), in_shortlist, p_escape, need_tail, head_ok, exact_ok. Default 0 = unchanged.
     eval_only=1 (worker a1): no training; load data/ckpt/<NAME>.pt and redo the final evaluation (the old curve
       and train_seconds in results/exp04g_<NAME>.json are kept). Default 0 = unchanged.
     device=cpu|cuda|auto (default cpu = the behaviour before worker r2 added the option): where the network is
     trained and evaluated. The candidate lookup (numba) always stays on the CPU. eval_bs: evaluation windows per
     batch (default 128; lower it if a small GPU runs out of memory). GPU and CPU runs are not bit-identical.
Out: results/exp04g_<NAME>.json, data/ckpt/<NAME>.pt
SMALL SCALE, CPU-trained. Quality numbers are hardware-independent; training speed is of the machine it ran on.
"""
import json, math, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from escape_lm import Head, build_index, build_index_kn  # noqa: E402
from gpu_info import cuda_memory  # noqa: E402

NAME = sys.argv[1]
A = dict(d=128, L=2, m=64, prior=1, mem_in=0, tokens=2e7, seed=0, lr=3e-3, bs=64, T=128, tok="bpe8k", index_frac=0.8, grad_from=-1.0, machine="unlabelled", dump=0, eval_only=0, device="cpu", eval_bs=128)
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(float(v)) if isinstance(A[k], (int, float)) else v
d, L, T, BS, M_ = int(A["d"]), int(A["L"]), int(A["T"]), int(A["bs"]), int(A["m"])
torch.manual_seed(int(A["seed"])); np.random.seed(int(A["seed"]))
info = json.load(open(os.path.join(ROOT, "results", f"exp04a_tokenize_{A['tok']}.json")))
V = info["vocab"]
ld = lambda s: np.load(os.path.join(ROOT, "data", "tok", f"wt103_{A['tok']}_{s}.npy"))
train, valid, test = ld("train"), ld("validation"), ld("test")

# ---- successor index with per-candidate log share --------------------------------------------------------------
# The successor index must not contain the positions the network is trained on: otherwise the count features
# of a training position include its own target (for a rare context the target is the only successor, share 1.0)
# and the network learns to trust counts far more than it can at test time. (Seen in the first attempt: training
# loss 3.0 bits after 4 M tokens against 6.6 held out.) So: index from the first index_frac of the corpus,
# gradient training only on the rest.
n_index = int(len(train) * float(A["index_frac"]))
t0 = time.time()
IDX = (build_index_kn if int(A["prior"]) == 2 else build_index)(train[:n_index], V)   # prior=2: Kneser-Ney smoothed feature
n_grad = int(len(train) * (float(A["grad_from"]) if float(A["grad_from"]) >= 0 else float(A["index_frac"])))
assert n_grad >= n_index, "gradient data must not overlap the index"
train = train[n_grad:]
index_bytes = sum(a.nbytes for a in IDX)
print("index", round(time.time() - t0), "s", round(index_bytes / 1e9, 2), "GB", flush=True)


model = Head(V, d, L, T, M_, IDX, int(A["mem_in"]), bool(int(A["prior"])))
dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if A["device"] == "auto" else A["device"])
model.to(dev)                                    # initialised on the CPU (same initial weights as a CPU run), then moved
sparse = [p for n, p in model.named_parameters() if ".min." in n]
dense = [p for n, p in model.named_parameters() if ".min." not in n and p.requires_grad]
opt = torch.optim.AdamW(dense, lr=A["lr"], betas=(0.9, 0.98), weight_decay=0.01)
opt_s = torch.optim.SparseAdam(sparse, lr=A["lr"]) if sparse else None
steps = int(A["tokens"] / (BS * T)); warm = min(500, steps // 10)
lr_at = lambda s: A["lr"] * (s + 1) / warm if s < warm else A["lr"] * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
train_t = torch.from_numpy(train.astype(np.int64))


@torch.no_grad()
def evaluate(arr, limit=0, dump_path=None):
    model.eval()
    arr = torch.from_numpy(arr.astype(np.int64))
    if limit:
        arr = arr[:limit]
    half = T // 2
    starts = list(range(0, len(arr) - T - 1, half))
    acc = {k: [] for k in ("lp", "in", "pesc", "head_ok", "exact_ok", "need")}
    EB = int(A["eval_bs"])
    for b in range(0, len(starts), EB):
        st = starts[b:b + EB]
        x = torch.stack([arr[s:s + T] for s in st]); y = torch.stack([arr[s + 1:s + T + 1] for s in st])
        lp, in_sl, pesc, ht, et, need = [o.cpu() for o in model.logp(x.to(dev), y.to(dev))]
        for i, s in enumerate(st):
            sl = slice(0 if s == 0 else half, T)
            acc["lp"].append(lp[i, sl].double()); acc["in"].append(in_sl[i, sl].float()); acc["pesc"].append(pesc[i, sl])
            acc["head_ok"].append((ht[i, sl] == y[i, sl]).float()); acc["exact_ok"].append((et[i, sl] == y[i, sl]).float())
            acc["need"].append(need[i, sl].float())
    model.train()
    c = {k: torch.cat(v) for k, v in acc.items()}
    if dump_path:                                   # per-position dump; element i belongs to token arr[i+1]
        os.makedirs(os.path.dirname(dump_path), exist_ok=True)
        np.savez_compressed(dump_path, lp=c["lp"].numpy(), in_shortlist=c["in"].numpy() > 0.5, p_escape=c["pesc"].numpy(),
                            need_tail=c["need"].numpy() > 0.5, head_ok=c["head_ok"].numpy() > 0.5, exact_ok=c["exact_ok"].numpy() > 0.5)
    bits = float(-c["lp"].mean() / math.log(2))
    return {"bits_per_token": bits, "perplexity": 2 ** bits, "tokens_scored": int(len(c["lp"])),
            "true_token_in_shortlist": float(c["in"].mean()), "mean_p_escape": float(c["pesc"].mean()),
            "top1_acc_exact_greedy": float(c["exact_ok"].mean()), "top1_acc_head_only_greedy": float(c["head_ok"].mean()),
            "frac_positions_greedy_needs_tail": float(c["need"].mean())}


n_core = sum(p.numel() for n, p in model.named_parameters() if ".blocks." in n or ".nf." in n)
R = {"name": NAME, "args": A, "vocab": V, "core_params": int(n_core), "memory_params": int(sum(p.numel() for p in sparse)),
     "shortlist_index_bytes": int(index_bytes), "index_tokens": int(n_index), "gradient_train_tokens_available": int(len(train)), "steps": steps, "threads": torch.get_num_threads(),
     "device": str(dev), "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None, "torch": torch.__version__,
     "flops_per_token_core": int(2 * L * 12 * d * d), "flops_per_token_full_softmax": int(2 * V * d),
     "flops_per_token_head": int(2 * (M_ + 1) * d), "curve": []}
R.update(cuda_memory("start", dev))
out_path = os.path.join(ROOT, "results", f"exp04g_{NAME}.json")
print(NAME, "core", n_core, "steps", steps, flush=True)
EVAL_ONLY = bool(int(A["eval_only"]))
if EVAL_ONLY:                                       # re-evaluate a saved checkpoint; keeps the old curve
    model.load_state_dict(torch.load(os.path.join(ROOT, "data", "ckpt", f"{NAME}.pt"), map_location="cpu"))
    if os.path.exists(out_path):
        old_r = json.load(open(out_path))
        R["curve"] = old_r.get("curve", [])
        R["train_seconds_original_run"] = old_r.get("train_seconds", old_r.get("train_seconds_original_run"))
    R["note"] = "final metrics recomputed from the saved checkpoint with eval_only=1"
t0 = time.time(); g = torch.Generator().manual_seed(int(A["seed"])); run = 0.0
for s in range(0 if EVAL_ONLY else steps):
    for gr in opt.param_groups:
        gr["lr"] = lr_at(s)
    if opt_s:
        for gr in opt_s.param_groups:
            gr["lr"] = lr_at(s)
    ix = torch.randint(0, len(train_t) - T - 1, (BS,), generator=g)
    x = torch.stack([train_t[i:i + T] for i in ix]); y = torch.stack([train_t[i + 1:i + T + 1] for i in ix])
    loss = -model.logp(x.to(dev), y.to(dev))[0].mean()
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
R.update(cuda_memory("end", dev))
R["machine"] = A["machine"]
if not EVAL_ONLY:
    os.makedirs(os.path.join(ROOT, "data", "ckpt"), exist_ok=True)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, os.path.join(ROOT, "data", "ckpt", f"{NAME}.pt"))
R["prior_scale_a"] = float(model.a.item()); R["prior_offsets_by_context_order_0_to_3"] = model.off.tolist()
for sname, arr in (("valid", valid), ("test", test)):
    R[sname] = evaluate(arr, dump_path=os.path.join(ROOT, "data", "dump", f"exp04g_{NAME}_{sname}.npz") if int(A["dump"]) else None)
    R[sname]["bits_per_byte"] = R[sname]["bits_per_token"] / info["splits"]["test" if sname == "test" else "validation"]["bytes_per_token"]
    # expected output-layer cost per token under exact greedy decoding, in multiply-adds
    R[sname]["expected_output_madds_exact_greedy"] = (M_ + 1) * d + R[sname]["frac_positions_greedy_needs_tail"] * V * d
    R[sname]["expected_output_madds_sampling"] = (M_ + 1) * d + R[sname]["mean_p_escape"] * V * d
    R[sname]["full_softmax_madds"] = V * d
    print(sname, R[sname], flush=True)
    json.dump(R, open(out_path, "w"), indent=1)
