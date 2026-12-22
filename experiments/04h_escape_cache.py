"""EXP-04h (nodes E3, G3): the two-level shortlist output layer of EXP-04g with a context cache.

Up to c of the m head slots are filled with tokens taken from the running window (successors of earlier occurrences of
the current 2-gram / token, optionally the most recent distinct tokens), the rest with index successors as in 04g; each
candidate also gets 5 cache features with learned scalar weights (see implementations/escape_cache_lm.py). The model
stays a proper distribution (head over candidates + ESC, tail over the rest), so bits/token compare with 04g.

  python experiments/04h_escape_cache.py NAME c=16 feats=1 recent=1 d=128 L=2 m=64 prior=1 tokens=2e7 index_frac=0.8 grad_from=0.8 seed=0 machine=...
     c      number of head slots reserved for cache candidates (0 = none)
     feats  1 = cache features + source offsets learned; 0 = cache candidates get only the learned constant off[4]
     recent 1 = source 3 (most recent distinct tokens) fills cache slots left over by sources 1 and 2
  python experiments/04h_escape_cache.py coverage mode=coverage     (no training: shortlist coverage on the validation set)
  ... NAME <same args> eval_ckpt=04h_<NAME>.pt   (re-evaluate a saved checkpoint, adds missing valid/test to the JSON)
Out: results/exp04h_<NAME>.json, data/ckpt/04h_<NAME>.pt. The index is cached in data/idx_cache_<index_frac>.npz.
SMALL SCALE, CPU-trained. Quality numbers are hardware-independent; training speed is of the machine it ran on.
"""
import json, math, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from escape_lm import build_index, batch_shortlists  # noqa: E402
from escape_cache_lm import CacheHead, batch_cache_shortlists  # noqa: E402

NAME = sys.argv[1]
A = dict(d=128, L=2, m=64, prior=1, mem_in=0, tokens=2e7, seed=0, lr=3e-3, bs=64, T=128, tok="bpe8k", index_frac=0.8, grad_from=-1.0, machine="unlabelled",
         c=16, feats=1, recent=1, mode="train", eval_ckpt="")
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
cache_f = os.path.join(ROOT, "data", f"idx_cache_{A['tok']}_{float(A['index_frac'])}.npz")
if os.path.exists(cache_f):
    with np.load(cache_f) as zf:
        IDX = [zf[f"a{i}"] for i in range(11)]
else:
    IDX = build_index(train[:n_index], V)
    np.savez(cache_f, **{f"a{i}": a for i, a in enumerate(IDX)})
n_grad = int(len(train) * (float(A["grad_from"]) if float(A["grad_from"]) >= 0 else float(A["index_frac"])))
assert n_grad >= n_index, "gradient data must not overlap the index"
train = train[n_grad:]
index_bytes = sum(a.nbytes for a in IDX)
print("index", round(time.time() - t0), "s", round(index_bytes / 1e9, 2), "GB", flush=True)


if A["mode"] == "coverage":      # model-free: how often is the true next token among the m candidates? (validation set)
    arr = valid.astype(np.int64)[:400000]
    half = T // 2
    st = list(range(0, len(arr) - T - 1, half))
    X = np.stack([arr[s:s + T] for s in st]); Y = np.stack([arr[s + 1:s + T + 1] for s in st])
    rows = []
    for c_, rec_ in ((0, 0), (4, 0), (8, 0), (16, 0), (32, 0), (4, 1), (8, 1), (16, 1), (32, 1), (48, 1)):
        cand, feat, lev, src, cf = batch_cache_shortlists(X, M_, c_, rec_, V, *IDX)
        hit = cand == Y[..., None]
        sl = (slice(None), slice(half, T))
        row = {"c": c_, "recent": rec_, "m": M_, "tokens_scored": int(hit[sl].any(-1).size),
               "true_token_in_shortlist": float(hit[sl].any(-1).mean()),
               "true_token_in_cache_slot": float((hit & (src > 0))[sl].any(-1).mean()),
               "true_token_cache_slot_not_index_candidate": float((hit & (lev == 4))[sl].any(-1).mean()),
               "mean_cache_slots_used": float((src > 0)[sl].sum(-1).mean()),
               "by_source_1_2_3": [float((hit & (src == k))[sl].any(-1).mean()) for k in (1, 2, 3)]}
        rows.append(row); print(row, flush=True)
    json.dump({"what": "shortlist coverage, validation set, windows of 128, stride 64, second half scored", "rows": rows},
              open(os.path.join(ROOT, "results", "exp04h_coverage.json"), "w"), indent=1)
    sys.exit(0)

model = CacheHead(V, d, L, T, M_, IDX, c=int(A["c"]), feats=bool(int(A["feats"])), recent=bool(int(A["recent"])),
                  mem_in=int(A["mem_in"]), prior=bool(int(A["prior"])))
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
    acc = {k: [] for k in ("lp", "in", "pesc", "head_ok", "exact_ok", "need", "in_cache", "in_base", "ncache")}
    for b in range(0, len(starts), 128):
        st = starts[b:b + 128]
        x = torch.stack([arr[s:s + T] for s in st]); y = torch.stack([arr[s + 1:s + T + 1] for s in st])
        lp, in_sl, pesc, ht, et, need, cand, src = model.logp(x, y)
        in_cache = ((cand == y[..., None]) & (src > 0)).any(-1)
        in_base = (torch.from_numpy(batch_shortlists(x.numpy(), M_, V, *IDX)[0]) == y[..., None]).any(-1)
        ncache = (src > 0).sum(-1).float()
        for i, s in enumerate(st):
            sl = slice(0 if s == 0 else half, T)
            acc["lp"].append(lp[i, sl].double()); acc["in"].append(in_sl[i, sl].float()); acc["pesc"].append(pesc[i, sl])
            acc["head_ok"].append((ht[i, sl] == y[i, sl]).float()); acc["exact_ok"].append((et[i, sl] == y[i, sl]).float())
            acc["need"].append(need[i, sl].float())
            acc["in_cache"].append(in_cache[i, sl].float()); acc["in_base"].append(in_base[i, sl].float()); acc["ncache"].append(ncache[i, sl])
    model.train()
    c = {k: torch.cat(v) for k, v in acc.items()}
    bits = float(-c["lp"].mean() / math.log(2))
    return {"bits_per_token": bits, "perplexity": 2 ** bits, "tokens_scored": int(len(c["lp"])),
            "true_token_in_shortlist": float(c["in"].mean()), "mean_p_escape": float(c["pesc"].mean()),
            "top1_acc_exact_greedy": float(c["exact_ok"].mean()), "top1_acc_head_only_greedy": float(c["head_ok"].mean()),
            "frac_positions_greedy_needs_tail": float(c["need"].mean()),
            "true_token_in_cache_slot": float(c["in_cache"].mean()), "true_token_in_index_only_shortlist_04g": float(c["in_base"].mean()),
            "mean_cache_slots_used": float(c["ncache"].mean()),
            "bits_where_true_in_cache_slot": float(-(c["lp"] * c["in_cache"]).sum() / max(1.0, float(c["in_cache"].sum())) / math.log(2)),
            "bits_where_true_in_04g_shortlist": float(-(c["lp"] * c["in_base"]).sum() / max(1.0, float(c["in_base"].sum())) / math.log(2)),
            "bits_where_true_not_in_04g_shortlist": float(-(c["lp"] * (1 - c["in_base"])).sum() / max(1.0, float((1 - c["in_base"]).sum())) / math.log(2))}


if A["eval_ckpt"]:               # recover the final evaluation of a finished run from its checkpoint (no training, nothing retrained)
    model.load_state_dict(torch.load(os.path.join(ROOT, "data", "ckpt", A["eval_ckpt"])))
    out_path = os.path.join(ROOT, "results", f"exp04h_{NAME}.json")
    R = json.load(open(out_path))
    for sname, arr in (("valid", valid), ("test", test)):
        r = evaluate(arr)
        r["bits_per_byte"] = r["bits_per_token"] / info["splits"]["test" if sname == "test" else "validation"]["bytes_per_token"]
        r["expected_output_madds_exact_greedy"] = (M_ + 1) * d + r["frac_positions_greedy_needs_tail"] * V * d
        r["expected_output_madds_sampling"] = (M_ + 1) * d + r["mean_p_escape"] * V * d
        r["full_softmax_madds"] = V * d
        if sname in R:
            print(sname, "already present:", R[sname]["bits_per_token"], "recomputed:", r["bits_per_token"], flush=True)
            R[sname + "_recomputed_from_checkpoint"] = r
        else:
            R[sname] = r
            R[sname + "_note"] = "evaluated from the saved checkpoint in a second process (the training process was killed during this evaluation)"
        print(sname, r, flush=True)
    json.dump(R, open(out_path, "w"), indent=1)
    sys.exit(0)

n_core = sum(p.numel() for n, p in model.named_parameters() if ".blocks." in n or ".nf." in n)
R = {"name": NAME, "args": A, "vocab": V, "core_params": int(n_core), "memory_params": int(sum(p.numel() for p in sparse)),
     "shortlist_index_bytes": int(index_bytes), "index_tokens": int(n_index), "gradient_train_tokens_available": int(len(train)), "steps": steps, "threads": torch.get_num_threads(),
     "flops_per_token_core": int(2 * L * 12 * d * d), "flops_per_token_full_softmax": int(2 * V * d),
     "flops_per_token_head": int(2 * (M_ + 1) * d), "curve": [],
     "cache_slots_c": int(A["c"]), "cache_features": int(A["feats"]), "cache_recent_source": int(A["recent"])}
out_path = os.path.join(ROOT, "results", f"exp04h_{NAME}.json")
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
    loss = -model.logp(x, y)[0].mean()
    if s == 0:
        R["step0_train_bits"] = loss.item() / math.log(2)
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
torch.save(model.state_dict(), os.path.join(ROOT, "data", "ckpt", f"04h_{NAME}.pt"))
R["prior_scale_a"] = float(model.a.item()); R["prior_offsets_by_context_order_0_to_3"] = model.off.tolist()[:4]
R["offset_not_index_candidate"] = float(model.off[4].item())
R["cache_feature_weights"] = dict(zip(["log1p_n_bigram_succ", "log1p_n_token_succ", "log1p_n_in_window", "in_window", "0.2*log1p_distance"], model.wc.tolist()))
R["cache_source_offsets_1_2_3"] = model.soff.tolist()
R["new_scalar_params_trained"] = 1 + (8 if model.feats else 0)
for sname, arr in (("valid", valid), ("test", test)):
    R[sname] = evaluate(arr)
    R[sname]["bits_per_byte"] = R[sname]["bits_per_token"] / info["splits"]["test" if sname == "test" else "validation"]["bytes_per_token"]
    # expected output-layer cost per token under exact greedy decoding, in multiply-adds
    R[sname]["expected_output_madds_exact_greedy"] = (M_ + 1) * d + R[sname]["frac_positions_greedy_needs_tail"] * V * d
    R[sname]["expected_output_madds_sampling"] = (M_ + 1) * d + R[sname]["mean_p_escape"] * V * d
    R[sname]["full_softmax_madds"] = V * d
    print(sname, R[sname], flush=True)
    json.dump(R, open(out_path, "w"), indent=1)
