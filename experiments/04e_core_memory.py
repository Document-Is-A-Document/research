"""EXP-04e (nodes C1, F3, G3): tiny transformer core with and without hashed n-gram memory, trained from
scratch on WikiText-103 (8k byte-level BPE from 04d). SMALL SCALE, CPU-trained: cores of d <= 256.

Memory = rows of a table addressed by a hash of the last n tokens (n = 2..5), one table per n.
  input memory : rows are added to the token embedding before the first block
  output memory: rows are added to the final hidden state before the (tied) vocabulary projection
Per token the memory costs 4 row reads of d floats per side and no matrix multiplications, so core
FLOPs/token are unchanged; the question is how much held-out loss the rows buy compared with spending
the same budget on a wider/deeper core.

  python experiments/04e_core_memory.py NAME d=128 L=4 mem_in=18 mem_out=0 tokens=60e6 [seed=0 lr=3e-3 bs=64 T=128 train_from=0.0]
     mem_in / mem_out = log2(rows per table), 0 = none
     dump=1 (worker a1): also write the per-position natural-log probabilities of the final validation and test
       evaluation to data/dump/exp04e_<NAME>_<valid|test>.npz (array lp; element i belongs to token arr[i+1] of the
       split). Works with eval_only=1 too. Default 0 = unchanged.
Out: results/exp04e_<NAME>.json  (held-out bits/token, bits/byte, analytic FLOPs and bytes touched per token,
     optional interpolation with a Kneser-Ney 5-gram tier; training tokens/s is of the machine it ran on)
"""
import json, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
NAME = sys.argv[1]
A = dict(d=128, L=4, mem_in=0, mem_out=0, tokens=60e6, seed=0, lr=3e-3, bs=64, T=128, tok="bpe8k", kn=1, sl=1, eval_only=0, eval_tokens=0,
         machine="unlabelled", train_from=0.0, dump=0)
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(float(v)) if isinstance(A[k], (int, float)) else v
d, L, T, BS = int(A["d"]), int(A["L"]), int(A["T"]), int(A["bs"])
ORDERS = (2, 3, 4, 5)
torch.manual_seed(int(A["seed"])); np.random.seed(int(A["seed"]))
info = json.load(open(os.path.join(ROOT, "results", f"exp04a_tokenize_{A['tok']}.json")))
V = info["vocab"]
ld = lambda s: np.load(os.path.join(ROOT, "data", "tok", f"wt103_{A['tok']}_{s}.npy"))
train, valid, test = ld("train"), ld("validation"), ld("test")
train_t = torch.from_numpy(train.astype(np.int64))

_P, _M = -7046029254386353131, -4658895280553007687        # 0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9 as int64


def hash_idx(x, n, rows):
    """x: [B, T] int64 tokens. Index of the n-gram ending at each position (shorter at the window start)."""
    h = torch.zeros_like(x)
    for j in range(n - 1, -1, -1):
        s = torch.zeros_like(x)
        if j == 0:
            s = x + 1
        else:
            s[:, j:] = x[:, :-j] + 1
        h = h * _P + s
    h = h + n
    h = (h ^ (h >> 31)) * _M
    h = h ^ (h >> 29)
    return (h & 0x7FFFFFFFFFFFFFFF) % rows


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        self.f1, self.f2 = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)
        self.h = heads

    def forward(self, x):
        B, T_, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T_, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T_, D)
        x = x + self.o(a)
        return x + self.f2(F.gelu(self.f1(self.n2(x))))


class LM(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb, self.pos = nn.Embedding(V, d), nn.Embedding(T, d)
        self.blocks = nn.ModuleList([Block(d, max(1, d // 32)) for _ in range(L)])
        self.nf = nn.LayerNorm(d)
        self.rows_in = 2 ** int(A["mem_in"]) if A["mem_in"] else 0
        self.rows_out = 2 ** int(A["mem_out"]) if A["mem_out"] else 0
        self.min = nn.ModuleList([nn.Embedding(self.rows_in, d, sparse=True) for _ in ORDERS]) if self.rows_in else None
        self.mout = nn.ModuleList([nn.Embedding(self.rows_out, d, sparse=True) for _ in ORDERS]) if self.rows_out else None
        nn.init.normal_(self.emb.weight, std=0.02); nn.init.normal_(self.pos.weight, std=0.02)
        for m in (self.min, self.mout):
            if m is not None:
                for e in m:
                    nn.init.zeros_(e.weight)

    def forward(self, x):
        h = self.emb(x) + self.pos(torch.arange(x.shape[1]))[None]
        if self.min is not None:
            for n, e in zip(ORDERS, self.min):
                h = h + e(hash_idx(x, n, self.rows_in))
        for b in self.blocks:
            h = b(h)
        h = self.nf(h)
        if self.mout is not None:
            for n, e in zip(ORDERS, self.mout):
                h = h + e(hash_idx(x, n, self.rows_out))
        return h @ self.emb.weight.t()


model = LM()
dense = [p for n, p in model.named_parameters() if not (n.startswith("min.") or n.startswith("mout."))]
sparse = [p for n, p in model.named_parameters() if n.startswith("min.") or n.startswith("mout.")]
opt = torch.optim.AdamW(dense, lr=A["lr"], betas=(0.9, 0.98), weight_decay=0.01)
opt_s = torch.optim.SparseAdam(sparse, lr=A["lr"]) if sparse else None
steps = int(A["tokens"] / (BS * T)); warm = min(500, steps // 10)
lr_at = lambda s: A["lr"] * (s + 1) / warm if s < warm else A["lr"] * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
n_core = sum(p.numel() for n, p in model.named_parameters() if n.startswith("blocks.") or n.startswith("nf."))
n_mem = sum(p.numel() for p in sparse)


@torch.no_grad()
def evaluate(arr, limit=0):
    """bits/token over arr; windows of T with stride T/2, the second half of each window is scored
    (every scored token has >= T/2 tokens of context; the first window is scored in full)."""
    model.eval()
    arr = torch.from_numpy(arr.astype(np.int64))
    if limit:
        arr = arr[:limit]
    half = T // 2
    starts = list(range(0, len(arr) - T - 1, half))
    lps = [None] * len(starts)
    for b in range(0, len(starts), 256):
        st = starts[b:b + 256]
        x = torch.stack([arr[s:s + T] for s in st]); y = torch.stack([arr[s + 1:s + T + 1] for s in st])
        lp = torch.log_softmax(model(x).double(), -1).gather(2, y[..., None])[..., 0]
        for i, s in enumerate(st):
            lps[b + i] = lp[i] if s == 0 else lp[i, half:]
    model.train()
    return torch.cat(lps).numpy()                      # log-prob of arr[1 : 1+len]


R = {"name": NAME, "args": A, "vocab": V, "core_params": int(n_core), "embedding_params": int(V * d + T * d),
     "memory_params": int(n_mem), "steps": steps, "torch": torch.__version__, "threads": torch.get_num_threads(),
     # analytic per-token inference cost with a KV cache, ignoring attention over the cache (O(T d) per layer)
     "flops_per_token_core": int(2 * L * 12 * d * d), "flops_per_token_full_softmax": int(2 * V * d),
     "memory_rows_read_per_token": (len(ORDERS) if A["mem_in"] else 0) + (len(ORDERS) if A["mem_out"] else 0),
     "memory_bytes_read_per_token": 4 * d * ((len(ORDERS) if A["mem_in"] else 0) + (len(ORDERS) if A["mem_out"] else 0)),
     "curve": []}
out_path = os.path.join(ROOT, "results", f"exp04e_{NAME}.json")
print(NAME, "core", n_core, "mem", n_mem, "steps", steps, flush=True)
if int(A["eval_only"]):                 # re-evaluate a saved checkpoint (e.g. after an interrupted run); keeps the old curve
    model.load_state_dict(torch.load(os.path.join(ROOT, "data", "ckpt", f"{NAME}.pt"), map_location="cpu"))
    if os.path.exists(out_path):
        old_r = json.load(open(out_path))
        R["curve"] = old_r.get("curve", [])
        R["train_seconds_original_run"] = R["curve"][-1]["seconds"] if R["curve"] else None
    R["note"] = "final metrics recomputed from the saved checkpoint with eval_only=1"
    steps_run = 0
else:
    steps_run = steps
# train_from: gradient windows are sampled only from train[int(train_from * len):]; 0.0 = whole split (unchanged behaviour).
# The Kneser-Ney / shortlist evaluation below always uses the full training split.
LO = int(float(A["train_from"]) * len(train_t))
R["train_from_token"] = LO
t0 = time.time(); g = torch.Generator().manual_seed(int(A["seed"])); run = 0.0
for s in range(steps_run):
    for gr in opt.param_groups:
        gr["lr"] = lr_at(s)
    if opt_s:
        for gr in opt_s.param_groups:
            gr["lr"] = lr_at(s)
    ix = torch.randint(0, len(train_t) - LO - T - 1, (BS,), generator=g) + LO
    x = torch.stack([train_t[i:i + T] for i in ix]); y = torch.stack([train_t[i + 1:i + T + 1] for i in ix])
    loss = F.cross_entropy(model(x).view(-1, V), y.view(-1))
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
            row["valid_bits"] = float(-evaluate(valid, 60000).mean() / math.log(2))
        R["curve"].append(row)
        print(row, f"{(s + 1) * BS * T / max(el, 1e-9):.0f} tok/s", flush=True)
        json.dump(R, open(out_path, "w"), indent=1)
R["train_seconds"] = time.time() - t0
os.makedirs(os.path.join(ROOT, "data", "ckpt"), exist_ok=True)
torch.save(model.state_dict(), os.path.join(ROOT, "data", "ckpt", f"{NAME}.pt"))   # data/ is git-ignored
R["train_tokens_per_s_this_machine"] = steps_run * BS * T / max(R["train_seconds"], 1e-9)
R["machine"] = A["machine"]
bpt = info["splits"]["test"]["bytes_per_token"]
for sname, arr in (("valid", valid), ("test", test)):
    lp = evaluate(arr)
    if int(A["dump"]):                                 # per-position dump; element i belongs to token arr[i+1]
        os.makedirs(os.path.join(ROOT, "data", "dump"), exist_ok=True)
        np.savez_compressed(os.path.join(ROOT, "data", "dump", f"exp04e_{NAME}_{sname}.npz"), lp=lp)
    bits = float(-lp.mean() / math.log(2))
    R[sname] = {"bits_per_token": bits, "perplexity": 2 ** bits, "tokens_scored": int(len(lp)),
                "bits_per_byte": bits / info["splits"]["test" if sname == "test" else "validation"]["bytes_per_token"]}
    if sname == "test":
        lp_test = lp
print("test", R["test"], flush=True)
json.dump(R, open(out_path, "w"), indent=1)
if int(A["kn"]):
    from ngram import KneserNey
    kn = KneserNey(train, 5, V)
    pos = np.arange(5, 1 + len(lp_test))                 # lp_test[i] is the log-prob of test[i+1]
    lk, _ = kn.logprob(test, pos)
    lm = lp_test[4:]
    R["kn5_test_bits_per_token"] = float(-lk.mean() / math.log(2))
    R["model_test_bits_same_positions"] = float(-lm.mean() / math.log(2))
    # interpolation weight chosen on the first half, reported on the second half (no tuning on reported tokens)
    hlf = len(lm) // 2
    best = min(np.linspace(0, 1, 21), key=lambda w: -np.logaddexp(np.log(max(w, 1e-12)) + lk[:hlf], np.log(max(1 - w, 1e-12)) + lm[:hlf]).mean())
    mix = np.logaddexp(np.log(max(best, 1e-12)) + lk[hlf:], np.log(max(1 - best, 1e-12)) + lm[hlf:])
    R["interp"] = {"kn_weight": float(best), "second_half_bits_model": float(-lm[hlf:].mean() / math.log(2)),
                   "second_half_bits_kn": float(-lk[hlf:].mean() / math.log(2)),
                   "second_half_bits_mix": float(-mix.mean() / math.log(2))}
    print(R["interp"], flush=True)
    json.dump(R, open(out_path, "w"), indent=1)
    del kn, lk
    import gc; gc.collect()
if int(A["sl"]):
    # node E3 in-domain: is the trained model's argmax inside the n-gram successor shortlist of the same corpus?
    from ngram import KneserNey
    P_SL, MS, half = 20000, [1, 4, 16, 64, 256, 1024], T // 2
    kn = KneserNey(train, 4, V, keep_successors=True)
    tst = test[:P_SL + 1].astype(np.int64)
    SL = np.full((P_SL, 1024), -1, dtype=np.int64)
    for i in range(P_SL):
        sl_, _, _ = kn.successors(tst[max(0, i - 2):i + 1], 1024)
        SL[i, :len(sl_)] = sl_
    del kn
    arr = torch.from_numpy(tst)
    am = np.zeros(P_SL, dtype=np.int64); massm = np.zeros((P_SL, len(MS)))
    model.eval()
    with torch.no_grad():
        for s0 in range(0, P_SL - T, half):
            lsm = torch.log_softmax(model(arr[s0:s0 + T][None])[0].double(), -1)
            lo = 0 if s0 == 0 else half
            idx = np.arange(s0 + lo, s0 + T)             # position i predicts tst[i+1]
            L_ = lsm[lo:]
            am[idx] = L_.argmax(-1).numpy()
            S_ = torch.from_numpy(SL[idx]); ok = S_ >= 0
            cs = torch.where(ok, L_.gather(1, S_.clamp(min=0)), torch.tensor(-1e30, dtype=torch.double)).exp().cumsum(1)
            for j, m in enumerate(MS):
                massm[idx, j] = cs[:, m - 1].numpy()
    sc = np.arange(4, (P_SL - T) // half * half + half)
    R["shortlist_in_domain"] = {"positions": int(len(sc)), "index_order": 4, "by_m": [
        {"m": m, "recall_argmax": float((SL[sc, :m] == am[sc, None]).any(1).mean()),
         "recall_true": float((SL[sc, :m] == tst[sc + 1, None]).any(1).mean()),
         "mean_model_mass": float(massm[sc, j].mean())} for j, m in enumerate(MS)]}
    print(R["shortlist_in_domain"], flush=True)
json.dump(R, open(out_path, "w"), indent=1)
