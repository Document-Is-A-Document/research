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

  python experiments/04g_escape_softmax.py NAME d=128 L=2 m=64 prior=1 mem_in=0 tokens=2e7 [seed=0 lr=3e-3]
Out: results/exp04g_<NAME>.json, data/ckpt/<NAME>.pt
SMALL SCALE, CPU-trained. Quality numbers are hardware-independent; training speed is of the machine it ran on.
"""
import json, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numba import njit, prange

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from tiny_lm import LM  # noqa: E402
from ngram import KneserNey  # noqa: E402
from tiny_infer import _key  # noqa: E402

NAME = sys.argv[1]
A = dict(d=128, L=2, m=64, prior=1, mem_in=0, tokens=2e7, seed=0, lr=3e-3, bs=64, T=128, tok="bpe8k", machine="unlabelled")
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
t0 = time.time()
kn = KneserNey(train, 4, V, keep_successors=True)
IDX = []
for n in (2, 3, 4):
    ck, nt, cn = kn.succ[n]
    starts = np.flatnonzero(np.r_[True, ck[1:] != ck[:-1]])
    tot = np.add.reduceat(cn.astype(np.float64), starts)
    grp = np.cumsum(np.r_[True, ck[1:] != ck[:-1]]) - 1
    IDX += [ck, nt, np.log(cn / tot[grp]).astype(np.float32)]
uc = kn.Cnt[1].astype(np.float64)
# unigram fill list: tokens by descending (continuation) count, with their log share
order_u = np.asarray(kn.top_unigrams, dtype=np.int32)
cnt_by_tok = np.zeros(V);
for n_, (ck, nt, cn) in ((2, kn.succ[2]),):
    np.add.at(cnt_by_tok, nt, cn)
uni_ls = np.log(np.maximum(cnt_by_tok[order_u], 0.5) / cnt_by_tok.sum()).astype(np.float32)
IDX += [order_u, uni_ls]
index_bytes = sum(a.nbytes for a in IDX)
del kn
print("index", round(time.time() - t0), "s", round(index_bytes / 1e9, 2), "GB", flush=True)


@njit(cache=True)
def _one(toks, t, m, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls, stamp, sid, cand, feat, lev):
    c = 0
    for n in (3, 2, 1):
        if t - n + 1 < 0:
            continue
        if n == 3:
            ck, nt, ls = ck4, nt4, ls4
        elif n == 2:
            ck, nt, ls = ck3, nt3, ls3
        else:
            ck, nt, ls = ck2, nt2, ls2
        q = _key(toks, t, n)
        i = np.searchsorted(ck, q)
        lo = i
        while i < ck.shape[0] and ck[i] == q and i < lo + m:
            w = nt[i]
            if stamp[w] != sid:
                stamp[w] = sid
                cand[c] = w; feat[c] = ls[i]; lev[c] = n
                c += 1
                if c >= m:
                    return
            i += 1
    for i in range(uni.shape[0]):
        w = uni[i]
        if stamp[w] != sid:
            stamp[w] = sid
            cand[c] = w; feat[c] = uls[i]; lev[c] = 0
            c += 1
            if c >= m:
                return


@njit(parallel=True, cache=True)
def batch_shortlists(x, m, V, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls):
    B, T_ = x.shape
    cand = np.zeros((B, T_, m), dtype=np.int64); feat = np.zeros((B, T_, m), dtype=np.float32)
    lev = np.zeros((B, T_, m), dtype=np.int64)
    for b in prange(B):
        stamp = np.full(V, -1, dtype=np.int64)
        for t in range(T_):
            _one(x[b], t, m, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls, stamp, t, cand[b, t], feat[b, t], lev[b, t])
    return cand, feat, lev


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.lm = LM(V, d, L, T, int(A["mem_in"]), 0)
        nn.init.normal_(self.lm.emb.weight, std=0.02); nn.init.normal_(self.lm.pos.weight, std=0.02)
        if self.lm.min is not None:
            for e in self.lm.min:
                nn.init.zeros_(e.weight)
        self.esc = nn.Linear(d, 1)
        self.a = nn.Parameter(torch.ones(1) if int(A["prior"]) else torch.zeros(1), requires_grad=bool(int(A["prior"])))
        self.off = nn.Parameter(torch.zeros(4), requires_grad=bool(int(A["prior"])))

    def logp(self, x, y):
        """returns log P(y), plus diagnostics (in_shortlist mask, P(esc), head-greedy token, exact-greedy token, tail needed)."""
        cand, feat, lev = batch_shortlists(x.numpy(), M_, V, *IDX)
        cand, feat, lev = torch.from_numpy(cand), torch.from_numpy(feat), torch.from_numpy(lev)
        h = self.lm.hidden(x)
        z = h @ self.lm.emb.weight.t()                                   # [B,T,V]
        zc = z.gather(2, cand) + self.a * feat + self.off[lev]           # [B,T,m]
        e = self.esc(h)                                                  # [B,T,1]
        head = torch.log_softmax(torch.cat([zc, e], -1), -1)             # [B,T,m+1]
        hit = cand == y[..., None]
        in_sl = hit.any(-1)
        lp_in = (head[..., :M_] * hit).sum(-1)
        zt = z.scatter(2, cand, float("-inf"))
        lt = torch.log_softmax(zt, -1)
        lp_tail = head[..., M_] + lt.gather(2, y[..., None])[..., 0]
        lp = torch.where(in_sl, lp_in, lp_tail)
        with torch.no_grad():
            bh, bi = head[..., :M_].max(-1)
            head_tok = cand.gather(2, bi[..., None])[..., 0]
            need_tail = head[..., M_] > bh                               # a tail token could beat the best candidate
            tail_best_lp, tail_tok = lt.max(-1)
            exact_tok = torch.where(need_tail & (head[..., M_] + tail_best_lp > bh), tail_tok, head_tok)
        return lp, in_sl, head[..., M_].exp(), head_tok, exact_tok, need_tail


model = Head()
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
    acc = {k: [] for k in ("lp", "in", "pesc", "head_ok", "exact_ok", "need")}
    for b in range(0, len(starts), 128):
        st = starts[b:b + 128]
        x = torch.stack([arr[s:s + T] for s in st]); y = torch.stack([arr[s + 1:s + T + 1] for s in st])
        lp, in_sl, pesc, ht, et, need = model.logp(x, y)
        for i, s in enumerate(st):
            sl = slice(0 if s == 0 else half, T)
            acc["lp"].append(lp[i, sl].double()); acc["in"].append(in_sl[i, sl].float()); acc["pesc"].append(pesc[i, sl])
            acc["head_ok"].append((ht[i, sl] == y[i, sl]).float()); acc["exact_ok"].append((et[i, sl] == y[i, sl]).float())
            acc["need"].append(need[i, sl].float())
    model.train()
    c = {k: torch.cat(v) for k, v in acc.items()}
    bits = float(-c["lp"].mean() / math.log(2))
    return {"bits_per_token": bits, "perplexity": 2 ** bits, "tokens_scored": int(len(c["lp"])),
            "true_token_in_shortlist": float(c["in"].mean()), "mean_p_escape": float(c["pesc"].mean()),
            "top1_acc_exact_greedy": float(c["exact_ok"].mean()), "top1_acc_head_only_greedy": float(c["head_ok"].mean()),
            "frac_positions_greedy_needs_tail": float(c["need"].mean())}


n_core = sum(p.numel() for n, p in model.named_parameters() if ".blocks." in n or ".nf." in n)
R = {"name": NAME, "args": A, "vocab": V, "core_params": int(n_core), "memory_params": int(sum(p.numel() for p in sparse)),
     "shortlist_index_bytes": int(index_bytes), "steps": steps, "threads": torch.get_num_threads(),
     "flops_per_token_core": int(2 * L * 12 * d * d), "flops_per_token_full_softmax": int(2 * V * d),
     "flops_per_token_head": int(2 * (M_ + 1) * d), "curve": []}
out_path = os.path.join(ROOT, "results", f"exp04g_{NAME}.json")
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
    # expected output-layer cost per token under exact greedy decoding, in multiply-adds
    R[sname]["expected_output_madds_exact_greedy"] = (M_ + 1) * d + R[sname]["frac_positions_greedy_needs_tail"] * V * d
    R[sname]["expected_output_madds_sampling"] = (M_ + 1) * d + R[sname]["mean_p_escape"] * V * d
    R[sname]["full_softmax_madds"] = V * d
    print(sname, R[sname], flush=True)
    json.dump(R, open(out_path, "w"), indent=1)
