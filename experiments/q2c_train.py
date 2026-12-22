"""EXP-q2c (worker q2): the two-level shortlist model on TinyStories for a given tokenisation / vocabulary size.

  python experiments/q2c_train.py RUN tok=p32k tail=count d=128 L=2 m=64 order=4 T=128 tokens=4e7 [seed=0 lr=3e-3 bs=64
                                   threads=2 prior=1 eval_only=0 machine=...]
     tok    tokenizer name of experiments/q2a_tokenizers.py (w8k = the reference 8,192 vocabulary)
     grad   grad (default: the text of reference tokens [2e8, 2.6e8)) or gradext ([2e8, 4e8), q2a2_gradext.py)
     tail   class : implementations/class_tail.ClassTailHead (class-factored neural tail; an extension, see there)
     tail   count  : implementations/bigvocab.TailHeadN, learned ESCAPE + Kneser-Ney bigram tail (as w9); no
                     vocabulary-sized product in training, scoring or decoding
            neural : implementations/escape_lm.Head, unchanged (the tail is a softmax over the rest of the vocabulary:
                     a V x d product per position in training); order 4 only
     order  order of the successor index (4 = context lengths 1..3 as everywhere before; 5 adds length 4)
Data (q2a): index and tail-table statistics from the index text, gradient windows from the disjoint gradient text of
the SAME tokenisation, nothing tuned on the evaluation stories (M17). Optimiser, schedule, batch and evaluation are
those of experiments/06d_tinystories_escape.py (AdamW 3e-3, betas 0.9/0.98, wd 0.01, warm-up 500, cosine to 5%,
batch 64 x T; evaluation windows of T with stride T/2, every evaluation token after the leading separator scored once).
bits/byte = bits / UTF-8 bytes of all story text; `bits_per_byte_content` charges EVERY story token (first token
included) and not the end-of-story markers; the markers are reported separately.
Out: results/expq2_run_<RUN>.json, data/ckpt/q2_<RUN>.pt
SMALL SCALE, CPU-trained. Quality numbers are hardware-independent; training speed is of the machine it ran on.
"""
import json, math, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
RUN = sys.argv[1]
A = dict(tok="w8k", tail="count", d=128, L=2, m=64, order=4, T=128, tokens=4e7, seed=0, lr=3e-3, bs=64, threads=2, prior=1,
         eval_only=0, tailK=129, save_every=250, die_at=-1, C=0, grad="grad", machine="unlabelled")
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(float(v)) if isinstance(A[k], (int, float)) else v
os.environ.setdefault("NUMBA_NUM_THREADS", str(int(A["threads"])))
import numba  # noqa: E402
import bigvocab as bv  # noqa: E402
import q2_common as qc  # noqa: E402
import tinystories_common as tc  # noqa: E402
from escape_lm import Head  # noqa: E402
from escape_tail_lm import tail_q  # noqa: E402

d, L, T, BS, M_, ORDER = int(A["d"]), int(A["L"]), int(A["T"]), int(A["bs"]), int(A["m"]), int(A["order"])
COUNT, CLASS = A["tail"] == "count", A["tail"] == "class"
assert A["tail"] in ("count", "neural", "class") and (COUNT or CLASS or ORDER == 4)
torch.set_num_threads(int(A["threads"]))
numba.set_num_threads(min(int(A["threads"]), numba.config.NUMBA_NUM_THREADS))
torch.manual_seed(int(A["seed"])); np.random.seed(int(A["seed"]))
MT = qc.meta(A["tok"])
V, SEP, NBYTES = MT["vocab"], MT["sep_id"], MT["eval"]["utf8_bytes_story_text"]
BPT = MT["eval"]["bytes_per_content_token"]
toklen = qc.toklen(A["tok"]).astype(np.int64)
train = qc.stream(A["tok"], A["grad"])                      # "grad": the standard gradient text; "gradext": q2a2_gradext.py
GRAD_BYTES = (MT["grad"]["utf8_bytes_story_text"] if A["grad"] == "grad" else
              json.load(open(os.path.join(ROOT, "results", f"expq2_gradext_{A['tok']}.json")))["utf8_bytes_story_text"])
ev = qc.stream(A["tok"], "eval").astype(np.int64)
IDX = bv.load_index(qc.index_dir(A["tok"], ORDER))
TAB = None
if COUNT:                                                   # the bigram tail table; top-list length >= m + 1
    A["tailK"] = max(int(A["tailK"]), M_ + 1)
    TAB = bv.load_tail(qc.ensure_tail(A["tok"], int(A["tailK"])))
    assert TAB[5].shape[1] >= min(M_ + 1, V), "tailK must be at least m + 1"
index_bytes = bv.index_nbytes(IDX)
if COUNT:
    model = bv.TailHeadN(V, d, L, T, M_, IDX, TAB, prior=bool(int(A["prior"])))
elif CLASS:                                                 # class-factored neural tail (implementations/class_tail.py)
    import class_tail as ct
    NC = int(A["C"]) or 1 << int(math.ceil(math.log2(math.sqrt(V))))     # default: the power of two >= sqrt(V)
    classes = ct.make_classes(np.bincount(qc.stream(A["tok"], "index", mmap=True), minlength=V), NC)
    model = ct.ClassTailHead(V, d, L, T, M_, IDX, classes, prior=bool(int(A["prior"])))
else:
    model = Head(V, d, L, T, M_, bv.as_ref_layout(IDX), 0, bool(int(A["prior"])))
core_named = [(n, p) for n, p in model.named_parameters() if ".blocks." in n or ".nf." in n]
dense = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(dense, lr=A["lr"], betas=(0.9, 0.98), weight_decay=0.01)
steps = int(A["tokens"] / (BS * T)); warm = min(500, steps // 10)
lr_at = lambda s: A["lr"] * (s + 1) / warm if s < warm else A["lr"] * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
train_t = torch.from_numpy(train.astype(np.int64))
del train


@numba.njit(parallel=True, cache=True)
def tail_const(x, y, cand, in_sl, rowptr, col, val, bow, p1):
    """log q(y | c) - log(1 - sum over the shortlist of q(s | c)) at the positions whose token is outside the list
    (0 elsewhere): the parameter-free part of log P(y)."""
    B, T_ = x.shape
    out = np.zeros((B, T_), dtype=np.float32)
    for b in numba.prange(B):
        for t in range(T_):
            if not in_sl[b, t]:
                c = x[b, t]
                s = 0.0
                for i in range(cand.shape[2]):
                    s += tail_q(c, cand[b, t, i], rowptr, col, val, bow, p1)
                out[b, t] = np.log(tail_q(c, y[b, t], rowptr, col, val, bow, p1)) - np.log(max(1.0 - s, 1e-300))
    return out


def train_loss(x, y):
    """mean negative log P(y) (nats). Count tail: the gradient comes from the head only (the tail term is constant)."""
    if CLASS:
        return -model.logp(x, y)["lp"].mean()
    if not COUNT:
        return -model.logp(x, y)[0].mean()
    head, cand = model.head(x)
    hit = cand == y[..., None]
    in_sl = hit.any(-1)
    tgt = torch.where(in_sl, hit.float().argmax(-1), torch.full_like(y, M_))
    lp = head.gather(-1, tgt[..., None])[..., 0]
    const = torch.from_numpy(tail_const(x.numpy(), y.numpy(), cand.numpy(), in_sl.numpy(), *TAB[:5]))
    return -(lp + const).mean()


def logp(x, y):
    """log P(y), exact-greedy token, head-only-greedy token, in-list, P(ESC), P(ESC) > best candidate, tail token wins."""
    if COUNT:
        r = model.logp(x, y)
        return r["lp"], r["exact_tok"], r["head_tok"], r["in_sl"].float(), r["pesc"], (r["lesc"] > r["lc"].max(-1)[0]).float(), r["tail_wins"].float()
    if CLASS:                                               # "needs tail" = the class probabilities must be computed
        r, g_ = model.logp(x, y), model.greedy(x)
        return r["lp"], g_["exact_tok"], g_["head_tok"], r["in_sl"].float(), r["pesc"], g_["need"].float(), g_["tail_wins"].float()
    lp, in_sl, pesc, ht, et, need = model.logp(x, y)
    return lp, et, ht, in_sl.float(), pesc, need.float(), (et != ht).float()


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
    outs = [np.zeros(n) for _ in range(7)]
    EB = 128 if (COUNT or CLASS) else max(8, 128 * 8192 // V)   # the neural tail forms [windows, T, V] tensors
    for b in range(0, len(starts), EB):
        st = starts[b:b + EB]
        x = torch.stack([arr[s:s + T] for s in st]); y = torch.stack([arr[s + 1:s + T + 1] for s in st])
        res = logp(x, y)
        res = (res[0].double(), (res[1] == y).double(), (res[2] == y).double()) + tuple(r.double() for r in res[3:])
        for i, s in enumerate(st):
            lo = lo_of[s]
            for o, r in zip(outs, res):
                o[s + lo:s + T] = r[i, lo:].numpy()
    model.train()
    tg = arr[1:].numpy()
    if limit:
        return {"bits_per_token_all": float(-outs[0].mean() / math.log(2)), "bits_per_byte_all": float(-outs[0].sum() / math.log(2) / toklen[tg].sum())}
    R_ = tc.split_bits(outs[0], tg, SEP, NBYTES, arr[:-1].numpy())
    assert np.isfinite(outs[0]).all()
    cont = tg != SEP
    bits = -outs[0] / math.log(2)
    inl = outs[3] > 0.5
    w = toklen[tg].astype(np.float64)
    R_.update(top1_acc_exact_greedy_all=float(outs[1].mean()), top1_acc_exact_greedy_content=float(outs[1][cont].mean()),
              top1_acc_head_only_greedy_content=float(outs[2][cont].mean()),
              byte_weighted_top1_exact_greedy=float((outs[1] * w).sum() / w.sum()),
              byte_weighted_top1_head_only_greedy=float((outs[2] * w).sum() / w.sum()),
              true_token_in_shortlist=float(outs[3].mean()), true_token_in_shortlist_byte_weighted=float((outs[3] * w).sum() / w.sum()),
              mean_p_escape=float(outs[4].mean()),
              frac_positions_p_escape_exceeds_best_candidate=float(outs[5].mean()),
              frac_positions_exact_greedy_token_is_tail_token=float(outs[6].mean()),
              bits_per_position_when_true_token_in_list=float(bits[inl].mean()),
              bits_per_position_when_true_token_in_tail=float(bits[~inl].mean()) if (~inl).any() else 0.0,
              bits_per_byte_contributed_by_in_list_positions=float(bits[inl & cont].sum() / NBYTES),
              bits_per_byte_contributed_by_tail_positions=float(bits[~inl & cont].sum() / NBYTES),
              bytes_per_content_token=NBYTES / int(cont.sum()))
    return R_


n_core = sum(p.numel() for _, p in core_named)
n_total = sum(p.numel() for p in model.parameters() if p.requires_grad)
R = {"name": RUN, "args": A, "vocab": V, "tokenizer_kind": MT["kind"], "bytes_per_content_token_eval": BPT,
     "core_params": int(n_core), "total_trainable_params": int(n_total), "embedding_params": int(V * d + T * d),
     "shortlist_index_bytes": int(index_bytes), "tail_table_bytes": int(sum(a.nbytes for a in TAB)) if COUNT else 0,
     "tail_note": {"count": "Kneser-Ney bigram table, no vocabulary-sized product",
                   "neural": "softmax over the rest of the vocabulary (V x d product)",
                   "class": "class-factored softmax mixed with the head (C x d + S x d per opened class)"}[A["tail"]],
     "index_tokens": MT["index"]["tokens_incl_separators"], "index_utf8_bytes": MT["index"]["utf8_bytes_story_text"],
     "gradient_train_tokens_available": int(len(train_t)), "gradient_utf8_bytes_available": GRAD_BYTES,
     "steps": steps, "threads": torch.get_num_threads(),
     "gradient_passes_over_the_gradient_text": steps * BS * T / len(train_t),
     "madds_per_token_core": int(L * 12 * d * d), "madds_per_token_head": int((M_ + 1) * d),
     "madds_per_token_full_softmax_not_used_by_count_tail": int(V * d), "curve": []}
out_path = os.path.join(ROOT, "results", f"expq2_run_{RUN}.json")
ckpt = os.path.join(ROOT, "data", "ckpt", f"q2_{RUN}.pt")
os.makedirs(os.path.dirname(ckpt), exist_ok=True)
LIMIT = int(40000 * 4.2229 / BPT)                           # about the same text as "first 40k tokens" of the 8k runs
print(RUN, "V", V, "core", n_core, "total", n_total, "steps", steps, "index GB", round(index_bytes / 1e9, 3), flush=True)
if int(A["eval_only"]):
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    if os.path.exists(out_path):
        old = json.load(open(out_path))
        R["curve"] = old.get("curve", []); R["train_seconds"] = old.get("train_seconds")
    R["note"] = "final metrics recomputed from the saved checkpoint with eval_only=1"
    steps = 0
t0 = time.time(); g = torch.Generator().manual_seed(int(A["seed"])); run = 0.0
# ---- exact resume after an interruption (the container was restarted once in the middle of two runs) -------------------
state_path = ckpt[:-3] + ".state.pt"
SAME = lambda a, b: all(a.get(k) == b.get(k) for k in set(a) | set(b) if k not in ("machine", "threads", "eval_only", "die_at", "save_every"))
s0, el0 = 0, 0.0
if steps and os.path.exists(state_path):
    st = torch.load(state_path, map_location="cpu", weights_only=False)
    if SAME(st["args"], A):
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); g.set_state(st["gen"])
        s0, run, el0, R["curve"] = st["step"], st["run"], st["seconds"], st["curve"]
        R["resumed_at_steps"] = st.get("resumed_at_steps", []) + [s0]
        print("resumed at step", s0, flush=True)
    del st


def save_state(next_step):
    tmp = state_path + ".tmp"
    torch.save({"args": A, "step": next_step, "model": model.state_dict(), "opt": opt.state_dict(), "gen": g.get_state(), "run": run,
                "seconds": el0 + time.time() - t0, "curve": R["curve"], "resumed_at_steps": R.get("resumed_at_steps", [])}, tmp)
    os.replace(tmp, state_path)


for s in range(s0, steps):
    if s == int(A["die_at"]):
        os._exit(3)                                         # test hook: simulate an interruption
    for gr in opt.param_groups:
        gr["lr"] = lr_at(s)
    ix = torch.randint(0, len(train_t) - T - 1, (BS,), generator=g)
    x = torch.stack([train_t[i:i + T] for i in ix]); y = torch.stack([train_t[i + 1:i + T + 1] for i in ix])
    loss = train_loss(x, y)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(dense, 1.0)
    opt.step()
    run = loss.item() if s == 0 else 0.98 * run + 0.02 * loss.item()
    if s % 250 == 0 or s == steps - 1:
        el = el0 + time.time() - t0
        row = {"step": s, "tokens": (s + 1) * BS * T, "train_bits": run / math.log(2), "seconds": el}
        if s == 0:                                          # leak check (M17): bits per BYTE of this batch vs held-out text
            row["train_bits_per_byte_this_batch"] = float(loss.item() * BS * T / math.log(2) / toklen[y.numpy()].sum())
        if s % 1000 == 0 or s == steps - 1:
            e_ = evaluate(ev, LIMIT)                        # progress only, not used for any choice
            row["eval_first_part_bits"], row["eval_first_part_bits_per_byte"] = e_["bits_per_token_all"], e_["bits_per_byte_all"]
        R["curve"].append(row)
        print(row, f"{(s + 1) * BS * T / max(el, 1e-9):.0f} tok/s", flush=True)
        json.dump(R, open(out_path, "w"), indent=1)
    if s % 1000 == 999:
        torch.save(model.state_dict(), ckpt)                # so a run cut short by the deadline can still be evaluated
    if (s + 1) % int(A["save_every"]) == 0 and s + 1 < steps:
        save_state(s + 1)
if steps:
    R["train_seconds"] = el0 + time.time() - t0
    torch.save(model.state_dict(), ckpt)
    if os.path.exists(state_path):
        os.remove(state_path)
R["machine"] = A["machine"]
R["prior_scale_a"] = float(model.a.item()); R["prior_offsets_by_context_length"] = model.off.tolist()
t1 = time.time()
E = evaluate(ev)
if CLASS:                                                   # + S x d per opened class: counted by the engine (q2d)
    R["classes"], R["class_size"] = int(model.members.shape[0]), int(model.members.shape[1])
    E["madds_per_token_exact_greedy"] = (L * 12 * d * d + (M_ + 1) * d
                                         + E["frac_positions_p_escape_exceeds_best_candidate"] * R["classes"] * d)
    E["note_madds"] = "excludes the S x d of each opened class (free-running count in the decoding benchmark)"
else:
    E["madds_per_token_exact_greedy"] = (L * 12 * d * d + (M_ + 1) * d
                                         + (0 if COUNT else E["frac_positions_p_escape_exceeds_best_candidate"] * V * d))
E["madds_per_byte_exact_greedy"] = E["madds_per_token_exact_greedy"] / E["bytes_per_content_token"]
R["eval"] = E; R["eval_seconds"] = time.time() - t1
print("eval", E, flush=True)
json.dump(R, open(out_path, "w"), indent=1)
