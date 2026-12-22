"""Ancestral sampling for the tiny models in the compiled single-stream engine of tiny_infer.py (worker q9).

Two-level model (escape_lm.Head). Its exact next-token distribution over the whole vocabulary is
    P(w) = head_w                  for w in the shortlist S(c)      (head = softmax over S(c) and ESC)
    P(w) = head_ESC * tail_w       for w not in S(c)                (tail = softmax over V \\ S(c) of E h)
sample_escape() draws from P^(1/temp) / Z in two stages: first among the m candidates and "tail", then, if "tail"
came out, among the tail tokens:
    temp == 1 : stage 1 = the head softmax itself (the tail product is computed only when ESC is drawn);
    temp != 1 : stage-1 weight of the tail = head_ESC^(1/temp) * sum over the tail of tail_w^(1/temp), stage 2 =
                tail^(1/temp) renormalised. This is exactly temperature scaling of the flat distribution P, the
                same operation as dividing a dense model's logits by temp (it needs the tail at every token);
    temp == 0 : the exact argmax of P (same rule as tiny_infer.generate_escape).
Full-softmax model (tiny_lm.LM): sample_full() draws from softmax(E h / temp).
Approximate samplers for comparison only (not the models' distributions): head_only=1 in sample_escape (never ESC,
the m candidates renormalised) and top_k in sample_hf_causal.

Random numbers are passed in (U[i, 0] for stage 1 / the dense draw of the i-th new token, U[i, 1] for stage 2), draws
are by inverse CDF (candidates in list order, vocabulary in id order), so runs are reproducible and testable.

Sequences longer than the model's window T: when the window is full the oldest `hop` tokens are dropped and the
remaining T - hop are re-encoded from position 0 (hop = T/2 gives every new token between T/2 and T-1 tokens of
context, the same convention as the evaluation in experiments/06d: windows of T, stride T/2, second half scored).

PyTorch references for the tests: head_flat_logprobs(), ref_greedy_escape(), ref_greedy_full().
"""
import math
import numpy as np
from numba import njit
from tiny_infer import step, _cands


@njit(cache=True)
def head_logp(h, cand, feat, lev, m, emb, esc_w, esc_b, a, off, lh):
    """lh[i] = log P(candidate i) for i < m, lh[m] = log P(ESC)   (float64 log-softmax of the m+1 head logits)."""
    for i in range(m):
        lh[i] = np.dot(emb[cand[i]], h) + a * feat[i] + off[lev[i]]
    lh[m] = np.dot(esc_w, h) + esc_b
    mx = lh[0]
    for i in range(1, m + 1):
        if lh[i] > mx:
            mx = lh[i]
    s = 0.0
    for i in range(m + 1):
        s += math.exp(lh[i] - mx)
    ls = mx + math.log(s)
    for i in range(m + 1):
        lh[i] -= ls


@njit(cache=True)
def tail_logp(h, cand, m, emb, lt):
    """lt[w] = log of the tail probability of w (softmax of E h over the vocabulary without the candidates);
    -inf at the candidates."""
    V = emb.shape[0]
    z = np.dot(emb, h)
    for w in range(V):
        lt[w] = z[w]
    for i in range(m):
        lt[cand[i]] = -np.inf
    mx = -np.inf
    for w in range(V):
        if lt[w] > mx:
            mx = lt[w]
    if mx == -np.inf:                                  # empty tail (m >= V): nothing to normalise
        return
    s = 0.0
    for w in range(V):
        s += math.exp(lt[w] - mx)
    ls = mx + math.log(s)
    for w in range(V):
        lt[w] -= ls


@njit(cache=True)
def draw_escape(h, cand, feat, lev, m, emb, esc_w, esc_b, a, off, temp, u1, u2, lh, lt, head_only):
    """One token from P^(1/temp)/Z of the two-level model (temp == 0: the exact argmax of P).
    head_only != 0: NOT the model's distribution: ESC is never taken, the token is drawn from the m candidates
    with probability proportional to head_w^(1/temp) (the approximate fast mode; no tail product).
    Returns (token, source, tail_evaluated): source = context order of the candidate drawn (3, 2, 1; 0 = unigram
    fill), or -1 for a tail token."""
    V = emb.shape[0]
    head_logp(h, cand, feat, lev, m, emb, esc_w, esc_b, a, off, lh)
    if head_only != 0:
        bi = 0
        for i in range(1, m):
            if lh[i] > lh[bi]:
                bi = i
        if temp == 0.0:
            return cand[bi], lev[bi], 0
        it = 1.0 / temp
        z = 0.0
        for i in range(m):
            z += math.exp((lh[i] - lh[bi]) * it)
        c = 0.0
        for i in range(m):
            c += math.exp((lh[i] - lh[bi]) * it) / z
            if u1 < c:
                return cand[i], lev[i], 0
        return cand[m - 1], lev[m - 1], 0
    if temp == 0.0:
        bi = 0
        for i in range(1, m):
            if lh[i] > lh[bi]:
                bi = i
        if lh[m] > lh[bi]:                             # only then can a tail token be the argmax
            tail_logp(h, cand, m, emb, lt)
            tb = 0
            for w in range(1, V):
                if lt[w] > lt[tb]:
                    tb = w
            if lh[m] + lt[tb] > lh[bi]:
                return tb, -1, 1
            return cand[bi], lev[bi], 1
        return cand[bi], lev[bi], 0
    if temp == 1.0:
        c = 0.0
        for i in range(m):
            c += math.exp(lh[i])
            if u1 < c:
                return cand[i], lev[i], 0
        tail_logp(h, cand, m, emb, lt)                 # ESC drawn
        c = 0.0
        last = -1
        for w in range(V):
            if lt[w] > -np.inf:
                c += math.exp(lt[w])
                last = w
                if u2 < c:
                    return w, -1, 1
        return last, -1, 1
    it = 1.0 / temp
    tail_logp(h, cand, m, emb, lt)
    st = 0.0
    for w in range(V):
        if lt[w] > -np.inf:
            st += math.exp(lt[w] * it)
    z = math.exp(lh[m] * it) * st                      # weight of the whole tail
    for i in range(m):
        z += math.exp(lh[i] * it)
    c = 0.0
    for i in range(m):
        c += math.exp(lh[i] * it) / z
        if u1 < c:
            return cand[i], lev[i], 1
    c = 0.0
    last = -1
    for w in range(V):
        if lt[w] > -np.inf:
            c += math.exp(lt[w] * it) / st
            last = w
            if u2 < c:
                return w, -1, 1
    return last, -1, 1


@njit(cache=True)
def draw_full(h, emb, temp, u, lz):
    """One token from softmax(E h / temp) (temp == 0: argmax). lz: float64 work array [V]."""
    V = emb.shape[0]
    z = np.dot(emb, h)
    if temp == 0.0:
        return np.argmax(z)
    it = 1.0 / temp
    mx = -np.inf
    for w in range(V):
        lz[w] = z[w] * it
        if lz[w] > mx:
            mx = lz[w]
    s = 0.0
    for w in range(V):
        lz[w] = math.exp(lz[w] - mx)
        s += lz[w]
    c = 0.0
    for w in range(V):
        c += lz[w] / s
        if u < c:
            return w
    return V - 1


@njit(cache=True)
def sample_escape(prompt, n_new, m, temp, U, stop_tok, hop, emb, pos, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b,
                  nfw, nfb, mem_in, mem_out, heads, esc_w, esc_b, a, off, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4,
                  uni, uls, head_only=0):
    """Continue `prompt` (the model's window starts at prompt[0]) by up to n_new tokens drawn from the two-level
    model at temperature temp; stops after emitting stop_tok (pass -1 for never). U: [n_new, 2] uniforms in [0, 1).
    head_only = 1: the approximate head-only sampler (see draw_escape) instead of the exact distribution.
    Returns (tokens = prompt + new tokens, source of every new token (see draw_escape), tail products computed)."""
    L, d, T, V = qkv.shape[0], emb.shape[1], pos.shape[0], emb.shape[0]
    out = np.zeros(len(prompt) + n_new, dtype=np.int64)
    out[:len(prompt)] = prompt
    src = np.zeros(n_new, dtype=np.int64)
    win = np.zeros(T, dtype=np.int64)
    Kc = np.zeros((L, heads, T, d // heads), dtype=np.float32)
    Vc = np.zeros((L, heads, T, d // heads), dtype=np.float32)
    stamp = np.full(V, -1, dtype=np.int64)
    cand = np.zeros(m, dtype=np.int64); feat = np.zeros(m, dtype=np.float32); lev = np.zeros(m, dtype=np.int64)
    lh = np.zeros(m + 1, dtype=np.float64); lt = np.zeros(V, dtype=np.float64)
    h = np.zeros(d, dtype=np.float32)
    p = 0; k = 0; ngen = 0; tails = 0; sid = 0
    while True:
        if p == T:                                     # window full: drop the oldest `hop` tokens, re-encode the rest
            keep = T - hop
            for i in range(keep):
                win[i] = win[hop + i]
            for i in range(keep):
                h = step(win, i, emb, pos, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, mem_in, mem_out, Kc, Vc, heads)
            p = keep
        win[p] = out[k]
        h = step(win, p, emb, pos, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, mem_in, mem_out, Kc, Vc, heads)
        p += 1; k += 1
        if k < len(prompt):
            continue
        if ngen == n_new:
            break
        _cands(win, p - 1, m, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls, stamp, sid, cand, feat, lev)
        sid += 1
        tok, s, te = draw_escape(h, cand, feat, lev, m, emb, esc_w, esc_b, a, off, temp, U[ngen, 0], U[ngen, 1], lh, lt, head_only)
        out[k] = tok; src[ngen] = s; tails += te; ngen += 1
        if tok == stop_tok or ngen == n_new:
            break
    return out[:len(prompt) + ngen], src[:ngen], tails


@njit(cache=True)
def sample_full(prompt, n_new, temp, U, stop_tok, hop, emb, pos, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b,
                nfw, nfb, mem_in, mem_out, heads):
    """As sample_escape for the full-softmax model: tokens drawn from softmax(E h / temp) with U[i, 0]."""
    L, d, T, V = qkv.shape[0], emb.shape[1], pos.shape[0], emb.shape[0]
    out = np.zeros(len(prompt) + n_new, dtype=np.int64)
    out[:len(prompt)] = prompt
    win = np.zeros(T, dtype=np.int64)
    Kc = np.zeros((L, heads, T, d // heads), dtype=np.float32)
    Vc = np.zeros((L, heads, T, d // heads), dtype=np.float32)
    lz = np.zeros(V, dtype=np.float64)
    h = np.zeros(d, dtype=np.float32)
    p = 0; k = 0; ngen = 0
    while True:
        if p == T:
            keep = T - hop
            for i in range(keep):
                win[i] = win[hop + i]
            for i in range(keep):
                h = step(win, i, emb, pos, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, mem_in, mem_out, Kc, Vc, heads)
            p = keep
        win[p] = out[k]
        h = step(win, p, emb, pos, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, mem_in, mem_out, Kc, Vc, heads)
        p += 1; k += 1
        if k < len(prompt):
            continue
        if ngen == n_new:
            break
        tok = draw_full(h, emb, temp, U[ngen, 0], lz)
        out[k] = tok; ngen += 1
        if tok == stop_tok or ngen == n_new:
            break
    return out[:len(prompt) + ngen]


@njit(cache=True)
def escape_seq_logprobs(seq, m, emb, pos, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, mem_in, mem_out,
                        heads, esc_w, esc_b, a, off, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls):
    """Teacher-forced pass over one window (len(seq) <= T) with the same code the sampler uses.
    Returns [len(seq), V] float64: row t = the exact log P(. | seq[:t+1]) over the whole vocabulary."""
    L, d, T, V = qkv.shape[0], emb.shape[1], pos.shape[0], emb.shape[0]
    n = len(seq)
    out = np.zeros((n, V), dtype=np.float64)
    Kc = np.zeros((L, heads, T, d // heads), dtype=np.float32)
    Vc = np.zeros((L, heads, T, d // heads), dtype=np.float32)
    stamp = np.full(V, -1, dtype=np.int64)
    cand = np.zeros(m, dtype=np.int64); feat = np.zeros(m, dtype=np.float32); lev = np.zeros(m, dtype=np.int64)
    lh = np.zeros(m + 1, dtype=np.float64); lt = np.zeros(V, dtype=np.float64)
    for t in range(n):
        h = step(seq, t, emb, pos, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, mem_in, mem_out, Kc, Vc, heads)
        _cands(seq, t, m, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls, stamp, t, cand, feat, lev)
        head_logp(h, cand, feat, lev, m, emb, esc_w, esc_b, a, off, lh)
        tail_logp(h, cand, m, emb, lt)
        for w in range(V):
            out[t, w] = lh[m] + lt[w]
        for i in range(m):
            out[t, cand[i]] = lh[i]
    return out


@njit(cache=True)
def full_seq_logprobs(seq, emb, pos, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, mem_in, mem_out, heads):
    """Teacher-forced [len(seq), V] float64 log-softmax of the full-softmax model over one window."""
    L, d, T, V = qkv.shape[0], emb.shape[1], pos.shape[0], emb.shape[0]
    n = len(seq)
    out = np.zeros((n, V), dtype=np.float64)
    Kc = np.zeros((L, heads, T, d // heads), dtype=np.float32)
    Vc = np.zeros((L, heads, T, d // heads), dtype=np.float32)
    for t in range(n):
        h = step(seq, t, emb, pos, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, mem_in, mem_out, Kc, Vc, heads)
        z = np.dot(emb, h)
        mx = z.max()
        s = 0.0
        for w in range(V):
            s += math.exp(z[w] - mx)
        ls = mx + math.log(s)
        for w in range(V):
            out[t, w] = z[w] - ls
    return out


def inv_cdf(p, u):
    """Index drawn by inverse CDF from the probability vector p (numpy, any float type) with the uniform u:
    the first i with u < p[0] + ... + p[i] (the last index with p > 0 if rounding leaves u above the total)."""
    c = np.cumsum(np.asarray(p, dtype=np.float64))
    i = int(np.searchsorted(c, u, side="right"))
    if i >= len(c):
        i = int(np.flatnonzero(np.asarray(p) > 0)[-1])
    return i


# ---- PyTorch references (tests) ---------------------------------------------------------------------------
def head_flat_logprobs(model, x):
    """[B, T, V] exact log-probabilities of an escape_lm.Head model for every position of x (LongTensor [B, T])."""
    import torch
    from escape_lm import batch_shortlists
    cand, feat, lev = batch_shortlists(x.numpy(), model.m, model.V, *model.IDX)
    cand, feat, lev = torch.from_numpy(cand), torch.from_numpy(feat), torch.from_numpy(lev)
    h = model.lm.hidden(x)
    z = h @ model.lm.emb.weight.t()
    zc = z.gather(2, cand) + model.a * feat + model.off[lev]
    head = torch.log_softmax(torch.cat([zc, model.esc(h)], -1), -1)
    lt = torch.log_softmax(z.scatter(2, cand, float("-inf")), -1)
    return (head[..., model.m:] + lt).scatter(2, cand, head[..., :model.m])


def _ref_greedy(next_tok, prompt, n_new, T, hop):
    win, out = [], [int(t) for t in prompt]
    for t in out:
        if len(win) == T:
            win = win[hop:]
        win.append(t)
    for _ in range(n_new):
        t = next_tok(win)
        out.append(t)
        if len(win) == T:
            win = win[hop:]
        win.append(t)
    return out


def ref_greedy_escape(model, prompt, n_new, T, hop):
    """PyTorch exact greedy continuation of a Head model with the same window rule as sample_escape."""
    import torch

    def nxt(win):
        x = torch.tensor([win])
        with torch.no_grad():
            return int(model.logp(x, torch.zeros_like(x))[4][0, -1])
    return _ref_greedy(nxt, prompt, n_new, T, hop)


def ref_greedy_full(model, prompt, n_new, T, hop):
    """PyTorch greedy continuation of a tiny_lm.LM model with the same window rule as sample_full."""
    import torch

    def nxt(win):
        with torch.no_grad():
            return int(model(torch.tensor([win]))[0, -1].argmax())
    return _ref_greedy(nxt, prompt, n_new, T, hop)


def sample_hf_causal(model, prompt_ids, n_new, temp, u, eos_id, top_k=0):
    """Ancestral sampling from a Hugging Face causal LM (the published TinyStories GPT-Neo models) with a KV cache,
    batch 1: token i is drawn by inverse CDF (vocabulary in id order, float64) from softmax(logits / temp) with the
    uniform u[i] (temp == 0: argmax). top_k > 0: only the top_k most probable tokens are kept and renormalised
    (NOT the model's distribution). Stops after emitting eos_id. Returns the list of new token ids."""
    import torch
    new = []
    with torch.no_grad():
        o = model(input_ids=torch.as_tensor(prompt_ids, dtype=torch.long)[None], use_cache=True)
        for i in range(n_new):
            lg = o.logits[0, -1].double()
            if temp == 0.0:
                t = int(lg.argmax())
            else:
                if top_k:
                    kth = torch.topk(lg, top_k).values[-1]
                    lg = torch.where(lg >= kth, lg, torch.full_like(lg, float("-inf")))
                p = torch.softmax(lg / temp, -1)
                t = int(torch.searchsorted(torch.cumsum(p, 0), torch.tensor(float(u[i]), dtype=torch.float64), right=True))
                if t >= p.shape[0]:
                    t = int(torch.nonzero(p > 0)[-1])
            new.append(t)
            if t == eos_id or i == n_new - 1:
                break
            o = model(input_ids=torch.tensor([[t]]), past_key_values=o.past_key_values, use_cache=True)
    return new
