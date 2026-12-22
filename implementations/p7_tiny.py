"""The tiny two-level model in the compacted GPT-2 tokenisation, and its incremental draft engine (task p7).

load_stream / cached_index / make_model : data and model for experiments/p7b_tiny_gpt2c.py (model = escape_lm.Head, unchanged)
draft_run (numba)                        : exact greedy continuation of the two-level model from a KV cache that is kept
                                           between calls (the same decision rule as tiny_infer.generate_escape)
TinyDrafter                              : stateful wrapper used by the replay and by the real speculative loop. Its
                                           draft is a pure function of the context (SEP + prompt + tokens so far): the
                                           window always starts at the story start, so replay and loop see the same drafts.
"""
import os
import numpy as np
from numba import njit
import tiny_infer as ti
import tiny_infer_fast as tf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOK = os.path.join(ROOT, "data", "tok")


def load_stream(which, VT, lo=0, hi=None):
    """compact GPT-2 stream (06h) cut to the VT most frequent ids (rarer ids -> UNK = 1); uint16."""
    a = np.load(os.path.join(TOK, f"ts_gpt2c_{which}.npy"), mmap_mode="r")
    a = np.array(a[lo:hi])
    a[a >= VT] = 1
    return a


def cached_index(n_index, VT):
    """escape_lm.build_index over the first n_index tokens of the tiny-id train stream, cached in data/idx/."""
    from escape_lm import build_index
    p = os.path.join(ROOT, "data", "idx", f"ts_gpt2c{VT}_succ4_{n_index}.npz")
    if os.path.exists(p):
        z = np.load(p)
        return [z[f"a{i}"] for i in range(len(z.files))]
    IDX = build_index(load_stream("train", VT, 0, n_index), VT)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    np.savez(p, **{f"a{i}": a for i, a in enumerate(IDX)})
    return IDX


def make_model(VT, d, L, T, m, IDX, prior=True):
    from escape_lm import Head
    return Head(VT, d, L, T, m, IDX, 0, prior)


@njit(cache=True)
def _pick(toks, t, h, m, tail_mode, emb, esc_w, esc_b, a, off, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls,
          stamp, sid, cand, feat, lev):
    """greedy token of the two-level model after position t (hidden state h).
    tail_mode 0: exact (the full-vocabulary tail only when a tail token could win); 2: head only.
    returns (token, log-probability of the best HEAD candidate, second-best head candidate, 1 if the tail was computed)."""
    ti._cands(toks, t, m, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls, stamp, sid, cand, feat, lev)
    best, bv = cand[0], np.float32(-1e30)
    sec, sv = cand[0], np.float32(-1e30)
    e = np.dot(esc_w, h) + esc_b
    mx = e
    vals = np.empty(m, dtype=np.float32)
    for i in range(m):
        v = np.dot(emb[cand[i]], h) + a * feat[i] + off[lev[i]]
        vals[i] = v
        if v > bv:
            sec, sv = best, bv
            bv, best = v, cand[i]
        elif v > sv:
            sv, sec = v, cand[i]
        if v > mx:
            mx = v
    s = np.exp(e - mx)
    for i in range(m):
        s += np.exp(vals[i] - mx)
    lp = bv - mx - np.log(s)
    tail = 0
    if e > bv and tail_mode == 0:
        tail = 1
        z = np.dot(emb, h)
        for i in range(m):
            z[cand[i]] = np.float32(-1e30)
        tb = np.argmax(z)
        zmax = z[tb]
        lse = zmax + np.log(np.exp(z - zmax).sum())
        if e + zmax - lse > bv:
            sec = best                       # a tail token wins: the runner-up is the best head candidate
            best = tb
    return best, lp, sec, tail


@njit(cache=True)
def draft_run(toks, n_ctx, n_cached, k, m, tail_mode, stop_tok,
              emb, pos, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, mem_in, mem_out, heads,
              esc_w, esc_b, a, off, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls,
              Kc, Vc, stamp, sidc, cand, feat, lev, conf, second):
    """toks[:n_ctx] is the context; the KV cache holds positions < n_cached (n_cached < n_ctx). Writes the greedy
    continuation to toks[n_ctx : n_ctx + w] (w <= k; stops after stop_tok or at the end of the position table) and
    returns (w, number of tail evaluations). Afterwards the cache holds positions < n_ctx + w - 1."""
    T = pos.shape[0]
    h = np.zeros(emb.shape[1], dtype=np.float32)
    for t in range(n_cached, n_ctx):
        h = ti.step(toks, t, emb, pos, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, mem_in, mem_out, Kc, Vc, heads)
    w = 0
    tails = 0
    for j in range(k):
        t = n_ctx - 1 + j
        if t >= T or t + 1 >= toks.shape[0]:
            break
        if j > 0:
            h = ti.step(toks, t, emb, pos, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, mem_in, mem_out, Kc, Vc, heads)
        sidc[0] += 1
        best, lp, sec, tl = _pick(toks, t, h, m, tail_mode, emb, esc_w, esc_b, a, off, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4,
                                  uni, uls, stamp, sidc[0], cand, feat, lev)
        toks[t + 1] = best
        conf[j] = lp; second[j] = sec
        tails += tl
        w += 1
        if best == stop_tok:
            break
    return w, tails


@njit(cache=True)
def draft_run_fast(toks, n_ctx, n_cached, k, m, tail_mode, stop_tok,
                   emb, embT, pos, n1w, n1b, qkvT, owT, n2w, n2b, f1T, f1b, f2T, f2b, nfw, nfb, mem_in, mem_out, heads,
                   esc_w, esc_b, a_, off, ck2, nt2, ls2, dr2, sh2, ck3, nt3, ls3, dr3, sh3, ck4, nt4, ls4, dr4, sh4, uni, uls,
                   Kt, Vc, h, x, y, a, u, sc, hf, z, w64, stats, stamp, sidc, cand, feat, lev, conf, second, vals):
    """draft_run with the kernels of implementations/tiny_infer_fast.py (no allocation per token, column-form
    products, bucket-directory index lookups). Same decision rule; tokens equal draft_run's except at numerical ties."""
    T = pos.shape[0]
    for t in range(n_cached, n_ctx):
        tf.step_fast(toks, t, emb, embT, pos, n1w, n1b, qkvT, owT, n2w, n2b, f1T, f1b, f2T, f2b, nfw, nfb, mem_in, mem_out,
                     Kt, Vc, heads, h, x, y, a, u, sc, hf)
    w = 0
    tails = 0
    for j in range(k):
        t = n_ctx - 1 + j
        if t >= T or t + 1 >= toks.shape[0]:
            break
        if j > 0:
            tf.step_fast(toks, t, emb, embT, pos, n1w, n1b, qkvT, owT, n2w, n2b, f1T, f1b, f2T, f2b, nfw, nfb, mem_in, mem_out,
                         Kt, Vc, heads, h, x, y, a, u, sc, hf)
        sidc[0] += 1
        tf._cands_fast(toks, t, m, ck2, nt2, ls2, dr2, sh2, ck3, nt3, ls3, dr3, sh3, ck4, nt4, ls4, dr4, sh4, uni, uls,
                       stamp, sidc[0], cand, feat, lev)
        best, bv = cand[0], np.float32(-1e30)
        sec, sv = cand[0], np.float32(-1e30)
        e = tf._dot(esc_w, hf) + esc_b
        mx = e
        for i in range(m):
            v = tf._dot(emb[cand[i]], hf) + a_ * feat[i] + off[lev[i]]
            vals[i] = v
            if v > bv:
                sec, sv = best, bv
                bv, best = v, cand[i]
            elif v > sv:
                sv, sec = v, cand[i]
            if v > mx:
                mx = v
        s = np.exp(e - mx)
        for i in range(m):
            s += np.exp(vals[i] - mx)
        conf[j] = bv - mx - np.log(s)
        if e > bv and tail_mode == 0:
            tails += 1
            tf._full_logits(embT, hf, z)
            for i in range(m):
                z[cand[i]] = np.float32(-1e30)
            tb = tf._argmax(z)
            if tf._tail_wins(z, e, bv, z[tb], w64, stats, False):
                sec = best
                best = tb
        toks[t + 1] = best
        second[j] = sec
        w += 1
        if best == stop_tok:
            break
    return w, tails


@njit(cache=True)
def rank_run_fast(toks, n_start, n_end, true_tok, nl_tok, top, m,
                  emb, embT, pos, n1w, n1b, qkvT, owT, n2w, n2b, f1T, f1b, f2T, f2b, nfw, nfb, mem_in, mem_out, heads,
                  esc_w, esc_b, a_, off, ck2, nt2, ls2, dr2, sh2, ck3, nt3, ls3, dr3, sh3, ck4, nt4, ls4, dr4, sh4, uni, uls,
                  Kt, Vc, h, x, y, a, u, sc, hf, z, w64, stats, stamp, sidc, cand, feat, lev, vals, out):
    """Teacher-forced along toks[:n_end] (positions < n_start are context only). For every predicted position
    p = n_start .. n_end-1 (predicted from toks[:p]) writes to out[p - n_start]:
      [0] rank (1..top, 0 = not among the first `top`) of true_tok[p - n_start] in the MODEL's order: rank 1 is the exact
          greedy token of the two-level model (what draft_run_fast emits), then the head candidates by head score;
      [1], [2] the same rank for the tokens nl_tok and 0 (SEP);
      [3] rank of the true token in the N-GRAM INDEX order (the candidate list as the count index returns it: longest
          context first, most frequent successor first), [4], [5] the same for nl_tok and SEP.
    A true token equal to 1 (UNK) has rank 0 everywhere."""
    order = np.zeros(m, dtype=np.int64)
    for t in range(0, n_end - 1):
        tf.step_fast(toks, t, emb, embT, pos, n1w, n1b, qkvT, owT, n2w, n2b, f1T, f1b, f2T, f2b, nfw, nfb, mem_in, mem_out,
                     Kt, Vc, heads, h, x, y, a, u, sc, hf)
        p = t + 1
        if p < n_start:
            continue
        sidc[0] += 1
        tf._cands_fast(toks, t, m, ck2, nt2, ls2, dr2, sh2, ck3, nt3, ls3, dr3, sh3, ck4, nt4, ls4, dr4, sh4, uni, uls,
                       stamp, sidc[0], cand, feat, lev)
        best, bv = cand[0], np.float32(-1e30)
        for i in range(m):
            v = tf._dot(emb[cand[i]], hf) + a_ * feat[i] + off[lev[i]]
            vals[i] = v
            if v > bv:
                bv, best = v, cand[i]
        e = tf._dot(esc_w, hf) + esc_b
        if e > bv:
            tf._full_logits(embT, hf, z)
            for i in range(m):
                z[cand[i]] = np.float32(-1e30)
            tb = tf._argmax(z)
            if tf._tail_wins(z, e, bv, z[tb], w64, stats, False):
                best = tb
        # model order: best first, then head candidates by descending score (first occurrence wins ties, as in the argmax)
        for i in range(m):
            order[i] = i
        for i in range(1, m):                               # insertion sort, stable, descending by vals
            j = i; oi = order[i]
            while j > 0 and vals[order[j - 1]] < vals[oi]:
                order[j] = order[j - 1]; j -= 1
            order[j] = oi
        row = out[p - n_start]
        for c in range(6):
            row[c] = 0
        tt = true_tok[p - n_start]
        want0, want1, want2 = tt, nl_tok, 0
        r = 1
        if best == want0 and tt != 1:
            row[0] = 1
        if best == want1:
            row[1] = 1
        if best == want2:
            row[2] = 1
        for i in range(m):
            w = cand[order[i]]
            if w == best:
                continue
            r += 1
            if r > top:
                break
            if w == want0 and tt != 1:
                row[0] = r
            if w == want1:
                row[1] = r
            if w == want2:
                row[2] = r
        for i in range(min(top, m)):
            w = cand[i]
            if w == want0 and tt != 1:
                row[3] = i + 1
            if w == want1:
                row[4] = i + 1
            if w == want2:
                row[5] = i + 1


class TinyDrafter:
    """Incremental greedy drafter. Token ids in and out are COMPACT ids; internally ids >= VT are UNK (1).
    engine 'ref': kernels of tiny_infer.py (draft_run); 'fast': kernels of tiny_infer_fast.py (draft_run_fast)."""

    def __init__(self, state, IDX, m, tail_mode=0, max_len=512, engine="ref"):
        self.W, self.heads, self.ew, self.eb, self.a, self.off = ti.load_escape(state)
        self.IDX, self.m, self.tail_mode, self.engine = IDX, int(m), int(tail_mode), engine
        emb, pos = self.W[0], self.W[1]
        self.VT, self.T = emb.shape[0], pos.shape[0]
        L, d = self.W[4].shape[0], emb.shape[1]
        dh = d // self.heads
        self.stamp = np.full(self.VT, -1, dtype=np.int64)
        self.sidc = np.zeros(1, dtype=np.int64)
        self.cand = np.zeros(self.m, dtype=np.int64); self.feat = np.zeros(self.m, dtype=np.float32); self.lev = np.zeros(self.m, dtype=np.int64)
        self.conf = np.zeros(max_len, dtype=np.float32); self.second = np.zeros(max_len, dtype=np.int64)
        self.toks = np.zeros(self.T + 1, dtype=np.int64)
        self.n = self.n_cached = 0
        self.tail_evals = self.steps = 0
        if engine == "fast":
            self.FW = tf.prepare(self.W)
            self.E = tf.prepare_index_escape(*IDX)
            f32 = lambda n: np.zeros(n, dtype=np.float32)
            self.state = (np.zeros((L, self.heads, dh, self.T), dtype=np.float32), np.zeros((L, self.heads, self.T, dh), dtype=np.float32),
                          f32(d), f32(d), f32(3 * d), f32(d), f32(4 * d), f32(self.T), f32(d), f32(self.VT),
                          np.zeros(self.VT, dtype=np.float64), np.zeros(3, dtype=np.int64))
            self.vals = f32(self.m)
        else:
            self.Kc = np.zeros((L, self.heads, self.T, dh), dtype=np.float32)
            self.Vc = np.zeros_like(self.Kc)

    def _run(self, n_ctx, n_cached, k):
        if self.engine == "fast":
            return draft_run_fast(self.toks, n_ctx, n_cached, int(k), self.m, self.tail_mode, 0, *self.FW, self.heads,
                                  self.ew, self.eb, self.a, self.off, *self.E, *self.state, self.stamp, self.sidc,
                                  self.cand, self.feat, self.lev, self.conf, self.second, self.vals)
        return draft_run(self.toks, n_ctx, n_cached, int(k), self.m, self.tail_mode, 0, *self.W, self.heads,
                         self.ew, self.eb, self.a, self.off, *self.IDX, self.Kc, self.Vc, self.stamp, self.sidc,
                         self.cand, self.feat, self.lev, self.conf, self.second)

    def rank_table(self, ctx_c, n_prompt, true_c, nl_c, top=16):
        """ranks of the true next tokens, teacher-forced (fast engine only). ctx_c: compact ids of prompt + continuation
        as the drafter sees them (SEP is prepended here); the first n_prompt are the prompt; true_c[i] is the token to be
        predicted at continuation position i. Returns int16 [len(true_c), 6] (see rank_run_fast). Resets the drafter."""
        assert self.engine == "fast"
        c = np.asarray(ctx_c, dtype=np.int64)
        t = np.asarray(true_c, dtype=np.int64)
        self.toks[:] = 0
        self.toks[1:1 + len(c)] = np.where(c < self.VT, c, 1)
        tt = np.where(t < self.VT, t, 1)
        out = np.zeros((len(t), 6), dtype=np.int16)
        n_start = 1 + n_prompt
        assert n_start + len(t) <= self.T + 1 and len(c) >= n_prompt + len(t) - 1
        rank_run_fast(self.toks, n_start, n_start + len(t), tt, int(nl_c), int(top), self.m, *self.FW, self.heads,
                      self.ew, self.eb, self.a, self.off, *self.E, *self.state, self.stamp, self.sidc,
                      self.cand, self.feat, self.lev, self.vals, out)
        self.n = self.n_cached = 0
        return out

    def reset(self, prompt_c):
        """start a story: context = SEP + prompt (compact ids)."""
        p = np.asarray(prompt_c, dtype=np.int64)
        self.toks[:] = 0
        self.toks[1:1 + len(p)] = np.where(p < self.VT, p, 1)
        self.n, self.n_cached = 1 + len(p), 0

    def draft(self, k):
        """greedy continuation of the current context, <= k tokens (stops after SEP = 0). Returns (tokens, log-prob of each
        token in the head softmax, second-best head candidate at each step)."""
        assert self.n <= self.T, "context longer than the model's position table"
        nc = min(self.n_cached, self.n - 1)
        w, tails = self._run(self.n, nc, k)
        self.steps += (self.n - nc) + max(0, w - 1); self.tail_evals += tails
        self.n_cached = self.n + max(w, 1) - 1
        return self.toks[self.n:self.n + w].copy(), self.conf[:w].copy(), self.second[:w].copy()

    def draft_alt(self, k):
        """the second-best first token (second head candidate of the last draft() call) followed by the greedy
        continuation after it: a second draft for verification in parallel. Call right after draft(); the cached draft
        positions are dropped (the next draft() recomputes them), the context is unchanged."""
        alt = int(self.second[0])
        save = self.toks[self.n:].copy()
        self.toks[self.n] = alt
        out = [alt]
        if alt != 0 and k > 1 and self.n + 1 <= self.T:
            w, tails = self._run(self.n + 1, self.n, int(k) - 1)
            out += self.toks[self.n + 1:self.n + 1 + w].tolist()
            self.steps += 1 + max(0, w - 1); self.tail_evals += tails
        self.toks[self.n:] = save
        self.n_cached = min(self.n_cached, self.n)
        return np.asarray(out, dtype=np.int64)

    def accept(self, new_c):
        """append the tokens the target actually emitted (compact ids); keeps the part of the cache that is still valid."""
        new = np.asarray(new_c, dtype=np.int64)
        new = np.where(new < self.VT, new, 1)
        j = 0
        while j < len(new) and self.n + j < self.n_cached and self.toks[self.n + j] == new[j]:
            j += 1
        valid = min(self.n_cached, self.n + j)
        room = len(self.toks) - self.n
        new = new[:room]
        self.toks[self.n:self.n + len(new)] = new
        self.n += len(new)
        self.n_cached = min(valid, self.n)
