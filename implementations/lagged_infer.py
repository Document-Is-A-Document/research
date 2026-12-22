"""Decoding path of the two-lane system of task n1: compiled per-token fast lane + heavy lane once per block.

FastLane.generate_two_lane   exact greedy decoding, block by block. The fast lane is the compiled engine of
                             tiny_infer_fast (step_fast, candidate lookup, tail routines: imported, unchanged),
                             made resumable between blocks (run_block); the heavy lane is one
                             heavy_lane.NeoTrunk.extend pass per block of K tokens plus the projection.
                             Family S: the pass over block j-1 must finish before block j starts (critical path).
                             Family P: the pass over block j-2 is all block j needs; here it runs just before
                             block j, but it only reads tokens of blocks <= j-2 (off the critical path).
FastLane.replay              the fast lane alone in ONE compiled call (tiny_infer_fast.generate_escape_fast,
                             unchanged) fed the injection vectors recorded by generate_two_lane: same tokens.
                             This is the fast lane's critical path without Python between blocks (timing).
reference_greedy             slow PyTorch reference of the same system (tests).

How the heavy state enters the compiled engine without changing it: the engine computes emb[token] + pos[t]; the
per-sequence position table handed to it is pos[t] + injection_t, where injection_t = W((g - mu)/sigma) + b +
stale_emb[staleness] (or stale_emb[0] when no heavy state exists yet). One vector add per token; the block's
projected state is computed once per block.
"""
import time
import numpy as np
import torch
from numba import njit
import tiny_infer as ti
import tiny_infer_fast as tf
from tiny_infer_fast import step_fast, _cands_fast, _dot, _tail_screened, _full_logits, _argmax, _tail_wins
import n1_common as nc
from heavy_lane import stream_states


@njit(cache=True)
def run_block(toks, t0, n, emit_from, sep, m, tail_mode, u_blk, stale_emb, st0, st_inc, pos_base, inj_out, counters,
              emb, embT, pos, n1w, n1b, qkvT, owT, n2w, n2b, f1T, f1b, f2T, f2b, nfw, nfb, mem_in, mem_out, heads,
              esc_w, esc_b, a_, off, ck2, nt2, ls2, dr2, sh2, ck3, nt3, ls3, dr3, sh3, ck4, nt4, ls4, dr4, sh4, uni, uls,
              Qt, sw, cw, Kt, Vc, h, x, y, a, u, sc, hf, stamp, cand, feat, lev, z, w64, ep, stats):
    """Input positions t0 .. t0+n-1 of one stream. Position t reads toks[t] with the injection
    u_blk + stale_emb[st0 + (t - t0) * st_inc]; for t >= emit_from the exact-greedy next token is written to
    toks[t+1] (same rule as tiny_infer_fast.generate_escape_fast; tail_mode 0 exact, 1 tail always, 2 never).
    Stops after a position whose next token is `sep` (a new story starts: the caller re-plans the block).
    Returns the number of positions processed; counters[0] += tail evaluations."""
    d, V = emb.shape[1], emb.shape[0]
    screen = Qt.shape[1] == V
    cwmax = np.float32(0.0)
    for i in range(cw.shape[0]):
        if cw[i] > cwmax:
            cwmax = cw[i]
    done = 0
    for i in range(n):
        t = t0 + i
        st = st0 + i * st_inc
        for k in range(d):
            v = u_blk[k] + stale_emb[st, k]
            inj_out[t, k] = v
            pos[t, k] = pos_base[t, k] + v
        step_fast(toks, t, emb, embT, pos, n1w, n1b, qkvT, owT, n2w, n2b, f1T, f1b, f2T, f2b, nfw, nfb, mem_in, mem_out,
                  Kt, Vc, heads, h, x, y, a, u, sc, hf)
        done += 1
        if t >= emit_from:
            _cands_fast(toks, t, m, ck2, nt2, ls2, dr2, sh2, ck3, nt3, ls3, dr3, sh3, ck4, nt4, ls4, dr4, sh4, uni, uls,
                        stamp, t, cand, feat, lev)
            best, bv = cand[0], np.float32(-1e30)
            for c in range(m):
                v = _dot(emb[cand[c]], hf) + a_ * feat[c] + off[lev[c]]
                if v > bv:
                    bv, best = v, cand[c]
            e = _dot(esc_w, hf) + esc_b
            if (e > bv and tail_mode == 0) or tail_mode == 1:
                counters[0] += 1
                if screen:
                    win, tb = _tail_screened(emb, embT, Qt, sw, cw, cwmax, hf, z, ep, cand, m, e, bv, w64, stats, False)
                    if win:
                        best = tb
                else:
                    _full_logits(embT, hf, z)
                    for c in range(m):
                        z[cand[c]] = np.float32(-1e30)
                    tb = _argmax(z)
                    if _tail_wins(z, e, bv, z[tb], w64, stats, False):
                        best = tb
            toks[t + 1] = best
        if toks[t + 1] == sep:
            break
    return done


class FastLane:
    """Compiled-engine form of a lagged_lm.LaggedHead (dg = 0: the plain two-level model)."""

    def __init__(self, model, IDX, screen=True):
        sd = {k: v.detach() for k, v in model.state_dict().items()}
        W, heads, esc_w, esc_b, a_, off = ti.load_escape({k: v for k, v in sd.items() if k.startswith("lm.") or k in ("esc.weight", "esc.bias", "a", "off")})
        self.FW, self.heads = tf.prepare(W), heads
        self.head = (esc_w, esc_b, a_, np.ascontiguousarray(off))
        self.E = tf.prepare_index_escape(*[np.array(a) for a in IDX])      # in RAM, not memory-mapped
        self.SC = tf.prepare_screen(self.FW[0]) if screen else tf.NO_SCREEN
        self.pos_base = self.FW[2].copy()
        self.T, self.d = self.pos_base.shape
        self.V, self.m, self.L = self.FW[0].shape[0], model.m, self.FW[5].shape[0]
        self.dg = getattr(model, "dg", 0)
        self.model = model
        self.stale_emb = np.ascontiguousarray(sd["stale.weight"].numpy().astype(np.float32)) if self.dg else np.zeros((1, self.d), dtype=np.float32)

    def _buffers(self):
        L, d, T, H, V, m = self.L, self.d, self.T, self.heads, self.V, self.m
        dh = d // H
        f32 = lambda *s: np.zeros(s, dtype=np.float32)
        return (f32(L, H, dh, T), f32(L, H, T, dh), f32(d), f32(d), f32(3 * d), f32(d), f32(4 * d), f32(T), f32(d),
                np.full(V, -1, dtype=np.int64), np.zeros(m, dtype=np.int64), f32(m), np.zeros(m, dtype=np.int64),
                f32(V), np.zeros(V, dtype=np.float64), f32(V), np.zeros(3, dtype=np.int64))

    def project(self, g):
        with torch.no_grad():
            return np.ascontiguousarray(self.model.project(g).numpy().astype(np.float32))

    def generate_two_lane(self, prompt, n_new, K=1, fam="none", trunk=None, cmap=None, tail_mode=0, sep=nc.SEP):
        """Exact greedy decoding of prompt + n_new tokens (<= T tokens in all). Returns a dict: tokens, the injection
        used at every input position, seconds in the fast lane / in the heavy lane, heavy passes, tail evaluations."""
        P = len(prompt)
        total = P + n_new
        assert total <= self.T + 1 and P >= 1
        toks = np.zeros(total, dtype=np.int64); toks[:P] = prompt
        inj = np.zeros((self.T, self.d), dtype=np.float32)
        counters = np.zeros(1, dtype=np.int64)
        buf = self._buffers()
        lag = fam in ("S", "P") and self.dg > 0
        back = 1 if fam == "S" else 2
        zero_u = np.zeros(self.d, dtype=np.float32)
        t = 0; b = 0
        cache = trunk.new_cache() if lag else None
        hp = 0                                                    # the heavy lane has read story tokens [b, hp)
        t_fast = t_heavy = 0.0; passes = 0; heavy_tokens = 0
        u, src_cur = zero_u, -1
        try:
            while t < total - 1:
                p = t + 1
                if toks[t] == sep:                                # the predicted token starts a new story
                    b = p; hp = p
                    if lag:
                        cache = trunk.new_cache()
                j = (p - b) // K if lag else 0
                n = (min(b + (j + 1) * K - 1, total - 1) - t) if lag else (total - 1 - t)
                st0, inc = 0, 0
                u_now = zero_u
                if lag and j >= back:
                    src = b + (j - back + 1) * K - 1
                    if src != src_cur:
                        h0 = time.perf_counter()
                        if hp <= src:                             # one heavy pass over the tokens it has not read yet
                            hs = trunk.extend(torch.as_tensor(np.asarray(cmap)[toks[hp:src + 1]], dtype=torch.long), cache)
                            passes += 1; heavy_tokens += src + 1 - hp
                            hp = src + 1
                            g = hs[-1]
                        u = self.project(g); src_cur = src
                        t_heavy += time.perf_counter() - h0
                    u_now, st0, inc = u, p - src, 1
                f0 = time.perf_counter()
                done = run_block(toks, t, n, P - 1, sep, self.m, tail_mode, u_now, self.stale_emb, st0, inc, self.pos_base, inj, counters,
                                 *self.FW, self.heads, *self.head, *self.E, *self.SC, *buf)
                t_fast += time.perf_counter() - f0
                t += done
        finally:
            self.FW[2][...] = self.pos_base                       # the engine's position table is restored
        return {"tokens": toks, "injection": inj, "fast_seconds": t_fast, "heavy_seconds": t_heavy, "heavy_passes": passes,
                "heavy_tokens": heavy_tokens, "tail_evaluations": int(counters[0])}

    def replay(self, prompt, n_new, injection=None, tail_mode=0):
        """tiny_infer_fast.generate_escape_fast (unchanged) in one call, position table = pos + injection.
        Returns (tokens, tail evaluations, seconds)."""
        try:
            if injection is not None:
                self.FW[2][...] = self.pos_base + injection
            t0 = time.perf_counter()
            toks, tails, _ = tf.generate_escape_fast(np.asarray(prompt, dtype=np.int64), n_new, self.m, tail_mode, *self.FW, self.heads,
                                                     *self.head, *self.E, *self.SC)
            dt = time.perf_counter() - t0
        finally:
            self.FW[2][...] = self.pos_base
        return toks, int(tails), dt


def reference_greedy(model, prompt, n_new, K=1, fam="none", trunk=None, cmap=None, sep=nc.SEP):
    """PyTorch reference of the two-lane system: every token recomputed from scratch (argmax of the full distribution;
    heavy states of the whole stream so far, lag schedule of n1_common)."""
    toks = [int(v) for v in prompt]
    for _ in range(n_new):
        s = np.asarray(toks, dtype=np.int64)
        inj = None
        if fam in ("S", "P") and getattr(model, "dg", 0):
            G = stream_states(trunk, s, cmap, sep)
            src, stale = nc.lag_sources(s, K, fam, sep)
            g = np.where((src >= 0)[:, None], G[np.maximum(src, 0)], 0.0).astype(np.float32)
            with torch.no_grad():
                inj = model.inject(torch.from_numpy(g)[None], torch.from_numpy(np.minimum(stale, model.max_stale))[None])
        toks.append(int(model.full_distribution(torch.from_numpy(s)[None], inj)[0, -1].argmax()))
    return np.asarray(toks, dtype=np.int64)
