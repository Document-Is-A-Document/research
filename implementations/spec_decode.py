"""Speculative pipelined decoding of ONE stream on several cores (worker q5).

Exact greedy decoding of the two-level short-list model (implementations/escape_lm.py) with the kernels of the
fast single-thread engine (implementations/tiny_infer_fast.py); the output is token for token the output of
tiny_infer_fast.generate_escape_fast. Speculation changes the timing only.

Idea. Position t+1 needs token t+1, which the network has not chosen yet, but the n-gram index (or any cheap
predictor) proposes it before the network runs. While the main thread computes position t, worker threads compute
position t+1 for the guessed token(s), position t+2 for the guess after the guess, and so on. The attention of
layer l at position t+1 needs the key/value row of layer l at position t, which the thread at position t produces
right after its first matrix product of that layer; so all threads run through the layers side by side (a
wavefront), each a few microseconds behind its parent, and a correct guess is finished when its parent is.

One cycle (base position t; tokens 0..t and the key/value rows of positions < t are committed):
  * every thread ("slot") s has a fixed place in a small tree (the scheme): its parent slot, the rank of the
    parent's guess it takes, hence its depth j; it computes position t + j under the assumed tokens of its path.
    Slot 0 is the main thread at position t (no assumption). Examples for 4 threads:
        chain   0 <- 1 <- 2 <- 3          (ranks 0, 0, 0: best guess after best guess)
        wide    0 <- 1, 0 <- 2, 0 <- 3    (ranks 0, 1, 2: the three best guesses for token t+1)
        mixed   0 <- 1 <- 2, 0 <- 3       (ranks 0, 0 and 1)
  * a slot: (a) copies the rows committed since it last looked into its PRIVATE key/value cache; (b) waits for
    its assignment (the assumed tokens, published by its parent); (c) looks up the short list of its position
    and publishes the guesses for its children; (d) runs the transformer step, publishing its key/value row of
    each layer as soon as it exists and reading the rows of its ancestors (waiting for them if necessary);
    (e) scores the short list and publishes its choice (or "the tail is needed" with its hidden state).
  * the main thread, after its own step and choice, walks down the tree: while a child was given exactly the
    token just chosen, wait for it, take its choice, commit its rows. Then the next cycle starts at the first
    position without a committed token; everything else is abandoned (threads notice the new cycle id at their
    next check, at most one matrix product later).
  * the full-vocabulary tail is evaluated only by the main thread, for committed positions (never speculatively).

Exactness. Every thread runs the same compiled kernels as step_fast on a private, contiguous key/value cache
that holds exactly the rows the single-thread engine would have at that position, so the floating-point
operations and their order are identical; the hidden states are bit-identical (tests/test_spec_decode.py).

Synchronisation: no locks, no queues. One int64 control block; every word that is polled has one writer and
sits on its own cache line; writers publish data first and then a cycle-tagged word with an atomic store,
readers spin on atomic loads (PAUSE, optionally sched_yield after a number of spins). A value read under a tag of
cycle c is only used while the main thread is still in cycle c; the main thread ends a cycle only when it no
longer needs anything in flight, so stale readers can at worst compute garbage that carries a dead tag.

Needs: numba only (llvmlite atomics and the PAUSE / RDTSC intrinsics); no C compiler.

Use:  dec = SpecDecoder(W, heads, esc_w, esc_b, a, off, IDX, m=64, scheme="chain", n_threads=4)
      with dec:
          toks, tails = dec.generate(prompt, n_new)
"""
import os
import threading
import time
import numpy as np
from numba import njit, types
from numba.extending import intrinsic
from llvmlite import ir
import tiny_infer_fast as tf
from tiny_infer import _hash_row
from tiny_infer_fast import (_ln, _mv_acc, _scores, _exp_shift, _max, _sum32, _wsum4, _gelu_inplace, _dot, _cands_fast,
                             _tail_screened, _full_logits, _argmax, _tail_wins)

MAXS = 8                                  # slots (threads) at most

# ---- control block (int64, 8 words per cache line) -------------------------------------------------------------
C_CYC, C_BASE, C_SEQ, C_NEND, C_P = 0, 1, 2, 3, 4    # line 0, written by the main thread at the start of a cycle
C_QUIT = 8                                           # line 1
SLOT0, SLOTSZ = 64, 64                               # 8 lines per slot
A_SEQ, A_TSC, A_TOK = 0, 1, 2                        # lines 0-1: assignment, written by the slot's PARENT
S_PROG = 16                                          # line 2: cycle * 256 + layers whose rows are published
S_START = 24                                         # line 3: cycle whose assignment was picked up
S_DONE, S_BEST, S_TAIL = 32, 33, 34                  # line 4: cycle whose result is published, the result
S_READY = 40                                         # line 5: the worker thread is in its loop
CTL_WORDS = SLOT0 + SLOTSZ * MAXS

# ---- configuration (int64, read-only during a session) -----------------------------------------------------------
G_M, G_TAIL, G_PRED, G_YIELD, G_PAUSE, G_WLIMIT, G_PIPE, G_PROF = 0, 1, 2, 3, 4, 5, 6, 7
CFG_WORDS = 16

# ---- per-slot profile counters (int64 [MAXS, 32]; each slot writes only its own row) ---------------------------
PF_SYNC, PF_WASG, PF_LOOK, PF_STEP, PF_WANC, PF_HEAD, PF_IDLE = 0, 1, 2, 3, 4, 5, 6      # TSC ticks
PF_NSTART, PF_NDONE, PF_NABORT, PF_HOFF, PF_NHOFF, PF_NCYC, PF_NNOWORK, PF_NLATE = 7, 8, 9, 10, 11, 12, 13, 14
PF_WORDS = 32
# ---- main-thread statistics (int64 [64]) -------------------------------------------------------------------------
M_CYCLES, M_STEPS_MAIN, M_ACC, M_TAILS, M_GIVEUP_NS, M_GIVEUP_TO = 0, 1, 2, 3, 4, 5
M_TSC_TOTAL, M_TSC_TAIL, M_TSC_WCHILD, M_TSC_COMMIT, M_TSC_OWN = 6, 7, 8, 9, 10
M_ACC_SLOT = 16                                      # + slot: accepted results of that slot
M_HIST = 32                                          # + k: cycles that committed k + 1 positions
M_WORDS = 64


# --------------------------------------------------------------------------------------------------- primitives
@intrinsic
def _aload(typingctx, a, i):
    """atomic (seq_cst) load of a[i], a int64 array: never hoisted out of a spin loop by the optimiser."""
    def codegen(context, builder, sig, args):
        ary = context.make_array(sig.args[0])(context, builder, args[0])
        p = builder.gep(ary.data, [args[1]], inbounds=True)
        return builder.load_atomic(p, "seq_cst", 8)
    return types.int64(a, types.intp), codegen


@intrinsic
def _astore(typingctx, a, i, v):
    """atomic (seq_cst) store a[i] = v."""
    def codegen(context, builder, sig, args):
        ary = context.make_array(sig.args[0])(context, builder, args[0])
        p = builder.gep(ary.data, [args[1]], inbounds=True)
        builder.store_atomic(args[2], p, "seq_cst", 8)
        return context.get_dummy_value()
    return types.void(a, types.intp, types.int64), codegen


@intrinsic
def _pause(typingctx):
    """the x86 PAUSE instruction (spin-wait hint)."""
    def codegen(context, builder, sig, args):
        fn = builder.module.declare_intrinsic("llvm.x86.sse2.pause", (), ir.FunctionType(ir.VoidType(), []))
        builder.call(fn, [])
        return context.get_dummy_value()
    return types.void(), codegen


@intrinsic
def _rdtsc(typingctx):
    """time-stamp counter (ticks at a constant rate on this hardware; see tsc_hz())."""
    def codegen(context, builder, sig, args):
        fn = builder.module.declare_intrinsic("llvm.x86.rdtsc", (), ir.FunctionType(ir.IntType(64), []))
        return builder.call(fn, [])
    return types.int64(), codegen


_sched_yield = types.ExternalFunction("sched_yield", types.int32())


@njit(cache=True, nogil=True)
def _relax(n, cfg):
    """one turn of a spin-wait: PAUSE (if enabled); after cfg[G_YIELD] turns give the core away instead (only
    matters when there are more runnable threads than cores)."""
    ya = cfg[G_YIELD]
    if ya > 0 and n > ya:
        _sched_yield()
    elif cfg[G_PAUSE] != 0:
        _pause()


@njit(cache=True, nogil=True)
def _now():
    return _rdtsc()


def tsc_hz(seconds=0.2):
    """ticks of _rdtsc per second, measured against time.perf_counter."""
    a, pa = _now(), time.perf_counter()
    time.sleep(seconds)
    b, pb = _now(), time.perf_counter()
    return (b - a) / (pb - pa)


# ------------------------------------------------------------------------------------- hand-off cost (benchmark)
@njit(cache=True, nogil=True)
def _pong(ctl, n, cfg):
    k = 1
    while k <= n:
        i = 0
        while _aload(ctl, 0) != k:
            i += 1
            _relax(i, cfg)
        _astore(ctl, 8, k)
        k += 1


@njit(cache=True, nogil=True)
def _ping(ctl, n, cfg):
    t0 = _rdtsc()
    k = 1
    while k <= n:
        _astore(ctl, 0, k)
        i = 0
        while _aload(ctl, 8) != k:
            i += 1
            _relax(i, cfg)
        k += 1
    return _rdtsc() - t0


def handoff_ns(n=200000, pause=True, cpus=None):
    """Round trip of one word between two spinning threads, in ns: thread A stores k, B sees it and stores k back,
    A sees it. Half of it is the cost of one hand-off (a store on one core becoming visible to a spinning loop on
    another). cpus = (a, b) pins the two threads."""
    ctl = _aligned(16, np.int64)
    cfg = np.zeros(CFG_WORDS, dtype=np.int64)
    cfg[G_PAUSE] = 1 if pause else 0
    hz = tsc_hz(0.05)
    old = os.sched_getaffinity(0)

    def run():
        if cpus is not None:
            os.sched_setaffinity(0, {cpus[1]})
        _pong(ctl, n, cfg)
    th = threading.Thread(target=run)
    if cpus is not None:
        os.sched_setaffinity(0, {cpus[0]})
    try:
        th.start()
        ticks = _ping(ctl, n, cfg)
        th.join()
    finally:
        if cpus is not None:
            os.sched_setaffinity(0, old)
    return ticks / hz / n * 1e9


# ------------------------------------------------------------------------------------------------------ the step
@njit(cache=True, nogil=True)
def _step_sync(ctl, cfg, slot, depth, c, t_base, anc, rows, toks, t, FW, heads, Kt, Vc, h, x, y, a, u, sc, hf, prof):
    """tiny_infer_fast.step_fast for position t on the PRIVATE cache Kt, Vc of this thread, with the hand-over
    of key/value rows: after the first product of layer l this position's rows are published in rows[slot, l]
    and S_PROG; the rows of the ancestors (slots anc[0..depth-1] at positions t_base..t_base+depth-1) are copied
    from their published rows before the attention of layer l (waiting for them if necessary).
    Returns 0, or 1 if cycle c ended meanwhile (the caller abandons the position)."""
    emb, embT, pos, n1w, n1b, qkvT, owT, n2w, n2b, f1T, f1b, f2T, f2b, nfw, nfb, mem_in, mem_out = FW
    L, d = qkvT.shape[0], emb.shape[1]
    sb = SLOT0 + SLOTSZ * slot
    tok = toks[t]
    for i in range(d):
        h[i] = emb[tok, i] + pos[t, i]
    if mem_in.shape[1] > 1:
        for j in range(mem_in.shape[0]):
            r = _hash_row(toks, t, j + 2, mem_in.shape[1])
            for i in range(d):
                h[i] += mem_in[j, r, i]
    dh = d // heads
    scale = np.float32(1.0 / np.sqrt(dh))
    n = t + 1
    for l in range(L):
        _ln(h, n1w[l], n1b[l], x)
        for i in range(3 * d):
            y[i] = np.float32(0.0)
        _mv_acc(qkvT[l], x, y)
        for i in range(2 * d):                          # publish this position's key and value row of layer l
            rows[slot, l, i] = y[d + i]
        _astore(ctl, sb + S_PROG, c * 256 + l + 1)
        for j in range(depth):                          # rows of the ancestors (they are a little ahead of us)
            pa = SLOT0 + SLOTSZ * anc[j] + S_PROG
            v = _aload(ctl, pa)
            if not ((v >> 8) == c and (v & 255) > l):
                w0 = _rdtsc()
                k = 0
                while True:
                    v = _aload(ctl, pa)
                    if (v >> 8) == c and (v & 255) > l:
                        break
                    if _aload(ctl, C_CYC) != c:
                        return 1
                    k += 1
                    _relax(k, cfg)
                prof[slot, PF_WANC] += _rdtsc() - w0
            pj = t_base + j
            aj = anc[j]
            for hd in range(heads):
                lo = hd * dh
                for k in range(dh):
                    Kt[l, hd, k, pj] = rows[aj, l, lo + k]
                    Vc[l, hd, pj, k] = rows[aj, l, d + lo + k]
        for hd in range(heads):
            lo = hd * dh
            for k in range(dh):
                Kt[l, hd, k, t] = y[d + lo + k]
                Vc[l, hd, t, k] = y[2 * d + lo + k]
            _scores(Kt[l, hd], y[lo:lo + dh], n, scale, sc)
            _exp_shift(sc, n, _max(sc, n))
            s = _sum32(sc, n)
            ah = a[lo:lo + dh]
            _wsum4(Vc[l, hd], sc, n, ah)
            for k in range(dh):
                ah[k] /= s
        _mv_acc(owT[l], a, h)
        if depth > 0 and _aload(ctl, C_CYC) != c:
            return 1
        _ln(h, n2w[l], n2b[l], x)
        for i in range(4 * d):
            u[i] = f1b[l, i]
        _mv_acc(f1T[l], x, u)
        if depth > 0 and _aload(ctl, C_CYC) != c:
            return 1
        _gelu_inplace(u)
        for i in range(d):
            h[i] += f2b[l, i]
        _mv_acc(f2T[l], u, h)
        if depth > 0 and _aload(ctl, C_CYC) != c:
            return 1
    _ln(h, nfw, nfb, hf)
    if mem_out.shape[1] > 1:
        for j in range(mem_out.shape[0]):
            r = _hash_row(toks, t, j + 2, mem_out.shape[1])
            for i in range(d):
                hf[i] += mem_out[j, r, i]
    return 0


@njit(cache=True, nogil=True)
def hidden_states_spec(toks, FW, heads):
    """final hidden state of every position through _step_sync on one thread: [len(toks), d]. For the tests:
    must be bit-identical to tiny_infer_fast.hidden_states_fast."""
    L, d, T = FW[5].shape[0], FW[0].shape[1], FW[2].shape[0]
    dh = d // heads
    Kt = np.zeros((L, heads, dh, T), dtype=np.float32); Vc = np.zeros((L, heads, T, dh), dtype=np.float32)
    h = np.zeros(d, dtype=np.float32); x = np.zeros(d, dtype=np.float32); a = np.zeros(d, dtype=np.float32)
    y = np.zeros(3 * d, dtype=np.float32); u = np.zeros(4 * d, dtype=np.float32); sc = np.zeros(T, dtype=np.float32)
    ctl = np.zeros(CTL_WORDS, dtype=np.int64); cfg = np.zeros(CFG_WORDS, dtype=np.int64)
    rows = np.zeros((1, L, 2 * d), dtype=np.float32); prof = np.zeros((1, PF_WORDS), dtype=np.int64)
    anc = np.zeros(1, dtype=np.int64)
    H = np.zeros((len(toks), d), dtype=np.float32)
    for t in range(len(toks)):
        _step_sync(ctl, cfg, 0, 0, 1, t, anc, rows, toks, t, FW, heads, Kt, Vc, h, x, y, a, u, sc, H[t], prof)
    return H


# ------------------------------------------------------------------------------------------- the cheap predictor
@njit(cache=True, nogil=True)
def guesses(pred, R, toks, p, m, cand, feat, lev, PR, h0, x0, gs, g):
    """g[0..R-1] = the R most likely tokens for position p + 1 according to the cheap predictor, best first.
    cand, feat, lev: the short list of position p (index order: longest context first, by count).
      pred 0  index order: g[r] = cand[r]                                                 (free)
      pred 1  zero-layer head: x0 = LayerNorm(E'[tok_p] + pos'[p]); score_i = E'[cand_i].x0 + a' feat_i + off'[lev_i]
              with the arrays PR = (E', pos', nf weight, nf bias, a', off') of ANY two-level model without
              transformer layers, or of the main model itself (its own head applied to the bare embedding)
      pred 3  count prior only: score_i = a' feat_i + off'[lev_i]
    Ties keep the earlier candidate, as the engine's own choice does."""
    if pred == 0:
        for r in range(R):
            g[r] = cand[r]
        return
    pemb, ppos, pnfw, pnfb, pa, poff = PR
    if pred == 1:
        dp = pemb.shape[1]
        tok = toks[p]
        for i in range(dp):
            h0[i] = pemb[tok, i] + ppos[p, i]
        _ln(h0, pnfw, pnfb, x0)
    for r in range(R):
        gs[r] = np.float32(-np.inf)
        g[r] = -1
    for i in range(m):
        if pred == 1:
            v = _dot(pemb[cand[i]], x0) + pa * feat[i] + poff[lev[i]]
        else:
            v = pa * feat[i] + poff[lev[i]]
        if v > gs[R - 1]:
            r = R - 1
            while r > 0 and v > gs[r - 1]:
                gs[r] = gs[r - 1]
                g[r] = g[r - 1]
                r -= 1
            gs[r] = v
            g[r] = cand[i]


# ------------------------------------------------------------------------------------------ one slot, one cycle
@njit(cache=True, nogil=True)
def _slot_work(slot, c, t, P, nend, ctl, cfg, SCH, SH, B, FW, heads, HD, E, PR):
    """The share of slot `slot` in cycle c (base position t): see the module docstring, steps (a)-(e).
    Returns 0 when its result is published (S_DONE = c), 1 when the cycle ended first."""
    sch_depth, sch_nchild, sch_child, sch_rank, sch_anc, sch_R = SCH
    rows, clog, ctoks, resf, hfpub, candpub, prof = SH
    Kt, Vc, h, x, y, a, u, sc, hf, stamp, cand, feat, lev, h0, x0, g, gs, mytoks, st = B
    esc_w, esc_b, a_, off = HD
    emb = FW[0]
    m = cfg[G_M]
    tail_mode = cfg[G_TAIL]
    L, d = FW[5].shape[0], emb.shape[1]
    dh = d // heads
    sb = SLOT0 + SLOTSZ * slot
    dpt = sch_depth[slot]
    p = t + dpt
    t0 = _rdtsc()
    # (a) rows and tokens committed since this thread last looked
    for pp in range(st[0], t):
        for l in range(L):
            for hd in range(heads):
                lo = hd * dh
                for k in range(dh):
                    Kt[l, hd, k, pp] = clog[pp, l, lo + k]
                    Vc[l, hd, pp, k] = clog[pp, l, d + lo + k]
    if slot != 0:
        for pp in range(st[0], t + 1):
            mytoks[pp] = ctoks[pp]
    st[0] = t
    t1 = _rdtsc()
    prof[slot, PF_SYNC] += t1 - t0
    # (b) the assignment: assumed tokens of positions t+1 .. t+dpt, from the parent
    if slot != 0:
        k = 0
        while _aload(ctl, sb + A_SEQ) != c:
            if _aload(ctl, C_CYC) != c:
                prof[slot, PF_WASG] += _rdtsc() - t1
                return 1
            k += 1
            _relax(k, cfg)
        t2 = _rdtsc()
        prof[slot, PF_WASG] += t2 - t1
        if k > 0:                                       # we were waiting: publish -> pick-up is a pure hand-off
            prof[slot, PF_HOFF] += t2 - ctl[sb + A_TSC]
            prof[slot, PF_NHOFF] += 1
        else:
            prof[slot, PF_NLATE] += 1
        _astore(ctl, sb + S_START, c)
        for j in range(dpt):
            mytoks[t + 1 + j] = ctl[sb + A_TOK + j]
        t1 = t2
    prof[slot, PF_NSTART] += 1
    # (c) short list of this position; guesses for the children
    need_dec = p >= P - 1
    if need_dec:
        st[1] += 1
        _cands_fast(mytoks, p, m, *E, stamp, st[1], cand, feat, lev)
    nch = sch_nchild[slot]
    pc = p + 1
    if nch > 0 and pc <= nend and (pc >= P or cfg[G_PIPE] != 0):
        if pc >= P:
            guesses(cfg[G_PRED], sch_R[slot], mytoks, p, m, cand, feat, lev, PR, h0, x0, gs, g)
        for ci in range(nch):
            ch = sch_child[slot, ci]
            if pc < P:                                  # inside the prompt the next token is known
                if sch_rank[ch] != 0:
                    continue
                gt = ctoks[pc]
            else:
                gt = g[sch_rank[ch]]
            cb = SLOT0 + SLOTSZ * ch
            for j in range(dpt):
                ctl[cb + A_TOK + j] = mytoks[t + 1 + j]
            ctl[cb + A_TOK + dpt] = gt
            ctl[cb + A_TSC] = _rdtsc()
            _astore(ctl, cb + A_SEQ, c)
    t2 = _rdtsc()
    prof[slot, PF_LOOK] += t2 - t1
    # (d) the transformer step
    if _step_sync(ctl, cfg, slot, dpt, c, t, sch_anc[slot], rows, mytoks, p, FW, heads, Kt, Vc, h, x, y, a, u, sc, hf, prof) != 0:
        prof[slot, PF_STEP] += _rdtsc() - t2
        prof[slot, PF_NABORT] += 1
        return 1
    t3 = _rdtsc()
    prof[slot, PF_STEP] += t3 - t2
    # (e) the choice among the short list (same expressions as generate_escape_fast)
    if need_dec:
        best, bv = cand[0], np.float32(-1e30)
        for i in range(m):
            v = _dot(emb[cand[i]], hf) + a_ * feat[i] + off[lev[i]]
            if v > bv:
                bv, best = v, cand[i]
        e = _dot(esc_w, hf) + esc_b
        nt = 1 if ((e > bv and tail_mode == 0) or tail_mode == 1) else 0
        resf[slot, 0] = bv
        resf[slot, 1] = e
        if nt != 0:
            for i in range(d):
                hfpub[slot, i] = hf[i]
            for i in range(m):
                candpub[slot, i] = cand[i]
        ctl[sb + S_BEST] = best
        ctl[sb + S_TAIL] = nt
    _astore(ctl, sb + S_DONE, c)
    prof[slot, PF_HEAD] += _rdtsc() - t3
    prof[slot, PF_NDONE] += 1
    return 0


@njit(cache=True, nogil=True)
def _resolve(s, ctl, cfg, SH, FW, SC, TB, cwmax, mstat):
    """the token chosen at slot s's position: its best short-list candidate, or the best tail token if the tail
    is needed and wins (the tail is evaluated here, by the main thread, exactly as generate_escape_fast does)."""
    rows, clog, ctoks, resf, hfpub, candpub, prof = SH
    Qt, sw, cw = SC
    z, ep, w64, tstats = TB
    emb, embT = FW[0], FW[1]
    m = cfg[G_M]
    sb = SLOT0 + SLOTSZ * s
    best = ctl[sb + S_BEST]
    if ctl[sb + S_TAIL] != 0:
        t0 = _rdtsc()
        mstat[M_TAILS] += 1
        bv = resf[s, 0]
        e = resf[s, 1]
        hf = hfpub[s]
        cand = candpub[s]
        if Qt.shape[1] == emb.shape[0]:
            win, tb = _tail_screened(emb, embT, Qt, sw, cw, cwmax, hf, z, ep, cand, m, e, bv, w64, tstats, False)
            if win:
                best = tb
        else:
            _full_logits(embT, hf, z)
            for i in range(m):
                z[cand[i]] = np.float32(-1e30)
            tb = _argmax(z)
            if _tail_wins(z, e, bv, z[tb], w64, tstats, False):
                best = tb
        mstat[M_TSC_TAIL] += _rdtsc() - t0
    return best


# ----------------------------------------------------------------------------------------------- the main thread
@njit(cache=True, nogil=True)
def spec_generate(prompt, n_new, ctl, cfg, SCH, SH, B, FW, heads, HD, E, PR, SC, TB, mstat):
    """Greedy generation of n_new tokens after `prompt` with the worker threads of the session speculating.
    Same tokens as tiny_infer_fast.generate_escape_fast(prompt, n_new, m, tail_mode, ...) for tail_mode 0 (exact
    greedy), 1 (tail at every token) and 2 (head only). Returns the tokens; counters are added to mstat."""
    sch_depth, sch_nchild, sch_child, sch_rank, sch_anc, sch_R = SCH
    rows, clog, ctoks, resf, hfpub, candpub, prof = SH
    st = B[18]
    cw = SC[2]
    L, d = FW[5].shape[0], FW[0].shape[1]
    tg0 = _rdtsc()
    cwmax = np.float32(0.0)
    for i in range(cw.shape[0]):
        if cw[i] > cwmax:
            cwmax = cw[i]
    P = len(prompt)
    N = P + n_new
    nend = N - 2                                    # last position that needs a step
    c = ctl[C_CYC]
    seq = ctl[C_SEQ] + 1
    for i in range(P):
        ctoks[i] = prompt[i]
    st[0] = 0
    wlimit = cfg[G_WLIMIT]
    t = 0
    while t <= nend:
        c += 1
        ctl[C_BASE] = t
        ctl[C_SEQ] = seq
        ctl[C_NEND] = nend
        ctl[C_P] = P
        _astore(ctl, C_CYC, c)
        ts = _rdtsc()
        _slot_work(0, c, t, P, nend, ctl, cfg, SCH, SH, B, FW, heads, HD, E, PR)
        mstat[M_TSC_OWN] += _rdtsc() - ts
        mstat[M_CYCLES] += 1
        mstat[M_STEPS_MAIN] += 1
        for l in range(L):
            for i in range(2 * d):
                clog[t, l, i] = rows[0, l, i]
        st[0] = t + 1                               # the main thread's own row of position t is already in its cache
        if t >= P - 1:
            nxt = _resolve(0, ctl, cfg, SH, FW, SC, TB, cwmax, mstat)
            ctoks[t + 1] = nxt
        else:
            nxt = ctoks[t + 1]
        # walk down the tree: accept the child that was given the token just chosen, then its child, ...
        k = 0
        cur = 0
        while True:
            pn = t + 1 + k                          # the position whose token is nxt
            if pn > nend:
                break
            found = -1
            for ci in range(sch_nchild[cur]):
                ch = sch_child[cur, ci]
                cb = SLOT0 + SLOTSZ * ch
                if _aload(ctl, cb + A_SEQ) == c and ctl[cb + A_TOK + sch_depth[ch] - 1] == nxt:
                    found = ch
                    break
            if found < 0:
                break
            fb = SLOT0 + SLOTSZ * found
            if _aload(ctl, fb + S_START) != c:      # the thread has not even picked the guess up: do not wait
                mstat[M_GIVEUP_NS] += 1
                break
            w0 = _rdtsc()
            j = 0
            ok = True
            while _aload(ctl, fb + S_DONE) != c:
                j += 1
                if wlimit > 0 and (j & 63) == 0 and _rdtsc() - w0 > wlimit:
                    ok = False
                    break
                _relax(j, cfg)
            w1 = _rdtsc()
            mstat[M_TSC_WCHILD] += w1 - w0
            if not ok:
                mstat[M_GIVEUP_TO] += 1
                break
            for l in range(L):
                for i in range(2 * d):
                    clog[pn, l, i] = rows[found, l, i]
            if pn >= P - 1:
                nx2 = _resolve(found, ctl, cfg, SH, FW, SC, TB, cwmax, mstat)
                ctoks[pn + 1] = nx2
            else:
                nx2 = ctoks[pn + 1]
            mstat[M_TSC_COMMIT] += _rdtsc() - w1
            mstat[M_ACC] += 1
            mstat[M_ACC_SLOT + found] += 1
            k += 1
            cur = found
            nxt = nx2
        mstat[M_HIST + min(k, MAXS - 1)] += 1
        t += 1 + k
    # park the workers: a cycle without work
    ctl[C_BASE] = 0
    ctl[C_NEND] = -1
    _astore(ctl, C_CYC, c + 1)
    out = np.empty(N, dtype=np.int64)
    for i in range(N):
        out[i] = ctoks[i]
    mstat[M_TSC_TOTAL] += _rdtsc() - tg0
    return out


def _buffers(L, d, T, V, m, heads):
    """private work buffers of one thread (tuple B of _slot_work), without the token view."""
    dh = d // heads
    f = np.float32
    return (np.zeros((L, heads, dh, T), dtype=f), np.zeros((L, heads, T, dh), dtype=f), np.zeros(d, dtype=f), np.zeros(d, dtype=f),
            np.zeros(3 * d, dtype=f), np.zeros(d, dtype=f), np.zeros(4 * d, dtype=f), np.zeros(T, dtype=f), np.zeros(d, dtype=f),
            np.full(V, -1, dtype=np.int64), np.zeros(m, dtype=np.int64), np.zeros(m, dtype=f), np.zeros(m, dtype=np.int64))


# ---------------------------------------------------------------------------------------------- a worker thread
@njit(cache=True, nogil=True)
def spec_worker(slot, ctl, cfg, SCH, SH, FW, heads, HD, E, PR, dpred):
    """Body of worker thread `slot` (>= 1): spins until the main thread opens a cycle, does its share, repeats;
    returns when C_QUIT is set. All its buffers are private; it writes only its own words and rows."""
    sch_depth = SCH[0]
    prof = SH[6]
    L, d, T, V = FW[5].shape[0], FW[0].shape[1], FW[2].shape[0], FW[0].shape[0]
    m = cfg[G_M]
    dh = d // heads
    f = np.float32
    Kt = np.zeros((L, heads, dh, T), dtype=f); Vc = np.zeros((L, heads, T, dh), dtype=f)
    h = np.zeros(d, dtype=f); x = np.zeros(d, dtype=f); a = np.zeros(d, dtype=f)
    y = np.zeros(3 * d, dtype=f); u = np.zeros(4 * d, dtype=f); sc = np.zeros(T, dtype=f); hf = np.zeros(d, dtype=f)
    stamp = np.full(V, -1, dtype=np.int64)
    cand = np.zeros(m, dtype=np.int64); feat = np.zeros(m, dtype=f); lev = np.zeros(m, dtype=np.int64)
    h0 = np.zeros(dpred, dtype=f); x0 = np.zeros(dpred, dtype=f)
    g = np.zeros(MAXS, dtype=np.int64); gs = np.zeros(MAXS, dtype=f)
    mytoks = np.zeros(T, dtype=np.int64)
    st = np.zeros(8, dtype=np.int64)
    st[2] = -1
    B = (Kt, Vc, h, x, y, a, u, sc, hf, stamp, cand, feat, lev, h0, x0, g, gs, mytoks, st)
    dpt = sch_depth[slot]
    sb = SLOT0 + SLOTSZ * slot
    last_c = _aload(ctl, C_CYC)
    _astore(ctl, sb + S_READY, 1)
    n = 0
    ti = _rdtsc()
    while True:
        c = _aload(ctl, C_CYC)
        if c == last_c:
            if _aload(ctl, C_QUIT) != 0:
                _astore(ctl, sb + S_READY, 0)
                return
            n += 1
            _relax(n, cfg)
            continue
        t = ctl[C_BASE]
        seq = ctl[C_SEQ]
        nend = ctl[C_NEND]
        P = ctl[C_P]
        if _aload(ctl, C_CYC) != c:                 # the header may belong to two cycles: read it again
            continue
        n = 0
        last_c = c
        tw = _rdtsc()
        prof[slot, PF_IDLE] += tw - ti
        prof[slot, PF_NCYC] += 1
        if seq != st[2]:                            # a new sequence: nothing in the private cache is valid
            st[2] = seq
            st[0] = 0
        if t + dpt > nend:
            prof[slot, PF_NNOWORK] += 1
        else:
            _slot_work(slot, c, t, P, nend, ctl, cfg, SCH, SH, B, FW, heads, HD, E, PR)
        ti = _rdtsc()


# ------------------------------------------------------------------------------------------------- Python side
def _aligned(shape, dtype, align=64):
    """zero array whose data starts on a cache-line boundary."""
    n = int(np.prod(shape)) * np.dtype(dtype).itemsize
    raw = np.zeros(n + align, dtype=np.uint8)
    off = (-raw.ctypes.data) % align
    return raw[off:off + n].view(dtype).reshape(shape)


SCHEMES = {
    # name -> list of (parent slot, rank of the parent's guess) for slots 1, 2, ...
    "single": [],
    "chain2": [(0, 0)], "chain3": [(0, 0), (1, 0)], "chain4": [(0, 0), (1, 0), (2, 0)],
    "wide3": [(0, 0), (0, 1)], "wide4": [(0, 0), (0, 1), (0, 2)],
    "mixed4": [(0, 0), (1, 0), (0, 1)],             # depth 2 on the best guess + the second guess for t+1
    "mixed4b": [(0, 0), (0, 1), (1, 0)],            # the same tree, the second guess on slot 2 (stagger differs)
    "fork4": [(0, 0), (1, 0), (1, 1)],              # best guess for t+1, then the two best guesses for t+2
}


def scheme_arrays(spec):
    """spec: name in SCHEMES or list of (parent, rank) for slots 1.. -> (arrays for the compiled code, n slots)."""
    spec = SCHEMES[spec] if isinstance(spec, str) else list(spec)
    n = 1 + len(spec)
    assert n <= MAXS
    depth = np.zeros(MAXS, dtype=np.int64); nchild = np.zeros(MAXS, dtype=np.int64)
    child = np.zeros((MAXS, MAXS), dtype=np.int64); rank = np.zeros(MAXS, dtype=np.int64)
    anc = np.zeros((MAXS, MAXS), dtype=np.int64); R = np.zeros(MAXS, dtype=np.int64)
    parent = np.full(MAXS, -1, dtype=np.int64)
    for s, (par, r) in enumerate(spec, start=1):
        assert 0 <= par < s and 0 <= r < MAXS, "a slot's parent must be an earlier slot"
        assert all(not (parent[q] == par and rank[q] == r) for q in range(1, s)), "two slots with the same guess"
        parent[s], rank[s], depth[s] = par, r, depth[par] + 1
        child[par, nchild[par]] = s; nchild[par] += 1
        R[par] = max(R[par], r + 1)
        anc[s, :depth[par]] = anc[par, :depth[par]]
        anc[s, depth[par]] = par
    return (depth, nchild, child, rank, anc, R), n, parent


class SpecDecoder:
    """Session object: holds the model, the index, the shared state and the worker threads.

    W, heads, esc_w, esc_b, a, off : tiny_infer.load_escape(state_dict)
    IDX                            : escape_lm.build_index output (the successor index)
    scheme                         : name in SCHEMES or list of (parent, rank); its size is the number of threads
    predictor                      : "index" (guess r = r-th candidate of the index), "self0" (the model's own
                                     head on the bare embedding), "prior" (count prior only), or
                                     ("model", (Wp, a_p, off_p)) = a separately trained two-level model WITHOUT
                                     transformer layers (Wp from tiny_infer.load_escape of its state_dict)
    tail_mode                      : 0 exact greedy, 1 tail at every token (same tokens), 2 head only
    cpus                           : CPUs to pin the threads to (slot i -> cpus[i]); None = no pinning
    yield_after                    : spins before a waiting thread calls sched_yield (0 = never; use > 0 when
                                     other jobs share the cores)
    wait_limit_us                  : the main thread gives a late child up after this long (0 = wait)
    """

    def __init__(self, W, heads, esc_w, esc_b, a, off, IDX, m=64, scheme="chain2", predictor="index", tail_mode=0,
                 screen=True, pipeline_prompt=True, cpus=None, yield_after=0, pause=True, wait_limit_us=0.0, dir_bits=None):
        self.FW = tf.prepare(W)
        self.heads = int(heads)
        self.HD = (np.ascontiguousarray(esc_w, dtype=np.float32), np.float32(esc_b), np.float32(a),
                   np.ascontiguousarray(off, dtype=np.float32))
        self.E = tf.prepare_index_escape(*IDX, bits=dir_bits)
        self.SC = tf.prepare_screen(self.FW[0]) if screen else tf.NO_SCREEN
        emb, pos = self.FW[0], self.FW[2]
        self.V, self.d, self.T, self.L = emb.shape[0], emb.shape[1], pos.shape[0], self.FW[5].shape[0]
        self.m = int(m)
        self.SCH, self.n, self.parent = scheme_arrays(scheme)
        self.scheme = scheme
        if predictor == "index":
            pred, PR = 0, (emb, pos, self.FW[13], self.FW[14], self.HD[2], self.HD[3])
        elif predictor == "self0":
            pred, PR = 1, (emb, pos, self.FW[13], self.FW[14], self.HD[2], self.HD[3])
        elif predictor == "prior":
            pred, PR = 3, (emb, pos, self.FW[13], self.FW[14], self.HD[2], self.HD[3])
        else:
            kind, (Wp, ap, offp) = predictor
            assert kind == "model" and Wp[4].shape[0] == 0, "the predictor model must have no transformer layers"
            assert Wp[1].shape[0] >= self.T and Wp[0].shape[0] == self.V
            PRp = tf.pack((np.ascontiguousarray(Wp[0]), np.ascontiguousarray(Wp[1]), Wp[12], Wp[13]))
            pred, PR = 1, (PRp[0], PRp[1], PRp[2], PRp[3], np.float32(ap), np.ascontiguousarray(offp, dtype=np.float32))
        self.PR, self.pred = PR, pred
        self.predictor = predictor if isinstance(predictor, str) else "model"
        self.dpred = int(PR[0].shape[1])
        self.cfg = np.zeros(CFG_WORDS, dtype=np.int64)
        self.cfg[G_M], self.cfg[G_TAIL], self.cfg[G_PRED] = self.m, int(tail_mode), pred
        self.cfg[G_YIELD], self.cfg[G_PAUSE], self.cfg[G_PIPE] = int(yield_after), int(bool(pause)), int(bool(pipeline_prompt))
        self.hz = tsc_hz(0.05)
        self.cfg[G_WLIMIT] = int(wait_limit_us * 1e-6 * self.hz)
        self.ctl = _aligned(CTL_WORDS, np.int64)
        f = np.float32
        self.SH = (_aligned((MAXS, self.L, 2 * self.d), f), _aligned((self.T, self.L, 2 * self.d), f), _aligned(self.T, np.int64),
                   _aligned((MAXS, 16), f), _aligned((MAXS, self.d), f), _aligned((MAXS, self.m), np.int64),
                   _aligned((MAXS, PF_WORDS), np.int64))
        self.prof = self.SH[6]
        g = np.zeros(MAXS, dtype=np.int64); gs = np.zeros(MAXS, dtype=f)
        st = np.zeros(8, dtype=np.int64)
        self.B = _buffers(self.L, self.d, self.T, self.V, self.m, self.heads) + (
            np.zeros(self.dpred, dtype=f), np.zeros(self.dpred, dtype=f), g, gs, self.SH[2], st)
        self.TB = (np.zeros(self.V, dtype=f), np.zeros(self.V, dtype=f), np.zeros(self.V, dtype=np.float64), np.zeros(3, dtype=np.int64))
        self.mstat = np.zeros(M_WORDS, dtype=np.int64)
        self.cpus = list(cpus) if cpus is not None else None
        self.threads = []
        self._old_aff = None
        # compile both entry points on this thread before any worker exists
        self.ctl[C_QUIT] = 1
        spec_worker(1, self.ctl, self.cfg, self.SCH, self.SH, self.FW, self.heads, self.HD, self.E, self.PR, self.dpred)
        self.ctl[C_QUIT] = 0

    # -- session ------------------------------------------------------------------------------------------------
    def start(self):
        assert not self.threads
        self.ctl[C_QUIT] = 0
        if self.cpus is not None:
            self._old_aff = os.sched_getaffinity(0)
            os.sched_setaffinity(0, {self.cpus[0]})
        for s in range(1, self.n):
            th = threading.Thread(target=self._run, args=(s,), daemon=True)
            th.start()
            self.threads.append(th)
        for s in range(1, self.n):
            while self.ctl[SLOT0 + SLOTSZ * s + S_READY] != 1:
                time.sleep(0.0005)
        return self

    def _run(self, slot):
        if self.cpus is not None:
            os.sched_setaffinity(0, {self.cpus[slot]})
        spec_worker(slot, self.ctl, self.cfg, self.SCH, self.SH, self.FW, self.heads, self.HD, self.E, self.PR, self.dpred)

    def stop(self):
        self.ctl[C_QUIT] = 1
        for th in self.threads:
            th.join()
        self.threads = []
        if self._old_aff is not None:
            os.sched_setaffinity(0, self._old_aff)
            self._old_aff = None

    __enter__ = start

    def __exit__(self, *exc):
        self.stop()

    # -- decoding -----------------------------------------------------------------------------------------------
    def generate(self, prompt, n_new):
        """(tokens [len(prompt) + n_new], tail evaluations in this call)."""
        prompt = np.ascontiguousarray(prompt, dtype=np.int64)
        assert 1 <= len(prompt) and n_new >= 1 and len(prompt) + n_new <= self.T, "prompt + new tokens must fit the context"
        assert self.n == 1 or len(self.threads) == self.n - 1, "start() the session first"
        t0 = self.mstat[M_TAILS]
        out = spec_generate(prompt, n_new, self.ctl, self.cfg, self.SCH, self.SH, self.B, self.FW, self.heads, self.HD,
                            self.E, self.PR, self.SC, self.TB, self.mstat)
        return out, int(self.mstat[M_TAILS] - t0)

    def reset_stats(self):
        self.mstat[:] = 0
        self.prof[:] = 0

    def stats(self):
        """counters since reset_stats(), times in microseconds."""
        ms, pf, us = self.mstat, self.prof, 1e6 / self.hz
        cyc = max(1, int(ms[M_CYCLES]))
        R = {"threads": self.n, "cycles": int(ms[M_CYCLES]), "positions_committed": int(ms[M_CYCLES] + ms[M_ACC]),
             "accepted_speculative_steps": int(ms[M_ACC]), "positions_per_cycle": float((ms[M_CYCLES] + ms[M_ACC]) / cyc),
             "accepted_by_slot": [int(v) for v in ms[M_ACC_SLOT + 1:M_ACC_SLOT + self.n]],
             "cycles_by_positions_committed": [int(v) for v in ms[M_HIST:M_HIST + self.n]],
             "tails": int(ms[M_TAILS]), "giveups_child_not_started": int(ms[M_GIVEUP_NS]), "giveups_timeout": int(ms[M_GIVEUP_TO]),
             "main_us_total": float(ms[M_TSC_TOTAL] * us), "main_us_own_work": float(ms[M_TSC_OWN] * us),
             "main_us_tails": float(ms[M_TSC_TAIL] * us), "main_us_waiting_for_children": float(ms[M_TSC_WCHILD] * us),
             "main_us_commit": float(ms[M_TSC_COMMIT] * us), "slots": []}
        for s in range(self.n):
            r = pf[s]
            R["slots"].append({
                "slot": s, "depth": int(self.SCH[0][s]), "parent": int(self.parent[s]), "rank": int(self.SCH[3][s]),
                "assignments_started": int(r[PF_NSTART]), "steps_finished": int(r[PF_NDONE]), "aborted": int(r[PF_NABORT]),
                "cycles_seen": int(r[PF_NCYC]), "cycles_without_work": int(r[PF_NNOWORK]),
                "us_sync": float(r[PF_SYNC] * us), "us_wait_assignment": float(r[PF_WASG] * us),
                "us_lookup_predict_publish": float(r[PF_LOOK] * us), "us_step": float(r[PF_STEP] * us),
                "us_wait_ancestor_rows": float(r[PF_WANC] * us), "us_head": float(r[PF_HEAD] * us), "us_idle": float(r[PF_IDLE] * us),
                "handoffs_waited_for": int(r[PF_NHOFF]), "assignment_already_there": int(r[PF_NLATE]),
                "handoff_ns_mean": float(r[PF_HOFF] * us * 1e3 / r[PF_NHOFF]) if r[PF_NHOFF] else None})
        steps = sum(x["assignments_started"] for x in R["slots"])
        R["steps_started_all_threads"] = int(steps)
        R["useful_fraction_of_started_steps"] = float(R["positions_committed"] / max(1, steps))
        return R
