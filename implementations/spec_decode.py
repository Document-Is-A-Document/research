"""Speculative pipelined decoding of ONE stream on several cores (worker q5).

Exact greedy decoding of the two-level short-list model (implementations/escape_lm.py) with the kernels of the
fast single-thread engine (implementations/tiny_infer_fast.py); the output is token for token the output of
tiny_infer_fast.generate_escape_fast. Speculation changes the timing only.

Idea. Position t+1 needs token t+1, which the network has not chosen yet, but the n-gram index (or any cheap
predictor) proposes it before the network runs. While the main thread computes position t, worker threads compute
position t+1 for the guessed token(s), position t+2 for the guess after the guess, and so on. The attention of
layer l at position t+1 needs the key/value row of layer l at position t, which the thread at position t produces
right after its first matrix product of that layer; so all threads run through the layers side by side (a
wavefront), each a little behind its parent, and a correct guess is finished when its parent is.

One cycle (base position t; tokens 0..t are committed):
  * every thread ("slot") s has a fixed place in a small tree (the scheme): its parent slot and the rank of the
    parent's guess it takes, hence its depth j; it computes position t + j under the assumed tokens of its path.
    Slot 0 is the main thread at position t (no assumption). Examples for 4 threads:
        chain4  0 <- 1 <- 2 <- 3          (ranks 0, 0, 0: best guess after best guess)
        wide4   0 <- 1, 0 <- 2, 0 <- 3    (ranks 0, 1, 2: the three best guesses for token t+1)
        mixed4  0 <- 1 <- 2, 0 <- 3       (ranks 0, 0 and 1)
  * a slot: (a) waits for its assignment (the assumed tokens, published by its parent); (b) looks up the short
    list of its position and publishes the guesses for its children at once; (c) brings its PRIVATE key/value
    cache up to date from the commit log; (d) runs the transformer step, publishing its key/value row of each
    layer as soon as it exists and copying the rows of its ancestors before the attention (waiting for them if
    necessary); (e) scores the short list and publishes its choice (or "the tail is needed" + its hidden state).
  * the main thread, after its own step and choice, walks down the tree: while a child was given exactly the
    token just chosen, wait for it and take its choice. Then the next cycle starts at the first position
    without a committed token; everything else is abandoned (threads notice the new cycle id at their next
    check, at most one matrix product later). The rows of the accepted positions go to the commit log at the
    start of the next cycle, after the new guesses are out (published rows are double-buffered by cycle parity,
    so they stay intact for that long).
  * the full-vocabulary tail is evaluated only for committed positions (never speculatively), by the main
    thread; its large matrix product is split into chunks that idle worker threads claim (exact: every logit
    is computed by the same expression, whoever computes it).

Exactness. Every thread runs the same compiled kernels as step_fast on a private, contiguous key/value cache
that holds exactly the rows the single-thread engine would have at that position, so the floating-point
operations and their order are identical; the hidden states are bit-identical (tests/test_spec_decode.py).

Synchronisation: no locks, no queues. One int64 control block; every word that is polled has one writer (two
chunk counters use compare-and-swap) and sits on its own cache line; writers publish data first and then a
cycle-tagged word with an atomic store, readers spin on atomic loads (PAUSE, optionally sched_yield after a
number of spins). A value read under a tag of cycle c is only used while the main thread is still in cycle c;
the main thread ends a cycle only when it no longer needs anything in flight, so a stale reader can at worst
compute garbage that carries a dead tag. Threads write only their own buffers and their own published rows.

Needs: numba only (llvmlite atomics and the PAUSE / RDTSC intrinsics); no C compiler.

Use:  dec = SpecDecoder(W, heads, esc_w, esc_b, a, off, IDX, m=64, scheme="chain4")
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
import llvmlite.binding as llb
import tiny_infer_fast as tf
from tiny_infer import _hash_row
from tiny_infer_fast import (_ln, _mv_acc, _scores, _exp_shift, _max, _sum32, _wsum4, _gelu_inplace, _dot, _cands_fast,
                             _argmax, _tail_wins, _norm2, _screen_bounds, _argmax_screened, _exp_shift64, _sum64, _CT)

MAXS = 8                                  # slots (threads) at most
NCH = 16                                  # chunks of a full-vocabulary product (tail), claimed by idle threads

# ---- control block (int64, 8 words per cache line) -------------------------------------------------------------
C_CYC, C_BASE, C_SEQ, C_NEND, C_P, C_ACC, C_PBASE, C_PATH = 0, 1, 2, 3, 4, 5, 6, 7   # line 0: cycle header (main thread)
C_QUIT = 8                                           # line 1
C_COMMIT = 16                                        # line 2: cycle whose base is fully in the commit log
J_ID, J_KIND, J_SLOT = 24, 25, 26                    # line 3: tail job (main thread)
J_NEXT = 32                                          # line 4: job id << 16 | next unclaimed chunk   (CAS)
J_DONE = 40                                          # line 5: job id << 16 | finished chunks        (CAS)
SLOT0, SLOTSZ = 64, 64                               # 8 lines per slot
A_SEQ, A_TSC, A_TOK = 0, 1, 2                        # lines 0-1: assignment, written by the slot's PARENT
S_PROG = 16                                          # line 2: cycle * 256 + layers whose rows are published
S_START = 24                                         # line 3: cycle whose assignment was picked up
S_DONE, S_BEST, S_TAIL = 32, 33, 34                  # line 4: cycle whose result is published, the result
S_READY = 40                                         # line 5: the worker thread is in its loop
CTL_WORDS = SLOT0 + SLOTSZ * MAXS

# ---- configuration (int64, read-only during a session) -----------------------------------------------------------
G_M, G_TAIL, G_PRED, G_YIELD, G_PAUSE, G_WLIMIT, G_PIPE, G_STRICT, G_PARTAIL, G_DEMOTE, G_PREFETCH, G_EARLY, G_PREDM = 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12
CFG_WORDS = 16

# ---- per-slot profile counters (int64 [MAXS, 32]; each slot writes only its own row) ---------------------------
PF_SYNC, PF_WASG, PF_LOOK, PF_STEP, PF_WANC, PF_HEAD, PF_IDLE, PF_JOB = 0, 1, 2, 3, 4, 5, 6, 15     # TSC ticks
PF_NSTART, PF_NDONE, PF_NABORT, PF_HOFF, PF_NHOFF, PF_NCYC, PF_NNOWORK, PF_NLATE = 7, 8, 9, 10, 11, 12, 13, 14
PF_NCHUNK, PF_NSYNC, PF_QPART = 16, 17, 18
PF_WORDS = 32
# ---- main-thread statistics (int64 [64]) -------------------------------------------------------------------------
M_CYCLES, M_ACC, M_TAILS, M_GIVEUP_NS, M_GIVEUP_TO, M_JOBS, M_CHUNKS_MAIN, M_EARLY = 0, 2, 3, 4, 5, 11, 12, 14
M_TSC_TOTAL, M_TSC_TAIL, M_TSC_WCHILD, M_TSC_COMMIT, M_TSC_OWN, M_TSC_JOB = 6, 7, 8, 9, 10, 13
M_ACC_SLOT = 16                                      # + slot: accepted results of that slot
M_HIST = 32                                          # + k: cycles that committed k + 1 positions
M_WORDS = 64
# ---- private state of a thread (int64 [16]) ----------------------------------------------------------------------
T_ROWS, T_STAMP, T_SEQ, T_LASTC, T_LASTBASE, T_TOKS, T_PB, T_PATH = 0, 1, 2, 3, 4, 5, 6, 7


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
def _cas(typingctx, a, i, old, new):
    """atomic compare-and-swap: if a[i] == old then a[i] = new; returns whether it was swapped."""
    def codegen(context, builder, sig, args):
        ary = context.make_array(sig.args[0])(context, builder, args[0])
        p = builder.gep(ary.data, [args[1]], inbounds=True)
        res = builder.cmpxchg(p, args[2], args[3], "seq_cst", "seq_cst")
        return builder.extract_value(res, 1)
    return types.boolean(a, types.intp, types.int64, types.int64), codegen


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


@intrinsic
def _prefetch(typingctx, a, i):
    """software prefetch (into all cache levels) of the cache line of a[i]; a hint, never a fault."""
    def codegen(context, builder, sig, args):
        ary = context.make_array(sig.args[0])(context, builder, args[0])
        i8p, i32 = ir.IntType(8).as_pointer(), ir.IntType(32)
        p8 = builder.bitcast(builder.gep(ary.data, [args[1]]), i8p)
        fn = builder.module.declare_intrinsic("llvm.prefetch", [i8p], ir.FunctionType(ir.VoidType(), [i8p, i32, i32, i32]))
        builder.call(fn, [p8, i32(0), i32(3), i32(1)])
        return context.get_dummy_value()
    return types.void(a, types.intp), codegen


HAVE_CLDEMOTE = bool(llb.get_host_cpu_features().get("cldemote", False))


@intrinsic
def _cldemote(typingctx, a, i):
    """CLDEMOTE of the cache line of a[i]: a hint to move a line this core has just written towards the shared
    cache, where other cores read it faster than out of this core's private cache. Compiled only when the host
    CPU has the instruction (the target laptop does not: there _demote is empty)."""
    def codegen(context, builder, sig, args):
        ary = context.make_array(sig.args[0])(context, builder, args[0])
        i8p = ir.IntType(8).as_pointer()
        p8 = builder.bitcast(builder.gep(ary.data, [args[1]]), i8p)
        fn = builder.module.declare_intrinsic("llvm.x86.cldemote", (), ir.FunctionType(ir.VoidType(), [i8p]))
        builder.call(fn, [p8])
        return context.get_dummy_value()
    return types.void(a, types.intp), codegen


if HAVE_CLDEMOTE:
    @njit(cache=True, nogil=True)
    def _demote(a, lo, n):
        for i in range(lo, lo + n, 16):
            _cldemote(a, i)
else:
    @njit(cache=True, nogil=True)
    def _demote(a, lo, n):
        pass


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


# ------------------------------------------------------------------ full-vocabulary products in claimable chunks
@njit(cache=True, fastmath=_CT)
def _screen_raw_range(Qt, x, y, lo, hi):
    """entries lo..hi-1 of tiny_infer_fast._screen_raw(Qt, x, y): y[i] = Q_i . x with the expression of
    _mv_acc_i8, so every entry has the bits the whole-array call gives it (tests)."""
    n_in = Qt.shape[0]
    for i in range(lo, hi):
        y[i] = np.float32(0.0)
    j = 0
    while j + 8 <= n_in:
        x0, x1, x2, x3 = x[j], x[j + 1], x[j + 2], x[j + 3]
        x4, x5, x6, x7 = x[j + 4], x[j + 5], x[j + 6], x[j + 7]
        for i in range(lo, hi):
            y[i] += (np.float32(Qt[j, i]) * x0 + np.float32(Qt[j + 1, i]) * x1 + np.float32(Qt[j + 2, i]) * x2
                     + np.float32(Qt[j + 3, i]) * x3 + np.float32(Qt[j + 4, i]) * x4 + np.float32(Qt[j + 5, i]) * x5
                     + np.float32(Qt[j + 6, i]) * x6 + np.float32(Qt[j + 7, i]) * x7)
        j += 8
    while j < n_in:
        x0 = x[j]
        for i in range(lo, hi):
            y[i] += np.float32(Qt[j, i]) * x0
        j += 1


@njit(cache=True, fastmath=_CT)
def _full_logits_range(Wt, x, y, lo, hi):
    """entries lo..hi-1 of tiny_infer_fast._full_logits(Wt, x, y) (the expression of _mv_acc)."""
    n_in = Wt.shape[0]
    for i in range(lo, hi):
        y[i] = np.float32(0.0)
    j = 0
    while j + 8 <= n_in:
        x0, x1, x2, x3 = x[j], x[j + 1], x[j + 2], x[j + 3]
        x4, x5, x6, x7 = x[j + 4], x[j + 5], x[j + 6], x[j + 7]
        for i in range(lo, hi):
            y[i] += (Wt[j, i] * x0 + Wt[j + 1, i] * x1 + Wt[j + 2, i] * x2 + Wt[j + 3, i] * x3
                     + Wt[j + 4, i] * x4 + Wt[j + 5, i] * x5 + Wt[j + 6, i] * x6 + Wt[j + 7, i] * x7)
        j += 8
    while j < n_in:
        x0 = x[j]
        for i in range(lo, hi):
            y[i] += Wt[j, i] * x0
        j += 1


@njit(cache=True, nogil=True)
def _job_work(ctl, jid, Qt, embT, hfpub, zsh):
    """claim and compute chunks of tail job jid until none is left; returns the number computed.
    kind 0: zsh[lo:hi] = int8 screen product; kind 1: the float32 logits. Chunk claims and completions are
    compare-and-swaps on job-tagged words, so a thread that arrives late for a finished job changes nothing."""
    kind = ctl[J_KIND]
    s = ctl[J_SLOT]
    V = zsh.shape[0]
    n = 0
    while True:
        v = _aload(ctl, J_NEXT)
        if (v >> 16) != jid:
            return n
        k = v & 0xFFFF
        if k >= NCH:
            return n
        if not _cas(ctl, J_NEXT, v, v + 1):
            continue
        lo = (k * V) // NCH
        hi = ((k + 1) * V) // NCH
        if kind == 0:
            _screen_raw_range(Qt, hfpub[s], zsh, lo, hi)
        else:
            _full_logits_range(embT, hfpub[s], zsh, lo, hi)
        n += 1
        while True:
            w = _aload(ctl, J_DONE)
            if (w >> 16) != jid:
                return n
            if _cas(ctl, J_DONE, w, w + 1):
                break


@njit(cache=True, nogil=True)
def _job(ctl, cfg, kind, s, Qt, embT, hfpub, zsh, mstat):
    """main thread: zsh = full-vocabulary product of hfpub[s] (kind 0: int8 screen, 1: float32), computed in
    NCH chunks by this thread and whichever worker threads are idle."""
    t0 = _rdtsc()
    V = zsh.shape[0]
    if cfg[G_PARTAIL] == 0:
        if kind == 0:
            _screen_raw_range(Qt, hfpub[s], zsh, 0, V)
        else:
            _full_logits_range(embT, hfpub[s], zsh, 0, V)
    else:
        jid = ctl[J_ID] + 1
        ctl[J_KIND] = kind
        ctl[J_SLOT] = s
        _astore(ctl, J_NEXT, jid << 16)
        _astore(ctl, J_DONE, jid << 16)
        _astore(ctl, J_ID, jid)
        mstat[M_CHUNKS_MAIN] += _job_work(ctl, jid, Qt, embT, hfpub, zsh)
        k = 0
        while _aload(ctl, J_DONE) != (jid << 16) + NCH:
            k += 1
            _relax(k, cfg)
    mstat[M_JOBS] += 1
    mstat[M_TSC_JOB] += _rdtsc() - t0


@njit(cache=True, nogil=True)
def _tail(ctl, cfg, s, m, e, bv, emb, embT, Qt, sw, cw, cwmax, hfpub, candpub, zsh, ep, w64, tstats, mstat):
    """(tail wins, best tail token) for the position of slot s: tiny_infer_fast._tail_screened (or the unscreened
    lines of generate_escape_fast when Qt is NO_SCREEN) line for line, with the two full-vocabulary products
    computed through _job. Same result as the single-thread engine (tests)."""
    h = hfpub[s]
    cand = candpub[s]
    if Qt.shape[1] != emb.shape[0]:                 # no int8 screen
        _job(ctl, cfg, 1, s, Qt, embT, hfpub, zsh, mstat)
        for i in range(m):
            zsh[cand[i]] = np.float32(-1e30)
        tb = _argmax(zsh)
        return _tail_wins(zsh, e, bv, zsh[tb], w64, tstats, False), tb
    _job(ctl, cfg, 0, s, Qt, embT, hfpub, zsh, mstat)
    for i in range(m):
        zsh[cand[i]] = np.float32(-np.inf)
    hn = np.float32(_norm2(h) * 1.00001)
    LB = _screen_bounds(zsh, sw, cw, hn, ep)
    tb, zmax = _argmax_screened(emb, h, ep, LB, tstats)
    if not e > bv:
        return False, tb
    epmax = np.float64(cwmax) * np.float64(hn)
    band = 1e-3 * max(1.0, zsh.shape[0] / 8192.0) + 1e-6 * (abs(np.float64(e)) + abs(np.float64(bv)) + 2.0 * abs(np.float64(zmax)) + 10.0)
    if cfg[G_EARLY] != 0:
        # Early "the tail loses" (most evaluations end this way). With S' = the sum of exp(zs_w - zmax) over a
        # prefix of the vocabulary, S' <= S_mid up to rounding (all terms >= 0; each term is within 2e-10 of its
        # value in the full pass, a sum of <= 2^16 doubles within 1e-11), so the reference's
        # g_mid = e - bv - log S_mid <= e - bv - log S' + 1e-9. If e - bv - log S' + epmax < -band - 1e-6 the
        # reference finds g_mid + epmax < -band and returns "loses" as well; nothing else is decided here.
        V = zsh.shape[0]
        sp = 0.0
        k = 0
        while k < NCH // 2:
            lo = (k * V) // NCH
            hi = ((k + 1) * V) // NCH
            _exp_shift64(zsh[lo:hi], np.float64(zmax), w64[lo:hi])
            sp += _sum64(w64[lo:hi])
            k += 1
            if sp > 0.0 and np.float64(e) - np.float64(bv) - np.log(sp) + epmax < -band - 1e-6:
                mstat[M_EARLY] += 1
                return False, tb
    _exp_shift64(zsh, np.float64(zmax), w64)
    gm = np.float64(e) - np.float64(bv) - np.log(_sum64(w64))
    if gm - epmax > band:
        return True, tb
    if gm + epmax < -band:
        return False, tb
    tstats[1] += 1
    _job(ctl, cfg, 1, s, Qt, embT, hfpub, zsh, mstat)
    for i in range(m):
        zsh[cand[i]] = np.float32(-1e30)
    return _tail_wins(zsh, e, bv, zsh[tb], w64, tstats, False), tb


# ------------------------------------------------------------------------------------------- the cheap predictor
@njit(cache=True, nogil=True)
def guesses(pred, R, toks, p, m, cand, feat, lev, PR, h0, x0, gs, g):
    """g[0..R-1] = the R most likely tokens for position p + 1 according to the cheap predictor, best first.
    cand, feat, lev: the short list of position p (index order: longest context first, by count); only its first
    m entries are ranked (m may be smaller than the short list: the first 8 hold the model's choice 93% of the time).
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


# ------------------------------------------------------------------------------------------------- the threads
@njit(cache=True, nogil=True)
def spec_thread(role, prompt, n_new, ctl, cfg, SCH, SH, B, FW, heads, HD, E, PR, SC, TB, mstat, H):
    """The code of every thread of a session, in one function so that the per-cycle work is inlined (the inner
    functions below are closures over the arrays: a call costs nothing, where passing ~90 arrays to a separate
    function costs a fraction of a microsecond per cycle).

    role 0   main thread: greedy generation of n_new tokens after `prompt` with the worker threads speculating.
             Same tokens as tiny_infer_fast.generate_escape_fast(prompt, n_new, m, tail_mode, ...) for tail_mode
             0 (exact greedy), 1 (tail at every token) and 2 (head only). Returns the tokens.
    role s   (1 <= s < MAXS) body of worker thread s: spins until the main thread opens a cycle (or a tail
             job), does its share, repeats; returns when C_QUIT is set.
    role -1  test hook: H[t] = final hidden state of every position of `prompt` through the step below, on this
             thread (must be bit-identical to tiny_infer_fast.hidden_states_fast).
    B: the private buffers of the calling thread; a thread writes only those, its own control words and published
    rows, and the chunks of a tail product it claimed."""
    sch_depth, sch_nchild, sch_child, sch_rank, sch_anc, sch_R = SCH
    rows, clog, ctoks, resf, hfpub, candpub, prof, zsh = SH
    Kt, Vc, h, x, y, a, u, sc, hf, stamp, cand, feat, lev, h0, x0, g, gs, mytoks, st, accp = B
    emb, embT, pos, n1w, n1b, qkvT, owT, n2w, n2b, f1T, f1b, f2T, f2b, nfw, nfb, mem_in, mem_out = FW
    esc_w, esc_b, a_, off = HD
    ck2, nt2, ls2, dr2, sh2, ck3, nt3, ls3, dr3, sh3, ck4, nt4, ls4, dr4, sh4, uni, uls = E
    Qt, sw, cw = SC
    ep, w64, tstats = TB
    L, d = qkvT.shape[0], emb.shape[1]
    dh = d // heads
    scale = np.float32(1.0 / np.sqrt(dh))
    m = cfg[G_M]
    tail_mode = cfg[G_TAIL]
    cwmax = np.float32(0.0)
    for i in range(cw.shape[0]):
        if cw[i] > cwmax:
            cwmax = cw[i]

    rows_f = rows.reshape(rows.size)
    clog_f = clog.reshape(clog.size)
    LR = L * 2 * d                                  # floats of one position's key and value rows, all layers

    def src_slot(pp, pb, path):
        """the slot whose published rows of the previous cycle (base pb) are the rows of position pp >= pb."""
        if pp == pb:
            return 0
        return (path >> (4 * (pp - pb - 1))) & 15

    def prefetch_rows(r0, t, pb, pq, path):
        """ask for the cache lines sync_rows(r0, t, ...) will read; they come from other cores, about 0.1 us
        each, and arrive while this thread does its lookup and first matrix product."""
        for pp in range(r0, t):
            if pp < pb:
                for i in range(0, LR, 16):
                    _prefetch(clog_f, pp * LR + i)
            else:
                base = (pq * MAXS + src_slot(pp, pb, path)) * LR
                for i in range(0, LR, 16):
                    _prefetch(rows_f, base + i)

    def sync_rows(r0, t, pb, pq, path):
        """private cache rows of the committed positions r0 .. t-1: positions before the previous base pb from
        the commit log, the positions committed in the previous cycle straight from the rows their slots
        published then (parity pq; untouched until the next cycle begins)."""
        for pp in range(r0, t):
            if pp < pb:
                for l in range(L):
                    for hd in range(heads):
                        lo = hd * dh
                        for k in range(dh):
                            Kt[l, hd, k, pp] = clog[pp, l, lo + k]
                            Vc[l, hd, pp, k] = clog[pp, l, d + lo + k]
            else:
                sa = src_slot(pp, pb, path)
                for l in range(L):
                    for hd in range(heads):
                        lo = hd * dh
                        for k in range(dh):
                            Kt[l, hd, k, pp] = rows[pq, sa, l, lo + k]
                            Vc[l, hd, pp, k] = rows[pq, sa, l, d + lo + k]

    def step(slot, depth, c, t_base, t):
        """tiny_infer_fast.step_fast for position t on the PRIVATE cache Kt, Vc of this thread (final hidden state
        in hf), with the hand-over of key/value rows: after the first product of layer l this position's rows are
        published in rows[c & 1, slot, l] and S_PROG; the rows of the ancestors (slots sch_anc[slot, 0..depth-1]
        at positions t_base..t_base+depth-1) are copied from their published rows before the attention of layer l
        (waiting for them if necessary). Returns 0, or 1 if cycle c ended meanwhile."""
        sb = SLOT0 + SLOTSZ * slot
        par = c & 1
        tq = _rdtsc()
        tok = mytoks[t]
        for i in range(d):
            h[i] = emb[tok, i] + pos[t, i]
        if mem_in.shape[1] > 1:
            for j in range(mem_in.shape[0]):
                r = _hash_row(mytoks, t, j + 2, mem_in.shape[1])
                for i in range(d):
                    h[i] += mem_in[j, r, i]
        n = t + 1
        for l in range(L):
            _ln(h, n1w[l], n1b[l], x)
            for i in range(3 * d):
                y[i] = np.float32(0.0)
            _mv_acc(qkvT[l], x, y)
            if depth > 0 and _aload(ctl, C_CYC) != c:
                return 1
            for i in range(2 * d):                      # publish this position's key and value row of layer l
                rows[par, slot, l, i] = y[d + i]
            if cfg[G_DEMOTE] != 0:
                _demote(rows_f, ((par * MAXS + slot) * L + l) * 2 * d, 2 * d)
            _astore(ctl, sb + S_PROG, c * 256 + l + 1)
            if l == 0:
                prof[slot, PF_QPART] += _rdtsc() - tq
            if l == 0 and st[T_ROWS] < t_base:          # committed rows this thread does not hold yet (prefetched)
                ws = _rdtsc()
                if st[T_ROWS] < st[T_PB]:               # far behind: the commit log must cover everything before pb
                    k = 0
                    while _aload(ctl, C_COMMIT) < c - 1:
                        if _aload(ctl, C_CYC) != c:
                            return 1
                        k += 1
                        _relax(k, cfg)
                sync_rows(st[T_ROWS], t_base, st[T_PB], (c - 1) & 1, st[T_PATH])
                prof[slot, PF_NSYNC] += t_base - st[T_ROWS]
                if slot != 0 and _aload(ctl, C_CYC) != c:
                    return 1                            # the sources may have been reused meanwhile: trust nothing
                st[T_ROWS] = t_base
                prof[slot, PF_SYNC] += _rdtsc() - ws
            for j in range(depth):                      # rows of the ancestors (they are a little ahead of us)
                aj = sch_anc[slot, j]
                pa_ = SLOT0 + SLOTSZ * aj + S_PROG
                v = _aload(ctl, pa_)
                if not ((v >> 8) == c and (v & 255) > l):
                    w0 = _rdtsc()
                    k = 0
                    while True:
                        v = _aload(ctl, pa_)
                        if (v >> 8) == c and (v & 255) > l:
                            break
                        if _aload(ctl, C_CYC) != c:
                            return 1
                        k += 1
                        _relax(k, cfg)
                    prof[slot, PF_WANC] += _rdtsc() - w0
                pj = t_base + j
                for hd in range(heads):
                    lo = hd * dh
                    for k in range(dh):
                        Kt[l, hd, k, pj] = rows[par, aj, l, lo + k]
                        Vc[l, hd, pj, k] = rows[par, aj, l, d + lo + k]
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
                r = _hash_row(mytoks, t, j + 2, mem_out.shape[1])
                for i in range(d):
                    hf[i] += mem_out[j, r, i]
        return 0

    def work(slot, c, t, P, nend):
        """The share of slot `slot` in cycle c (base position t): module docstring, steps (a)-(e).
        Returns 0 when its result is published (S_DONE = c), 1 when the cycle ended first."""
        sb = SLOT0 + SLOTSZ * slot
        dpt = sch_depth[slot]
        p = t + dpt
        t1 = _rdtsc()
        if cfg[G_PREFETCH] != 0 and st[T_ROWS] < t:
            prefetch_rows(st[T_ROWS], t, st[T_PB], (c - 1) & 1, st[T_PATH])
        # (a) the assignment: assumed tokens of positions t+1 .. t+dpt, from the parent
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
            if k > 0:                                   # we were waiting: publish -> pick-up is a pure hand-off
                prof[slot, PF_HOFF] += t2 - ctl[sb + A_TSC]
                prof[slot, PF_NHOFF] += 1
            else:
                prof[slot, PF_NLATE] += 1
            _astore(ctl, sb + S_START, c)
            for pp in range(st[T_TOKS], t + 1):
                mytoks[pp] = ctoks[pp]
            st[T_TOKS] = t + 1
            for j in range(dpt):
                mytoks[t + 1 + j] = ctl[sb + A_TOK + j]
            t1 = t2
        prof[slot, PF_NSTART] += 1
        # (b) short list of this position; guesses for the children, published before anything else
        need_dec = p >= P - 1
        if need_dec:
            st[T_STAMP] += 1
            _cands_fast(mytoks, p, m, ck2, nt2, ls2, dr2, sh2, ck3, nt3, ls3, dr3, sh3, ck4, nt4, ls4, dr4, sh4, uni, uls,
                        stamp, st[T_STAMP], cand, feat, lev)
        nch = sch_nchild[slot]
        pc = p + 1
        if nch > 0 and pc <= nend and (pc >= P or cfg[G_PIPE] != 0):
            if pc >= P:
                guesses(cfg[G_PRED], sch_R[slot], mytoks, p, cfg[G_PREDM], cand, feat, lev, PR, h0, x0, gs, g)
            for ci in range(nch):
                ch = sch_child[slot, ci]
                if pc < P:                              # inside the prompt the next token is known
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
        t3 = _rdtsc()
        prof[slot, PF_LOOK] += t3 - t1
        # (c) the committed rows this thread does not hold are copied inside the step, just before the first
        #     attention (they were asked for above and arrive while the lookup and the first product run)
        # (d) the transformer step
        if step(slot, dpt, c, t, p) != 0:
            prof[slot, PF_STEP] += _rdtsc() - t3
            prof[slot, PF_NABORT] += 1
            return 1
        t4 = _rdtsc()
        prof[slot, PF_STEP] += t4 - t3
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
        st[T_LASTC] = c
        st[T_LASTBASE] = t
        _astore(ctl, sb + S_DONE, c)
        prof[slot, PF_HEAD] += _rdtsc() - t4
        prof[slot, PF_NDONE] += 1
        return 0

    def resolve(s):
        """the token chosen at slot s's position: its best short-list candidate, or the best tail token if the
        tail is needed and wins."""
        sb = SLOT0 + SLOTSZ * s
        best = ctl[sb + S_BEST]
        if ctl[sb + S_TAIL] != 0:
            t0 = _rdtsc()
            mstat[M_TAILS] += 1
            win, tb = _tail(ctl, cfg, s, m, resf[s, 1], resf[s, 0], emb, embT, Qt, sw, cw, cwmax, hfpub, candpub, zsh, ep, w64,
                            tstats, mstat)
            if win:
                best = tb
            mstat[M_TSC_TAIL] += _rdtsc() - t0
        return best

    out = np.zeros(max(1, len(prompt) + n_new), dtype=np.int64)
    if role == 0:
        # ------------------------------------------------------------------------------------------ main thread
        tg0 = _rdtsc()
        P = len(prompt)
        N = P + n_new
        nend = N - 2                                # last position that needs a step
        c = ctl[C_CYC]
        seq = ctl[C_SEQ] + 1
        for i in range(P):
            ctoks[i] = prompt[i]
        st[T_PB] = -1
        st[T_PATH] = 0
        st[T_ROWS] = 0
        wlimit = cfg[G_WLIMIT]
        mask = 0
        t = 0
        while t <= nend:
            c += 1
            ctl[C_BASE] = t
            ctl[C_SEQ] = seq
            ctl[C_NEND] = nend
            ctl[C_P] = P
            ctl[C_ACC] = (c << 8) | mask
            ctl[C_PBASE] = st[T_PB]
            ctl[C_PATH] = st[T_PATH]
            _astore(ctl, C_CYC, c)
            ts = _rdtsc()
            work(0, c, t, P, nend)
            mstat[M_TSC_OWN] += _rdtsc() - ts
            mstat[M_CYCLES] += 1
            if t >= P - 1:
                nxt = resolve(0)
                ctoks[t + 1] = nxt
            else:
                nxt = ctoks[t + 1]
            # the rows committed in the previous cycle go to the commit log now (their sources stay intact
            # until the next cycle is opened); only threads that missed a whole cycle read them from there
            tc0 = _rdtsc()
            pb = st[T_PB]
            if pb >= 0:
                pq = (c - 1) & 1
                for pp in range(pb, t):
                    sa = src_slot(pp, pb, st[T_PATH])
                    for l in range(L):
                        for i in range(2 * d):
                            clog[pp, l, i] = rows[pq, sa, l, i]
            _astore(ctl, C_COMMIT, c)
            mstat[M_TSC_COMMIT] += _rdtsc() - tc0
            # walk down the tree: accept the child that was given the token just chosen, then its child, ...
            k = 0
            cur = 0
            mask = 0
            path = 0
            while True:
                pn = t + 1 + k                      # the position whose token is nxt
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
                if cfg[G_STRICT] == 0 and _aload(ctl, fb + S_START) != c:
                    mstat[M_GIVEUP_NS] += 1         # the thread has not even picked the guess up: do not wait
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
                if pn >= P - 1:
                    nx2 = resolve(found)
                    ctoks[pn + 1] = nx2
                else:
                    nx2 = ctoks[pn + 1]
                mstat[M_ACC] += 1
                mstat[M_ACC_SLOT + found] += 1
                path |= found << (4 * k)
                mask |= 1 << found
                k += 1
                cur = found
                nxt = nx2
            mstat[M_HIST + min(k, MAXS - 1)] += 1
            st[T_PB] = t
            st[T_PATH] = path
            st[T_ROWS] = t + 1                      # this thread's own row of position t is in its cache
            t += 1 + k
        # park the workers: a cycle without work
        ctl[C_BASE] = 0
        ctl[C_NEND] = -1
        ctl[C_ACC] = 0
        ctl[C_PBASE] = -1
        ctl[C_PATH] = 0
        _astore(ctl, C_CYC, c + 1)
        for i in range(N):
            out[i] = ctoks[i]
        mstat[M_TSC_TOTAL] += _rdtsc() - tg0
    elif role > 0:
        # ---------------------------------------------------------------------------------------- worker thread
        slot = role
        dpt = sch_depth[slot]
        sb = SLOT0 + SLOTSZ * slot
        st[T_SEQ] = -1
        st[T_LASTC] = -1
        last_c = _aload(ctl, C_CYC)
        last_j = _aload(ctl, J_ID)
        _astore(ctl, sb + S_READY, 1)
        n = 0
        ti = _rdtsc()
        while True:
            c = _aload(ctl, C_CYC)
            if c == last_c:
                jid = _aload(ctl, J_ID)
                if jid != last_j:                   # the main thread evaluates a tail: help with the product
                    last_j = jid
                    tj = _rdtsc()
                    prof[slot, PF_NCHUNK] += _job_work(ctl, jid, Qt, embT, hfpub, zsh)
                    prof[slot, PF_JOB] += _rdtsc() - tj
                    n = 0
                    continue
                if _aload(ctl, C_QUIT) != 0:
                    _astore(ctl, sb + S_READY, 0)
                    break
                n += 1
                _relax(n, cfg)
                continue
            t = ctl[C_BASE]
            seq = ctl[C_SEQ]
            nend = ctl[C_NEND]
            P = ctl[C_P]
            acc = ctl[C_ACC]
            pb = ctl[C_PBASE]
            path = ctl[C_PATH]
            if _aload(ctl, C_CYC) != c:             # the header may belong to two cycles: read it again
                continue
            n = 0
            last_c = c
            tw = _rdtsc()
            prof[slot, PF_IDLE] += tw - ti
            prof[slot, PF_NCYC] += 1
            if seq != st[T_SEQ]:                    # a new sequence: nothing in the private cache is valid
                st[T_SEQ] = seq
                st[T_ROWS] = 0
                st[T_TOKS] = 0
            elif (acc >> 8) == c and ((acc >> slot) & 1) != 0 and st[T_LASTC] == c - 1 and st[T_LASTBASE] == pb:
                st[T_ROWS] = pb + dpt + 1           # accepted last cycle: its rows up to its own position are the committed ones
            st[T_PB] = pb
            st[T_PATH] = path
            if t + dpt > nend:
                prof[slot, PF_NNOWORK] += 1
            else:
                work(slot, c, t, P, nend)
            ti = _rdtsc()
    else:
        # ----------------------------------------------------------------------- test hook: hidden states
        for t in range(len(prompt)):
            mytoks[t] = prompt[t]
        st[T_ROWS] = 1 << 40                        # nothing to fetch: this thread computes every row itself
        for t in range(len(prompt)):
            step(0, 0, t + 1, t, t)
            for i in range(d):
                H[t, i] = hf[i]
        st[T_ROWS] = 0
    return out


# ------------------------------------------------------------------------------------------------- Python side
def _aligned(shape, dtype, align=64):
    """zero array whose data starts on a cache-line boundary."""
    n = int(np.prod(shape)) * np.dtype(dtype).itemsize
    raw = np.zeros(n + align, dtype=np.uint8)
    off = (-raw.ctypes.data) % align
    return raw[off:off + n].view(dtype).reshape(shape)


def _buffers(L, d, T, V, m, heads, dpred, mytoks=None):
    """private work buffers of one thread (tuple B of the thread functions)."""
    dh = d // heads
    f = np.float32
    return (np.zeros((L, heads, dh, T), dtype=f), np.zeros((L, heads, T, dh), dtype=f), np.zeros(d, dtype=f), np.zeros(d, dtype=f),
            np.zeros(3 * d, dtype=f), np.zeros(d, dtype=f), np.zeros(4 * d, dtype=f), np.zeros(T, dtype=f), np.zeros(d, dtype=f),
            np.full(V, -1, dtype=np.int64), np.zeros(m, dtype=np.int64), np.zeros(m, dtype=f), np.zeros(m, dtype=np.int64),
            np.zeros(dpred, dtype=f), np.zeros(dpred, dtype=f), np.zeros(MAXS, dtype=np.int64), np.zeros(MAXS, dtype=f),
            mytoks if mytoks is not None else np.zeros(T, dtype=np.int64), np.zeros(16, dtype=np.int64), np.zeros(MAXS, dtype=np.int64))


SCHEMES = {
    # name -> list of (parent slot, rank of the parent's guess) for slots 1, 2, ...
    "single": [],
    "chain2": [(0, 0)], "chain3": [(0, 0), (1, 0)], "chain4": [(0, 0), (1, 0), (2, 0)],
    "wide3": [(0, 0), (0, 1)], "wide4": [(0, 0), (0, 1), (0, 2)],
    "mixed4": [(0, 0), (1, 0), (0, 1)],             # depth 2 on the best guess + the second guess for t+1
    "fork4": [(0, 0), (1, 0), (1, 1)],              # best guess for t+1, then the two best guesses for t+2
}


def scheme_arrays(spec):
    """spec: name in SCHEMES or list of (parent, rank) for slots 1.. -> (arrays for the compiled code, n slots,
    parent of every slot)."""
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
    pred_m                         : the predictor ranks only the first pred_m candidates of the short list
    tail_mode                      : 0 exact greedy, 1 tail at every token (same tokens), 2 head only
    par_tail                       : idle worker threads share the full-vocabulary product of a tail
    cpus                           : CPUs to pin the threads to (slot i -> cpus[i]); None = no pinning
    yield_after                    : spins before a waiting thread calls sched_yield (0 = never; use > 0 when
                                     other jobs share the cores)
    wait_limit_us                  : the main thread gives a late child up after this long (0 = wait)
    like                           : another SpecDecoder of the same model and index whose read-only arrays
                                     (weights, index directory, screen) are shared instead of built again
    early_tail                     : stop the tail's log-sum-exp as soon as a prefix of it proves that the tail loses
                                     (same decision as the fast engine; see _tail)
    prefetch                       : ask early for the rows another core committed (software prefetch)
    demote                         : CLDEMOTE published rows (only where the CPU has the instruction)
    strict                         : always wait for the thread that holds the right guess, even if it has not
                                     started (the number of cycles is then a function of the tokens alone; by
                                     default a thread that has not picked its guess up is not waited for)
    """

    def __init__(self, W, heads, esc_w, esc_b, a, off, IDX, m=64, scheme="chain2", predictor="index", tail_mode=0,
                 screen=True, pipeline_prompt=True, par_tail=True, cpus=None, yield_after=0, pause=True, wait_limit_us=0.0,
                 strict=False, dir_bits=None, prefetch=True, demote=False, like=None, early_tail=True, pred_m=None):
        self.heads = int(heads)
        if like is not None:                        # same model and index as another decoder: share the read-only arrays
            self.FW, self.HD, self.E = like.FW, like.HD, like.E
            self.SC = (like.SC if like.SC[0].shape[1] == like.V else tf.prepare_screen(self.FW[0])) if screen else tf.NO_SCREEN
        else:
            self.FW = tf.prepare(W)
            self.HD = (np.ascontiguousarray(esc_w, dtype=np.float32), np.float32(esc_b), np.float32(a),
                       np.ascontiguousarray(off, dtype=np.float32))
            self.E = tf.prepare_index_escape(*IDX, bits=dir_bits)
            self.SC = tf.prepare_screen(self.FW[0]) if screen else tf.NO_SCREEN
        emb, pos = self.FW[0], self.FW[2]
        self.V, self.d, self.T, self.L = emb.shape[0], emb.shape[1], pos.shape[0], self.FW[5].shape[0]
        self.m = int(m)
        self.SCH, self.n, self.parent = scheme_arrays(scheme)
        self.scheme = scheme
        own = (emb, pos, self.FW[13], self.FW[14], self.HD[2], self.HD[3])
        if predictor == "index":
            pred, PR = 0, own
        elif predictor == "self0":
            pred, PR = 1, own
        elif predictor == "prior":
            pred, PR = 3, own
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
        self.cfg[G_STRICT] = int(bool(strict))
        self.cfg[G_PARTAIL] = int(bool(par_tail)) if self.n > 1 else 0
        self.cfg[G_PREFETCH] = int(bool(prefetch))
        self.cfg[G_EARLY] = int(bool(early_tail))
        self.cfg[G_PREDM] = self.m if pred_m is None else max(int(self.SCH[5].max()), min(self.m, int(pred_m)))
        self.cfg[G_DEMOTE] = int(bool(demote)) if HAVE_CLDEMOTE else 0
        self.ctl = _aligned(CTL_WORDS, np.int64)
        f = np.float32
        self.SH = (_aligned((2, MAXS, self.L, 2 * self.d), f), _aligned((self.T, self.L, 2 * self.d), f), _aligned(self.T, np.int64),
                   _aligned((MAXS, 16), f), _aligned((MAXS, self.d), f), _aligned((MAXS, self.m), np.int64),
                   _aligned((MAXS, PF_WORDS), np.int64), _aligned(self.V, f))
        self.prof = self.SH[6]
        self.B = [_buffers(self.L, self.d, self.T, self.V, self.m, self.heads, self.dpred, self.SH[2] if s == 0 else None)
                  for s in range(max(2, self.n))]
        self.TB = (np.zeros(self.V, dtype=f), np.zeros(self.V, dtype=np.float64), np.zeros(3, dtype=np.int64))
        self.mstat = np.zeros(M_WORDS, dtype=np.int64)
        self.cpus = list(cpus) if cpus is not None else None
        self.threads = []
        self._old_aff = None
        self._P0 = np.zeros(1, dtype=np.int64)
        self._H0 = np.zeros((1, 1), dtype=f)
        self.ctl[C_QUIT] = 1                        # compile on this thread before any worker exists
        self._call(1, self._P0, 0)
        self.ctl[C_QUIT] = 0

    # -- session ------------------------------------------------------------------------------------------------
    def _call(self, role, prompt, n_new, H=None):
        return spec_thread(role, prompt, n_new, self.ctl, self.cfg, self.SCH, self.SH, self.B[max(role, 0)], self.FW, self.heads,
                           self.HD, self.E, self.PR, self.SC, self.TB, self.mstat, self._H0 if H is None else H)

    def _worker(self, slot):
        self._call(slot, self._P0, 0)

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
        self._worker(slot)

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
        out = self._call(0, prompt, n_new)
        return out, int(self.mstat[M_TAILS] - t0)

    def hidden_states(self, toks):
        """final hidden state of every position of toks through the step of spec_thread, on the calling thread
        (for the tests: bit-identical to tiny_infer_fast.hidden_states_fast). Not while a session is running."""
        assert not self.threads and len(toks) <= self.T
        H = np.zeros((len(toks), self.d), dtype=np.float32)
        self._call(-1, np.ascontiguousarray(toks, dtype=np.int64), 0, H)
        return H

    def reset_stats(self):
        self.mstat[:] = 0
        self.prof[:] = 0
        self.TB[2][:] = 0

    def stats(self):
        """counters since reset_stats(), times in microseconds."""
        ms, pf, us = self.mstat, self.prof, 1e6 / self.hz
        cyc = max(1, int(ms[M_CYCLES]))
        R = {"threads": self.n, "cycles": int(ms[M_CYCLES]), "positions_committed": int(ms[M_CYCLES] + ms[M_ACC]),
             "accepted_speculative_steps": int(ms[M_ACC]), "positions_per_cycle": float((ms[M_CYCLES] + ms[M_ACC]) / cyc),
             "accepted_by_slot": [int(v) for v in ms[M_ACC_SLOT + 1:M_ACC_SLOT + self.n]],
             "cycles_by_positions_committed": [int(v) for v in ms[M_HIST:M_HIST + self.n]],
             "tails": int(ms[M_TAILS]), "tail_products": int(ms[M_JOBS]), "tail_chunks_computed_by_main": int(ms[M_CHUNKS_MAIN]),
             "tails_needing_float32_product": int(self.TB[2][1]), "tails_decided_early_as_lost": int(ms[M_EARLY]),
             "giveups_child_not_started": int(ms[M_GIVEUP_NS]), "giveups_timeout": int(ms[M_GIVEUP_TO]),
             "main_us_total": float(ms[M_TSC_TOTAL] * us), "main_us_own_work": float(ms[M_TSC_OWN] * us),
             "main_us_tails": float(ms[M_TSC_TAIL] * us), "main_us_tail_products": float(ms[M_TSC_JOB] * us),
             "main_us_waiting_for_children": float(ms[M_TSC_WCHILD] * us),
             "main_us_commit_log": float(ms[M_TSC_COMMIT] * us), "slots": []}
        for s in range(self.n):
            r = pf[s]
            R["slots"].append({
                "slot": s, "depth": int(self.SCH[0][s]), "parent": int(self.parent[s]), "rank": int(self.SCH[3][s]),
                "assignments_started": int(r[PF_NSTART]), "steps_finished": int(r[PF_NDONE]), "aborted": int(r[PF_NABORT]),
                "cycles_seen": int(r[PF_NCYC]), "cycles_without_work": int(r[PF_NNOWORK]),
                "rows_copied_from_commit_log": int(r[PF_NSYNC]), "tail_chunks": int(r[PF_NCHUNK]),
                "us_wait_assignment": float(r[PF_WASG] * us), "us_lookup_predict_publish": float(r[PF_LOOK] * us),
                "us_sync": float(r[PF_SYNC] * us), "us_step": float(r[PF_STEP] * us),
                "us_wait_ancestor_rows": float(r[PF_WANC] * us), "us_head": float(r[PF_HEAD] * us),
                "us_step_until_first_rows_published": float(r[PF_QPART] * us),
                "us_tail_chunks": float(r[PF_JOB] * us), "us_idle": float(r[PF_IDLE] * us),
                "handoffs_waited_for": int(r[PF_NHOFF]), "assignment_already_there": int(r[PF_NLATE]),
                "handoff_ns_mean": float(r[PF_HOFF] * us * 1e3 / r[PF_NHOFF]) if r[PF_NHOFF] else None})
        steps = sum(x["assignments_started"] for x in R["slots"])
        R["steps_started_all_threads"] = int(steps)
        R["useful_fraction_of_started_steps"] = float(R["positions_committed"] / max(1, steps))
        return R
