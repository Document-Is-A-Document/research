"""Compiled single-thread engine (numba) for the two-level model with a LOOKUP-TABLE core (worker b1, N9).

A product in lookup form costs, per token:  encoding  (for each of C sub-vectors the nearest of K = 16 prototypes:
K*d_in multiply-adds and C small argmaxes; _enc_block is a hand-written 16-wide vector kernel)  +  row sums  (C rows of d_out table entries: int8 rows summed in int16,
int16 rows in int32, or float32 rows)  +  d_out multiply-adds to scale the sum.  Everything else (LayerNorm, GELU,
attention over the KV cache, the short-list head, the tail, the int8 screen of the vocabulary product) is the code of
implementations/tiny_infer_fast.py, imported unchanged.

  LW, heads, esc_w, esc_b, a, off = export(model, bits)     # model: escape_lm.Head whose core holds LookupBlocks
                                                            # (lookup_lm.convert); bits 8 / 16: integer tables, 0: float32
  toks, tails, stats = decode_lut(seq, P, n_new, forced, m, tail_mode, *LW, heads, esc_w, esc_b, a, off, *E, *SC)
        forced = 0: greedy generation of n_new tokens after the prompt seq[:P] (tiny_infer_fast.generate_escape_fast)
        forced = 1: teacher-forced over seq, decisions recorded (tiny_infer_forced.forced_escape_fast)
  hidden_states_lut(toks, *LW, heads) -> (final hidden states [n, d], row indices of every lookup [n, L, 4, Cmax])

The integer tables are those of lookup_lm.deploy(model, bits): the PyTorch forward in deployed mode is what this engine
computes, up to float32 rounding of the non-table arithmetic (tests/test_lookup_lm.py).
Flags (int64 [6]): qkv, o, f1, f2 in lookup form (0/1); feed-forward mode (0: f1 -> GELU -> f2, 1: ONE additive table,
2: additive table indexed by PAIRS of codes); K.
"""
import numpy as np
import torch
from numba import njit, types
from numba.core import cgutils
from numba.extending import intrinsic
from llvmlite import ir
import tiny_infer_fast as tf
from tiny_infer_fast import (_mv_acc, _ln, _gelu_inplace, _scores, _exp_shift, _max, _sum32, _wsum4, _dot, _cands_fast,
                             _full_logits, _argmax, _tail_wins, _tail_screened)

_CT = {"contract"}


# ----------------------------------------------------------------------------------------------- kernels
@njit(cache=True, fastmath=_CT)
def _encode(x, Pt, hb, rows, sc):
    """rows[c] = c*K + argmax_k (x_c . D[c,k] + hb[c,k]): the table row of the nearest prototype
    (D, hb = lookup_lm.PQ.enc_arrays(): prototypes minus their codebook mean, and the matching offsets).
    Pt [C, s, K] = D transposed, so the K scores of a sub-vector are a sum of columns."""
    C, s, K = Pt.shape
    for c in range(C):
        base = c * s
        for k in range(K):
            sc[k] = hb[c, k]
        j = 0
        while j + 4 <= s:
            x0, x1, x2, x3 = x[base + j], x[base + j + 1], x[base + j + 2], x[base + j + 3]
            for k in range(K):
                sc[k] += Pt[c, j, k] * x0 + Pt[c, j + 1, k] * x1 + Pt[c, j + 2, k] * x2 + Pt[c, j + 3, k] * x3
            j += 4
        while j < s:
            x0 = x[base + j]
            for k in range(K):
                sc[k] += Pt[c, j, k] * x0
            j += 1
        best = 0
        bv = sc[0]
        for k in range(1, K):
            v = sc[k]
            if v > bv:
                bv = v
                best = k
        rows[c] = c * K + best


@intrinsic
def _enc_block(typingctx, pa, ha, xa, s):
    """index (0..15) of the FIRST maximum of  hb[k] + sum_{j<s} P[j*16 + k] * x[j]  over k: the nearest of 16
    prototypes of one sub-vector. pa, ha, xa: addresses of float32 data (P: s rows of 16, hb: 16, x: s).
    Written as LLVM vector IR because the loop vectoriser leaves a 16-iteration loop scalar (its interleaved vector
    body needs 32 iterations; measured 45-55 ns per codebook): here each term is ONE <16 x float> fused multiply-add
    (two 256-bit or one 512-bit instruction, whatever the CPU has), accumulated in four independent partial sums
    (acc_q takes the terms j = q mod 4; result (acc0 + acc1) + (acc2 + acc3)) so that the additions do not form one
    latency chain; the maximum is a pairwise tree and the index the lowest set bit of the equality mask.
    Measured 4-10 ns per codebook for sub-vectors of 2-8 numbers (worker b1 notes)."""
    sig = types.int64(types.int64, types.int64, types.int64, types.int64)

    def codegen(context, builder, signature, args):
        pa_, ha_, xa_, s_ = args
        f32 = ir.FloatType(); v16 = ir.VectorType(f32, 16); i64 = ir.IntType(64); i32 = ir.IntType(32)
        c64 = lambda v: ir.Constant(i64, v)
        pf = builder.inttoptr(pa_, f32.as_pointer()); xf = builder.inttoptr(xa_, f32.as_pointer())
        hv = builder.inttoptr(ha_, v16.as_pointer())
        fma = cgutils.get_or_insert_function(builder.module, ir.FunctionType(v16, [v16, v16, v16]), "llvm.fmuladd.v16f32")
        zero_mask = ir.Constant(ir.VectorType(i32, 16), [0] * 16)
        und = ir.Constant(v16, ir.Undefined)

        def term(j, acc):
            xj = builder.load(builder.gep(xf, [j]), align=4)
            xs = builder.shuffle_vector(builder.insert_element(und, xj, ir.Constant(i32, 0)), und, zero_mask)
            pj = builder.load(builder.bitcast(builder.gep(pf, [builder.shl(j, c64(4))]), v16.as_pointer()), align=4)
            return builder.call(fma, [pj, xs, acc])

        accs = [cgutils.alloca_once(builder, v16) for _ in range(4)]
        builder.store(builder.load(hv, align=4), accs[0])
        for a in accs[1:]:
            builder.store(ir.Constant(v16, [0.0] * 16), a)
        n4 = builder.lshr(s_, c64(2))
        with cgutils.for_range(builder, n4) as loop:
            j = builder.shl(loop.index, c64(2))
            for q in range(4):
                builder.store(term(builder.add(j, c64(q)), builder.load(accs[q])), accs[q])
        rem = builder.and_(s_, c64(3))
        base = builder.shl(n4, c64(2))
        with cgutils.for_range(builder, rem) as loop:
            builder.store(term(builder.add(base, loop.index), builder.load(accs[0])), accs[0])
        acc = builder.fadd(builder.fadd(builder.load(accs[0]), builder.load(accs[1])),
                           builder.fadd(builder.load(accs[2]), builder.load(accs[3])))
        vmax = lambda a, b: builder.select(builder.fcmp_ordered(">", a, b), a, b)
        half = lambda v, n, lo: builder.shuffle_vector(v, ir.Constant(v.type, ir.Undefined),
                                                      ir.Constant(ir.VectorType(i32, n), list(range(lo, lo + n))))
        h8 = vmax(half(acc, 8, 0), half(acc, 8, 8))
        h4 = vmax(half(h8, 4, 0), half(h8, 4, 4))
        h2 = vmax(half(h4, 2, 0), half(h4, 2, 2))
        m = vmax(builder.extract_element(h2, ir.Constant(i32, 0)), builder.extract_element(h2, ir.Constant(i32, 1)))
        ms = builder.shuffle_vector(builder.insert_element(und, m, ir.Constant(i32, 0)), und, zero_mask)
        bits = builder.bitcast(builder.fcmp_ordered("==", acc, ms), ir.IntType(16))
        cttz = cgutils.get_or_insert_function(builder.module, ir.FunctionType(ir.IntType(16), [ir.IntType(16), ir.IntType(1)]),
                                              "llvm.cttz.i16")
        idx = builder.zext(builder.call(cttz, [bits, ir.Constant(ir.IntType(1), 0)]), i64)
        return builder.select(builder.icmp_unsigned(">", idx, c64(15)), c64(15), idx)
    return sig, codegen


@njit(cache=True)
def _encode16(x, Pt, hb, rows):
    """_encode for K = 16 with the vector kernel: Pt [C, s, 16] and hb [C, 16] contiguous, x contiguous float32."""
    C, s = Pt.shape[0], Pt.shape[1]
    pa = Pt.ctypes.data; ha = hb.ctypes.data; xa = x.ctypes.data
    for c in range(C):
        rows[c] = c * 16 + _enc_block(pa + c * s * 64, ha + c * 64, xa + c * s * 4, s)


@njit(cache=True)
def _enc(x, Pt, hb, rows, sc):
    """table rows of the nearest prototypes: the vector kernel for 16 prototypes, the plain loops otherwise."""
    if Pt.shape[2] == 16:
        _encode16(x, Pt, hb, rows)
    else:
        _encode(x, Pt, hb, rows, sc)


@njit(cache=True)
def _fake_rows(rows, C, K, salt):
    """timing ablation only: valid row indices that vary with position without any encoding work."""
    for c in range(C):
        rows[c] = c * K + ((salt * 7 + c * 5) % K)


@njit(cache=True)
def _pair_rows(rows, C, K):
    """in place: rows[j] = j*K*K + k[2j]*K + k[2j+1] for j < C/2 (tables indexed by pairs of codes)."""
    for j in range(C // 2):
        k0 = rows[2 * j] - 2 * j * K
        k1 = rows[2 * j + 1] - (2 * j + 1) * K
        rows[j] = j * K * K + k0 * K + k1


@njit(cache=True)
def _rowsum(tab, rows, n_rows, acc):
    """acc[i] = sum_j tab[rows[j], i] over the first n_rows entries of rows; 8 rows per pass. The element type of
    acc (int16 for int8 tables, int32 for int16 tables, float32 for float32 tables) holds the sum exactly for the
    integer tables (n_rows * 127 < 2^15, n_rows * 32767 < 2^31)."""
    n = tab.shape[1]
    for i in range(n):
        acc[i] = 0
    j = 0
    while j + 8 <= n_rows:
        r0, r1, r2, r3 = rows[j], rows[j + 1], rows[j + 2], rows[j + 3]
        r4, r5, r6, r7 = rows[j + 4], rows[j + 5], rows[j + 6], rows[j + 7]
        for i in range(n):
            acc[i] += (tab[r0, i] + tab[r1, i] + tab[r2, i] + tab[r3, i]
                       + tab[r4, i] + tab[r5, i] + tab[r6, i] + tab[r7, i])
        j += 8
    while j < n_rows:
        r0 = rows[j]
        for i in range(n):
            acc[i] += tab[r0, i]
        j += 1


@njit(cache=True, fastmath=_CT)
def _deq_set(acc, scale, bias, out, n):
    for i in range(n):
        out[i] = np.float32(acc[i]) * scale[i] + bias[i]


@njit(cache=True, fastmath=_CT)
def _deq_set0(acc, scale, out, n):
    for i in range(n):
        out[i] = np.float32(acc[i]) * scale[i]


@njit(cache=True, fastmath=_CT)
def _deq_add(acc, scale, out, n):
    for i in range(n):
        out[i] += np.float32(acc[i]) * scale[i]


@njit(cache=True, fastmath=_CT)
def _deq_addb(acc, scale, bias, out, n):
    for i in range(n):
        out[i] += np.float32(acc[i]) * scale[i] + bias[i]


# ------------------------------------------------------------------------------------------------- core
@njit(cache=True)
def step_lut(toks, t, emb, embT, pos, n1w, n1b, n2w, n2b, nfw, nfb,
             qkvT, qP, qhb, qTab, qS, owT, oP, ohb, oTab, oS,
             f1T, f1b, f1P, f1hb, f1Tab, f1S, f2T, f2b, f2P, f2hb, f2Tab, f2S, flags,
             Kt, Vc, heads, h, x, y, a, u, sc, hf, rows, ksc, acc, rec, skip):
    """process toks[t]; the final hidden state is written to hf (d,). Work buffers as tiny_infer_fast.step_fast plus
    rows (int64 [>= Cmax]), ksc (float32 [K]), acc ([4d], see _rowsum). rec [L, 4, Cmax] int64 or shape (0,0,0):
    when given, the row indices of every lookup are recorded (tests).
    skip (0 = the model; anything else is a TIMING ABLATION whose outputs are meaningless): bit 1 no encoding (the
    rows are a cheap pseudo-random function of position, so the row sums keep a realistic access pattern), bit 2 no
    row sums / scaling and no dense products, bit 4 no attention over the cache (keys and values are still stored),
    bit 16 no GELU, bit 32 no LayerNorm. The time of the full step minus the time with one bit set is the in-place
    cost of that stage (experiments/b1_timing.py)."""
    L, d = n1w.shape[0], emb.shape[1]
    K = flags[5]
    tok = toks[t]
    for i in range(d):
        h[i] = emb[tok, i] + pos[t, i]
    dh = d // heads
    scale = np.float32(1.0 / np.sqrt(dh))
    n = t + 1
    record = rec.shape[0] > 0
    s_enc, s_sum, s_att = (skip & 1) != 0, (skip & 2) != 0, (skip & 4) != 0
    s_gelu, s_ln = (skip & 16) != 0, (skip & 32) != 0
    for l in range(L):
        if s_ln:
            for i in range(d):
                x[i] = h[i]
        else:
            _ln(h, n1w[l], n1b[l], x)
        if flags[0]:
            C = qP.shape[1]
            if s_enc:
                _fake_rows(rows, C, K, t + l)
            else:
                _enc(x, qP[l], qhb[l], rows, ksc)
            if record:
                for c in range(C):
                    rec[l, 0, c] = rows[c]
            if not s_sum:
                _rowsum(qTab[l], rows, C, acc)
                _deq_set0(acc, qS[l], y, 3 * d)
        elif not s_sum:
            for i in range(3 * d):
                y[i] = np.float32(0.0)
            _mv_acc(qkvT[l], x, y)
        for hd in range(heads):
            lo = hd * dh
            for k in range(dh):
                Kt[l, hd, k, t] = y[d + lo + k]
                Vc[l, hd, t, k] = y[2 * d + lo + k]
            if s_att:
                continue
            _scores(Kt[l, hd], y[lo:lo + dh], n, scale, sc)
            _exp_shift(sc, n, _max(sc, n))
            s = _sum32(sc, n)
            ah = a[lo:lo + dh]
            _wsum4(Vc[l, hd], sc, n, ah)
            for k in range(dh):
                ah[k] /= s
        if flags[1]:
            C = oP.shape[1]
            if s_enc:
                _fake_rows(rows, C, K, t + l + 1)
            else:
                _enc(a, oP[l], ohb[l], rows, ksc)
            if record:
                for c in range(C):
                    rec[l, 1, c] = rows[c]
            if not s_sum:
                _rowsum(oTab[l], rows, C, acc)
                _deq_add(acc, oS[l], h, d)
        elif not s_sum:
            _mv_acc(owT[l], a, h)
        if s_ln:
            for i in range(d):
                x[i] = h[i]
        else:
            _ln(h, n2w[l], n2b[l], x)
        if flags[4] > 0:                                     # the whole feed-forward block is one sum of rows
            C = f1P.shape[1]
            if s_enc:
                _fake_rows(rows, C, K, t + l + 2)
            else:
                _enc(x, f1P[l], f1hb[l], rows, ksc)
            nr = C
            if flags[4] == 2:
                _pair_rows(rows, C, K)
                nr = C // 2
            if record:
                for c in range(nr):
                    rec[l, 2, c] = rows[c]
            if not s_sum:
                _rowsum(f1Tab[l], rows, nr, acc)
                _deq_addb(acc, f1S[l], f2b[l], h, d)
        else:
            if flags[2]:
                C = f1P.shape[1]
                if s_enc:
                    _fake_rows(rows, C, K, t + l + 2)
                else:
                    _enc(x, f1P[l], f1hb[l], rows, ksc)
                if record:
                    for c in range(C):
                        rec[l, 2, c] = rows[c]
                if not s_sum:
                    _rowsum(f1Tab[l], rows, C, acc)
                    _deq_set(acc, f1S[l], f1b[l], u, 4 * d)
            elif not s_sum:
                for i in range(4 * d):
                    u[i] = f1b[l, i]
                _mv_acc(f1T[l], x, u)
            if not s_gelu:
                _gelu_inplace(u)
            if flags[3]:
                C = f2P.shape[1]
                if s_enc:
                    _fake_rows(rows, C, K, t + l + 3)
                else:
                    _enc(u, f2P[l], f2hb[l], rows, ksc)
                if record:
                    for c in range(C):
                        rec[l, 3, c] = rows[c]
                if not s_sum:
                    _rowsum(f2Tab[l], rows, C, acc)
                    _deq_addb(acc, f2S[l], f2b[l], h, d)
            elif not s_sum:
                for i in range(d):
                    h[i] += f2b[l, i]
                _mv_acc(f2T[l], u, h)
    if s_ln:
        for i in range(d):
            hf[i] = h[i]
    else:
        _ln(h, nfw, nfb, hf)


@njit(cache=True)
def hidden_states_lut(toks, emb, embT, pos, n1w, n1b, n2w, n2b, nfw, nfb,
                      qkvT, qP, qhb, qTab, qS, owT, oP, ohb, oTab, oS,
                      f1T, f1b, f1P, f1hb, f1Tab, f1S, f2T, f2b, f2P, f2hb, f2Tab, f2S, flags, acc, heads):
    """final hidden state of every position [n, d] and the table rows used [n, L, 4, Cmax] (for tests)."""
    L, d, T = n1w.shape[0], emb.shape[1], pos.shape[0]
    dh = d // heads
    Cmax = max(max(qP.shape[1], oP.shape[1]), max(f1P.shape[1], f2P.shape[1]))
    Kt = np.zeros((L, heads, dh, T), dtype=np.float32); Vc = np.zeros((L, heads, T, dh), dtype=np.float32)
    h = np.zeros(d, dtype=np.float32); x = np.zeros(d, dtype=np.float32); a = np.zeros(d, dtype=np.float32)
    y = np.zeros(3 * d, dtype=np.float32); u = np.zeros(4 * d, dtype=np.float32); sc = np.zeros(T, dtype=np.float32)
    rows = np.zeros(Cmax, dtype=np.int64); ksc = np.zeros(max(flags[5], 1), dtype=np.float32)
    n = len(toks)
    H = np.zeros((n, d), dtype=np.float32)
    R = np.full((n, L, 4, Cmax), -1, dtype=np.int64)
    for t in range(n):
        step_lut(toks, t, emb, embT, pos, n1w, n1b, n2w, n2b, nfw, nfb, qkvT, qP, qhb, qTab, qS, owT, oP, ohb, oTab, oS,
                 f1T, f1b, f1P, f1hb, f1Tab, f1S, f2T, f2b, f2P, f2hb, f2Tab, f2S, flags,
                 Kt, Vc, heads, h, x, y, a, u, sc, H[t], rows, ksc, acc, R[t], 0)
    return H, R


@njit(cache=True)
def decode_lut(seq, P, n_new, forced, m, tail_mode, emb, embT, pos, n1w, n1b, n2w, n2b, nfw, nfb,
               qkvT, qP, qhb, qTab, qS, owT, oP, ohb, oTab, oS,
               f1T, f1b, f1P, f1hb, f1Tab, f1S, f2T, f2b, f2P, f2hb, f2Tab, f2S, flags, acc,
               heads, esc_w, esc_b, a_, off,
               ck2, nt2, ls2, dr2, sh2, ck3, nt3, ls3, dr3, sh3, ck4, nt4, ls4, dr4, sh4, uni, uls, Qt, sw, cw, skip=0):
    """Exact greedy decoding of the two-level model with a lookup core (the loop of generate_escape_fast /
    forced_escape_fast). tail_mode 0: tail on demand (exact), 1: tail at every token (same tokens), 2: never
    (head-only, APPROXIMATE). forced = 0: generation of n_new tokens after seq[:P]; forced = 1: every position of seq
    is processed and the decision for position t+1 (t >= P-1) is recorded, the next input being seq[t+1].
    skip: timing ablations (see step_lut; bit 8: no candidate lookup and no candidate scores); 0 = the model.
    Returns (tokens or decisions, number of tail evaluations, stats as generate_escape_fast)."""
    L, d, T = n1w.shape[0], emb.shape[1], pos.shape[0]
    V = emb.shape[0]
    dh = d // heads
    if forced:
        n = len(seq)
        toks = seq.copy()
        out = seq.copy()
    else:
        n = P + n_new
        toks = np.zeros(n, dtype=np.int64)
        toks[:P] = seq[:P]
        out = toks
    Cmax = max(max(qP.shape[1], oP.shape[1]), max(f1P.shape[1], f2P.shape[1]))
    Kt = np.zeros((L, heads, dh, T), dtype=np.float32); Vc = np.zeros((L, heads, T, dh), dtype=np.float32)
    h = np.zeros(d, dtype=np.float32); x = np.zeros(d, dtype=np.float32); a = np.zeros(d, dtype=np.float32)
    y = np.zeros(3 * d, dtype=np.float32); u = np.zeros(4 * d, dtype=np.float32); sc = np.zeros(T, dtype=np.float32)
    hf = np.zeros(d, dtype=np.float32)
    rows = np.zeros(Cmax, dtype=np.int64); ksc = np.zeros(max(flags[5], 1), dtype=np.float32)
    rec = np.zeros((0, 0, 0), dtype=np.int64)
    stamp = np.full(V, -1, dtype=np.int64)
    cand = np.zeros(m, dtype=np.int64); feat = np.zeros(m, dtype=np.float32); lev = np.zeros(m, dtype=np.int64)
    z = np.zeros(V, dtype=np.float32); w64 = np.zeros(V, dtype=np.float64)
    ep = np.zeros(V, dtype=np.float32)
    stats = np.zeros(3, dtype=np.int64)
    screen = Qt.shape[1] == V
    cwmax = np.float32(0.0)
    for i in range(cw.shape[0]):
        if cw[i] > cwmax:
            cwmax = cw[i]
    tails = 0
    for t in range(n - 1):
        step_lut(toks, t, emb, embT, pos, n1w, n1b, n2w, n2b, nfw, nfb, qkvT, qP, qhb, qTab, qS, owT, oP, ohb, oTab, oS,
                 f1T, f1b, f1P, f1hb, f1Tab, f1S, f2T, f2b, f2P, f2hb, f2Tab, f2S, flags,
                 Kt, Vc, heads, h, x, y, a, u, sc, hf, rows, ksc, acc, rec, skip)
        if t < P - 1:
            continue
        if (skip & 8) != 0:
            out[t + 1] = toks[t] if forced else 1
            continue
        _cands_fast(toks, t, m, ck2, nt2, ls2, dr2, sh2, ck3, nt3, ls3, dr3, sh3, ck4, nt4, ls4, dr4, sh4, uni, uls,
                    stamp, t, cand, feat, lev)
        best, bv = cand[0], np.float32(-1e30)
        for i in range(m):
            v = _dot(emb[cand[i]], hf) + a_ * feat[i] + off[lev[i]]
            if v > bv:
                bv, best = v, cand[i]
        e = _dot(esc_w, hf) + esc_b
        if (e > bv and tail_mode == 0) or tail_mode == 1:
            tails += 1
            if screen:
                win, tb = _tail_screened(emb, embT, Qt, sw, cw, cwmax, hf, z, ep, cand, m, e, bv, w64, stats, False)
                if win:
                    best = tb
            else:
                _full_logits(embT, hf, z)
                for i in range(m):
                    z[cand[i]] = np.float32(-1e30)
                tb = _argmax(z)
                if _tail_wins(z, e, bv, z[tb], w64, stats, False):
                    best = tb
        out[t + 1] = best
    return out, tails, stats


# ------------------------------------------------------------------------------------------ preparation
def export(model, bits=8, packed=True):
    """escape_lm.Head with a core of lookup_lm.LookupBlocks (or plain tiny_lm.Blocks) -> engine arguments.
    Returns (LW, heads, esc_w, esc_b, a, off, info). LW ends with the flags array and the accumulator work buffer."""
    import lookup_lm as ll
    lm = model.lm
    g = lambda t: np.ascontiguousarray(t.detach().cpu().numpy().astype(np.float32))
    blocks = list(lm.blocks)
    L, d = len(blocks), lm.emb.weight.shape[1]
    heads = blocks[0].h if L else max(1, d // 32)
    st = lambda f: np.ascontiguousarray(np.stack([g(f(b)) for b in blocks]))
    tdt = {8: np.int8, 16: np.int16, 0: np.float32}[bits]
    adt = {8: np.int16, 16: np.int32, 0: np.float32}[bits]
    emb, pos = g(lm.emb.weight), g(lm.pos.weight)
    K = 16
    info = {"table_bytes": 0, "prototype_bytes": 0, "dense_weight_bytes": 0, "rows_bytes_touched_per_token": 0,
            "products": {}}

    def lut(name, tabfn, pqfn):
        """(dense dummy, Pt [L,C,s,K], hb [L,C,K], Tab [L,rows,n_out], S [L,n_out])"""
        Pt, hb, Tab, S = [], [], [], []
        for b in blocks:
            pq = pqfn(b)
            D, hbv = pq.enc_arrays()                              # the arrays PyTorch's scores() uses
            Pt.append(D.detach().numpy().transpose(0, 2, 1)); hb.append(hbv.detach().numpy())
            Tq, s = ll.quantise_table(tabfn(b), bits)
            Tab.append(Tq.numpy().astype(tdt)); S.append(s.numpy().astype(np.float32))
        Pt, hb = np.ascontiguousarray(np.stack(Pt), dtype=np.float32), np.ascontiguousarray(np.stack(hb), dtype=np.float32)
        Tab, S = np.ascontiguousarray(np.stack(Tab)), np.ascontiguousarray(np.stack(S))
        C = Pt.shape[1]
        nrows = Tab.shape[1] // (K * K) if Tab.shape[1] != C * K else C
        info["table_bytes"] += Tab.nbytes; info["prototype_bytes"] += Pt.nbytes + hb.nbytes
        info["rows_bytes_touched_per_token"] += L * nrows * Tab.shape[2] * Tab.itemsize
        info["products"][name] = {"C": int(C), "K": K, "sub_vector": int(Pt.shape[2]), "table_shape": list(Tab.shape),
                                  "table_dtype": str(Tab.dtype), "rows_summed_per_token_per_layer": int(nrows),
                                  "encode_madds_per_layer": int(K * C * Pt.shape[2]),
                                  "additions_per_layer": int(nrows * Tab.shape[2])}
        return np.zeros((L, 1, 1), np.float32), Pt, hb, Tab, S

    def dense(name, wfn):
        Wt = np.ascontiguousarray(np.stack([g(wfn(b)).T for b in blocks]))
        info["dense_weight_bytes"] += Wt.nbytes
        info["products"][name] = {"dense_madds_per_layer": int(Wt.shape[1] * Wt.shape[2])}
        return (Wt, np.zeros((L, 1, 1, 1), np.float32), np.zeros((L, 1, 1), np.float32), np.zeros((L, 1, 1), tdt),
                np.zeros((L, 1), np.float32))

    is_lb = L > 0 and isinstance(blocks[0], ll.LookupBlock)
    has = lambda n: is_lb and getattr(blocks[0], "pq_" + n, None) is not None
    ffadd = is_lb and bool(blocks[0].cfg.get("ffadd"))
    flags = np.zeros(6, dtype=np.int64); flags[5] = K
    q = lut("qkv", lambda b: b.float_table("qkv"), lambda b: b.pq_qkv) if has("qkv") else dense("qkv", lambda b: b.qkv.weight)
    o = lut("o", lambda b: b.float_table("o"), lambda b: b.pq_o) if has("o") else dense("o", lambda b: b.o.weight)
    flags[0], flags[1] = int(has("qkv")), int(has("o"))
    if ffadd:
        pairs = bool(blocks[0].cfg.get("pairs"))

        def addtab(b):
            if b.ff.qbits and bits == b.ff.qbits:                    # the integer table the model was trained with
                Q = 2 ** (bits - 1) - 1
                s = b.ff.qs.abs().clamp(min=1e-10).detach()
                return torch.round((b.ff.T.detach() / s).clamp(-Q, Q)) * s, s
            return b.ff.table().detach(), None
        Pt, hb, Tab, S = [], [], [], []
        for b in blocks:
            pq = b.ff.pq
            D, hbv = pq.enc_arrays()
            Pt.append(D.detach().numpy().transpose(0, 2, 1)); hb.append(hbv.detach().numpy())
            Tf, s_tr = addtab(b)
            if s_tr is not None:
                Q = 2 ** (bits - 1) - 1
                Tq, s = torch.round(Tf / s_tr).clamp(-Q, Q), s_tr
            else:
                Tq, s = ll.quantise_table(Tf, bits)
            Tab.append(Tq.numpy().astype(tdt)); S.append(s.numpy().astype(np.float32))
        Pt, hb = np.ascontiguousarray(np.stack(Pt), dtype=np.float32), np.ascontiguousarray(np.stack(hb), dtype=np.float32)
        Tab, S = np.ascontiguousarray(np.stack(Tab)), np.ascontiguousarray(np.stack(S))
        C = Pt.shape[1]
        nrows = C // 2 if pairs else C
        info["table_bytes"] += Tab.nbytes; info["prototype_bytes"] += Pt.nbytes + hb.nbytes
        info["rows_bytes_touched_per_token"] += L * nrows * Tab.shape[2] * Tab.itemsize
        info["products"]["ffadd"] = {"C": int(C), "K": K, "pairs": pairs, "sub_vector": int(Pt.shape[2]),
                                     "table_shape": list(Tab.shape), "table_dtype": str(Tab.dtype),
                                     "rows_summed_per_token_per_layer": int(nrows),
                                     "encode_madds_per_layer": int(K * C * Pt.shape[2]),
                                     "additions_per_layer": int(nrows * Tab.shape[2])}
        f1 = (np.zeros((L, 1, 1), np.float32), np.zeros((L, 1), np.float32), Pt, hb, Tab, S)
        f2 = (np.zeros((L, 1, 1), np.float32), st(lambda b: b.ff.b), np.zeros((L, 1, 1, 1), np.float32),
              np.zeros((L, 1, 1), np.float32), np.zeros((L, 1, 1), tdt), np.zeros((L, 1), np.float32))
        flags[4] = 2 if pairs else 1
    else:
        if has("f1"):
            dd, Pt, hb, Tab, S = lut("f1", lambda b: b.float_table("f1"), lambda b: b.pq_f1)
            f1 = (dd, st(lambda b: b.f1.bias), Pt, hb, Tab, S)
        else:
            Wt, Pd, hd_, Td, Sd = dense("f1", lambda b: b.f1.weight)
            f1 = (Wt, st(lambda b: b.f1.bias), Pd, hd_, Td, Sd)
        if has("f2"):
            dd, Pt, hb, Tab, S = lut("f2", lambda b: b.float_table("f2"), lambda b: b.pq_f2)
            f2 = (dd, st(lambda b: b.f2.bias), Pt, hb, Tab, S)
        else:
            Wt, Pd, hd_, Td, Sd = dense("f2", lambda b: b.f2.weight)
            f2 = (Wt, st(lambda b: b.f2.bias), Pd, hd_, Td, Sd)
        flags[2], flags[3] = int(has("f1")), int(has("f2"))
    acc = np.zeros(4 * d, dtype=adt)
    LW = (emb, np.ascontiguousarray(emb.T), pos, st(lambda b: b.n1.weight), st(lambda b: b.n1.bias),
          st(lambda b: b.n2.weight), st(lambda b: b.n2.bias), g(lm.nf.weight), g(lm.nf.bias)) + q + o + f1 + f2
    if packed:
        LW = tf.pack(LW)
    LW = LW + (flags, acc)
    info["flags_qkv_o_f1_f2_ffmode_K"] = flags.tolist()
    info["bits"] = bits
    gs = lambda k: model.state_dict()[k].detach().cpu().numpy().astype(np.float32)
    return (LW, heads, np.ascontiguousarray(gs("esc.weight")[0]), np.float32(gs("esc.bias")[0]), np.float32(gs("a")[0]),
            gs("off"), info)
