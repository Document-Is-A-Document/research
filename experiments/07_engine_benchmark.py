"""EXP-07: microseconds per generated token of the reference engine (implementations/tiny_infer.py) and the fast
engine (implementations/tiny_infer_fast.py), single stream, single thread, same machine, same inputs.

  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 python experiments/07_engine_benchmark.py [machine_label] [quick] [ckpt=NAME]
  ckpt=NAME: time a TRAINED checkpoint data/ckpt/NAME.pt instead of random weights (a two-level model of 04g, or a
             plain LM of 04e: then only the full-softmax and shortlist modes); adds the real exact-greedy mode
             (tail on demand) and writes results/exp07_engine_benchmark_NAME.json. The index must be the one the
             model was trained with (first 80% of train, the default of 04g).
In : data/tok/wt103_bpe8k_{train,test}.npy; the n-gram index of escape_lm.build_index on the first 80% of the
     training tokens (cached in data/idx_w8/ after the first run; ~2 minutes and ~6 GB to build).
Out: results/exp07_engine_benchmark.json (printed as it goes).

Weights are RANDOMLY INITIALISED (escape_lm.Head's initialisation): speed does not depend on their values, but
the generated text is not that of a trained model. Outputs of the two engines are compared token for token on
every sequence of every mode. Protocol as EXP-05: greedy, KV cache, 16-token prompts from the test split, 112
new tokens; "us per new token" = wall time / (sequences x 112) and includes the 15 prompt positions, as M16/M17.
Each cell is timed 5 times, the engines in alternation: best and median are reported. Run with nothing else on
the machine.

Modes: full softmax; shortlist m=64; two-level head-only (never the tail); two-level with the tail forced at
0 / 25 / 50 / 100 % of the positions (test hook tail_mode 4+q, the same positions in both engines).
Engines: "old" = tiny_infer; "new" = tiny_infer_fast with the float32 full-vocabulary product; "new_screened" =
tiny_infer_fast with the int8-screened product (prepare_screen), reported for the modes that use that product.
How often the screened tail still needs the float32 product depends on the weights: with random weights that
number says nothing about a trained model (use ckpt=NAME).
"""
import json, os, sys, time
import numpy as np
import torch
from numba import njit

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tiny_infer as ti  # noqa: E402
import tiny_infer_fast as tf  # noqa: E402
from escape_lm import Head, build_index  # noqa: E402

machine = sys.argv[1] if len(sys.argv) > 1 else "unlabelled"
QUICK = "quick" in sys.argv[2:]
CKPT = ([a[5:] for a in sys.argv[2:] if a.startswith("ckpt=")] + [None])[0]
V, T, M = 8192, 128, 64
PROMPT, NEW = 16, 112
NSEQ = 20 if QUICK else 100
REPS = 2 if QUICK else 5
CONFIGS = [(128, 2, 0), (128, 1, 0), (64, 1, 0), (256, 2, 0), (128, 2, 18)]       # (d, layers, log2 rows of input memory)

test = np.load(os.path.join(ROOT, "data", "tok", "wt103_bpe8k_test.npy")).astype(np.int64)
cache = os.path.join(ROOT, "data", "idx_w8")
if os.path.exists(os.path.join(cache, "idx10.npy")):
    IDX = [np.load(os.path.join(cache, f"idx{i}.npy")) for i in range(11)]
else:
    train = np.load(os.path.join(ROOT, "data", "tok", "wt103_bpe8k_train.npy"))
    IDX = build_index(train[:int(len(train) * 0.8)], V)
    os.makedirs(cache, exist_ok=True)
    for i, a in enumerate(IDX):
        np.save(os.path.join(cache, f"idx{i}.npy"), a)
    del train
S_OLD = (IDX[0], IDX[1], IDX[3], IDX[4], IDX[6], IDX[7], IDX[9])
t0 = time.time()
S_NEW = tf.prepare_index(*S_OLD)
E_NEW = tf.prepare_index_escape(*IDX)
dir_seconds = (time.time() - t0) / 2
dir_bytes = int(sum(S_NEW[i].nbytes for i in (2, 6, 10)))
starts = np.random.default_rng(0).integers(0, len(test) - 200, NSEQ)


def timed_interleaved(fns):
    """fns: list of callables, each runs all sequences once and returns the outputs. The engines are timed in
    alternation (old, new, ..., old, new, ...) so that drifts of the shared host hit all of them alike.
    -> list of (best seconds, median seconds, outputs)."""
    ts = [[] for _ in fns]
    outs = [None] * len(fns)
    for _ in range(REPS):
        for i, fn in enumerate(fns):
            t0 = time.perf_counter()
            outs[i] = fn()
            ts[i].append(time.perf_counter() - t0)
    return [(min(t), float(np.median(t)), o) for t, o in zip(ts, outs)]


def row(best, med):
    n = NSEQ * NEW
    return {"us_per_new_token_best": best / n * 1e6, "us_per_new_token_median": med / n * 1e6,
            "new_tokens_per_s_best": n / best, "us_per_position_best": best / (NSEQ * (NEW + PROMPT - 1)) * 1e6}


# ----------------------------------------------------------------- per-stage profile (teacher-forced on test text)
@njit
def prof_old(seqs, stage, m, emb, pos, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, mem_in, mem_out, heads,
             esc_w, esc_b, a, off, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls):
    """reference engine, cumulative stages. 0: transformer steps only; 1: + shortlist lookup (ti.shortlist);
    2: + candidate scores (= shortlist mode); 3: steps + full product + argmax (= full softmax mode);
    4: steps + _cands + two-level head scores + escape logit (= head-only); 5: stage 4 + tail (product, mask,
    argmax, log-sum-exp) at every position. -1: lookup only (no transformer). -2: lookup + candidate scores only
    (no transformer; the hidden state is a constant vector)."""
    L, d, T_ = qkv.shape[0], emb.shape[1], pos.shape[0]
    Vn = emb.shape[0]
    acc = 0.0
    stamp = np.full(Vn, -1, dtype=np.int64)
    cand = np.zeros(m, dtype=np.int64); feat = np.zeros(m, dtype=np.float32); lev = np.zeros(m, dtype=np.int64)
    h = np.ones(d, dtype=np.float32) * np.float32(0.1)
    for s in range(seqs.shape[0]):
        toks = seqs[s]
        Kc = np.zeros((L, heads, T_, d // heads), dtype=np.float32)
        Vc = np.zeros((L, heads, T_, d // heads), dtype=np.float32)
        stamp[:] = -1
        for t in range(T_ - 1):
            if stage >= 0:
                h = ti.step(toks, t, emb, pos, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, mem_in, mem_out, Kc, Vc, heads)
                acc += h[0]
            if stage == 1 or stage == 2 or stage == -1 or stage == -2:
                c = ti.shortlist(toks, t, m, ck2, nt2, ck3, nt3, ck4, nt4, uni, stamp, t, cand)
                acc += c
                if stage == 2 or stage == -2:
                    best, bv = cand[0], np.float32(-1e30)
                    for i in range(c):
                        v = np.dot(emb[cand[i]], h)
                        if v > bv:
                            bv, best = v, cand[i]
                    acc += best
            elif stage == 3:
                acc += np.argmax(np.dot(emb, h))
            elif stage >= 4:
                ti._cands(toks, t, m, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls, stamp, t, cand, feat, lev)
                best, bv = cand[0], np.float32(-1e30)
                for i in range(m):
                    v = np.dot(emb[cand[i]], h) + a * feat[i] + off[lev[i]]
                    if v > bv:
                        bv, best = v, cand[i]
                e = np.dot(esc_w, h) + esc_b
                if stage == 5:
                    z = np.dot(emb, h)
                    for i in range(m):
                        z[cand[i]] = np.float32(-1e30)
                    tb = np.argmax(z)
                    zmax = z[tb]
                    lse = zmax + np.log(np.exp(z - zmax).sum())
                    if e > bv and e + zmax - lse > bv:
                        best = tb
                acc += best + e
    return acc


@njit
def prof_new(seqs, stage, m, emb, embT, pos, n1w, n1b, qkvT, owT, n2w, n2b, f1T, f1b, f2T, f2b, nfw, nfb, mem_in, mem_out, heads,
             esc_w, esc_b, a_, off, ck2, nt2, ls2, dr2, sh2, ck3, nt3, ls3, dr3, sh3, ck4, nt4, ls4, dr4, sh4, uni, uls, Qt, sw, cw):
    """fast engine, the same stages as prof_old; 6 = stage 3 and 7 = stage 5 with the int8-screened product."""
    L, d, T_ = qkvT.shape[0], emb.shape[1], pos.shape[0]
    Vn = emb.shape[0]
    dh = d // heads
    acc = 0.0
    stamp = np.full(Vn, -1, dtype=np.int64)
    cand = np.zeros(m, dtype=np.int64); feat = np.zeros(m, dtype=np.float32); lev = np.zeros(m, dtype=np.int64)
    Kt = np.zeros((L, heads, dh, T_), dtype=np.float32); Vc = np.zeros((L, heads, T_, dh), dtype=np.float32)
    h = np.zeros(d, dtype=np.float32); x = np.zeros(d, dtype=np.float32); a = np.zeros(d, dtype=np.float32)
    y = np.zeros(3 * d, dtype=np.float32); u = np.zeros(4 * d, dtype=np.float32); sc = np.zeros(T_, dtype=np.float32)
    hf = np.ones(d, dtype=np.float32) * np.float32(0.1)
    z = np.zeros(Vn, dtype=np.float32); w64 = np.zeros(Vn, dtype=np.float64); stats = np.zeros(3, dtype=np.int64)
    ep = np.zeros(Vn, dtype=np.float32)
    cwmax = cw.max()
    for s in range(seqs.shape[0]):
        toks = seqs[s]
        stamp[:] = -1
        for t in range(T_ - 1):
            if stage >= 0:
                tf.step_fast(toks, t, emb, embT, pos, n1w, n1b, qkvT, owT, n2w, n2b, f1T, f1b, f2T, f2b, nfw, nfb, mem_in, mem_out,
                             Kt, Vc, heads, h, x, y, a, u, sc, hf)
                acc += hf[0]
            if stage == 1 or stage == 2 or stage == -1 or stage == -2:
                c = tf.shortlist_fast(toks, t, m, ck2, nt2, dr2, sh2, ck3, nt3, dr3, sh3, ck4, nt4, dr4, sh4, uni, stamp, t, cand)
                acc += c
                if stage == 2 or stage == -2:
                    best, bv = cand[0], np.float32(-1e30)
                    for i in range(c):
                        v = tf._dot(emb[cand[i]], hf)
                        if v > bv:
                            bv, best = v, cand[i]
                    acc += best
            elif stage == 3:
                tf._full_logits(embT, hf, z)
                acc += tf._argmax(z)
            elif stage == 6:
                acc += tf._full_argmax_screened(emb, Qt, sw, cw, hf, z, ep, stats)
            elif stage >= 4:
                tf._cands_fast(toks, t, m, ck2, nt2, ls2, dr2, sh2, ck3, nt3, ls3, dr3, sh3, ck4, nt4, ls4, dr4, sh4, uni, uls,
                               stamp, t, cand, feat, lev)
                best, bv = cand[0], np.float32(-1e30)
                for i in range(m):
                    v = tf._dot(emb[cand[i]], hf) + a_ * feat[i] + off[lev[i]]
                    if v > bv:
                        bv, best = v, cand[i]
                e = tf._dot(esc_w, hf) + esc_b
                if stage == 5:
                    tf._full_logits(embT, hf, z)
                    for i in range(m):
                        z[cand[i]] = np.float32(-1e30)
                    tb = tf._argmax(z)
                    if tf._tail_wins(z, e, bv, z[tb], w64, stats, True):
                        best = tb
                elif stage == 7:
                    win, tb = tf._tail_screened(emb, embT, Qt, sw, cw, cwmax, hf, z, ep, cand, m, e, bv, w64, stats, True)
                    if win:
                        best = tb
                acc += best + e
    return acc


@njit
def kern_old(kind, n_tok, T_, qkv, ow, f1w, f1b, f2w, f2b, n1w, n1b, heads):
    """isolated pieces of the reference step, same shapes and the same sweep over the layers' weights.
    kind 0: the four matrix products per layer (np.dot); 1: LayerNorm x (2L+1); 2: GELU; 3: attention over the cache."""
    L, d = qkv.shape[0], qkv.shape[2]
    dh = d // heads
    x = np.ones(d, dtype=np.float32) * np.float32(0.01)
    u = np.ones(4 * d, dtype=np.float32) * np.float32(0.01)
    Kc = np.ones((L, heads, T_, dh), dtype=np.float32) * np.float32(0.01)
    Vc = np.ones((L, heads, T_, dh), dtype=np.float32) * np.float32(0.01)
    acc = 0.0
    for it in range(n_tok):
        t = it % (T_ - 1)
        for l in range(L):
            if kind == 0:
                y = np.dot(qkv[l], x); acc += y[0]
                h = np.dot(ow[l], x); acc += h[0]
                g = np.dot(f1w[l], x) + f1b[l]; acc += g[0]
                h = np.dot(f2w[l], u); acc += h[0]
            elif kind == 1:
                acc += ti._ln(x, n1w[l], n1b[l])[0]
                acc += ti._ln(x, n1w[l], n1b[l])[0]
            elif kind == 2:
                acc += ti._gelu(u)[0]
            else:
                a = np.zeros(d, dtype=np.float32)
                for hd in range(heads):
                    lo = hd * dh
                    Kc[l, hd, t] = x[lo:lo + dh]
                    Vc[l, hd, t] = x[lo:lo + dh]
                    sc = np.dot(Kc[l, hd, :t + 1], np.ascontiguousarray(x[lo:lo + dh])) * np.float32(0.17)
                    sc = np.exp(sc - sc.max())
                    sc = sc / sc.sum()
                    a[lo:lo + dh] = np.dot(sc, Vc[l, hd, :t + 1])
                acc += a[0]
        if kind == 1:
            acc += ti._ln(x, n1w[0], n1b[0])[0]
    return acc


@njit
def kern_new(kind, n_tok, T_, qkvT, owT, f1T, f1b, f2T, f2b, n1w, n1b, heads):
    """isolated pieces of the fast step (same kinds as kern_old)."""
    L, d = qkvT.shape[0], qkvT.shape[1]
    dh = d // heads
    x = np.ones(d, dtype=np.float32) * np.float32(0.01)
    u = np.ones(4 * d, dtype=np.float32) * np.float32(0.01)
    y = np.zeros(3 * d, dtype=np.float32); h = np.zeros(d, dtype=np.float32); a = np.zeros(d, dtype=np.float32)
    v = np.zeros(4 * d, dtype=np.float32); sc = np.zeros(T_, dtype=np.float32)
    Kt = np.ones((L, heads, dh, T_), dtype=np.float32) * np.float32(0.01)
    Vc = np.ones((L, heads, T_, dh), dtype=np.float32) * np.float32(0.01)
    acc = 0.0
    for it in range(n_tok):
        t = it % (T_ - 1)
        n = t + 1
        for l in range(L):
            if kind == 0:
                for i in range(3 * d):
                    y[i] = np.float32(0.0)
                tf._mv_acc(qkvT[l], x, y); acc += y[0]
                for i in range(d):
                    h[i] = np.float32(0.0)
                tf._mv_acc(owT[l], x, h); acc += h[0]
                for i in range(4 * d):
                    v[i] = f1b[l, i]
                tf._mv_acc(f1T[l], x, v); acc += v[0]
                tf._mv_acc(f2T[l], u, h); acc += h[0]
            elif kind == 1:
                tf._ln(x, n1w[l], n1b[l], h); acc += h[0]
                tf._ln(x, n1w[l], n1b[l], h); acc += h[0]
            elif kind == 2:
                for i in range(4 * d):
                    v[i] = u[i]
                tf._gelu_inplace(v); acc += v[0]
            else:
                for hd in range(heads):
                    lo = hd * dh
                    for k in range(dh):
                        Kt[l, hd, k, t] = x[lo + k]
                        Vc[l, hd, t, k] = x[lo + k]
                    tf._scores(Kt[l, hd], x[lo:lo + dh], n, np.float32(0.17), sc)
                    tf._exp_shift(sc, n, tf._max(sc, n))
                    s = tf._sum32(sc, n)
                    ah = a[lo:lo + dh]
                    tf._wsum4(Vc[l, hd], sc, n, ah)
                    for k in range(dh):
                        ah[k] /= s
                acc += a[0]
        if kind == 1:
            tf._ln(x, n1w[0], n1b[0], h); acc += h[0]
    return acc


def best_med_interleaved(fns, n_units):
    for fn in fns:
        fn()
    ts = [[] for _ in fns]
    for _ in range(REPS):
        for i, fn in enumerate(fns):
            t0 = time.perf_counter(); fn(); ts[i].append(time.perf_counter() - t0)
    return [{"us_best": min(t) / n_units * 1e6, "us_median": float(np.median(t)) / n_units * 1e6} for t in ts]


R = {"machine": machine, "threads": 1,
     "weights": "random (Head initialisation)" if CKPT is None else f"trained checkpoint {CKPT}",
     "index": "escape_lm.build_index on the first 80% of WikiText-103 train (bpe8k)",
     "vocab": V, "context": T, "m": M, "prompt_tokens": PROMPT, "new_tokens": NEW, "sequences": NSEQ, "repetitions": REPS,
     "index_bytes": int(sum(x.nbytes for x in IDX)), "directory_bytes": dir_bytes, "directory_bits": tf.DIR_BITS,
     "directory_build_seconds": dir_seconds, "configs": {}}
tag = ("_" + CKPT if CKPT else "") + ("_quick" if QUICK else "")
out_path = os.path.join(ROOT, "results", f"exp07_engine_benchmark{tag}.json")
NPROF = 20 if QUICK else 60
prof_seqs = np.stack([test[s:s + T] for s in np.random.default_rng(1).integers(0, len(test) - T, NPROF)])
npos = NPROF * (T - 1)


def bench_model(name, W, heads, esc, mem, real):
    """esc = (esc_w, esc_b, a, off) or None for a plain LM."""
    FW = tf.prepare(W)
    SC = tf.prepare_screen(FW[0])
    d, L = W[0].shape[1], W[4].shape[0]
    C = {"d": d, "layers": L, "heads": heads, "mem_in_log2_rows": mem, "modes": {}, "screen_bytes": int(SC[0].nbytes + SC[1].nbytes + SC[2].nbytes)}
    modes = [("full_softmax", "gen", 0), ("shortlist_64", "gen", M)]
    if esc is not None:
        ew, eb, a, off = esc
        modes += [("two_level_head_only", "esc", 2), ("two_level_tail_0pct", "esc", 4), ("two_level_tail_25pct", "esc", 5),
                  ("two_level_tail_50pct", "esc", 6), ("two_level_tail_100pct", "esc", 8)]
        if real:
            modes += [("two_level_exact_greedy_tail_on_demand", "esc", 0)]
        if mem and not real:
            modes = modes[:3]
    for mname, kind, arg in modes:
        if kind == "gen":
            f_old = lambda: [ti.generate(test[s:s + PROMPT], NEW, arg, *W, heads, *S_OLD) for s in starts]
            mk = lambda sc: (lambda: [tf.generate_fast(test[s:s + PROMPT], NEW, arg, *FW, heads, *S_NEW, *sc) for s in starts])
            uses_product = arg == 0
        else:
            f_old = lambda: [ti.generate_escape(test[s:s + PROMPT], NEW, M, arg, *W, heads, ew, eb, a, off, *IDX) for s in starts]
            mk = lambda sc: (lambda: [tf.generate_escape_fast(test[s:s + PROMPT], NEW, M, arg, *FW, heads, ew, eb, a, off, *E_NEW, *sc) for s in starts])
            uses_product = arg not in (2, 4)
        runs = [("new", tf.NO_SCREEN)] + ([("new_screened", SC)] if uses_product else [])
        fns = [f_old] + [mk(sc) for _, sc in runs]
        for fn in fns:
            fn()                                                         # compile / warm up
        res = timed_interleaved(fns)
        bo, mo, oo = res[0]
        row_ = {"old": row(bo, mo), "sequences": NSEQ}
        if kind == "esc":
            row_["tail_evaluations_per_new_token"] = sum(r[1] for r in oo) / (NSEQ * NEW)
        msg = "%s %s old %.1f us (med %.1f)" % (name, mname, bo / (NSEQ * NEW) * 1e6, mo / (NSEQ * NEW) * 1e6)
        for (ename, sc), (bn, mn, on) in zip(runs, res[1:]):
            row_[ename] = row(bn, mn)
            row_[ename]["speedup_vs_old_best"] = bo / bn
            row_[ename]["speedup_vs_old_median"] = mo / mn
            if kind == "esc":
                assert all(r[1] == q[1] for r, q in zip(oo, on))
                st = np.sum([r[2] for r in on], axis=0)
                tails = max(1, sum(r[1] for r in on))
                row_[ename]["tail_decisions_resolved_by_float32_reference_formula"] = int(st[0])
                if sc is not tf.NO_SCREEN:
                    row_[ename]["screened_tails_that_needed_the_float32_product_fraction"] = float(st[1] / tails)
                    row_[ename]["exact_rows_per_screened_tail"] = float(st[2] / tails)
                same = int(sum(bool((x[0] == y[0]).all()) for x, y in zip(oo, on)))
            else:
                same = int(sum(bool((x == y).all()) for x, y in zip(oo, on)))
            row_[ename]["sequences_identical_to_old"] = same
            msg += " | %s %.1f us (med %.1f) x%.2f identical %d/%d" % (ename, bn / (NSEQ * NEW) * 1e6, mn / (NSEQ * NEW) * 1e6, bo / bn, same, NSEQ)
        C["modes"][mname] = row_
        print(msg, flush=True)
    # per-stage profile, teacher-forced over test text (127 positions per sequence, average context 64)
    P = {}
    if esc is None:
        ew, eb, a, off = np.zeros(d, dtype=np.float32), np.float32(0), np.float32(0), np.zeros(4, dtype=np.float32)
    args_old = (*W, heads, ew, eb, a, off, *IDX)
    args_new = (*FW, heads, ew, eb, a, off, *E_NEW, *SC)
    for st, sname, st_scr in ((0, "steps_only", None), (-1, "lookup_only", None), (-2, "lookup+scores_only", None), (1, "steps+lookup", None), (2, "steps+lookup+scores", None),
                              (3, "steps+full_product+argmax", 6), (4, "steps+two_level_head", None), (5, "steps+two_level_head+tail", 7)):
        if (mem or esc is None) and st in (4, 5):
            continue
        fns = [lambda: prof_old(prof_seqs, st, M, *args_old), lambda: prof_new(prof_seqs, st, M, *args_new)]
        if st_scr is not None:
            fns.append(lambda: prof_new(prof_seqs, st_scr, M, *args_new))
        r = best_med_interleaved(fns, npos)
        P[sname] = {"old": r[0], "new": r[1]}
        if st_scr is not None:
            P[sname]["new_screened"] = r[2]
    K = {}
    ntok = 20000 if not QUICK else 4000
    ko = (W[4], W[5], W[8], W[9], W[10], W[11], W[2], W[3], heads)
    kn = (FW[5], FW[6], FW[9], FW[10], FW[11], FW[12], FW[3], FW[4], heads)
    if L:
        for kd, kname in ((0, "matrix_products"), (1, "layernorms"), (2, "gelu"), (3, "attention_over_cache")):
            r = best_med_interleaved([lambda: kern_old(kd, ntok, T, *ko), lambda: kern_new(kd, ntok, T, *kn)], ntok)
            K[kname] = {"old": r[0], "new": r[1]}
    C["profile_us_per_position"] = P
    C["step_kernels_us_per_position"] = K
    for k, v in list(P.items()) + list(K.items()):
        print("   %-28s old %7.2f  new %7.2f%s us/position" % (k, v["old"]["us_best"], v["new"]["us_best"],
              ("  new_screened %7.2f" % v["new_screened"]["us_best"]) if "new_screened" in v else ""), flush=True)
    R["configs"][name] = C
    json.dump(R, open(out_path, "w"), indent=1)


if CKPT is None:
    for d, L, mem in CONFIGS:
        torch.manual_seed(0)
        model = Head(V, d, L, T, M, IDX, mem_in=mem, prior=True).eval()
        if mem:
            with torch.no_grad():
                for e_ in model.lm.min:
                    e_.weight.normal_(std=0.02)
        W, heads, ew, eb, a, off = ti.load_escape(model.state_dict())
        del model
        bench_model(f"d{d}_L{L}" + (f"_min{mem}" if mem else ""), W, heads, (ew, eb, a, off), mem, False)
else:
    state = torch.load(os.path.join(ROOT, "data", "ckpt", f"{CKPT}.pt"), map_location="cpu")
    if any(k.startswith("lm.") for k in state):
        meta_path = os.path.join(ROOT, "results", f"exp04g_{CKPT}.json")
        if os.path.exists(meta_path):
            M = int(json.load(open(meta_path))["args"]["m"]); R["m"] = M
        W, heads, ew, eb, a, off = ti.load_escape(state)
        esc = (ew, eb, a, off)
    else:
        W, heads = ti.load(state)
        esc = None
    assert W[0].shape[0] == V and W[1].shape[0] == T
    bench_model(CKPT, W, heads, esc, int(W[14].shape[1] > 1), True)
print("saved", out_path)
