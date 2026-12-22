"""EXP-07b: the alternatives that were measured while building implementations/tiny_infer_fast.py (worker w8).

  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 python experiments/07b_kernel_variants.py [machine_label]
Out: results/exp07b_kernel_variants.json

1. Matrix-vector kernels at the engine's matrix shapes, cycling over the layers' weights as a decoding step does:
   column form 8 and 16 columns per pass (the engine uses 8), row form with reordered sums (4 rows at once, 1 row),
   numba np.dot (BLAS sgemv). Unit: multiply-adds per nanosecond (higher is better).
2. The same column kernel against the size of the matrix (which cache level the weights come from).
3. Shortlist lookup (3 context lookups + filling 64 candidates) on contexts from the test split: np.searchsorted
   against the bucket directory at several sizes, and with the index copied into huge pages.
4. Weights packed into one 2 MiB-aligned block against separate arrays (transformer steps only, alternated).
5. The full-vocabulary product in isolation (random embedding, std 0.02, random hidden states): float32 product +
   argmax, int8 and int16 screens + exact rows, and the argmax / exp-sum passes alone.
Each number is the best of 5 alternated repetitions (median also stored). One thread.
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
RE = {"reassoc", "contract"}


@njit(fastmath=RE)
def mv_row4(W, x, y):
    n_out, n_in = W.shape
    i = 0
    while i + 4 <= n_out:
        s0 = np.float32(0); s1 = np.float32(0); s2 = np.float32(0); s3 = np.float32(0)
        for j in range(n_in):
            xj = x[j]
            s0 += W[i, j] * xj; s1 += W[i + 1, j] * xj; s2 += W[i + 2, j] * xj; s3 += W[i + 3, j] * xj
        y[i] += s0; y[i + 1] += s1; y[i + 2] += s2; y[i + 3] += s3
        i += 4


@njit(fastmath=RE)
def mv_row1(W, x, y):
    for i in range(W.shape[0]):
        s0 = np.float32(0)
        for j in range(W.shape[1]):
            s0 += W[i, j] * x[j]
        y[i] += s0


@njit(fastmath={"contract"})
def mv_col16(Wt, x, y):
    n_in, n_out = Wt.shape
    j = 0
    while j + 16 <= n_in:
        x0, x1, x2, x3 = x[j], x[j + 1], x[j + 2], x[j + 3]
        x4, x5, x6, x7 = x[j + 4], x[j + 5], x[j + 6], x[j + 7]
        x8, x9, xa, xb = x[j + 8], x[j + 9], x[j + 10], x[j + 11]
        xc, xd, xe, xf = x[j + 12], x[j + 13], x[j + 14], x[j + 15]
        for i in range(n_out):
            y[i] += ((Wt[j, i] * x0 + Wt[j + 1, i] * x1 + Wt[j + 2, i] * x2 + Wt[j + 3, i] * x3
                      + Wt[j + 4, i] * x4 + Wt[j + 5, i] * x5 + Wt[j + 6, i] * x6 + Wt[j + 7, i] * x7)
                     + (Wt[j + 8, i] * x8 + Wt[j + 9, i] * x9 + Wt[j + 10, i] * xa + Wt[j + 11, i] * xb
                        + Wt[j + 12, i] * xc + Wt[j + 13, i] * xd + Wt[j + 14, i] * xe + Wt[j + 15, i] * xf))
        j += 16


@njit
def mv_dot(W, x, y):
    y += np.dot(W, x)


@njit
def run_mv(kind, reps, Ws, Wts, x, y):
    for r in range(reps):
        for l in range(Ws.shape[0]):
            if kind == 0:
                tf._mv_acc(Wts[l], x, y)
            elif kind == 1:
                mv_col16(Wts[l], x, y)
            elif kind == 2:
                mv_row4(Ws[l], x, y)
            elif kind == 3:
                mv_row1(Ws[l], x, y)
            else:
                mv_dot(Ws[l], x, y)
    return y[0]


def alternated(fns, reps=5):
    for f in fns:
        f()
    ts = [[] for _ in fns]
    for _ in range(reps):
        for i, f in enumerate(fns):
            t0 = time.perf_counter(); f(); ts[i].append(time.perf_counter() - t0)
    return [(min(t), float(np.median(t))) for t in ts]


R = {"machine": machine, "threads": 1, "note": "best of 5 alternated repetitions; shared cloud host, see worker_w8_notes.md", "matvec_kernels_mac_per_ns": {}, "column_kernel_vs_matrix_size_mac_per_ns": {},
     "lookup_us_per_position": {}, "packed_weights_steps_us_per_position": {}}
rng = np.random.default_rng(0)
names = ["column8 (engine)", "column16", "row4 reordered", "row1 reordered", "np.dot (BLAS)"]
for (no, ni, nl) in [(384, 128, 2), (128, 128, 2), (512, 128, 2), (128, 512, 2), (192, 64, 1), (256, 64, 1), (64, 256, 1),
                     (768, 256, 2), (1024, 256, 2), (256, 1024, 2), (8192, 128, 1)]:
    Ws = (rng.standard_normal((nl, no, ni)) * 0.01).astype(np.float32)
    Wts = np.ascontiguousarray(np.transpose(Ws, (0, 2, 1)))
    x = (rng.standard_normal(ni) * 0.01).astype(np.float32); y = np.zeros(no, dtype=np.float32)
    reps = max(2, int(2e8 / (no * ni * nl)))
    res = alternated([(lambda k=k: run_mv(k, reps, Ws, Wts, x, y)) for k in range(5)])
    f = no * ni * nl * reps / 1e9
    key = f"{no}x{ni}, {nl} matrices ({no * ni * nl * 4 // 1024} KB)"
    R["matvec_kernels_mac_per_ns"][key] = {nm: {"best": f / b, "median": f / m} for nm, (b, m) in zip(names, res)}
    print(key, "  ".join(f"{nm} {f / b:.1f}" for nm, (b, m) in zip(names, res)), flush=True)

for (ni, no) in [(32, 64), (128, 64), (128, 512), (128, 2048), (128, 8192), (128, 65536)]:
    Wts = (rng.standard_normal((1, ni, no)) * 0.01).astype(np.float32); Ws = np.zeros((1, 1, 1), dtype=np.float32)
    x = (rng.standard_normal(ni) * 0.01).astype(np.float32); y = np.zeros(no, dtype=np.float32)
    reps = max(2, int(2e8 / (ni * no)))
    (b, m), = alternated([lambda: run_mv(0, reps, Ws, Wts, x, y)])
    f = ni * no * reps / 1e9
    key = f"{ni * no * 4 // 1024} KB ({no}x{ni})"
    R["column_kernel_vs_matrix_size_mac_per_ns"][key] = {"best": f / b, "median": f / m}
    print("size", key, f"{f / b:.1f} MAC/ns", flush=True)


# ------------------------------------------------------------------------------------------------ lookup
@njit
def look_old(seqs, m, ck2, nt2, ck3, nt3, ck4, nt4, uni):
    stamp = np.full(8192, -1, dtype=np.int64); cand = np.zeros(m, dtype=np.int64); acc = 0
    for s in range(seqs.shape[0]):
        stamp[:] = -1
        for t in range(seqs.shape[1] - 1):
            acc += ti.shortlist(seqs[s], t, m, ck2, nt2, ck3, nt3, ck4, nt4, uni, stamp, t, cand)
    return acc


@njit
def look_new(seqs, m, ck2, nt2, dr2, sh2, ck3, nt3, dr3, sh3, ck4, nt4, dr4, sh4, uni):
    stamp = np.full(8192, -1, dtype=np.int64); cand = np.zeros(m, dtype=np.int64); acc = 0
    for s in range(seqs.shape[0]):
        stamp[:] = -1
        for t in range(seqs.shape[1] - 1):
            acc += tf.shortlist_fast(seqs[s], t, m, ck2, nt2, dr2, sh2, ck3, nt3, dr3, sh3, ck4, nt4, dr4, sh4, uni, stamp, t, cand)
    return acc


@njit
def steps_new(seqs, emb, embT, pos, n1w, n1b, qkvT, owT, n2w, n2b, f1T, f1b, f2T, f2b, nfw, nfb, mem_in, mem_out, heads):
    L, d, T_ = qkvT.shape[0], emb.shape[1], pos.shape[0]
    dh = d // heads
    Kt = np.zeros((L, heads, dh, T_), dtype=np.float32); Vc = np.zeros((L, heads, T_, dh), dtype=np.float32)
    h = np.zeros(d, dtype=np.float32); x = np.zeros(d, dtype=np.float32); a = np.zeros(d, dtype=np.float32)
    y = np.zeros(3 * d, dtype=np.float32); u = np.zeros(4 * d, dtype=np.float32); sc = np.zeros(T_, dtype=np.float32)
    hf = np.zeros(d, dtype=np.float32); acc = 0.0
    for s in range(seqs.shape[0]):
        for t in range(T_ - 1):
            tf.step_fast(seqs[s], t, emb, embT, pos, n1w, n1b, qkvT, owT, n2w, n2b, f1T, f1b, f2T, f2b, nfw, nfb, mem_in, mem_out,
                         Kt, Vc, heads, h, x, y, a, u, sc, hf)
            acc += hf[0]
    return acc


V, T, M = 8192, 128, 64
test = np.load(os.path.join(ROOT, "data", "tok", "wt103_bpe8k_test.npy")).astype(np.int64)
cache = os.path.join(ROOT, "data", "idx_w8")
if os.path.exists(os.path.join(cache, "idx10.npy")):
    IDX = [np.load(os.path.join(cache, f"idx{i}.npy")) for i in range(11)]
else:
    train = np.load(os.path.join(ROOT, "data", "tok", "wt103_bpe8k_train.npy"))
    IDX = build_index(train[:int(len(train) * 0.8)], V)
    del train
S_OLD = (IDX[0], IDX[1], IDX[3], IDX[4], IDX[6], IDX[7], IDX[9])
lseqs = np.stack([test[s:s + T] for s in np.random.default_rng(2).integers(0, len(test) - T, 400)])
nl = 400 * (T - 1)
variants = [("np.searchsorted (reference engine)", lambda: look_old(lseqs, M, *S_OLD), 0)]
keep = []
for bits in (16, 20, 22, 24, 26):
    S = tf.prepare_index(*S_OLD, bits=bits)
    keep.append(S)
    variants.append((f"directory 2^{bits}", (lambda S=S: look_new(lseqs, M, *S)), int(sum(S[i].nbytes for i in (2, 6, 10)))))
Sp = tf.pack(keep[2], max_bytes=1 << 40)
variants.append(("directory 2^22, index and directory copied into one huge-page block", lambda: look_new(lseqs, M, *Sp), 0))
res = alternated([v[1] for v in variants])
for (nm, _, nbytes), (b, m) in zip(variants, res):
    R["lookup_us_per_position"][nm] = {"best": b / nl * 1e6, "median": m / nl * 1e6, "directory_bytes": nbytes}
    print("lookup", nm, f"{b / nl * 1e6:.3f} us (median {m / nl * 1e6:.3f})", flush=True)
del keep, Sp

seqs = np.stack([test[s:s + T] for s in np.random.default_rng(1).integers(0, len(test) - T, 30)])
n = 30 * (T - 1)
for d, L in ((128, 2), (64, 1)):
    torch.manual_seed(0)
    model = Head(V, d, L, T, M, IDX, mem_in=0, prior=True).eval()
    W, heads, ew, eb, a, off = ti.load_escape(model.state_dict())
    FWs = {"separate arrays": tf.prepare(W, packed=False), "one 2 MiB-aligned block (default)": tf.prepare(W)}
    res = alternated([(lambda FW=FW: steps_new(seqs, *FW, heads)) for FW in FWs.values()], reps=9)
    R["packed_weights_steps_us_per_position"][f"d{d}_L{L}"] = {k: {"best": b / n * 1e6, "median": m / n * 1e6} for k, (b, m) in zip(FWs, res)}
    print("packed", d, L, {k: round(b / n * 1e6, 2) for k, (b, m) in zip(FWs, res)}, flush=True)


# ------------------------------------------------------------------- full-vocabulary product: float32 vs screens
@njit
def run_screen(kind, reps, emb, embT, Qt, sw, cw, hs, zs, hi, stats, w64):
    acc = 0.0
    for r in range(reps):
        h = hs[r % hs.shape[0]]
        if kind == 0:
            tf._full_logits(embT, h, zs); acc += tf._argmax(zs)
        elif kind == 1:
            acc += tf._full_argmax_screened(emb, Qt, sw, cw, h, zs, hi, stats)
        elif kind == 2:
            acc += tf._argmax(zs)
        else:
            tf._exp_shift64(zs, 10.0, w64); acc += tf._sum64(w64)
    return acc


R["full_product_us"] = {}
for d in (128, 64, 256):
    emb = (rng.standard_normal((V, d)) * 0.02).astype(np.float32); embT = np.ascontiguousarray(emb.T)
    hs = rng.standard_normal((64, d)).astype(np.float32)
    zs = np.zeros(V, dtype=np.float32); hi = np.zeros(V, dtype=np.float32); w64 = np.zeros(V)
    SC = {b: tf.prepare_screen(emb, b) for b in (8, 16)}
    st = {b: np.zeros(3, dtype=np.int64) for b in (8, 16)}
    fns = [lambda: run_screen(0, 300, emb, embT, *SC[8], hs, zs, hi, st[8], w64),
           lambda: run_screen(1, 300, emb, embT, *SC[8], hs, zs, hi, st[8], w64),
           lambda: run_screen(1, 300, emb, embT, *SC[16], hs, zs, hi, st[16], w64),
           lambda: run_screen(2, 300, emb, embT, *SC[8], hs, zs, hi, st[8], w64),
           lambda: run_screen(3, 300, emb, embT, *SC[8], hs, zs, hi, st[8], w64)]
    res = alternated(fns)
    labels = ["float32 product + argmax", "int8 screen + exact rows (argmax)", "int16 screen + exact rows (argmax)",
              "argmax of 8,192 logits alone", "exp + sum over 8,192 (tail log-sum-exp)"]
    R["full_product_us"][f"d{d}"] = {l: {"best": b / 300 * 1e6, "median": m / 300 * 1e6} for l, (b, m) in zip(labels, res)}
    R["full_product_us"][f"d{d}"]["exact_rows_per_argmax_int8"] = float(st[8][2] / (300 * 6))
    R["full_product_us"][f"d{d}"]["exact_rows_per_argmax_int16"] = float(st[16][2] / (300 * 6))
    print("full product d", d, {l: round(b / 300 * 1e6, 1) for l, (b, m) in zip(labels, res)}, flush=True)
json.dump(R, open(os.path.join(ROOT, "results", "exp07b_kernel_variants.json"), "w"), indent=1)
print("saved")
