"""E1 - Hardware calibration for the target laptop.

Measures the physical quantities every bound in MATHEMATICAL_RESULTS.md depends on:
CPU FLOP rate, DRAM bandwidth, DRAM random-access rate, SSD sequential and random
(unbuffered) read rate, GPU FLOP rate, GPU memory bandwidth, GPU per-call overhead.

Run:  .venv/Scripts/python.exe benchmarks/hardware_calibration.py [out=PATH] [machine=LABEL] [quick=1]
Out:  results/hardware_calibration.json   (out= writes elsewhere, relative to the repository root, so that a re-run
      does not overwrite the file M0 was taken from; machine= stores a label; quick=1 uses a 256 MiB SSD test file
      and 256 MiB memory arrays for a smoke run, flagged in the output. Options added by worker r2.)
"""
import ctypes, json, os, platform, sys, threading, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_opt = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
QUICK = bool(int(_opt.get("quick", 0)))
OUT = os.path.join(ROOT, _opt["out"]) if "out" in _opt else os.path.join(ROOT, "results", "hardware_calibration.json")
res = {"date": time.strftime("%Y-%m-%d %H:%M:%S"), "python": sys.version.split()[0],
       "numpy": np.__version__, "platform": platform.platform(), "cpu": platform.processor()}
if "machine" in _opt:
    res["machine"] = _opt["machine"]
if QUICK:
    res["quick_smoke_run_not_a_measurement"] = True


def best(fn, reps=5):
    ts = []
    for _ in range(reps):
        t = time.perf_counter(); fn(); ts.append(time.perf_counter() - t)
    return min(ts)


# ---------------- CPU compute ----------------
rng = np.random.default_rng(0)
n = 2048
A = rng.standard_normal((n, n), dtype=np.float32); B = rng.standard_normal((n, n), dtype=np.float32)
t = best(lambda: A @ B, 5)
res["cpu_sgemm_gflops_2048"] = 2 * n**3 / t / 1e9
# in-cache matvec, the shape of a tiny-model layer (256x1024 fits in L2/L3)
W = rng.standard_normal((1024, 256), dtype=np.float32); x = rng.standard_normal(256, dtype=np.float32)
def mv():
    for _ in range(2000): W @ x
t = best(mv, 5)
res["cpu_sgemv_1024x256_gflops"] = 2000 * 2 * 1024 * 256 / t / 1e9
res["cpu_sgemv_1024x256_us_per_call"] = t / 2000 * 1e6
# batched small matmul (8 positions at once)
X8 = rng.standard_normal((256, 8), dtype=np.float32)
def mm():
    for _ in range(2000): W @ X8
t = best(mm, 5)
res["cpu_sgemm_1024x256x8_gflops"] = 2000 * 2 * 1024 * 256 * 8 / t / 1e9

# ---------------- DRAM bandwidth ----------------
N = 1 << (28 if QUICK else 30)  # 1 GiB
src = np.ones(N, dtype=np.uint8); dst = np.empty(N, dtype=np.uint8); dst[:] = 0
t = best(lambda: np.copyto(dst, src), 5)
res["dram_copy_gb_per_s_1thread"] = N / t / 1e9            # bytes copied; traffic is 2-3x this
f64 = np.ones(N // 8, dtype=np.float64)
t = best(lambda: f64.sum(), 5)
res["dram_read_gb_per_s_1thread"] = N / t / 1e9
def par_read(nth):
    chunks = np.array_split(f64, nth)
    th = [threading.Thread(target=lambda c=c: c.sum()) for c in chunks]
    t0 = time.perf_counter(); [x.start() for x in th]; [x.join() for x in th]
    return time.perf_counter() - t0
for nth in (4, 8):
    res[f"dram_read_gb_per_s_{nth}threads"] = N / min(par_read(nth) for _ in range(5)) / 1e9
del f64, dst

# ---------------- DRAM random access ----------------
big = np.frombuffer(src, dtype=np.uint64)  # 128M entries, 1 GiB, far beyond cache
idx = rng.integers(0, big.size, size=4_000_000)
t = best(lambda: big.take(idx), 5)
res["dram_random_reads_per_s_1thread"] = idx.size / t
res["dram_random_ns_per_read_1thread"] = t / idx.size * 1e9
del big, src

# ---------------- SSD ----------------
if os.name == "nt":
    path = os.path.join(ROOT, "results", "_ssd_test.bin")
    SZ = (256 << 20) if QUICK else (4 << 30)
    blk = np.random.default_rng(1).integers(0, 255, size=64 << 20, dtype=np.uint8).tobytes()
    t0 = time.perf_counter()
    with open(path, "wb", buffering=0) as f:
        for _ in range(SZ // len(blk)): f.write(blk)
        f.flush(); os.fsync(f.fileno())
    res["ssd_seq_write_gb_per_s"] = SZ / (time.perf_counter() - t0) / 1e9
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateFileW.restype = ctypes.c_void_p
    k32.CreateFileW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
                                ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p]
    k32.VirtualAlloc.restype = ctypes.c_void_p
    k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_uint32]
    k32.ReadFile.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
                             ctypes.POINTER(ctypes.c_uint32), ctypes.c_void_p]
    k32.SetFilePointerEx.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p, ctypes.c_uint32]
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    GENERIC_READ, OPEN_EXISTING = 0x80000000, 3
    NO_BUFFERING, RANDOM, SEQ = 0x20000000, 0x10000000, 0x08000000

    def open_raw(flags):
        h = k32.CreateFileW(path, GENERIC_READ, 1, None, OPEN_EXISTING, NO_BUFFERING | flags, None)
        assert h and h != ctypes.c_void_p(-1).value, ctypes.get_last_error()
        return h

    def seq_read():
        h = open_raw(SEQ); bs = 8 << 20
        buf = k32.VirtualAlloc(None, bs, 0x3000, 0x04); got = ctypes.c_uint32(0); tot = 0
        t0 = time.perf_counter()
        while True:
            ok = k32.ReadFile(h, buf, bs, ctypes.byref(got), None)
            if not ok or got.value == 0: break
            tot += got.value
        dt = time.perf_counter() - t0; k32.CloseHandle(h)
        return tot / dt / 1e9
    res["ssd_seq_read_unbuffered_gb_per_s"] = seq_read()

    def rand_reads(nthreads, per_thread, bs=4096):
        counts = [0] * nthreads
        def work(i):
            h = open_raw(RANDOM); buf = k32.VirtualAlloc(None, bs, 0x3000, 0x04)
            got = ctypes.c_uint32(0); r = np.random.default_rng(100 + i)
            offs = (r.integers(0, SZ // bs, size=per_thread) * bs).tolist()
            for o in offs:
                k32.SetFilePointerEx(h, o, None, 0)
                if k32.ReadFile(h, buf, bs, ctypes.byref(got), None) and got.value == bs: counts[i] += 1
            k32.CloseHandle(h)
        th = [threading.Thread(target=work, args=(i,)) for i in range(nthreads)]
        t0 = time.perf_counter(); [x.start() for x in th]; [x.join() for x in th]
        return sum(counts) / (time.perf_counter() - t0)
    for q in (1, 8, 32):
        res[f"ssd_rand4k_unbuffered_iops_qd{q}"] = rand_reads(q, 20000 if q == 1 else 8000)
    os.remove(path)

# ---------------- GPU ----------------
try:
    import torch
    res["torch"] = torch.__version__
    if torch.cuda.is_available():
        d = torch.device("cuda"); res["gpu"] = torch.cuda.get_device_name(0)
        res["gpu_vram_total_gb"] = torch.cuda.get_device_properties(0).total_memory / 1e9
        def sync(): torch.cuda.synchronize()
        n = 4096
        a = torch.randn(n, n, device=d); b = torch.randn(n, n, device=d)
        (a @ b); sync()
        def g():
            (a @ b); sync()
        res["gpu_sgemm_gflops_4096"] = 2 * n**3 / best(g, 5) / 1e9
        try:
            ah, bh = a.half(), b.half(); (ah @ bh); sync()
            def gh():
                (ah @ bh); sync()
            res["gpu_hgemm_gflops_4096"] = 2 * n**3 / best(gh, 5) / 1e9
            res["gpu_fp16_finite"] = bool(torch.isfinite(ah @ bh).all().item())
            del ah, bh
        except Exception as e:
            res["gpu_fp16_error"] = repr(e)
        del a, b
        v = torch.ones(1 << 29, dtype=torch.uint8, device=d)  # 512 MiB
        def c():
            v.clone(); sync()
        c(); res["gpu_copy_gb_per_s"] = (1 << 29) / best(c, 5) / 1e9
        f = torch.ones(1 << 27, device=d)  # 512 MiB float32
        def s():
            f.sum().item()
        s(); res["gpu_read_gb_per_s"] = (1 << 29) / best(s, 5) / 1e9
        del v, f
        Wg = torch.randn(1024, 256, device=d); xg = torch.randn(256, device=d)
        def small():
            for _ in range(2000): y = Wg @ xg
            sync()
        small(); res["gpu_small_matvec_us_per_call"] = best(small, 5) / 2000 * 1e6
        def small_sync():
            for _ in range(500): (Wg @ xg).argmax().item()
        small_sync(); res["gpu_small_matvec_roundtrip_us"] = best(small_sync, 5) / 500 * 1e6
    else:
        res["gpu"] = None
except Exception as e:  # torch missing or broken
    res["torch_error"] = repr(e)

os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(res, open(OUT, "w"), indent=2)
for k, v in res.items():
    print(f"{k:42s} {v:.3f}" if isinstance(v, float) else f"{k:42s} {v}")
