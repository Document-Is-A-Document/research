"""Worker b1: exploratory engine timing with RANDOM weights (structure only: the speed of the core does not depend on
the weight values; the tail rate of a trained model does, so the tail is timed separately as never / always).
Interleaved rounds, one pinned thread. Superseded by experiments/b1_timing.py on trained models.

  [FLAG=path NS=40 ROUNDS=5] python experiments/b1_idle_speed.py [name,name,...]
  FLAG: after building and compiling everything the script writes FLAG.ready and waits for FLAG.go, so that other
  jobs can be paused only for the timed section.
Out: a table on stdout (kept in results/b1_idle_speed_random_weights.txt). Cloud CPU timings, not target hardware.
"""
import os, sys, time, json
for v in ("OMP_NUM_THREADS", "NUMBA_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[v] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "implementations"))
import numpy as np, torch, psutil
torch.set_num_threads(1)
os.sched_setaffinity(0, {sorted(os.sched_getaffinity(0))[-1]})
import tinystories_common as tc, b1_common as bc, lookup_lm as ll, lookup_infer as li, tiny_infer as ti, tiny_infer_fast as tf, tiny_infer_forced as tfo
from escape_lm import Head
V = 8192; T = 128; m = 64
IDX = bc.shared_index(200_000_000, V)
E = tf.prepare_index_escape(*IDX)
ev = tc.load_eval().astype(np.int64)
NS = int(os.environ.get("NS", "40")); ROUNDS = int(os.environ.get("ROUNDS", "5"))
seqs = [np.ascontiguousarray(ev[s:s + 128]) for s in range(1000, 1000 + NS * 500, 500)]
X = torch.from_numpy(np.stack(seqs[:16]))
cfgs = {"dense128": (128, "", {}), "dense256": (256, "", {}),
        "ff32": (256, "ff", dict(C=32)), "ff64": (256, "ff", dict(C=64)), "ff128h512": (256, "ff", dict(C=128, Ch=512)),
        "ff+att32": (256, "ff+att", dict(C=32)), "ff+att64": (256, "ff+att", dict(C=64)), "ff64h256+att64": (256, "ff+att", dict(C=64, Ch=256)),
        "ffadd32+att32": (256, "ffadd+att", dict(C=32)), "ffadd64+att64": (256, "ffadd+att", dict(C=64)),
        "ffadd128+att64": (256, "ffadd+att", dict(C=128, Catt=64)), "ffadd128+att128": (256, "ffadd+att", dict(C=128)),
        "ffpair64+att64": (256, "ffpair+att", dict(C=64)), "ffadd256+att64": (256, "ffadd+att", dict(C=256, Catt=64)),
        "d512:ff+att32": (512, "ff+att", dict(C=32)), "d512:ffadd64+att64": (512, "ffadd+att", dict(C=64)),
        "d512:ffadd128+att64": (512, "ffadd+att", dict(C=128, Catt=64)), "dense384": (384, "", {}), "dense192": (192, "", {})}
want = sys.argv[1].split(",") if len(sys.argv) > 1 and sys.argv[1] else list(cfgs)
F = {}; INFO = {}
for name in want:
    d, spec, kw = cfgs[name]
    torch.manual_seed(0)
    model = Head(V, d, 2, T, m, IDX, 0, True)
    if spec:
        ll.convert(model.lm, ll.parse_spec(spec, **kw))
        model.train()
        with torch.no_grad(): model.lm.hidden(X)
    model.eval()
    if spec: ll.deploy(model, 8)
    LW, heads, ew, eb, a_, off, info = li.export(model, 8)
    SC = tf.prepare_screen(LW[0])
    INFO[name] = info
    for tail in (2, 1):
        F[(name, "lut", tail)] = (lambda q, LW=LW, heads=heads, ew=ew, eb=eb, a_=a_, off=off, SC=SC, tail=tail: li.decode_lut(q, 16, 0, 1, m, tail, *LW, heads, ew, eb, a_, off, *E, *SC, 0))
    if not spec:
        W, heads, ew, eb, a_, off = ti.load_escape(model.state_dict())
        FW = tf.prepare(W); SC = tf.prepare_screen(FW[0])
        for tail in (2, 1):
            F[(name, "tf", tail)] = (lambda q, FW=FW, heads=heads, ew=ew, eb=eb, a_=a_, off=off, SC=SC, tail=tail: tfo.forced_escape_fast(q, 16, m, tail, *FW, heads, ew, eb, a_, off, *E, *SC))
keys = list(F)
for k in keys: F[k](seqs[0])
secs = {k: [] for k in keys}
flag = os.environ.get("FLAG")
if flag:
    open(flag + ".ready", "w").write("ready")
    while not os.path.exists(flag + ".go"):
        time.sleep(0.2)
    time.sleep(1.0)
c = psutil.cpu_times(); b0 = sum(c) - c.idle - c.iowait; w0 = time.perf_counter()
for r in range(ROUNDS):
    for k in keys[r % len(keys):] + keys[:r % len(keys)]:
        t0 = time.perf_counter()
        for q in seqs: F[k](q)
        secs[k].append(time.perf_counter() - t0)
c = psutil.cpu_times(); busy = (sum(c) - c.idle - c.iowait - b0) / (time.perf_counter() - w0)
print("system busy CPUs during timing:", round(busy, 2), "load", os.getloadavg())
npos = len(seqs) * 127; ndec = len(seqs) * 112
print(f"{'config':22s} {'engine':4s} {'us/pos no tail (med, best)':>26s} {'us per tail eval':>16s}   tables MB / rows KB per token / dense MB")
for name in want:
    for eng in ("tf", "lut"):
        if (name, eng, 2) not in secs: continue
        a = np.array(secs[(name, eng, 2)]); b = np.array(secs[(name, eng, 1)])
        info = INFO[name]
        print(f"{name:22s} {eng:4s} {1e6*np.median(a)/npos:12.2f} {1e6*a.min()/npos:12.2f} {1e6*(np.median(b)-np.median(a))/ndec:16.1f}   {info['table_bytes']/1e6:.2f} / {info['rows_bytes_touched_per_token']/1e3:.0f} / {info['dense_weight_bytes']/1e6:.2f}")
