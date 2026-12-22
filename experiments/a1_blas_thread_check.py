"""Worker a1, item 3 (audit finding 3, "thread count for EXP-05 is unverified"): does the reference engine's
full-softmax decoder use more than one thread when no thread limit is set, as in EXP-05?

  python experiments/a1_blas_thread_check.py limit|nolimit|omp1 [full=a1_d128L2_dense_g80]
The reference engine computes the vocabulary product with np.dot inside numba, i.e. a BLAS call. EXP-05 set no
thread limit and wrote "threads": 1 as a constant. This script runs the same decoder (greedy, 200 prompts of 16
test tokens, 112 new tokens, 3 repetitions) with every thread limit set to 1 ("limit"), with the environment
untouched ("nolimit"), or with only OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 as the project's later queue scripts set
("omp1"); not pinned. It reports from inside the process: wall time, CPU time of the
whole process, CPU time / wall time, and how many OS threads consumed CPU. Run the two modes one after the
other on an idle machine. Out: one JSON line (collected in results/a1_blas_thread_check.json by the caller).
Timings are of the machine this runs on: cloud CPU child container, not target hardware.
"""
import os, sys
MODE = sys.argv[1]
if MODE == "limit":
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[_v] = "1"
elif MODE == "omp1":                                          # what the later queue scripts of the project set
    for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.pop(_v, None)
    os.environ["OMP_NUM_THREADS"] = "1"; os.environ["NUMBA_NUM_THREADS"] = "1"
import json, time                                             # noqa: E402
import numpy as np                                            # noqa: E402
import torch                                                  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tiny_infer as ti                                       # noqa: E402

name = "a1_d128L2_dense_g80"
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    if k == "full":
        name = v
W, heads = ti.load(torch.load(os.path.join(ROOT, "data", "ckpt", f"{name}.pt"), map_location="cpu"))
test = np.load(os.path.join(ROOT, "data", "tok", "wt103_bpe8k_test.npy")).astype(np.int64)
e = np.zeros(1, dtype=np.uint64); z = np.zeros(1, dtype=np.int32)
S0 = (e, z, e, z, e, z, np.zeros(1, dtype=np.int32))          # no shortlist index is needed for m = 0
PROMPT, NEW, NSEQ, REPS = 16, 112, 200, 3
starts = np.random.default_rng(0).integers(0, len(test) - 200, NSEQ)
prompts = [np.ascontiguousarray(test[s:s + PROMPT]) for s in starts]
ti.generate(prompts[0], 4, 0, *W, heads, *S0)                 # compile


def thread_cpu():
    out, tck = {}, os.sysconf("SC_CLK_TCK")
    for tid in os.listdir("/proc/self/task"):
        try:
            f = open(f"/proc/self/task/{tid}/stat").read().rsplit(")", 1)[1].split()
            out[int(tid)] = (int(f[11]) + int(f[12])) / tck
        except OSError:
            pass
    return out


th0, c0 = thread_cpu(), time.process_time()
secs = []
for _ in range(REPS):
    t0 = time.perf_counter()
    for p in prompts:
        ti.generate(p, NEW, 0, *W, heads, *S0)
    secs.append(time.perf_counter() - t0)
cpu = time.process_time() - c0
th1 = thread_cpu()
used = sorted((th1[t] - th0.get(t, 0.0) for t in th1), reverse=True)
print(json.dumps({"mode": MODE, "run": name,
                  "env": {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")},
                  "cpu_affinity": sorted(os.sched_getaffinity(0)), "os_threads_in_process": len(th1),
                  "os_threads_that_used_more_than_1pct_of_the_cpu_time": int(sum(u > 0.01 * cpu for u in used)),
                  "cpu_seconds_per_thread_top4": [round(u, 2) for u in used[:4]],
                  "wall_seconds": round(sum(secs), 3), "process_cpu_seconds": round(cpu, 3), "process_cpu_over_wall": round(cpu / sum(secs), 3),
                  "tokens_per_s_best_of_3": round(NSEQ * NEW / min(secs)), "tokens_per_s_median_of_3": round(NSEQ * NEW / float(np.median(secs))),
                  "loadavg_1min_after": round(os.getloadavg()[0], 2),
                  "machine": "cloud CPU child container (4 vCPU, worker a1), not target hardware"}))
