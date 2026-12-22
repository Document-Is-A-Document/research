"""Task q6: clean timings of the write-to-memory path.  Run on an idle machine; everything here is ONE thread.

  python experiments/q6_timing.py [doms=d1,d2,d3] [sizes=1e5,1e6,1e7,5e7] [reps=5]
For each domain and size of added text:
  write   wall and CPU seconds of DeltaIndex.add (count the 4-grams of the new text) and .overlay() (merge with the
          main index), best of 2; size of the delta state and of the overlay
  lookup  nanoseconds per position of the candidate lookup (3 context lengths, m=64) over the domain's evaluation
          stream and over the original evaluation stream: unchanged escape_lm._one on the main index against the
          overlay-aware lookup on main + overlay; best of `reps`, interleaved; share of context lookups answered by
          the overlay
Out: results/q6_timing.json.  Timings: cloud CPU child container, not target hardware.
"""
import json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import q6_common as qc  # noqa: E402
from q6_common import mw, tc, ROOT, V  # noqa: E402

A = dict(doms="d1,d2,d3", sizes="1e5,1e6,1e7,5e7", reps=5)
for kv in sys.argv[1:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(v)
IDX, CNT = qc.main_index()
old_tail = np.asarray(np.load(os.path.join(tc.TOK, "ts_bpe8k_train.npy"), mmap_mode="r")[qc.N_INDEX - 3:qc.N_INDEX])
ts_eval = qc.load_domain("ts")["eval"]
R = {"machine": qc.MACHINE + ", 1 thread", "args": A, "main_index_bytes": int(sum(a.nbytes for a in IDX)),
     "main_index_count_bytes": int(sum(a.nbytes for a in CNT.values())), "rows": []}
ref = json.load(open(os.path.join(ROOT, "results", "q6_main_index.json")))
R["full_rebuild_seconds_of_the_main_index_alone_for_reference"] = ref["build_seconds"]
# warm up the compiled functions
mw.stream_shortlists(ts_eval[:2000], qc.M_, V, *IDX)
mw.stream_shortlists_ov(ts_eval[:2000], qc.M_, V, *IDX, *mw.empty_overlay())


def best(f, reps):
    b = 1e99
    for _ in range(reps):
        t = time.perf_counter(); r = f(); b = min(b, time.perf_counter() - t)
    return b, r


for dom in A["doms"].split(","):
    Dd = qc.load_domain(dom)
    for N in [int(float(s)) for s in A["sizes"].split(",")]:
        if N > len(Dd["added"]):
            continue
        new = np.ascontiguousarray(Dd["added"][:N])
        w = []
        for rep in range(2):
            D = mw.DeltaIndex(IDX, CNT, V, qc.M_)
            t0, c0 = time.perf_counter(), time.process_time()
            D.add(new, left_context=old_tail)
            t1, c1 = time.perf_counter(), time.process_time()
            uni, uls, OV = D.overlay()
            t2, c2 = time.perf_counter(), time.process_time()
            w.append((t2 - t0, c2 - c0, t1 - t0, t2 - t1))
        w = min(w)
        row = {"domain": dom, "added_tokens": N, "write_wall_seconds": w[0], "write_cpu_seconds": w[1],
               "count_4grams_wall_seconds": w[2], "build_overlay_wall_seconds": w[3],
               "write_tokens_per_second": N / w[0], "delta": D.stats, "lookup": {}}
        for name, stream in (("domain_eval", Dd["eval"]), ("original_eval", ts_eval)):
            x = np.ascontiguousarray(stream[:300_000])
            tm, to = 1e99, 1e99
            for _ in range(int(A["reps"])):
                a, r0 = best(lambda: mw.stream_shortlists(x, qc.M_, V, *IDX), 1)
                b, (r1, hits) = best(lambda: mw.stream_shortlists_ov(x, qc.M_, V, *IDX[:9], uni, uls, *OV), 1)
                tm, to = min(tm, a), min(to, b)
            n = len(x) - 3
            row["lookup"][name] = {"positions": n, "ns_per_position_main_index": tm / n * 1e9, "ns_per_position_main_plus_overlay": to / n * 1e9,
                                   "overhead_ns_per_position": (to - tm) / n * 1e9, "ratio": to / tm,
                                   "share_of_context_lookups_answered_by_overlay": hits / (3 * n)}
        print(row, flush=True)
        R["rows"].append(row)
        json.dump(R, open(os.path.join(ROOT, "results", "q6_timing.json"), "w"), indent=1)
        del D, uni, uls, OV
print("done")
