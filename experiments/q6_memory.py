"""Task q6, conditions a / b / c: the base two-level model with its memory unchanged, with new text ADDED to the index
(delta overlay, no rebuild, no gradient step), and with the index REPLACED by an index of the new text only.

  python experiments/q6_memory.py DOM [sizes=1e5,1e6,1e7,5e7] [model=two|tail|cache] [base=...] [out=...]
     model=two    the base two-level model of 06d (neural tail)                       -> results/q6_memory_DOM.json
     model=tail   count tail (Kneser-Ney bigram), written / replaced with the index   -> results/q6_memory_tail_DOM.json
     model=cache  context cache of 16 slots in the head (escape_cache_lm), neural tail -> results/q6_memory_cache_DOM.json
DOM: d1 (TinyStoriesV2-GPT4), d2 (WikiText-103), d3 (TinyStories with invented names); see experiments/q6_domains.py.
After every change of memory the model is scored on the domain's evaluation set and on the ORIGINAL TinyStories
evaluation set (forgetting).  No weight changes anywhere in this script.  Timings here may be taken while other jobs
run; clean single-thread timings are in experiments/q6_timing.py.
Out: results/<out>.json
"""
import json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import q6_common as qc  # noqa: E402
from q6_common import mw, tc, ROOT, V  # noqa: E402
from escape_lm import build_index  # noqa: E402

DOM = sys.argv[1]
A = dict(sizes="1e5,1e6,1e7,5e7", base="", out="", threads=4, model="two")
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(v)
torch.set_num_threads(int(os.environ.get("Q6_THREADS", A["threads"])))
sizes = [int(float(s)) for s in A["sizes"].split(",")]
TAIL = A["model"] == "tail"                                   # count tail (written too) instead of the neural tail
CACHE = A["model"] == "cache"                                 # context cache in the head (escape_cache_lm), neural tail
A["base"] = A["base"] or {"tail": "q6_tail", "cache": "q6_cache", "two": "q6_base"}[A["model"]]
A["out"] = A["out"] or (f"q6_memory_{DOM}" if A["model"] == "two" else f"q6_memory_{A['model']}_{DOM}")
IDX, CNT = qc.main_index()
TAB_main = None
if TAIL:
    P_main = qc.main_pairs()
    TAB_main = mw.tail_table_from_pairs(P_main, qc.M_ + 1)
    model = qc.base_tail(IDX, TAB_main, A["base"])
elif CACHE:
    model = qc.base_cache(IDX, A["base"])
else:
    model = qc.base_two_level(IDX, A["base"])
Dd, Dt = qc.load_domain(DOM), qc.load_domain("ts")
added = Dd["added"]
old_tail = np.asarray(np.load(os.path.join(tc.TOK, "ts_bpe8k_train.npy"), mmap_mode="r")[qc.N_INDEX - 3:qc.N_INDEX])
out_path = os.path.join(ROOT, "results", A["out"] + ".json")
R = {"domain": DOM, "args": A, "machine": qc.MACHINE,
     "base_model": f"data/ckpt/ts_{A['base']}.pt (two-level d=128 L=2 m=64, 4e7 gradient tokens, "
                   f"{'Kneser-Ney bigram count tail' if TAIL else 'neural tail'}{', context cache of 16 slots in the head' if CACHE else ''})",
     "main_index_tokens": qc.N_INDEX, "added_text_available_tokens": int(len(added)), "runs": []}


def both(tag):
    t = time.time()
    Ed, Et = qc.evaluate(model, Dd["eval"]), qc.evaluate(model, Dt["eval"])
    r = {"domain_eval": qc.summarize(Ed, Dd), "original_eval": qc.summarize(Et, Dt), "eval_seconds": time.time() - t}
    print(tag, "domain bpb %.4f  original bpb %.4f  in-list %.3f" % (r["domain_eval"]["bpb"], r["original_eval"]["bpb"],
                                                                      r["domain_eval"]["in_shortlist"]), flush=True)
    return r, Ed["lp"]


ra, lp_a = both("a base")
R["a_base"] = ra
json.dump(R, open(out_path, "w"), indent=1)
for N in sizes:
    if N > len(added):
        print("skip", N, "only", len(added), "tokens available", flush=True)
        continue
    new = np.ascontiguousarray(added[:N])
    row = {"added_tokens": N}
    # ---- b: write the text into the memory
    D = mw.DeltaIndex(IDX, CNT, V, qc.M_)
    t0, c0 = time.time(), time.process_time()
    D.add(new, left_context=old_tail)
    t1, c1 = time.time(), time.process_time()
    ovl = D.overlay()
    t2, c2 = time.time(), time.process_time()
    if TAIL:
        P_new = mw.bigram_pairs(new, V, left_context=old_tail)
        t3 = time.time()
        TAB = mw.tail_table_from_pairs(P_main + P_new, qc.M_ + 1)
        t4, c4 = time.time(), time.process_time()
        qc.set_memory(model, IDX, ovl, TAB)
    else:
        qc.set_memory(model, IDX, ovl)
    rb, _ = both(f"b add {N:.0e}")
    row["b_added"] = {**rb, "write_wall_seconds": t2 - t0, "write_cpu_seconds": c2 - c0, "count_4grams_wall_seconds": t1 - t0,
                      "build_overlay_wall_seconds": t2 - t1, "delta": D.stats, "timing_note": "other jobs may have been running"}
    if TAIL:
        row["b_added"].update(tail_count_bigrams_wall_seconds=t3 - t2, tail_table_rebuild_wall_seconds=t4 - t3,
                              write_incl_tail_wall_seconds=t4 - t0, write_incl_tail_cpu_seconds=c4 - c0)
    # ---- exact reversal: forget the text, the base outputs must come back bit for bit
    if N <= 10_000_000:
        D.remove(new, left_context=old_tail)
        uni, uls, OV = D.overlay()
        assert all(len(a) == 0 for a in OV) and np.array_equal(uni, IDX[9]) and np.array_equal(uls, IDX[10])
        qc.set_memory(model, IDX, (uni, uls, OV), mw.tail_table_from_pairs(P_main + P_new - P_new, qc.M_ + 1) if TAIL else None)
        lp_back = qc.evaluate(model, Dd["eval"])["lp"]
        row["b_added"]["after_remove_outputs_identical_to_base"] = bool(np.array_equal(lp_back, lp_a))
        print("remove -> identical to base:", row["b_added"]["after_remove_outputs_identical_to_base"], flush=True)
    del D, ovl
    # ---- c: replace the memory by an index of the new text only
    t0, c0 = time.time(), time.process_time()
    IDXc = build_index(new, V)
    qc.set_memory(model, IDXc, None, mw.tail_table_from_pairs(mw.bigram_pairs(new, V), qc.M_ + 1) if TAIL else None)
    tb, cb = time.time() - t0, time.process_time() - c0
    rc, _ = both(f"c replace {N:.0e}")
    row["c_replaced"] = {**rc, "build_wall_seconds": tb, "build_cpu_seconds": cb, "index_bytes": int(sum(a.nbytes for a in IDXc)),
                         "unigram_fill_tokens": int(len(IDXc[9]))}
    del IDXc
    qc.set_memory(model, IDX, None, TAB_main)
    R["runs"].append(row)
    json.dump(R, open(out_path, "w"), indent=1)
print("done", flush=True)
