"""EXP-q2b2 (worker q2): successor index of a given order with the memory-lean builder (bigvocab.build_index_lean,
array-for-array equal to the builder that goes through ngram.KneserNey; tested). Used for the order-5 indexes of the
phrase vocabularies, whose Kneser-Ney based build does not fit beside anything else in 15 GB.

  python experiments/q2b2_index_lean.py NAME ORDER
Out: data/idx/q2_<NAME>_o<ORDER>/, and the entry index[ORDER] of results/expq2_kn_<NAME>.json
"""
import json, os, resource, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import bigvocab as bv  # noqa: E402
import q2_common as qc  # noqa: E402

NAME, order = sys.argv[1], int(sys.argv[2])
M = qc.meta(NAME)
tr = qc.stream(NAME, "index")
t0 = time.time()
IDX = bv.build_index_lean(tr, M["vocab"], order)
bv.save_index(qc.index_dir(NAME, order), IDX)
b = IDX[3]
out_path = os.path.join(ROOT, "results", f"expq2_kn_{NAME}.json")
R = json.load(open(out_path)) if os.path.exists(out_path) else {"name": NAME, "vocab": M["vocab"], "index_tokens": len(tr), "kn": {}, "index": {},
                                                                 "note": "no count-only baseline was run for this vocabulary"}
R["index"][str(order)] = {"order": order, "builder": "bigvocab.build_index_lean", "index_bytes": bv.index_nbytes(IDX),
                          "bytes_per_index_token": bv.index_nbytes(IDX) / len(tr),
                          "bytes_per_index_text_byte": bv.index_nbytes(IDX) / M["index"]["utf8_bytes_story_text"],
                          "successor_entries_by_context_length": [int(b[i + 1] - b[i]) for i in range(len(b) - 1)],
                          "tokens_in_unigram_list": int(len(IDX[4])), "seconds": time.time() - t0,
                          "peak_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6}
print(R["index"][str(order)], flush=True)
json.dump(R, open(out_path, "w"), indent=1)
