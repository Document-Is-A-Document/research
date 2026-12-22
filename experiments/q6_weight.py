"""Task q6: the write weight.  A text of 1e5..1e7 tokens written into a 2e8-token index is outvoted 20..2000 to 1
wherever its contexts also occur in the old text.  Here every count the written text contributes is multiplied by an
integer weight (DeltaIndex.overlay(weight)); weight 1 is condition b.  The whole sweep is reported for the domain's
evaluation set AND the original one (the weight buys new-domain bits with old-domain bits); nothing is selected on it.

  python experiments/q6_weight.py DOM [sizes=1e5,1e6,1e7] [weights=4,16,64,256,1024] [model=two|tail]
Out: results/q6_weight_<model>_<DOM>.json
"""
import json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import q6_common as qc  # noqa: E402
from q6_common import mw, tc, ROOT, V  # noqa: E402

DOM = sys.argv[1]
A = dict(sizes="1e5,1e6,1e7", weights="4,16,64,256,1024", model="two", threads=4)
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(v)
torch.set_num_threads(int(os.environ.get("Q6_THREADS", A["threads"])))
TAIL = A["model"] == "tail"
IDX, CNT = qc.main_index()
if TAIL:
    P_main = qc.main_pairs()
    model = qc.base_tail(IDX, mw.tail_table_from_pairs(P_main, qc.M_ + 1))
else:
    model = qc.base_two_level(IDX)
Dd, Dt = qc.load_domain(DOM), qc.load_domain("ts")
old_tail = np.asarray(np.load(os.path.join(tc.TOK, "ts_bpe8k_train.npy"), mmap_mode="r")[qc.N_INDEX - 3:qc.N_INDEX])
out = os.path.join(ROOT, "results", f"q6_weight_{A['model']}_{DOM}.json")
R = {"domain": DOM, "args": A, "machine": qc.MACHINE, "rows": []}
for N in [int(float(s)) for s in A["sizes"].split(",")]:
    new = np.ascontiguousarray(Dd["added"][:N])
    D = mw.DeltaIndex(IDX, CNT, V, qc.M_)
    D.add(new, left_context=old_tail)
    P_new = mw.bigram_pairs(new, V, left_context=old_tail) if TAIL else None
    for w in [int(x) for x in A["weights"].split(",")]:
        t0 = time.time()
        ovl = D.overlay(weight=w)
        if TAIL:
            model.set_memory(IDX, ovl, mw.tail_table_from_pairs(P_main + w * P_new, qc.M_ + 1))
        else:
            model.set_memory(IDX, ovl)
        tw = time.time() - t0
        rd = qc.summarize(qc.evaluate(model, Dd["eval"]), Dd)
        rt = qc.summarize(qc.evaluate(model, Dt["eval"]), Dt)
        R["rows"].append({"added_tokens": N, "weight": w, "domain_eval": rd, "original_eval": rt, "overlay_seconds": tw})
        print(N, "weight", w, "domain bpb %.4f original bpb %.4f in-list %.3f" % (rd["bpb"], rt["bpb"], rd["in_shortlist"]), flush=True)
        json.dump(R, open(out, "w"), indent=1)
print("done")
