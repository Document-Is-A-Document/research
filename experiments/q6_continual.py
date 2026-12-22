"""Task q6: three updates in a row (continual learning).  After each update the model is scored on ALL evaluation sets
(the original one and the three domains), to compare accumulation by writing with sequential fine-tuning.

  python experiments/q6_continual.py mode=write      [N=1e6 order=d1,d3,d2]      two-level model, text written to the index
  python experiments/q6_continual.py mode=write_tail                              count-tail model, index and tail written
  python experiments/q6_continual.py mode=ft_two  G=1e6 lr_d1=.. lr_d2=.. lr_d3=..  two-level model fine-tuned on each text in turn
  python experiments/q6_continual.py mode=ft_full G=1e6 lr_d1=.. lr_d2=.. lr_d3=..  full-softmax model fine-tuned in turn
Out: results/q6_continual_<mode>.json
"""
import json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import q6_common as qc  # noqa: E402
from q6_common import mw, tc, ROOT, V  # noqa: E402

A = dict(mode="write", N=1e6, G=1e6, order="d1,d3,d2", lr_d1=1e-3, lr_d2=1e-3, lr_d3=1e-3, threads=4, seed=0)
for kv in sys.argv[1:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(float(v)) if isinstance(A[k], (int, float)) else v
torch.set_num_threads(int(os.environ.get("Q6_THREADS", A["threads"]))); torch.manual_seed(int(A["seed"]))
N, G, mode = int(A["N"]), int(A["G"]), A["mode"]
order = A["order"].split(",")
DS = {k: qc.load_domain(k) for k in ("ts", "d1", "d2", "d3")}
TWO = mode != "ft_full"
if mode == "ft_full":
    model = qc.base_full()
else:
    IDX, CNT = qc.main_index()
    if mode == "write_tail":
        P = qc.main_pairs()
        model = qc.base_tail(IDX, mw.tail_table_from_pairs(P, qc.M_ + 1))
    else:
        model = qc.base_two_level(IDX)
    D = mw.DeltaIndex(IDX, CNT, V, qc.M_)
    left = np.asarray(np.load(os.path.join(tc.TOK, "ts_bpe8k_train.npy"), mmap_mode="r")[qc.N_INDEX - 3:qc.N_INDEX])


def score_all():
    r = {k: qc.summarize(qc.evaluate(model, d["eval"]), d, TWO)["bpb"] for k, d in DS.items()}
    print(r, flush=True)
    return r


R = {"args": A, "machine": qc.MACHINE, "stages": [{"after": "nothing (base model)", "bits_per_byte": score_all()}]}
out = os.path.join(ROOT, "results", f"q6_continual_{mode}.json")
for dom in order:
    new = np.ascontiguousarray(DS[dom]["added"][:N])
    t0, c0 = time.time(), time.process_time()
    st = {"after": f"+ {dom}", "tokens": N}
    if mode.startswith("write"):
        D.add(new, left_context=left)
        ovl = D.overlay()
        if mode == "write_tail":
            P = P + mw.bigram_pairs(new, V, left_context=left)
            model.set_memory(IDX, ovl, mw.tail_table_from_pairs(P, qc.M_ + 1))
        else:
            model.set_memory(IDX, ovl)
        left = new[-3:]
    else:
        st["finetune"] = qc.finetune(model, new, G, A[f"lr_{dom}"], seed=int(A["seed"]))
    st.update(update_wall_seconds=time.time() - t0, update_cpu_seconds=time.process_time() - c0, bits_per_byte=score_all())
    R["stages"].append(st)
    json.dump(R, open(out, "w"), indent=1)
print("done")
