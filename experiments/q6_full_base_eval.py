"""Task q6, condition a for the conventional alternative: the base full-softmax model (same core, no index), unchanged,
on every domain's evaluation set and on the original one.  Out: results/q6_full_base_eval.json"""
import json, os, sys
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import q6_common as qc  # noqa: E402

torch.set_num_threads(4)
model = qc.base_full()
Dt = qc.load_domain("ts")
R = {"machine": qc.MACHINE, "model": "data/ckpt/ts_q6_full.pt (full softmax d=128 L=2, 4e7 gradient tokens)"}
orig = qc.summarize(qc.evaluate(model, Dt["eval"]), Dt, False)
for dom in ("d1", "d2", "d3"):
    D = qc.load_domain(dom)
    R[dom] = {"domain_eval": qc.summarize(qc.evaluate(model, D["eval"]), D, False), "original_eval": orig}
    print(dom, R[dom]["domain_eval"]["bpb"], orig["bpb"], flush=True)
json.dump(R, open(os.path.join(qc.ROOT, "results", "q6_full_base_eval.json"), "w"), indent=1)
