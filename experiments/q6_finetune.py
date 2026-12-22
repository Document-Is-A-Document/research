"""Task q6, conditions d / e: gradient fine-tuning on the new text, with or without writing it to the memory.

  python experiments/q6_finetune.py NAME dom=d1 N=1e6 G=1e6 model=two mem=base lr=1e-3 [which=all seed=0 dev=0 threads=4]
    model=two   the base two-level model;  model=full  the same core with a full softmax (no index);
    model=tail  the two-level model with the count tail (q6_tail): index and tail table are written together
    mem=base         (d)  index untouched while training; scored with the base index, and also (same weights) with the
                          new text written to the index afterwards ("d_then_write")
    mem=added_split  (e)  the first 80% of the new text is written to the index, the model is fine-tuned on the last
                          20% (so no training position is inside the index it reads: the leak of M17), then the last
                          20% is written too and the model is scored
    mem=added_leaky       control: all the new text written, fine-tuning on the same text (the M17 leak, on purpose)
    which=scalars    only 6 numbers are trained: the prior scale, the 4 level offsets, the escape bias (two-level only)
    N: tokens of new text;  G: gradient tokens;  dev=1: score only on the dev slice (added[4.9e7 : 4.9e7 + 1e5]),
    used to choose the learning rate without touching an evaluation set.
Out: results/q6_ft_<NAME>.json
"""
import json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import q6_common as qc  # noqa: E402
from q6_common import mw, tc, ROOT, V  # noqa: E402

NAME = sys.argv[1]
A = dict(dom="d1", N=1e6, G=1e6, model="two", mem="base", lr=1e-3, which="all", seed=0, dev=0, threads=4, base="")
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(float(v)) if isinstance(A[k], (int, float)) else v
torch.set_num_threads(int(os.environ.get("Q6_THREADS", A["threads"])))
torch.manual_seed(int(A["seed"]))
N, G, TWO, TAIL = int(A["N"]), int(A["G"]), A["model"] in ("two", "tail"), A["model"] == "tail"
Dd, Dt = qc.load_domain(A["dom"]), qc.load_domain("ts")
new = np.ascontiguousarray(Dd["added"][:N])
DEV0 = 49_000_000
dev = np.ascontiguousarray(Dd["added"][DEV0:DEV0 + 100_000]).astype(np.int64)
assert N <= DEV0 or not int(A["dev"])
R = {"name": NAME, "args": A, "machine": qc.MACHINE}
out_path = os.path.join(ROOT, "results", f"q6_ft_{NAME}.json")
log = lambda *a: print(*a, flush=True)
t_all = time.time()
if TWO:
    IDX, CNT = qc.main_index()
    if TAIL:                                                  # count tail: its table is written together with the index
        P_all = qc.main_pairs()
        model = qc.base_tail(IDX, mw.tail_table_from_pairs(P_all, qc.M_ + 1), A["base"] or "q6_tail")
    else:
        model = qc.base_two_level(IDX, A["base"] or "q6_base")
    old_tail = np.asarray(np.load(os.path.join(tc.TOK, "ts_bpe8k_train.npy"), mmap_mode="r")[qc.N_INDEX - 3:qc.N_INDEX])
else:
    assert A["mem"] == "base" and A["which"] == "all"
    model = qc.base_full(A["base"] or "q6_full")


def write(D, a, b):
    global P_all
    t0, c0 = time.time(), time.process_time()
    left = old_tail if a == 0 else new[a - 3:a]
    D.add(new[a:b], left_context=left)
    ovl = D.overlay()
    if TAIL:
        P_all = P_all + mw.bigram_pairs(new[a:b], V, left_context=left)
        model.set_memory(IDX, ovl, mw.tail_table_from_pairs(P_all, qc.M_ + 1))
    else:
        model.set_memory(IDX, ovl)
    return {"tokens": b - a, "wall_seconds": time.time() - t0, "cpu_seconds": time.process_time() - c0}


def score(tag):
    if int(A["dev"]):
        E = qc.evaluate(model, dev)
        r = {"dev_bits_per_token": float(-E["lp"].mean() / qc.LN2)}
        log(tag, r)
        return r
    Ed, Et = qc.evaluate(model, Dd["eval"]), qc.evaluate(model, Dt["eval"])
    r = {"domain_eval": qc.summarize(Ed, Dd, TWO), "original_eval": qc.summarize(Et, Dt, TWO)}
    log(tag, "domain bpb %.4f  original bpb %.4f" % (r["domain_eval"]["bpb"], r["original_eval"]["bpb"]))
    return r


train = new
if A["mem"] == "added_split":
    cut = int(0.8 * N)
    D = mw.DeltaIndex(IDX, CNT, V, qc.M_)
    R["write_first_80pct"] = write(D, 0, cut)
    train = new[cut:]
    E = qc.evaluate(model, dev)
    R["before_finetune_dev_bits_per_token_with_80pct_memory"] = float(-E["lp"].mean() / qc.LN2)
elif A["mem"] == "added_leaky":
    D = mw.DeltaIndex(IDX, CNT, V, qc.M_)
    R["write_all"] = write(D, 0, N)
    E = qc.evaluate(model, dev)
    R["before_finetune_dev_bits_per_token_with_full_memory"] = float(-E["lp"].mean() / qc.LN2)
else:
    E = qc.evaluate(model, dev)
    R["before_finetune_dev_bits_per_token"] = float(-E["lp"].mean() / qc.LN2)
R["finetune"] = qc.finetune(model, train, G, A["lr"], seed=int(A["seed"]), which=A["which"], log=log)
R["finetune"]["text_tokens_sampled_from"] = int(len(train))
log("finetune", R["finetune"])
if A["mem"] == "added_split":
    R["write_last_20pct"] = write(D, cut, N)
    R["final"] = score("e (written + fine-tuned)")
elif A["mem"] == "added_leaky":
    R["final"] = score("leaky control")
else:
    R["final"] = score("d (fine-tuned, base memory)")
    if TWO and not int(A["dev"]):
        D = mw.DeltaIndex(IDX, CNT, V, qc.M_)
        R["write_after"] = write(D, 0, N)
        R["final_then_write"] = score("d then write")
if TWO:
    R["prior_scale_a"] = float(model.a.item()); R["prior_offsets_by_context_order_0_to_3"] = model.off.tolist()
R["total_wall_seconds"] = time.time() - t_all
json.dump(R, open(out_path, "w"), indent=1)
log("done", NAME, round(R["total_wall_seconds"]), "s")
