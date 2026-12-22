"""Task q6: two memories read by one network, chosen by what predicted the last tokens well.

Writing new text INTO a large old index dilutes it (new counts are outvoted wherever the context also occurs in the old
text); REPLACING the index forgets the old text.  Here the old memory and a memory of the new text alone are both kept,
the SAME network reads each of them (only the head is evaluated twice; the core runs once), and the two predictive
distributions are mixed with weights proportional to exp(decayed sum of their past log-probabilities):
    w_k(t) ~ exp( sum_{s<t} g^(t-1-s) log P_k(x_s) ),  g = 1 - 1/W,     P(x_t) = sum_k w_k(t) P_k(x_t)
(a causal, proper mixture; "fixed-share"-style model averaging, nothing new).  W = 64 tokens is fixed in advance;
16 and 256 are reported as sensitivity.  No gradient step, no weight change, exactly reversible.

Scored on a MIXED stream: original evaluation stories and pieces of the domain's evaluation text alternating
(stories for D1/D3, 256-token pieces for D2), so that a model has to be good on both kinds of text at once.

  python experiments/q6_switch.py DOM [sizes=1e6,1e7] [model=two|tail]
Out: results/q6_switch_<model>_<DOM>.json  (bits per token on each kind of text; lower is better)
"""
import json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import q6_common as qc  # noqa: E402
from q6_common import mw, tc, ROOT, V, SEP  # noqa: E402
from escape_lm import build_index  # noqa: E402

DOM = sys.argv[1]
A = dict(sizes="1e6,1e7", model="two", threads=4, W=64)
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(v)
torch.set_num_threads(int(os.environ.get("Q6_THREADS", A["threads"])))
TAIL = A["model"] == "tail"
IDX, CNT = qc.main_index()
P_main = TAB_main = None
if TAIL:
    P_main = qc.main_pairs()
    TAB_main = mw.tail_table_from_pairs(P_main, qc.M_ + 1)
    model = qc.base_tail(IDX, TAB_main)
else:
    model = qc.base_two_level(IDX)
Dd, Dt = qc.load_domain(DOM), qc.load_domain("ts")
old_tail = np.asarray(np.load(os.path.join(tc.TOK, "ts_bpe8k_train.npy"), mmap_mode="r")[qc.N_INDEX - 3:qc.N_INDEX])


def pieces(arr, stories):
    """token pieces of an evaluation stream, each ending with a separator."""
    arr = np.asarray(arr)
    if stories:
        cut = np.flatnonzero(arr == SEP)
        return [arr[a + 1:b + 1] for a, b in zip(cut[:-1], cut[1:])]
    return [np.r_[arr[i:i + 256], SEP] for i in range(0, len(arr) - 255, 256)]


pt, pd = pieces(Dt["eval"], True), pieces(Dd["eval"], Dd["kind"] == "stories")
n = min(len(pt), len(pd))
stream, src = [np.array([SEP])], [np.array([0])]
for i in range(n):
    stream += [pt[i], pd[i]]; src += [np.zeros(len(pt[i]), dtype=np.int64), np.ones(len(pd[i]), dtype=np.int64)]
stream, src = np.concatenate(stream).astype(np.int64), np.concatenate(src)
tg, sr = stream[1:], src[1:]
keep = tg != SEP                                             # separators are not charged
m0, m1 = keep & (sr == 0), keep & (sr == 1)
LN2 = np.log(2)


def bits(lp):
    b = -lp / LN2
    return {"original_text": float(b[m0].mean()), "domain_text": float(b[m1].mean()), "both": float(b[keep].mean())}


mix = mw.mix_memories


R = {"domain": DOM, "args": A, "machine": qc.MACHINE,
     "stream": {"tokens": int(len(stream)), "pieces_of_each_kind": n, "original_tokens_charged": int(m0.sum()), "domain_tokens_charged": int(m1.sum())},
     "rows": []}
out_path = os.path.join(ROOT, "results", f"q6_switch_{A['model']}_{DOM}.json")
qc.set_memory(model, IDX, None, TAB_main)
lp_old = qc.evaluate(model, stream)["lp"]
R["old_memory_only"] = bits(lp_old)
print("old memory", R["old_memory_only"], flush=True)
for N in [int(float(s)) for s in A["sizes"].split(",")]:
    new = np.ascontiguousarray(Dd["added"][:N])
    D = mw.DeltaIndex(IDX, CNT, V, qc.M_)
    D.add(new, left_context=old_tail)
    P_new = mw.bigram_pairs(new, V, left_context=old_tail) if TAIL else None
    qc.set_memory(model, IDX, D.overlay(), mw.tail_table_from_pairs(P_main + P_new, qc.M_ + 1) if TAIL else None)
    lp_add = qc.evaluate(model, stream)["lp"]
    del D
    qc.set_memory(model, build_index(new, V), None, mw.tail_table_from_pairs(mw.bigram_pairs(new, V), qc.M_ + 1) if TAIL else None)
    lp_new = qc.evaluate(model, stream)["lp"]
    W = int(A["W"])
    row = {"added_tokens": N, "written_into_old_memory_b": bits(lp_add), "new_memory_only_c": bits(lp_new),
           f"mixture_old_and_new_W{W}": bits(mix([lp_old, lp_new], W)),
           "sensitivity": {f"mixture_W{w}": bits(mix([lp_old, lp_new], w)) for w in (16, 256)},
           f"hard_switch_W{W}": bits(mix([lp_old, lp_new], W, hard=True)),
           f"mixture_old_added_new_W{W}": bits(mix([lp_old, lp_add, lp_new], W)),
           "oracle_best_memory_per_kind_of_text": {"original_text": min(bits(lp_old)["original_text"], bits(lp_new)["original_text"]),
                                                   "domain_text": min(bits(lp_old)["domain_text"], bits(lp_new)["domain_text"])}}
    print(N, {k: v for k, v in row.items() if k != "sensitivity"}, flush=True)
    R["rows"].append(row)
    json.dump(R, open(out_path, "w"), indent=1)
print("done")
