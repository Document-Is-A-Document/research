"""p9 diagnostic: would a lookup that tolerates one substituted token add useful candidates?

A pass starts right after a miss: the model's own token broke the match. If the model merely substituted one token and
then goes on as the stored text does, the tokens that follow TWO positions after the previous match are good
candidates. Skip store: for the n tokens before the context's last token (the last token is a wildcard), the tokens two
positions later in the store (RankedStore(..., ahead=2), queried on the context without its last token).
Measured teacher-forced on all 300 test prompts, next to the regular 16-candidate list (context + store).
Token statistics only.

  python experiments/p9h_skip_lookup_diag.py [model_name]
Out: results/p9h_skip_lookup_diag_<model>.json
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p9_common import ROOT, MAX_N, SUFFIX, load, store_tokens, dump, td     # noqa: E402

name = sys.argv[1] if len(sys.argv) > 1 else "SmolLM2-135M-Instruct"
G = load(name)
test, EOS, SEP = G["test"], G["eos"], G["sep"]
seq = store_tokens(G)
d = td.TreeDrafter(td.RankedStore(seq, SEP, max_n=MAX_N), eos=EOS)
dk = td.TreeDrafter(td.RankedStore(seq, SEP, max_n=MAX_N, ahead=2), eos=EOS, use_ctx=False)
tf = td.teacher_forced(d, test)
c = dict.fromkeys(["positions", "skip_first_right", "regular_absent", "absent_and_skip_first_right", "absent_and_skip_le4",
                   "absent_and_skip_le16", "regular_first_wrong", "first_wrong_and_skip_first_right", "after_a_miss",
                   "after_a_miss_skip_first_right", "after_a_miss_skip_first_right_and_regular_first_wrong",
                   "after_a_miss_regular_first_right"], 0)
for it, res in zip(test, tf):
    P, y = len(it["prompt"]), it["gen"]
    full = np.asarray(it["prompt"] + y, dtype=np.int64)
    dk.seq[:len(full)] = full
    for t in range(len(y)):
        toks = dk.cands(P + t - 1)[0].tolist()
        rk = toks.index(y[t]) if y[t] in toks else -1
        r, prev = res[t, 0], res[t, 10]
        c["positions"] += 1
        c["skip_first_right"] += rk == 0
        if r < 0:
            c["regular_absent"] += 1
            c["absent_and_skip_first_right"] += rk == 0
            c["absent_and_skip_le4"] += 0 <= rk < 4
            c["absent_and_skip_le16"] += rk >= 0
        if r != 0:
            c["regular_first_wrong"] += 1
            c["first_wrong_and_skip_first_right"] += rk == 0
        if prev != 0:                       # the previous token was not a first-candidate hit: where passes start
            c["after_a_miss"] += 1
            c["after_a_miss_skip_first_right"] += rk == 0
            c["after_a_miss_skip_first_right_and_regular_first_wrong"] += (rk == 0 and r != 0)
            c["after_a_miss_regular_first_right"] += r == 0
c = {k: int(v) for k, v in c.items()}
R = {"model": name, **G["store_info"], "note": "token statistics only; teacher-forced on all 300 test prompts", "counts": c,
     "skip_first_candidate_precision": c["skip_first_right"] / c["positions"],
     "of_positions_the_regular_list_misses": {"skip_first_right": c["absent_and_skip_first_right"] / c["regular_absent"],
                                              "skip_le4": c["absent_and_skip_le4"] / c["regular_absent"],
                                              "skip_le16": c["absent_and_skip_le16"] / c["regular_absent"]},
     "of_positions_where_the_regular_first_candidate_is_wrong": {"skip_first_right": c["first_wrong_and_skip_first_right"] / c["regular_first_wrong"]},
     "after_a_miss": {"skip_first_right": c["after_a_miss_skip_first_right"] / c["after_a_miss"],
                      "skip_first_right_and_regular_first_wrong": c["after_a_miss_skip_first_right_and_regular_first_wrong"] / c["after_a_miss"],
                      "regular_first_right": c["after_a_miss_regular_first_right"] / c["after_a_miss"]}}
dump(R, os.path.join(ROOT, "results", f"p9h_skip_lookup_diag_{name}{SUFFIX}.json"))
print({k: v for k, v in R.items() if k != "counts"})
