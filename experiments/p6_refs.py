"""p6: the published TinyStories models on the evaluation stories split by the duplicate flags, from the per-token
log-probabilities that experiments/p6_teacher.py stores (SPLIT=eval, layout story: each story scored from its start,
context = the story so far, which is 06b's protocol; tokens 2.. charged, bytes of the same stories).

  python experiments/p6_refs.py 1M:8 3M:8 28M:64        (MODEL:k of existing data/teacher/ts_gpt2c_<MODEL>_eval_k<k>_* files)
Out: results/p6_refs.json     groups: all_stories_contaminated, clean (dup = 0), strict (dup = 0 and near = 0), in_train_file
"""
import json, math, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations")); sys.path.insert(0, os.path.join(ROOT, "experiments"))
import tinystories_gpt2c as tg  # noqa: E402
import p6_teacher as pt  # noqa: E402

ev = tg.load_eval().astype(np.int64)
tgt, prev = ev[1:], ev[:-1]
is_sep = tgt == 0
rest = ~is_sep & ~(prev == 0)
story_of = tg.eval_story_of(ev)
nbytes = np.array([len(s.encode("utf-8")) for s in json.load(open(os.path.join(ROOT, "data", "tinystories", "eval_stories.json")))])
fl = json.load(open(os.path.join(ROOT, "results", "tinystories_eval_v1_flags.json")))
dup, near = np.array(fl["dup"], dtype=bool), np.array(fl["near"], dtype=bool)
groups = {"all_stories_contaminated": np.ones(len(dup), dtype=bool), "clean": ~dup, "strict": ~dup & ~near, "in_train_file": dup}
R = {"convention": "bits of story tokens 2.. / UTF-8 bytes of the same stories; context = the story so far (06b)", "models": {}}
for spec in sys.argv[1:]:
    m, k = spec.split(":")
    D = pt.open_teacher(pt.tag_of(m, "eval", 0, "story", int(k)))
    bits = -np.asarray(D["lpt"]).astype(np.float64) / math.log(2)
    assert not np.isnan(bits).any()
    t1 = np.asarray(D["ids"][:, 0]).astype(np.int64)
    R["models"][m] = {}
    for g, ms in groups.items():
        r = rest & ms[story_of]; nb = int(nbytes[ms].sum())
        R["models"][m][g] = {"stories": int(ms.sum()), "utf8_bytes": nb, "tokens_2_onward": int(r.sum()),
                             "bits_per_byte": float(bits[r].sum() / nb), "bits_per_token": float(bits[r].mean()),
                             "top1_over_compact_vocabulary": float((t1 == tgt)[r].mean())}
    print(m, {g: round(v["bits_per_byte"], 4) for g, v in R["models"][m].items()}, {g: round(v["bits_per_token"], 4) for g, v in R["models"][m].items()})
json.dump(R, open(os.path.join(ROOT, "results", "p6_refs.json"), "w"), indent=1)
