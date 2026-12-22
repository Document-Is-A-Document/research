"""EXP-05d (same-session comparison): all decoders of EXP-04j timed in ONE process, interleaved over ROUNDS rounds,
so that drift of the shared cloud machine hits every config alike (separate runs of 05d differed by 15-30% on the
identical computation). Single thread, KV cache, 16-token prompt, 112 new tokens, 200 test prompts (as 05b / 05d).

  python experiments/05d_same_session.py [machine_label] [rounds=7]
In : data/ckpt/{neural64_ref,tail_uni64,tail_bi64,tail_bi256,tail_bi64_fixedmass}.pt     Out: results/exp05d_same_session.json
Reports best and median seconds over the rounds for each config.
"""
import json, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tiny_infer as ti  # noqa: E402
import tiny_infer_tail as tt  # noqa: E402
from escape_tail_lm import build_index, build_tail_table  # noqa: E402

machine = sys.argv[1] if len(sys.argv) > 1 else "unlabelled"
ROUNDS = int(sys.argv[2]) if len(sys.argv) > 2 else 7
ld = lambda n: ti.load_escape(torch.load(os.path.join(ROOT, "data", "ckpt", f"{n}.pt"), map_location="cpu"))
meta = json.load(open(os.path.join(ROOT, "results", "exp04j_tail_bi64.json")))
train = np.load(os.path.join(ROOT, "data", "tok", "wt103_bpe8k_train.npy"))[:meta["index_tokens"]]
test = np.load(os.path.join(ROOT, "data", "tok", "wt103_bpe8k_test.npy")).astype(np.int64)
V = meta["vocab"]
UNI = build_tail_table(train, V, "unigram", 257); BI = build_tail_table(train, V, "bigram", 257)
IDX = build_index(train, V)
del train
PROMPT, NEW, NSEQ = 16, 112, 200
starts = np.random.default_rng(0).integers(0, len(test) - 200, NSEQ)


def esc(name, m, mode):
    W, heads, ew, eb, a, off = ld(name)
    return lambda s: ti.generate_escape(test[s:s + PROMPT], NEW, m, mode, *W, heads, ew, eb, a, off, *IDX)[0]


def tail(name, m, mode, TAB):
    W, heads, ew, eb, a, off = ld(name)
    return lambda s: tt.generate_tail(test[s:s + PROMPT], NEW, m, mode, *W, heads, ew, eb, a, off, *IDX, *TAB)[0]


cfg = {"neural_tail_m64_exact_tail_on_demand": esc("neural64_ref", 64, 0),
       "neural_tail_m64_always_full_vocab": esc("neural64_ref", 64, 1),
       "neural_tail_m64_head_only_approx": esc("neural64_ref", 64, 2),
       "unigram_tail_m64_exact": tail("tail_uni64", 64, 0, UNI),
       "bigram_tail_m64_exact": tail("tail_bi64", 64, 0, BI),
       "count_tail_m64_head_only_approx": tail("tail_bi64", 64, 2, BI),
       "bigram_tail_m64_fixed_mass_exact": tail("tail_bi64_fixedmass", 64, 1, BI),
       "bigram_tail_m256_exact": tail("tail_bi256", 256, 0, BI),
       "count_tail_m256_head_only_approx": tail("tail_bi256", 256, 2, BI)}
for fn in cfg.values():
    fn(starts[0])                                           # compile / warm up
secs = {k: [] for k in cfg}
for r in range(ROUNDS):
    for k, fn in cfg.items():
        t0 = time.perf_counter()
        for s in starts:
            fn(s)
        secs[k].append(time.perf_counter() - t0)
    print("round", r, {k: round(NSEQ * NEW / v[-1]) for k, v in secs.items()}, flush=True)
R = {"machine": machine, "threads": 1, "rounds": ROUNDS, "prompt_tokens": PROMPT, "new_tokens": NEW, "sequences": NSEQ, "configs": {}}
for k, v in secs.items():
    R["configs"][k] = {"seconds_all_rounds": v, "new_tokens_per_s_best": NSEQ * NEW / min(v), "new_tokens_per_s_median": NSEQ * NEW / float(np.median(v))}
c = R["configs"]
for key in ("best", "median"):
    f = lambda a, b: c[a][f"new_tokens_per_s_{key}"] / c[b][f"new_tokens_per_s_{key}"]
    R[f"ratios_{key}"] = {
        "bigram_tail_m64_exact / neural_tail_m64_exact": f("bigram_tail_m64_exact", "neural_tail_m64_exact_tail_on_demand"),
        "unigram_tail_m64_exact / neural_tail_m64_exact": f("unigram_tail_m64_exact", "neural_tail_m64_exact_tail_on_demand"),
        "bigram_tail_m64_exact / neural_tail_m64_head_only": f("bigram_tail_m64_exact", "neural_tail_m64_head_only_approx"),
        "unigram_tail_m64_exact / neural_tail_m64_head_only": f("unigram_tail_m64_exact", "neural_tail_m64_head_only_approx"),
        "bigram_tail_m64_exact / count_tail_m64_head_only": f("bigram_tail_m64_exact", "count_tail_m64_head_only_approx"),
        "bigram_tail_m64_exact / neural_tail_m64_always_full_vocab": f("bigram_tail_m64_exact", "neural_tail_m64_always_full_vocab"),
        "bigram_tail_m256_exact / count_tail_m256_head_only": f("bigram_tail_m256_exact", "count_tail_m256_head_only_approx"),
        "bigram_tail_m256_exact / bigram_tail_m64_exact": f("bigram_tail_m256_exact", "bigram_tail_m64_exact")}
print(json.dumps({k: v for k, v in R.items() if k != "configs"}, indent=1))
print({k: (round(v["new_tokens_per_s_best"]), round(v["new_tokens_per_s_median"])) for k, v in c.items()})
json.dump(R, open(os.path.join(ROOT, "results", "exp05d_same_session.json"), "w"), indent=1)
