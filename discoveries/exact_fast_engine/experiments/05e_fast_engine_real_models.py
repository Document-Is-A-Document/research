"""EXP-05e: decoding speed of the TRAINED tiny models with the faster engine (implementations/tiny_infer_fast.py,
worker w8) next to the reference engine, on one thread, with a token-for-token equality check between engines.

  python experiments/05e_fast_engine_real_models.py "machine label" [name ...]
Models: every two-level checkpoint data/ckpt/<name>.pt that has results/exp04g_<name>.json (default: all found),
plus the full-softmax model d128L2_min18 if present. Out: results/exp05e_fast_engine_real_models.json
Protocol as EXP-05/05b: greedy, KV cache, 200 prompts of 16 test tokens, 112 new tokens, best of 5 (median also
stored). Run with nothing else on the machine.
"""
import glob, json, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tiny_infer as ti  # noqa: E402
import tiny_infer_fast as tf  # noqa: E402
from escape_lm import build_index, build_index_kn  # noqa: E402

machine = sys.argv[1] if len(sys.argv) > 1 else "unlabelled"
names = sys.argv[2:] or sorted(os.path.basename(p)[len("exp04g_"):-5] for p in glob.glob(os.path.join(ROOT, "results", "exp04g_*.json"))
                               if os.path.exists(os.path.join(ROOT, "data", "ckpt", os.path.basename(p)[len("exp04g_"):-5] + ".pt")))
train = np.load(os.path.join(ROOT, "data", "tok", "wt103_bpe8k_train.npy"))
test = np.load(os.path.join(ROOT, "data", "tok", "wt103_bpe8k_test.npy")).astype(np.int64)
PROMPT, NEW, NSEQ, REPS = 16, 112, 200, 5
starts = np.random.default_rng(0).integers(0, len(test) - 200, NSEQ)
out_path = os.path.join(ROOT, "results", "exp05e_fast_engine_real_models.json")
R = {"machine": machine, "threads": 1, "prompt_tokens": PROMPT, "new_tokens": NEW, "sequences": NSEQ, "reps": REPS, "models": {}}


def timeit(fn):
    ts, res = [], None
    for _ in range(REPS):
        t0 = time.perf_counter()
        res = [fn(test[s:s + PROMPT]) for s in starts]
        ts.append(time.perf_counter() - t0)
    return res, {"tok_per_s_best": NSEQ * NEW / min(ts), "tok_per_s_median": NSEQ * NEW / float(np.median(ts))}


# group the models by the index they need so each index is built once
groups = {}
for n in names:
    meta = json.load(open(os.path.join(ROOT, "results", f"exp04g_{n}.json")))
    if "test" not in meta:
        continue
    groups.setdefault((int(meta["index_tokens"]), int(meta["args"]["prior"]) == 2), []).append((n, meta))
for (n_index, kn), items in sorted(groups.items()):
    IDX = (build_index_kn if kn else build_index)(train[:n_index], 8192)
    E = tf.prepare_index_escape(*IDX)
    for n, meta in items:
        m = int(meta["args"]["m"])
        W, heads, ew, eb, a, off = ti.load_escape(torch.load(os.path.join(ROOT, "data", "ckpt", f"{n}.pt"), map_location="cpu"))
        FW = tf.prepare(W); SC = tf.prepare_screen(FW[0])
        ti.generate_escape(test[:PROMPT], 4, m, 0, *W, heads, ew, eb, a, off, *IDX)
        tf.generate_escape_fast(test[:PROMPT], 4, m, 0, *FW, heads, ew, eb, a, off, *E, *SC)
        row = {"kind": "two-level", "m": m, "d": int(meta["args"]["d"]), "L": int(meta["args"]["L"]),
               "test_bits_per_token": meta["test"]["bits_per_token"], "test_top1_exact": meta["test"]["top1_acc_exact_greedy"],
               "test_top1_head_only": meta["test"]["top1_acc_head_only_greedy"], "core_params": meta["core_params"]}
        outs = {}
        for mode, label in ((0, "exact_greedy"), (2, "head_only"), (1, "always_tail")):
            ro, to = timeit(lambda p: ti.generate_escape(p, NEW, m, mode, *W, heads, ew, eb, a, off, *IDX))
            rn, tn = timeit(lambda p: tf.generate_escape_fast(p, NEW, m, mode, *FW, heads, ew, eb, a, off, *E, *SC))
            same = all((x[0] == y[0]).all() for x, y in zip(ro, rn))
            outs[label] = [x[0] for x in rn]
            row[label] = {"reference_engine": to, "fast_engine": tn, "identical_tokens_between_engines": bool(same),
                          "tail_evaluations_per_new_token": sum(int(x[1]) for x in rn) / (NSEQ * NEW)}
        row["exact_equals_always_tail"] = bool(all((x == y).all() for x, y in zip(outs["exact_greedy"], outs["always_tail"])))
        row["head_only_sequences_identical_to_exact"] = float(np.mean([(x == y).all() for x, y in zip(outs["head_only"], outs["exact_greedy"])]))
        R["models"][n] = row
        print(n, {k: (round(v["fast_engine"]["tok_per_s_best"]), round(v["reference_engine"]["tok_per_s_best"]), v["identical_tokens_between_engines"])
                  for k, v in row.items() if isinstance(v, dict)}, flush=True)
        json.dump(R, open(out_path, "w"), indent=1)
    del IDX, E

# the full-softmax model with input memory (the baseline of EXP-05)
n = "d128L2_min18"
if os.path.exists(os.path.join(ROOT, "data", "ckpt", f"{n}.pt")):
    from ngram import KneserNey
    meta = json.load(open(os.path.join(ROOT, "results", f"exp04e_{n}.json")))
    W, heads = ti.load(torch.load(os.path.join(ROOT, "data", "ckpt", f"{n}.pt"), map_location="cpu"))
    kn = KneserNey(train, 4, 8192, keep_successors=True)
    S = (kn.succ[2][0], kn.succ[2][1], kn.succ[3][0], kn.succ[3][1], kn.succ[4][0], kn.succ[4][1], kn.top_unigrams)
    del kn
    FW = tf.prepare(W); SC = tf.prepare_screen(FW[0]); SF = tf.prepare_index(*S)
    ti.generate(test[:PROMPT], 4, 0, *W, heads, *S); ti.generate(test[:PROMPT], 4, 8, *W, heads, *S)
    tf.generate_fast(test[:PROMPT], 4, 0, *FW, heads, *SF, *SC); tf.generate_fast(test[:PROMPT], 4, 8, *FW, heads, *SF, *SC)
    tf.generate_fast(test[:PROMPT], 4, 0, *FW, heads, *SF, *tf.NO_SCREEN)
    row = {"kind": "full softmax + input memory", "test_bits_per_token": meta["test"]["bits_per_token"], "core_params": meta["core_params"]}
    for m, label in ((0, "full_softmax"), (64, "shortlist_64")):
        ro, to = timeit(lambda p: ti.generate(p, NEW, m, *W, heads, *S))
        rn, tn = timeit(lambda p: tf.generate_fast(p, NEW, m, *FW, heads, *SF, *SC))
        row[label] = {"reference_engine": to, "fast_engine": tn,
                      "identical_tokens_between_engines": bool(all((x == y).all() for x, y in zip(ro, rn)))}
        if m == 0:
            rn2, tn2 = timeit(lambda p: tf.generate_fast(p, NEW, 0, *FW, heads, *SF, *tf.NO_SCREEN))
            row[label]["fast_engine_without_int8_screen"] = tn2
    R["models"][n] = row
    print(n, row, flush=True)
json.dump(R, open(out_path, "w"), indent=1)
