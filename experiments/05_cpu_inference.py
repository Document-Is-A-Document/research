"""EXP-05 (objective O1, nodes C1/E3/G2): measured single-stream CPU tokens/s of a tiny core + hashed-memory LM,
with the full vocabulary projection and with an n-gram-successor shortlist, quality stated beside it.

  python experiments/05_cpu_inference.py NAME [machine_label]
In : data/ckpt/NAME.pt and results/exp04e_NAME.json (from 04e), data/tok/wt103_bpe8k_*.npy
Out: results/exp05_cpu_inference_NAME.json
Timing is single-thread, greedy, KV cache, 112 new tokens after a 16-token prompt, numba-compiled
(implementations/tiny_infer.py). The tokens/s are those of the machine this runs on (label passed in);
agreement and quality numbers are hardware-independent.
"""
import json, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tiny_infer as ti  # noqa: E402
from ngram import KneserNey  # noqa: E402

NAME = sys.argv[1]
machine = sys.argv[2] if len(sys.argv) > 2 else "unlabelled"
meta = json.load(open(os.path.join(ROOT, "results", f"exp04e_{NAME}.json")))
state = torch.load(os.path.join(ROOT, "data", "ckpt", f"{NAME}.pt"), map_location="cpu")
W, heads = ti.load(state)
V, d = W[0].shape
train = np.load(os.path.join(ROOT, "data", "tok", "wt103_bpe8k_train.npy"))
test = np.load(os.path.join(ROOT, "data", "tok", "wt103_bpe8k_test.npy")).astype(np.int64)
t0 = time.time()
kn = KneserNey(train, 4, V, keep_successors=True)
S = (kn.succ[2][0], kn.succ[2][1], kn.succ[3][0], kn.succ[3][1], kn.succ[4][0], kn.succ[4][1], kn.top_unigrams)
index_bytes = sum(a.nbytes for n in (2, 3, 4) for a in kn.succ[n][:2])
print("index", round(time.time() - t0), "s", index_bytes / 1e9, "GB", flush=True)
PROMPT, NEW, NSEQ = 16, 112, 200
starts = np.random.default_rng(0).integers(0, len(test) - 200, NSEQ)
ti.generate(test[:PROMPT], 4, 0, *W, heads, *S); ti.generate(test[:PROMPT], 4, 8, *W, heads, *S)     # compile
R = {"name": NAME, "machine": machine, "threads": 1, "prompt_tokens": PROMPT, "new_tokens": NEW, "sequences": NSEQ,
     "model_test_bits_per_token": meta.get("test", {}).get("bits_per_token"), "model_test_bits_per_byte": meta.get("test", {}).get("bits_per_byte"),
     "core_params": meta["core_params"], "memory_params": meta["memory_params"], "vocab": int(V), "d": int(d),
     "shortlist_index_bytes": int(index_bytes), "shortlist_index_order": 4, "configs": {}}
full = None
for m in (0, 16, 64, 256, 1024):
    outs = []
    best = 1e9
    for rep in range(3):                              # best of 3 repetitions (other jobs may share the machine)
        t0 = time.perf_counter()
        outs = [ti.generate(test[s:s + PROMPT], NEW, m, *W, heads, *S) for s in starts]
        best = min(best, time.perf_counter() - t0)
    # the prompt positions are also processed inside the timed call: count all processed positions and the new tokens
    row = {"seconds_best_of_3": best, "new_tokens_per_s": NSEQ * NEW / best, "positions_per_s": NSEQ * (NEW + PROMPT) / best}
    if m == 0:
        full = outs
    else:
        # free-running agreement: identical continuation length before first divergence from the full-softmax greedy output
        same = [int((o[PROMPT:] == f[PROMPT:]).all()) for o, f in zip(outs, full)]
        first = [int(np.argmax(o[PROMPT:] != f[PROMPT:])) if (o[PROMPT:] != f[PROMPT:]).any() else NEW for o, f in zip(outs, full)]
        row.update({"sequences_identical_to_full_softmax": float(np.mean(same)), "mean_tokens_before_first_divergence": float(np.mean(first))})
        sl = [r for r in meta.get("shortlist_in_domain", {}).get("by_m", []) if r["m"] == m]
        if sl:
            row["teacher_forced_recall_of_model_argmax"] = sl[0]["recall_argmax"]
    R["configs"]["full_softmax" if m == 0 else f"shortlist_{m}"] = row
    print(m, row, flush=True)
# teacher-forced next-token accuracy: full softmax vs shortlist-restricted argmax (hardware-independent)
MS = np.array([16, 64, 256, 1024], dtype=np.int64)
T = W[1].shape[0]
acc = []
for s0 in range(0, 40000, T):
    o = ti.teacher_forced(test[s0:s0 + T + 1], MS, *W, heads, *S)
    acc.append(o[T // 2:] if s0 else o[4:])            # score positions with >= T/2 tokens of context
acc = np.concatenate(acc)
R["teacher_forced"] = {"positions": int(len(acc)), "full_softmax_top1_acc": float(acc[:, 0].mean()),
                       "by_m": [{"m": int(m), "restricted_top1_acc": float(acc[:, 1 + 2 * j].mean()),
                                 "restricted_equals_full_argmax": float(acc[:, 2 + 2 * j].mean())} for j, m in enumerate(MS)]}
print(R["teacher_forced"], flush=True)
json.dump(R, open(os.path.join(ROOT, "results", f"exp05_cpu_inference_{NAME}.json"), "w"), indent=1)
