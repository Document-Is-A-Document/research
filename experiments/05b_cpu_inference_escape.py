"""EXP-05b: single-stream CPU tokens/s of the two-level (shortlist head + escape + tail) model of EXP-04g with
EXACT greedy decoding: the tail is evaluated only when a tail token could win.

  python experiments/05b_cpu_inference_escape.py NAME [machine_label]
In : data/ckpt/NAME.pt, results/exp04g_NAME.json     Out: results/exp05b_cpu_inference_NAME.json
"head_only_never_tail" never evaluates the tail (approximate; agreement with exact greedy is reported).
"always_tail" evaluates head and tail at every token: the cost of the same model without the shortcut (it emits
the same tokens), i.e. the full-vocabulary baseline for this model on the same machine and engine.
Single thread, KV cache, 112 new tokens after a 16-token prompt, 200 prompts from the test split.
"""
import json, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tiny_infer as ti  # noqa: E402
from escape_lm import build_index, build_index_kn  # noqa: E402

NAME = sys.argv[1]
machine = sys.argv[2] if len(sys.argv) > 2 else "unlabelled"
meta = json.load(open(os.path.join(ROOT, "results", f"exp04g_{NAME}.json")))
m = int(meta["args"]["m"])
W, heads, ew, eb, a, off = ti.load_escape(torch.load(os.path.join(ROOT, "data", "ckpt", f"{NAME}.pt"), map_location="cpu"))
train = np.load(os.path.join(ROOT, "data", "tok", "wt103_bpe8k_train.npy"))
test = np.load(os.path.join(ROOT, "data", "tok", "wt103_bpe8k_test.npy")).astype(np.int64)
IDX = (build_index_kn if int(meta["args"]["prior"]) == 2 else build_index)(train[:meta["index_tokens"]], W[0].shape[0])      # the same index the model was trained with
PROMPT, NEW, NSEQ = 16, 112, 200
starts = np.random.default_rng(0).integers(0, len(test) - 200, NSEQ)
ti.generate_escape(test[:PROMPT], 4, m, 0, *W, heads, ew, eb, a, off, *IDX)
R = {"name": NAME, "machine": machine, "threads": 1, "m": m, "prompt_tokens": PROMPT, "new_tokens": NEW, "sequences": NSEQ,
     "test_bits_per_token": meta["test"]["bits_per_token"], "test_bits_per_byte": meta["test"]["bits_per_byte"],
     "test_top1_acc": meta["test"]["top1_acc_exact_greedy"], "core_params": meta["core_params"],
     "memory_params": meta["memory_params"], "index_bytes": int(sum(x.nbytes for x in IDX)), "configs": {}}
outs = {}
for cname, force in (("exact_greedy_tail_on_demand", 0), ("always_tail", 1), ("head_only_never_tail", 2)):
    best, tails = 1e9, 0
    for rep in range(3):
        t0 = time.perf_counter()
        res = [ti.generate_escape(test[s:s + PROMPT], NEW, m, force, *W, heads, ew, eb, a, off, *IDX) for s in starts]
        best = min(best, time.perf_counter() - t0)
    outs[cname] = [r[0] for r in res]
    R["configs"][cname] = {"seconds_best_of_3": best, "new_tokens_per_s": NSEQ * NEW / best,
                           "tail_evaluations_per_new_token": sum(r[1] for r in res) / (NSEQ * NEW)}
    print(cname, R["configs"][cname], flush=True)
R["outputs_identical"] = bool(all((x == y).all() for x, y in zip(outs["exact_greedy_tail_on_demand"], outs["always_tail"])))
R["speedup_exact_greedy_vs_always_tail"] = R["configs"]["exact_greedy_tail_on_demand"]["new_tokens_per_s"] / R["configs"]["always_tail"]["new_tokens_per_s"]
ho, ex = outs["head_only_never_tail"], outs["exact_greedy_tail_on_demand"]
R["head_only_sequences_identical_to_exact"] = float(np.mean([(x == y).all() for x, y in zip(ho, ex)]))
R["head_only_test_top1_acc"] = meta["test"]["top1_acc_head_only_greedy"]
R["speedup_head_only_vs_always_tail"] = R["configs"]["head_only_never_tail"]["new_tokens_per_s"] / R["configs"]["always_tail"]["new_tokens_per_s"]
print(R["outputs_identical"], R["speedup_exact_greedy_vs_always_tail"], R["head_only_sequences_identical_to_exact"], R["speedup_head_only_vs_always_tail"])
json.dump(R, open(os.path.join(ROOT, "results", f"exp05b_cpu_inference_{NAME}.json"), "w"), indent=1)
