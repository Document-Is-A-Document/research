"""EXP-05d reference: single-stream CPU tokens/s of the NEURAL-tail two-level model (escape_lm.Head) re-trained by
experiments/04j_count_tail.py with tail=neural, measured in the same container and with the same protocol as
experiments/05d_cpu_inference_count_tail.py (16-token prompt, 112 new tokens, 200 test prompts, 1 thread, best of 3,
configs interleaved). Same three configs as experiments/05b_cpu_inference_escape.py.

  python experiments/05d_ref_neural_tail.py NAME [machine_label]
In : data/ckpt/NAME.pt, results/exp04j_NAME.json     Out: results/exp05d_cpu_inference_NAME.json
"""
import json, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tiny_infer as ti  # noqa: E402
from escape_lm import build_index  # noqa: E402

NAME = sys.argv[1]
machine = sys.argv[2] if len(sys.argv) > 2 else "unlabelled"
meta = json.load(open(os.path.join(ROOT, "results", f"exp04j_{NAME}.json")))
assert meta["args"]["tail"] == "neural"
m = int(meta["args"]["m"])
W, heads, ew, eb, a, off = ti.load_escape(torch.load(os.path.join(ROOT, "data", "ckpt", f"{NAME}.pt"), map_location="cpu"))
train = np.load(os.path.join(ROOT, "data", "tok", "wt103_bpe8k_train.npy"))
test = np.load(os.path.join(ROOT, "data", "tok", "wt103_bpe8k_test.npy")).astype(np.int64)
IDX = build_index(train[:meta["index_tokens"]], W[0].shape[0])
del train
PROMPT, NEW, NSEQ = 16, 112, 200
starts = np.random.default_rng(0).integers(0, len(test) - 200, NSEQ)
ti.generate_escape(test[:PROMPT], 4, m, 0, *W, heads, ew, eb, a, off, *IDX)
R = {"name": NAME, "machine": machine, "threads": 1, "m": m, "tail": "neural", "prompt_tokens": PROMPT, "new_tokens": NEW,
     "sequences": NSEQ, "test_bits_per_token": meta["test"]["bits_per_token"], "test_top1_acc": meta["test"]["top1_acc_exact_greedy"],
     "configs": {}}
outs = {}
cfgs = (("exact_greedy_tail_on_demand", 0), ("always_tail", 1), ("head_only_never_tail", 2))
for rnd in range(3):
    for cname, force in cfgs:
        t0 = time.perf_counter()
        res = [ti.generate_escape(test[s:s + PROMPT], NEW, m, force, *W, heads, ew, eb, a, off, *IDX) for s in starts]
        R["configs"].setdefault(cname, {"seconds_all_runs": []})["seconds_all_runs"].append(time.perf_counter() - t0)
        outs[cname] = res
for cname, _ in cfgs:
    c = R["configs"][cname]
    c["seconds_best_of_3"] = min(c["seconds_all_runs"]); c["new_tokens_per_s"] = NSEQ * NEW / c["seconds_best_of_3"]
    c["tail_evaluations_per_new_token"] = sum(r[1] for r in outs[cname]) / (NSEQ * NEW)
    print(cname, c, flush=True)
R["outputs_identical_exact_vs_always_tail"] = bool(all((x[0] == y[0]).all() for x, y in zip(outs["exact_greedy_tail_on_demand"], outs["always_tail"])))
R["head_only_sequences_identical_to_exact"] = float(np.mean([(x[0] == y[0]).all() for x, y in zip(outs["head_only_never_tail"], outs["exact_greedy_tail_on_demand"])]))
print({k: v for k, v in R.items() if k != "configs"}, flush=True)
json.dump(R, open(os.path.join(ROOT, "results", f"exp05d_cpu_inference_{NAME}.json"), "w"), indent=1)
