"""EXP-05d: single-stream CPU tokens/s of the count-tail two-level model of EXP-04j with EXACT greedy decoding.
Exact greedy never computes a full-vocabulary product: the best tail token is a table lookup.

  python experiments/05d_cpu_inference_count_tail.py NAME [machine_label]
In : data/ckpt/NAME.pt, results/exp04j_NAME.json     Out: results/exp05d_cpu_inference_NAME.json
Configs (all single thread, KV cache, 112 new tokens after a 16-token prompt, 200 prompts from the test split,
same protocol as experiments/05b_cpu_inference_escape.py, best of 3):
  exact_greedy_count_tail        : tiny_infer_tail.generate_tail, exact for this model
  head_only_never_tail           : same engine, tail never consulted (approximation; not run for fixed_mass models)
  ref_engine_head_only           : tiny_infer.generate_escape tail_mode 2 on the same weights: the computation whose
                                   speed EXP-05b reported as "head-only" for the neural-tail model (same-machine calibration)
  ref_engine_always_full_vocab   : tiny_infer.generate_escape tail_mode 1 on the same weights: the per-token cost of
                                   head + one V*d product (same-machine calibration of the full-vocabulary cost; the
                                   tokens it emits are NOT this model's and are discarded)
The engine's tokens are also checked against the PyTorch model's exact greedy token along the generated sequences.
"""
import json, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tiny_infer as ti  # noqa: E402
import tiny_infer_tail as tt  # noqa: E402
from escape_tail_lm import TailHead, build_index, build_tail_table  # noqa: E402

NAME = sys.argv[1]
machine = sys.argv[2] if len(sys.argv) > 2 else "unlabelled"
meta = json.load(open(os.path.join(ROOT, "results", f"exp04j_{NAME}.json")))
A = meta["args"]
m, fixed = int(A["m"]), int(A["fixed_mass"])
state = torch.load(os.path.join(ROOT, "data", "ckpt", f"{NAME}.pt"), map_location="cpu")
W, heads, ew, eb, a, off = ti.load_escape(state)
V = W[0].shape[0]
train = np.load(os.path.join(ROOT, "data", "tok", "wt103_bpe8k_train.npy"))
test = np.load(os.path.join(ROOT, "data", "tok", "wt103_bpe8k_test.npy")).astype(np.int64)
TAB = build_tail_table(train[:meta["index_tokens"]], V, A["tail"], m + 1)     # the same tables the model was trained with
IDX = build_index(train[:meta["index_tokens"]], V)
del train
PROMPT, NEW, NSEQ = 16, 112, 200
starts = np.random.default_rng(0).integers(0, len(test) - 200, NSEQ)
mode = 1 if fixed else 0
tt.generate_tail(test[:PROMPT], 4, m, mode, *W, heads, ew, eb, a, off, *IDX, *TAB)
tt.generate_tail(test[:PROMPT], 4, m, 2, *W, heads, ew, eb, a, off, *IDX, *TAB)
ti.generate_escape(test[:PROMPT], 4, m, 2, *W, heads, ew, eb, a, off, *IDX)
R = {"name": NAME, "machine": machine, "threads": 1, "m": m, "tail": A["tail"], "fixed_mass": fixed, "prompt_tokens": PROMPT,
     "new_tokens": NEW, "sequences": NSEQ, "test_bits_per_token": meta["test"]["bits_per_token"],
     "test_bits_per_byte": meta["test"]["bits_per_byte"], "test_top1_acc": meta["test"]["top1_acc_exact_greedy"],
     "core_params": meta["core_params"], "index_bytes": int(sum(x.nbytes for x in IDX)),
     "tail_table_bytes": int(sum(x.nbytes for x in TAB)), "configs": {}}
outs = {}
runs = [("exact_greedy_count_tail", lambda s: tt.generate_tail(test[s:s + PROMPT], NEW, m, mode, *W, heads, ew, eb, a, off, *IDX, *TAB))]
if not fixed:
    runs.append(("head_only_never_tail", lambda s: tt.generate_tail(test[s:s + PROMPT], NEW, m, 2, *W, heads, ew, eb, a, off, *IDX, *TAB)))
runs.append(("ref_engine_head_only", lambda s: ti.generate_escape(test[s:s + PROMPT], NEW, m, 2, *W, heads, ew, eb, a, off, *IDX) + (0,)))
runs.append(("ref_engine_always_full_vocab", lambda s: ti.generate_escape(test[s:s + PROMPT], NEW, m, 1, *W, heads, ew, eb, a, off, *IDX) + (0,)))
for rnd in range(3):                                   # interleave the configs so that drift of the machine hits all alike
    for cname, fn in runs:
        t0 = time.perf_counter()
        res = [fn(s) for s in starts]
        el = time.perf_counter() - t0
        c = R["configs"].setdefault(cname, {"seconds_all_runs": []})
        c["seconds_all_runs"].append(el)
        outs[cname] = res
for cname, _ in runs:
    c = R["configs"][cname]
    best = min(c["seconds_all_runs"])
    c["seconds_best_of_3"] = best; c["new_tokens_per_s"] = NSEQ * NEW / best
    if cname in ("exact_greedy_count_tail", "head_only_never_tail"):
        c["tail_comparisons_per_new_token"] = sum(r[1] for r in outs[cname]) / (NSEQ * NEW)
        c["tail_tokens_emitted_per_new_token"] = sum(r[2] for r in outs[cname]) / (NSEQ * NEW)
    print(cname, c, flush=True)
ex = outs["exact_greedy_count_tail"]
if not fixed:
    ho = outs["head_only_never_tail"]
    R["head_only_sequences_identical_to_exact"] = float(np.mean([(x[0] == y[0]).all() for x, y in zip(ho, ex)]))
    R["head_only_test_top1_acc"] = meta["test"]["top1_acc_head_only_greedy"]
    R["exact_speed_over_head_only_speed_same_engine"] = R["configs"]["exact_greedy_count_tail"]["new_tokens_per_s"] / R["configs"]["head_only_never_tail"]["new_tokens_per_s"]
R["exact_speed_over_ref_engine_head_only_speed"] = R["configs"]["exact_greedy_count_tail"]["new_tokens_per_s"] / R["configs"]["ref_engine_head_only"]["new_tokens_per_s"]
R["exact_speed_over_ref_engine_always_full_vocab"] = R["configs"]["exact_greedy_count_tail"]["new_tokens_per_s"] / R["configs"]["ref_engine_always_full_vocab"]["new_tokens_per_s"]
# check against PyTorch: teacher-force the generated sequences, the model's exact greedy token must be the emitted one
torch.set_num_threads(1)
model = TailHead(V, W[0].shape[1], W[4].shape[0], W[1].shape[0], m, IDX, TAB, 0, True, bool(fixed)).eval()
model.load_state_dict(state)
seqs = torch.from_numpy(np.stack([r[0] for r in ex]))
with torch.no_grad():
    r = model.logp(seqs, torch.zeros_like(seqs))
agree = (r["exact_tok"][:, PROMPT - 1:-1] == seqs[:, PROMPT:])
R["engine_tokens_equal_pytorch_exact_greedy"] = float(agree.float().mean())
R["engine_tokens_checked"] = int(agree.numel())
R["frac_generated_tokens_from_tail"] = R["configs"]["exact_greedy_count_tail"]["tail_tokens_emitted_per_new_token"]
print({k: v for k, v in R.items() if k != "configs"}, flush=True)
json.dump(R, open(os.path.join(ROOT, "results", f"exp05d_cpu_inference_{NAME}.json"), "w"), indent=1)
