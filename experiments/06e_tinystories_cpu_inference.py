"""EXP-06e: single-stream CPU decoding speed of the TinyStories tiny models of EXP-06d with the compiled engine
(implementations/tiny_infer.py, unchanged): a copy of 05b_cpu_inference_escape.py for this data (worker w7).

  python experiments/06e_tinystories_cpu_inference.py NAME [machine_label]
In : data/ckpt/ts_NAME.pt, results/exp06_ts_NAME.json     Out: results/exp06_cpu_inference_NAME.json
Two-level model: exact greedy (tail on demand), always-tail (same tokens, no shortcut), head-only (approximate).
Full-softmax model (full=1): greedy with the full vocabulary product.
Single thread, KV cache, 100 new tokens after a 16-token prompt (the separator plus the first 15 tokens of an
evaluation story), the first 50 evaluation stories with >= 16 GPT-2 tokens (the same stories as 06b), best of 3;
the same with 200 stories as a lower-noise repeat. Bytes/s = UTF-8 bytes of the decoded new tokens / seconds.
"""
import json, os, sys, time
import numpy as np
import torch
from tokenizers import Tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tiny_infer as ti  # noqa: E402
import tinystories_common as tc  # noqa: E402

NAME = sys.argv[1]
machine = sys.argv[2] if len(sys.argv) > 2 else "unlabelled"
torch.set_num_threads(1)
meta = json.load(open(os.path.join(ROOT, "results", f"exp06_ts_{NAME}.json")))
FULL = bool(int(meta["args"]["full"]))
m = int(meta["args"]["m"])
state = torch.load(os.path.join(ROOT, "data", "ckpt", f"ts_{NAME}.pt"), map_location="cpu")
inf = tc.info()
SEP = inf["sep_id"]
tk = Tokenizer.from_file(os.path.join(ROOT, "data", "tok", "ts_bpe8k_tokenizer.json"))
ev = tc.load_eval().astype(np.int64)
story_starts = np.flatnonzero(ev[:-1] == SEP)                      # position of the separator before each story
PROMPT, NEW = 16, 100
starts = [int(s) for s, e in zip(story_starts, list(story_starts[1:]) + [len(ev)]) if e - s >= 40][:200]
R = {"name": NAME, "machine": machine, "threads": 1, "m": m, "prompt_tokens": PROMPT, "new_tokens": NEW,
     "eval_bits_per_byte_content": meta["eval"]["bits_per_byte_content"], "core_params": meta["core_params"],
     "index_bytes": meta["shortlist_index_bytes"], "runs": {}}
if FULL:
    W, heads = ti.load(state)
    z = np.zeros(1, dtype=np.uint64); zi = np.zeros(1, dtype=np.int32)
    fns = {"full_softmax_greedy": lambda p: (ti.generate(p, NEW, 0, *W, heads, z, zi, z, zi, z, zi, zi), 0)}
else:
    W, heads, ew, eb, a, off = ti.load_escape(state)
    IDX = tc.cached_index(int(meta["index_tokens"]), W[0].shape[0])
    mk = lambda force: (lambda p: ti.generate_escape(p, NEW, m, force, *W, heads, ew, eb, a, off, *IDX))
    fns = {"exact_greedy_tail_on_demand": mk(0), "always_tail": mk(1), "head_only_never_tail": mk(2)}
for f in fns.values():
    f(ev[:PROMPT])                                                  # compile
outs = {}
for nseq in (50, 200):
    R["runs"][str(nseq)] = {}
    for cname, fn in fns.items():
        best = 1e9
        for rep in range(3):
            t0 = time.perf_counter()
            res = [fn(ev[s:s + PROMPT]) for s in starts[:nseq]]
            best = min(best, time.perf_counter() - t0)
        outs[cname] = [r[0] for r in res]
        nb = sum(len(tk.decode([int(t) for t in r[0][PROMPT:]], skip_special_tokens=False).encode("utf-8")) for r in res)
        R["runs"][str(nseq)][cname] = {"sequences": nseq, "seconds_best_of_3": best, "new_tokens_per_s": nseq * NEW / best,
                                       "generated_utf8_bytes": nb, "generated_bytes_per_s": nb / best,
                                       "tail_evaluations_per_new_token": sum(r[1] for r in res) / (nseq * NEW)}
        print(nseq, cname, R["runs"][str(nseq)][cname], flush=True)
if not FULL:
    ex, al, ho = outs["exact_greedy_tail_on_demand"], outs["always_tail"], outs["head_only_never_tail"]
    R["outputs_identical_exact_vs_always_tail"] = bool(all((x == y).all() for x, y in zip(ex, al)))
    R["head_only_sequences_identical_to_exact"] = float(np.mean([(x == y).all() for x, y in zip(ho, ex)]))
key = "full_softmax_greedy" if FULL else "exact_greedy_tail_on_demand"
R["sample_continuation"] = tk.decode([int(t) for t in outs[key][0][:PROMPT]]) + " || " + tk.decode([int(t) for t in outs[key][0][PROMPT:]])
print(R["sample_continuation"])
json.dump(R, open(os.path.join(ROOT, "results", f"exp06_cpu_inference_{NAME}.json"), "w"), indent=1)
