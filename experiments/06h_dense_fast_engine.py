"""EXP-06h (worker p4): decoding speed of the full-softmax TinyStories models of EXP-06d (full=1) with the reference
engine (implementations/tiny_infer.py) and the faster engine (implementations/tiny_infer_fast.py) with and without
the int8-screened full-vocabulary product, one thread, with a token-for-token equality check between engines.

  python experiments/06h_dense_fast_engine.py NAME [machine_label] [out_suffix]
In : data/ckpt/ts_NAME.pt, results/exp06_ts_NAME.json     Out: results/exp06h_fast_engine_NAME[out_suffix].json
Protocol = 06e: greedy, KV cache, 100 new tokens after a 16-token prompt (separator + first 15 tokens of an
evaluation story), the first 50 evaluation stories with >= 40 tokens that are NOT verbatim in the train file
(results/tinystories_eval_v1_flags.json, dup = 0; 06e itself uses all stories), best of 3; the same with 200 stories.
Bytes/s = UTF-8 bytes of the decoded new tokens / seconds. Run with nothing else on the machine.
Multiply-adds per token (KV cache, attention over the cache ignored, as elsewhere in the repository):
L*12*d^2 + V*d; per byte = that / (evaluation-set bytes per content token).
"""
import json, os, sys, time
import numpy as np
import torch
from tokenizers import Tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tiny_infer as ti  # noqa: E402
import tiny_infer_fast as tf  # noqa: E402
import tinystories_common as tc  # noqa: E402

NAME = sys.argv[1]
machine = sys.argv[2] if len(sys.argv) > 2 else "unlabelled"
suffix = sys.argv[3] if len(sys.argv) > 3 else ""
torch.set_num_threads(1)
meta = json.load(open(os.path.join(ROOT, "results", f"exp06_ts_{NAME}.json")))
assert int(meta["args"]["full"]) == 1
state = torch.load(os.path.join(ROOT, "data", "ckpt", f"ts_{NAME}.pt"), map_location="cpu")
SEP = tc.info()["sep_id"]
tk = Tokenizer.from_file(os.path.join(ROOT, "data", "tok", "ts_bpe8k_tokenizer.json"))
ev = tc.load_eval().astype(np.int64)
story_starts = np.flatnonzero(ev[:-1] == SEP)
PROMPT, NEW = 16, 100
_fp = os.path.join(ROOT, "results", "tinystories_eval_v1_flags.json")      # DATA CONTAMINATION NOTICE: prompts from dup = 0 stories
_dup = json.load(open(_fp))["dup"] if os.path.exists(_fp) else [0] * len(story_starts)
PROMPTS = "evaluation stories with dup = 0 only" if os.path.exists(_fp) else "all evaluation stories (flags file absent)"
starts = [int(s) for i, (s, e) in enumerate(zip(story_starts, list(story_starts[1:]) + [len(ev)])) if e - s >= 40 and not _dup[i]][:200]

W, heads = ti.load(state)
V, d = W[0].shape
L = W[4].shape[0]
FW = tf.prepare(W)
SC = tf.prepare_screen(FW[0])
z = np.zeros(1, dtype=np.uint64); zi = np.zeros(1, dtype=np.int32)
dr = np.zeros(2, dtype=np.uint32); sh = np.uint64(63)
SF = (z, zi, dr, sh, z, zi, dr, sh, z, zi, dr, sh, zi)               # unused index arguments (m = 0)
fns = {"reference_engine": lambda p: ti.generate(p, NEW, 0, *W, heads, z, zi, z, zi, z, zi, zi),
       "fast_engine_int8_screen": lambda p: tf.generate_fast(p, NEW, 0, *FW, heads, *SF, *SC),
       "fast_engine_no_screen": lambda p: tf.generate_fast(p, NEW, 0, *FW, heads, *SF, *tf.NO_SCREEN)}
for f in fns.values():
    f(ev[:PROMPT])                                                    # compile
bpt = meta["eval"]["bytes_per_content_token"]
madds = L * 12 * d * d + V * d
R = {"name": NAME, "machine": machine, "threads": 1, "d": d, "L": L, "vocab": V, "heads": heads, "prompt_tokens": PROMPT, "prompts": PROMPTS,
     "new_tokens": NEW, "eval_bits_per_byte_excl_first_token": meta["eval"]["bits_per_byte_excl_first_token"],
     "eval_bits_per_byte_content": meta["eval"]["bits_per_byte_content"], "core_params": meta["core_params"],
     "madds_per_token_core": L * 12 * d * d, "madds_per_token_output": V * d, "madds_per_token": madds,
     "eval_bytes_per_content_token": bpt, "madds_per_byte": madds / bpt, "runs": {}}
outs = {}
for nseq in (50, 200):
    R["runs"][str(nseq)] = {}
    for cname, fn in fns.items():
        ts = []
        for rep in range(3):
            t0 = time.perf_counter()
            res = [fn(ev[s:s + PROMPT]) for s in starts[:nseq]]
            ts.append(time.perf_counter() - t0)
        best = min(ts)
        outs[cname] = [np.asarray(r) for r in res]
        nb = sum(len(tk.decode([int(t) for t in r[PROMPT:]], skip_special_tokens=False).encode("utf-8")) for r in res)
        R["runs"][str(nseq)][cname] = {"sequences": nseq, "seconds_best_of_3": best, "seconds_all": ts,
                                       "new_tokens_per_s": nseq * NEW / best, "generated_utf8_bytes": nb,
                                       "generated_bytes_per_s": nb / best}
        print(nseq, cname, R["runs"][str(nseq)][cname], flush=True)
    ref = outs["reference_engine"]
    R["runs"][str(nseq)]["identical_tokens_reference_vs_fast_screen"] = bool(all((x == y).all() for x, y in zip(ref, outs["fast_engine_int8_screen"])))
    R["runs"][str(nseq)]["identical_tokens_reference_vs_fast_no_screen"] = bool(all((x == y).all() for x, y in zip(ref, outs["fast_engine_no_screen"])))
    R["runs"][str(nseq)]["sequences_identical_reference_vs_fast_screen"] = float(np.mean([(x == y).all() for x, y in zip(ref, outs["fast_engine_int8_screen"])]))
    R["runs"][str(nseq)]["sequences_identical_reference_vs_fast_no_screen"] = float(np.mean([(x == y).all() for x, y in zip(ref, outs["fast_engine_no_screen"])]))
    R["runs"][str(nseq)]["identical_tokens_fast_screen_vs_fast_no_screen"] = bool(all((x == y).all() for x, y in zip(outs["fast_engine_int8_screen"], outs["fast_engine_no_screen"])))
    print(nseq, {k: v for k, v in R["runs"][str(nseq)].items() if "identical" in k}, flush=True)
o = outs["reference_engine"][0]
R["sample_continuation"] = tk.decode([int(t) for t in o[:PROMPT]]) + " || " + tk.decode([int(t) for t in o[PROMPT:]])
print(R["sample_continuation"])
json.dump(R, open(os.path.join(ROOT, "results", f"exp06h_fast_engine_{NAME}{suffix}.json"), "w"), indent=1)
