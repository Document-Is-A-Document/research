"""EXP-06j (worker p4): the two-level TinyStories model of EXP-06d timed with the reference engine and the faster
engine (tiny_infer_fast.generate_escape_fast, with and without the int8 screen) on the 06e protocol, one thread,
with token equality between engines. Companion of 06h (dense models) so that both sides of the comparison are
timed in the SAME container with the SAME engines.

  python experiments/06j_escape_fast_engine.py NAME [machine_label] [out_suffix]
In : data/ckpt/ts_NAME.pt, results/exp06_ts_NAME.json, cached index     Out: results/exp06j_fast_engine_NAME[suffix].json
Modes: exact greedy (tail on demand) and head-only (approximate). 16-token prompt, 100 new tokens, 50 and 200 of the
06e prompts restricted to stories that are not verbatim in the train file (dup = 0), best of 3.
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
assert int(meta["args"]["full"]) == 0
m = int(meta["args"]["m"])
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
W, heads, ew, eb, a, off = ti.load_escape(state)
V, d = W[0].shape; L = W[4].shape[0]
IDX = tc.cached_index(int(meta["index_tokens"]), V)
E = tf.prepare_index_escape(*IDX)
FW = tf.prepare(W); SC = tf.prepare_screen(FW[0])
fns = {}
for mode, label in ((0, "exact_greedy"), (2, "head_only")):
    fns[label + "/reference_engine"] = (lambda p, mode=mode: ti.generate_escape(p, NEW, m, mode, *W, heads, ew, eb, a, off, *IDX))
    fns[label + "/fast_engine_int8_screen"] = (lambda p, mode=mode: tf.generate_escape_fast(p, NEW, m, mode, *FW, heads, ew, eb, a, off, *E, *SC))
    fns[label + "/fast_engine_no_screen"] = (lambda p, mode=mode: tf.generate_escape_fast(p, NEW, m, mode, *FW, heads, ew, eb, a, off, *E, *tf.NO_SCREEN))
for f in fns.values():
    f(ev[:PROMPT])
tail = meta["eval"]["frac_positions_greedy_needs_tail"]
bpt = meta["eval"]["bytes_per_content_token"]
madds = L * 12 * d * d + (m + 1) * d + tail * V * d
R = {"name": NAME, "machine": machine, "threads": 1, "d": d, "L": L, "m": m, "prompt_tokens": PROMPT, "prompts": PROMPTS, "new_tokens": NEW,
     "eval_bits_per_byte_excl_first_token": meta["eval"]["bits_per_byte_excl_first_token"],
     "madds_per_token_exact_teacher_forced_tail_rate": madds, "madds_per_byte": madds / bpt,
     "madds_per_token_head_only": L * 12 * d * d + (m + 1) * d, "eval_bytes_per_content_token": bpt, "runs": {}}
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
        outs[cname] = [np.asarray(r[0]) for r in res]
        nb = sum(len(tk.decode([int(t) for t in r[0][PROMPT:]], skip_special_tokens=False).encode("utf-8")) for r in res)
        R["runs"][str(nseq)][cname] = {"sequences": nseq, "seconds_best_of_3": best, "seconds_all": ts,
                                       "new_tokens_per_s": nseq * NEW / best, "generated_utf8_bytes": nb,
                                       "generated_bytes_per_s": nb / best,
                                       "tail_evaluations_per_new_token": sum(int(r[1]) for r in res) / (nseq * NEW)}
        print(nseq, cname, R["runs"][str(nseq)][cname], flush=True)
    for label in ("exact_greedy", "head_only"):
        ref = outs[label + "/reference_engine"]
        for e in ("fast_engine_int8_screen", "fast_engine_no_screen"):
            R["runs"][str(nseq)][f"{label}/identical_tokens_reference_vs_{e}"] = bool(all((x == y).all() for x, y in zip(ref, outs[f"{label}/{e}"])))
    print(nseq, {k: v for k, v in R["runs"][str(nseq)].items() if "identical" in k}, flush=True)
json.dump(R, open(os.path.join(ROOT, "results", f"exp06j_fast_engine_{NAME}{suffix}.json"), "w"), indent=1)
