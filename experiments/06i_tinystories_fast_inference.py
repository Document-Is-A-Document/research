"""EXP-06i: single-stream CPU decoding speed of the TinyStories two-level models of EXP-06d with the FASTER engine
(implementations/tiny_infer_fast.py, unchanged) next to the reference engine (implementations/tiny_infer.py), with a
token-for-token equality check between the engines: the TinyStories version of 05e (worker p1).

  python experiments/06i_tinystories_fast_inference.py NAME [machine_label] [tag]
In : data/ckpt/ts_NAME.pt, results/exp06_ts_NAME.json, the cached index      Out: results/exp06i_fast_inference_NAME[_tag].json
Protocol identical to 06e: greedy, KV cache, 1 thread, 100 new tokens after a 16-token prompt (the separator plus the
first 15 tokens of an evaluation story), the first 50 evaluation stories of >= 40 tokens, best of 3 (median stored
too); the same with 200 stories. Modes: exact greedy (tail on demand), head-only (never the tail; approximate),
always-tail (same tokens as exact, no shortcut). Bytes/s = UTF-8 bytes of the decoded new tokens / seconds.
The fast engine is timed with the int8 screen (prepare_screen) and, for exact greedy and always-tail, also without it.
Run with nothing else on the machine.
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
tag = ("_" + sys.argv[3]) if len(sys.argv) > 3 else ""
torch.set_num_threads(1)
meta = json.load(open(os.path.join(ROOT, "results", f"exp06_ts_{NAME}.json")))
assert not int(meta["args"]["full"]), "two-level models only"
m = int(meta["args"]["m"])
state = torch.load(os.path.join(ROOT, "data", "ckpt", f"ts_{NAME}.pt"), map_location="cpu")
inf = tc.info()
SEP = inf["sep_id"]
tk = Tokenizer.from_file(os.path.join(ROOT, "data", "tok", "ts_bpe8k_tokenizer.json"))
ev = tc.load_eval().astype(np.int64)
story_starts = np.flatnonzero(ev[:-1] == SEP)
PROMPT, NEW, REPS = 16, 100, 3
starts = [int(s) for s, e in zip(story_starts, list(story_starts[1:]) + [len(ev)]) if e - s >= 40][:200]

W, heads, ew, eb, a, off = ti.load_escape(state)
IDX = tc.cached_index(int(meta["index_tokens"]), W[0].shape[0])
E = tf.prepare_index_escape(*IDX)
FW = tf.prepare(W)
SC = tf.prepare_screen(FW[0])
ref = lambda mode: (lambda p: ti.generate_escape(p, NEW, m, mode, *W, heads, ew, eb, a, off, *IDX))
fast = lambda mode, sc: (lambda p: tf.generate_escape_fast(p, NEW, m, mode, *FW, heads, ew, eb, a, off, *E, *sc))
for mode in (0, 1, 2):                                              # compile
    ref(mode)(ev[:PROMPT]); fast(mode, SC)(ev[:PROMPT]); fast(mode, tf.NO_SCREEN)(ev[:PROMPT])

R = {"name": NAME, "machine": machine, "threads": 1, "m": m, "d": int(meta["args"]["d"]), "L": int(meta["args"]["L"]),
     "prompt_tokens": PROMPT, "new_tokens": NEW, "reps": REPS,
     "eval_bits_per_byte_excl_first_token": meta["eval"].get("bits_per_byte_excl_first_token"),
     "eval_bits_per_byte_content": meta["eval"]["bits_per_byte_content"], "core_params": meta["core_params"],
     "index_bytes": meta["shortlist_index_bytes"],
     "fast_engine_extra_bytes_bucket_directories": int(sum(x.nbytes for x in E if isinstance(x, np.ndarray)) - sum(x.nbytes for x in IDX)),
     "runs": {}}


def timeit(fn, nseq):
    ts, res = [], None
    for _ in range(REPS):
        t0 = time.perf_counter()
        res = [fn(ev[s:s + PROMPT]) for s in starts[:nseq]]
        ts.append(time.perf_counter() - t0)
    nb = sum(len(tk.decode([int(t) for t in r[0][PROMPT:]], skip_special_tokens=False).encode("utf-8")) for r in res)
    best, med = min(ts), float(np.median(ts))
    return res, {"sequences": nseq, "seconds_best_of_3": best, "new_tokens_per_s": nseq * NEW / best,
                 "new_tokens_per_s_median": nseq * NEW / med, "generated_utf8_bytes": nb, "generated_bytes_per_s": nb / best,
                 "tail_evaluations_per_new_token": sum(int(r[1]) for r in res) / (nseq * NEW)}


for nseq in (50, 200):
    row, outs = {}, {}
    for mode, label in ((0, "exact_greedy"), (2, "head_only"), (1, "always_tail")):
        ro, to = timeit(ref(mode), nseq)
        rn, tn = timeit(fast(mode, SC), nseq)
        row[label] = {"reference_engine": to, "fast_engine": tn,
                      "identical_tokens_between_engines": bool(all((x[0] == y[0]).all() for x, y in zip(ro, rn))),
                      "fast_over_reference": tn["new_tokens_per_s"] / to["new_tokens_per_s"]}
        if mode != 2:
            rs, ts_ = timeit(fast(mode, tf.NO_SCREEN), nseq)
            row[label]["fast_engine_without_int8_screen"] = ts_
            row[label]["identical_tokens_without_screen"] = bool(all((x[0] == y[0]).all() for x, y in zip(ro, rs)))
        outs[label] = [x[0] for x in rn]
        print(nseq, label, {k: (round(v["new_tokens_per_s"]), round(v["generated_bytes_per_s"])) for k, v in row[label].items() if isinstance(v, dict)},
              "identical", row[label]["identical_tokens_between_engines"], flush=True)
    row["exact_equals_always_tail"] = bool(all((x == y).all() for x, y in zip(outs["exact_greedy"], outs["always_tail"])))
    row["head_only_sequences_identical_to_exact"] = float(np.mean([(x == y).all() for x, y in zip(outs["head_only"], outs["exact_greedy"])]))
    R["runs"][str(nseq)] = row
    json.dump(R, open(os.path.join(ROOT, "results", f"exp06i_fast_inference_{NAME}{tag}.json"), "w"), indent=1)
print(json.dumps({k: R["runs"]["200"][k] for k in ("exact_equals_always_tail", "head_only_sequences_identical_to_exact")}))
