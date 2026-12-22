"""EXP-N4d: same-session, interleaved single-thread decoding speed of the n4 students (task n4).

  python experiments/n4d_decode_timing.py "machine label" NAME [NAME ...]
In : results/n4_run_<NAME>.json, data/ckpt/n4_<NAME>.pt, data/idx/n4_<index>.npz
Out: results/n4_decode_timing.json (or the file name in the environment variable N4_TIMING_OUT)
Protocol (as 06e): greedy, KV cache, one thread, 100 new tokens after a 16-token prompt (the separator plus the first
15 tokens of an evaluation story), the first 50 evaluation stories with >= 40 tokens. The models are timed
INTERLEAVED: one round = every model, every mode once; 3 rounds (best and median reported); the whole measurement
is done twice ("run A", "run B"). Engines: implementations/tiny_infer.py (reference) and tiny_infer_fast.py (w8);
both must emit the same tokens. Modes: exact greedy (tail on demand), always-tail (same tokens), head-only (approximate).
Bytes/s = UTF-8 bytes of the decoded new tokens / seconds. Timings: cloud CPU child container, NOT target hardware.
"""
import json, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tiny_infer as ti  # noqa: E402
import tiny_infer_fast as tf  # noqa: E402
import n4_common as nc  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402

machine, names = sys.argv[1], sys.argv[2:]
torch.set_num_threads(1)
tk = Tokenizer.from_file(hf_hub_download("openai-community/gpt2", "tokenizer.json", local_dir=os.path.join(ROOT, "models", "gpt2-tokenizer")))
cm = nc.cmap().astype(np.int64)
ev = nc.load_eval().astype(np.int64)
seps = np.flatnonzero(ev[:-1] == 0)
PROMPT, NEW, NSEQ, ROUNDS = 16, 100, 50, 3
starts = [int(s) for s, e in zip(seps, list(seps[1:]) + [len(ev)]) if e - s >= 40][:NSEQ]
decode = lambda t: tk.decode([int(cm[i]) for i in t if i > 1], skip_special_tokens=False)
M = {}
for n in names:
    meta = json.load(open(os.path.join(ROOT, "results", f"n4_run_{n}.json")))
    m = int(meta["args"]["m"])
    W, heads, ew, eb, a, off = ti.load_escape(torch.load(os.path.join(ROOT, "data", "ckpt", f"n4_{n}.pt"), map_location="cpu"))
    IDX = nc.load_index(meta["index"])
    E = tf.prepare_index_escape(*IDX)
    FW = tf.prepare(W); SC = tf.prepare_screen(FW[0])
    fns = {}
    for mode, label in ((0, "exact_greedy"), (1, "always_tail"), (2, "head_only")):
        fns["ref_" + label] = (lambda p, mode=mode, W=W, heads=heads, ew=ew, eb=eb, a=a, off=off, IDX=IDX, m=m:
                               ti.generate_escape(p, NEW, m, mode, *W, heads, ew, eb, a, off, *IDX))
        fns["fast_" + label] = (lambda p, mode=mode, FW=FW, heads=heads, ew=ew, eb=eb, a=a, off=off, E=E, SC=SC, m=m:
                                tf.generate_escape_fast(p, NEW, m, mode, *FW, heads, ew, eb, a, off, *E, *SC))
    for f in fns.values():
        f(ev[:PROMPT])                                        # compile / warm
    M[n] = {"fns": fns, "meta": meta}
R = {"machine": machine, "threads": 1, "prompt_tokens": PROMPT, "new_tokens": NEW, "sequences": NSEQ, "rounds": ROUNDS,
     "protocol": "interleaved rounds over all models and modes; best and median of 3 rounds; two runs A, B", "models": {}}
outs = {}
for run in ("A", "B"):
    T = {(n, c): [] for n in names for c in M[n]["fns"]}
    for r in range(ROUNDS):
        for n in names:
            for c, fn in M[n]["fns"].items():
                t0 = time.perf_counter()
                res = [fn(ev[s:s + PROMPT]) for s in starts]
                T[(n, c)].append(time.perf_counter() - t0)
                outs[(n, c)] = res
    for n in names:
        row = R["models"].setdefault(n, {"index": M[n]["meta"]["index"], "index_bytes": M[n]["meta"]["index_stats"]["bytes"],
                                         "eval_bits_per_byte_excl_first_token": M[n]["meta"].get("eval", {}).get("all", {}).get("bits_per_byte_excl_first_token"),
                                         "runs": {}})
        row["runs"][run] = {}
        for c in M[n]["fns"]:
            res = outs[(n, c)]
            nb = sum(len(decode(x[0][PROMPT:]).encode("utf-8")) for x in res)
            ts = T[(n, c)]
            row["runs"][run][c] = {"tok_per_s_best": NSEQ * NEW / min(ts), "tok_per_s_median": NSEQ * NEW / float(np.median(ts)),
                                   "bytes_per_s_best": nb / min(ts), "generated_utf8_bytes": nb,
                                   "tail_evaluations_per_new_token": float(sum(int(np.sum(x[1])) if np.ndim(x[1]) else x[1] for x in res)) / (NSEQ * NEW)}
        print(run, n, {c: round(v["tok_per_s_best"]) for c, v in row["runs"][run].items()}, flush=True)
for n in names:
    g = lambda c: [x[0] for x in outs[(n, c)]]
    same = lambda a, b: bool(all((x == y).all() for x, y in zip(a, b)))
    R["models"][n].update(
        ref_exact_equals_always_tail=same(g("ref_exact_greedy"), g("ref_always_tail")),
        fast_equals_ref_exact=same(g("fast_exact_greedy"), g("ref_exact_greedy")),
        fast_equals_ref_head_only=same(g("fast_head_only"), g("ref_head_only")),
        head_only_sequences_identical_to_exact=float(np.mean([(x == y).all() for x, y in zip(g("ref_head_only"), g("ref_exact_greedy"))])),
        sample_continuation=decode(g("ref_exact_greedy")[0][:PROMPT]) + " || " + decode(g("ref_exact_greedy")[0][PROMPT:]))
json.dump(R, open(os.path.join(ROOT, "results", os.environ.get("N4_TIMING_OUT", "n4_decode_timing.json")), "w"), indent=1)
print(json.dumps({n: {k: v for k, v in R["models"][n].items() if k != "runs"} for n in names}, indent=1))
