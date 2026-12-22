"""Task p5: single-stream CPU decoding speed of the trunk + local models (implementations/trunk_infer.py) on the 06e
protocol, several models INTERLEAVED in one session so that their timings can be compared.

  python experiments/p5_trunk_cpu_inference.py OUT "machine label" NAME [NAME ...] [reps=3] [check=5] [n200=1]
In : results/p5_ts_<NAME>.json, data/ckpt/p5_<NAME>.pt        Out: results/p5_cpu_inference_<OUT>.json
Protocol (06e): one thread, greedy, KV cache, 100 new tokens after a 16-token prompt (the separator plus the first 15
tokens of an evaluation story), the first 50 evaluation stories with >= 40 tokens that are not verbatim in the train
file (the same 50 stories as 06e: none of its first 50 is a duplicate), best of `reps`; the same with 200 such stories
(06e's 200 contain 50 duplicated stories; session s1 was run before this restriction, so only its 50-prompt numbers are
used). Bytes/s = UTF-8 bytes of the decoded new tokens / seconds.
Per model:
  ref_exact         exact greedy, reference engine (tiny_infer.step for trunk and local decoder), tail on demand
  ref_always_tail   same tokens, tail product at every token (the cost without the escape shortcut)
  ref_head_only     tail never computed (approximate)
  fast_exact        exact greedy, tiny_infer_fast kernels, int8-screened tail
  fast_head_only    approximate
  fast_trunk_off    TIMING PROBE: the same weights with the trunk not run (the local decoder's share of the time;
                    its tokens are not the model's)
  w7_ref_exact / w7_fast_exact   only for models without trunk: tiny_infer.generate_escape /
                    tiny_infer_fast.generate_escape_fast, the functions 06e and 05e time (must give the same tokens)
Checks stored with the timings: exact == always-tail tokens; fast == reference tokens; and for the first `check`
prompts the engine's 100 tokens == the PyTorch model's exact greedy tokens (growing sequence fed again per token).
"""
import json, os, sys, time
import numpy as np
import torch
from tokenizers import Tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tiny_infer as ti  # noqa: E402
import tiny_infer_fast as tf  # noqa: E402
import trunk_infer as tr  # noqa: E402
import tinystories_common as tc  # noqa: E402
from trunk_lm import TrunkHead  # noqa: E402

OUT, machine = sys.argv[1], sys.argv[2]
names = [a for a in sys.argv[3:] if "=" not in a]
opts = dict(reps=3, check=5, n200=1)
opts.update({a.split("=")[0]: int(a.split("=")[1]) for a in sys.argv[3:] if "=" in a})
torch.set_num_threads(1)
inf = tc.info()
V, SEP = inf["vocab"], inf["sep_id"]
tk = Tokenizer.from_file(os.path.join(ROOT, "data", "tok", "ts_bpe8k_tokenizer.json"))
ev = tc.load_eval().astype(np.int64)
story_starts = np.flatnonzero(ev[:-1] == SEP)
PROMPT, NEW = 16, 100
# prompts only from evaluation stories that are NOT verbatim in the train file (dup = 0 in the flags of 06a1; DATA
# CONTAMINATION NOTICE in experiments/tasks/COMMON.md). The first 50 such stories are the first 50 stories of 06e's
# list (none of those is a duplicate); the 200-prompt list differs from 06e's (which contains 50 duplicated stories).
_dup = json.load(open(os.path.join(ROOT, "results", "tinystories_eval_v1_flags.json")))["dup"]
starts = [int(s) for k, (s, e) in enumerate(zip(story_starts, list(story_starts[1:]) + [len(ev)])) if e - s >= 40 and not _dup[k]][:200]
IDX = tc.cached_index(200_000_000, V)
E = tf.prepare_index_escape(*IDX)
R = {"machine": machine, "threads": 1, "prompt_tokens": PROMPT, "new_tokens": NEW, "reps": opts["reps"], "models": {},
     "prompts": "first 50 / 200 evaluation stories with >= 40 tokens and dup = 0 (not verbatim in the train file)",
     "order_of_timing": "for each of 50 / 200 prompts: `reps` rounds, every (model, engine) pair timed once per round"}
jobs = []          # (model name, config name, fn(prompt) -> (tokens, tail evaluations, trunk calls))
for name in names:
    meta = json.load(open(os.path.join(ROOT, "results", f"p5_ts_{name}.json")))
    A = meta["args"]
    assert int(A["n_index"]) == 200_000_000
    state = torch.load(os.path.join(ROOT, "data", "ckpt", f"p5_{name}.pt"), map_location="cpu")["model"]
    m = int(A["m"])
    LW, heads, ew, eb, a, off, TW, theads, win, proj, K = tr.load_trunk(state)
    assert K == int(A["K"]) and PROMPT + NEW <= int(A["T"])
    FL, FT, winT, projT = tr.prepare_fast(LW, TW, win, proj)
    SC = tf.prepare_screen(FL[0])
    ref = lambda p, mode, on, LW=LW, heads=heads, ew=ew, eb=eb, a=a, off=off, TW=TW, theads=theads, win=win, proj=proj, K=K, m=m: \
        tr.generate_trunk(p, NEW, m, mode, K, on, *LW, heads, ew, eb, a, off, *TW, theads, win, proj, *IDX)
    fast = lambda p, mode, on, FL=FL, heads=heads, ew=ew, eb=eb, a=a, off=off, FT=FT, theads=theads, winT=winT, projT=projT, K=K, m=m, SC=SC: \
        tr.generate_trunk_fast(p, NEW, m, mode, K, on, *FL, heads, ew, eb, a, off, *FT, theads, winT, projT, *E, *SC)[:3]
    cfgs = {"ref_exact": lambda p, f=ref: f(p, 0, 1), "ref_always_tail": lambda p, f=ref: f(p, 1, 1),
            "ref_head_only": lambda p, f=ref: f(p, 2, 1), "fast_exact": lambda p, f=fast: f(p, 0, 1),
            "fast_head_only": lambda p, f=fast: f(p, 2, 1)}
    if K:
        cfgs["fast_trunk_off"] = lambda p, f=fast: f(p, 0, 0)
    else:
        W2, heads2, ew2, eb2, a2, off2 = ti.load_escape({k[5:]: v for k, v in state.items() if k.startswith("head.")})
        FW2 = tf.prepare(W2); SC2 = tf.prepare_screen(FW2[0])
        cfgs["w7_ref_exact"] = lambda p, W2=W2, heads2=heads2, ew2=ew2, eb2=eb2, a2=a2, off2=off2, m=m: \
            ti.generate_escape(p, NEW, m, 0, *W2, heads2, ew2, eb2, a2, off2, *IDX) + (0,)
        cfgs["w7_fast_exact"] = lambda p, FW2=FW2, heads2=heads2, ew2=ew2, eb2=eb2, a2=a2, off2=off2, m=m, SC2=SC2: \
            tf.generate_escape_fast(p, NEW, m, 0, *FW2, heads2, ew2, eb2, a2, off2, *E, *SC2)[:2] + (0,)
    for f in cfgs.values():
        f(ev[:PROMPT])                                                      # compile
    for c, f in cfgs.items():
        jobs.append((name, c, f))
    ev_ = meta.get("eval", {})
    R["models"][name] = {"args": A, "K": K, "eval_bits_per_byte_excl_first_token": ev_.get("bits_per_byte_excl_first_token"),
                         "madds": ev_.get("madds"), "bytes_per_content_token": ev_.get("bytes_per_content_token"), "runs": {}}
    # ---- the compiled path against the PyTorch model (exact greedy tokens) ---------------------------------
    if opts["check"]:
        model = TrunkHead(V, int(A["d"]), int(A["L"]), int(A["T"]), m, IDX, K, int(A["D"]), int(A["Lt"]), bool(int(A["prior"])),
                          float(A.get("inj_scale", 1.0)), bool(int(A.get("gate", 0))), bool(int(A.get("detach_in", 0)))).eval()
        model.load_compat(state)
        same_ref = same_fast = 0
        with torch.no_grad():
            for s in starts[:opts["check"]]:
                seq = [int(v) for v in ev[s:s + PROMPT]]
                for _ in range(NEW):
                    x = torch.tensor([seq])
                    seq.append(int(model.logp(x, torch.zeros_like(x))[4][0, -1]))
                same_ref += int(list(cfgs["ref_exact"](ev[s:s + PROMPT])[0]) == seq)
                same_fast += int(list(cfgs["fast_exact"](ev[s:s + PROMPT])[0]) == seq)
        R["models"][name]["pytorch_check"] = {"prompts": opts["check"], "reference_engine_identical": same_ref, "fast_engine_identical": same_fast}
        print(name, "PyTorch check: reference engine", same_ref, "fast engine", same_fast, "of", opts["check"], flush=True)
        del model

outs = {}
for nseq in ((50, 200) if opts["n200"] else (50,)):
    best = {(n, c): 1e9 for n, c, _ in jobs}
    alls = {(n, c): [] for n, c, _ in jobs}
    for rep in range(opts["reps"]):
        for n, c, fn in jobs:
            t0 = time.perf_counter()
            res = [fn(ev[s:s + PROMPT]) for s in starts[:nseq]]
            dt = time.perf_counter() - t0
            alls[(n, c)].append(dt); best[(n, c)] = min(best[(n, c)], dt)
            outs[(n, c)] = res
    for n, c, _ in jobs:
        res = outs[(n, c)]
        nb = sum(len(tk.decode([int(t) for t in r[0][PROMPT:]], skip_special_tokens=False).encode("utf-8")) for r in res)
        b = best[(n, c)]
        R["models"][n]["runs"].setdefault(str(nseq), {})[c] = {
            "sequences": nseq, "seconds_best": b, "seconds_all_rounds": alls[(n, c)], "new_tokens_per_s": nseq * NEW / b,
            "generated_utf8_bytes": nb, "generated_bytes_per_s": nb / b, "us_per_token": 1e6 * b / (nseq * NEW),
            "tail_evaluations_per_new_token": sum(int(r[1]) for r in res) / (nseq * NEW),
            "trunk_calls_per_sequence": sum(int(r[2]) for r in res) / nseq}
        print(nseq, n, c, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in R["models"][n]["runs"][str(nseq)][c].items()
                           if k != "seconds_all_rounds"}, flush=True)
for n in names:
    g = lambda c: [r[0] for r in outs[(n, c)]]
    M = R["models"][n]
    M["outputs_identical_exact_vs_always_tail"] = bool(all((x == y).all() for x, y in zip(g("ref_exact"), g("ref_always_tail"))))
    M["outputs_identical_fast_vs_reference_engine"] = bool(all((x == y).all() for x, y in zip(g("ref_exact"), g("fast_exact"))))
    M["head_only_sequences_identical_to_exact"] = float(np.mean([(x == y).all() for x, y in zip(g("ref_head_only"), g("ref_exact"))]))
    if M["K"] == 0:
        M["outputs_identical_to_w7_generate_escape"] = bool(all((x == y).all() for x, y in zip(g("ref_exact"), g("w7_ref_exact"))))
        M["outputs_identical_to_w7_generate_escape_fast"] = bool(all((x == y).all() for x, y in zip(g("ref_exact"), g("w7_fast_exact"))))
    else:
        M["trunk_off_sequences_identical_to_exact"] = float(np.mean([(x == y).all() for x, y in zip(g("fast_trunk_off"), g("ref_exact"))]))
    o = g("ref_exact")[0]
    M["sample_continuation"] = tk.decode([int(t) for t in o[:PROMPT]]) + " || " + tk.decode([int(t) for t in o[PROMPT:]])
    print(n, {k: v for k, v in M.items() if k.startswith("outputs") or k.endswith("to_exact")}, flush=True)
    print(M["sample_continuation"], flush=True)
json.dump(R, open(os.path.join(ROOT, "results", f"p5_cpu_inference_{OUT}.json"), "w"), indent=1)
