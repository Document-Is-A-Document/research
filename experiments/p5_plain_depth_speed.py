"""Task p5: decoding speed of the plain two-level model (no trunk) as a function of its depth, with UNTRAINED weights
(speed only: the time per token of these engines does not depend on the weights except through how often the tail is
evaluated, which is set by hand here).

  python experiments/p5_plain_depth_speed.py TAG [machine label]
Out: results/p5_plain_depth_speed_<TAG>.json
Models: escape_lm.Head with d=128, T=128, L = 2, 4, 6, 8 local layers, random weights (std 0.05, seed 0). L = 8 is the
size of the published TinyStories-3M core (8 layers, d=128) under the two-level head instead of the 50,257-token softmax.
Engines: tiny_infer.generate_escape (reference) and tiny_infer_fast.generate_escape_fast, the functions timed by 06e/05e.
Tail policy: never (head only, a lower bound on the time), and at a fixed quarter of the positions (the test hook
tail_mode=5 of both engines; trained models here need the tail at 4-10% of the positions, so the truth lies between).
Protocol as 06e: one thread, 100 new tokens after a 16-token prompt, the first 50 clean evaluation stories, best of 3.
Bytes/s are NOT reported (the tokens of an untrained model are not text); tokens/s and microseconds per token are.
"""
import json, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tiny_infer as ti  # noqa: E402
import tiny_infer_fast as tf  # noqa: E402
import tinystories_common as tc  # noqa: E402
from escape_lm import Head  # noqa: E402

TAG = sys.argv[1]
machine = sys.argv[2] if len(sys.argv) > 2 else "unlabelled"
torch.set_num_threads(1)
inf = tc.info()
V, SEP = inf["vocab"], inf["sep_id"]
ev = tc.load_eval().astype(np.int64)
dup = json.load(open(os.path.join(ROOT, "results", "tinystories_eval_v1_flags.json")))["dup"]
ss = np.flatnonzero(ev[:-1] == SEP)
starts = [int(s) for k, (s, e) in enumerate(zip(ss, list(ss[1:]) + [len(ev)])) if e - s >= 40 and not dup[k]][:50]
PROMPT, NEW, m, d, T = 16, 100, 64, 128, 128
IDX = tc.cached_index(200_000_000, V)
E = tf.prepare_index_escape(*IDX)
jobs = []
for L in (2, 4, 6, 8):
    torch.manual_seed(0)
    model = Head(V, d, L, T, m, IDX, 0, True)
    for p in model.parameters():
        if p.requires_grad and p.dim() > 1:
            torch.nn.init.normal_(p, std=0.05)
    W, heads, ew, eb, a, off = ti.load_escape(model.state_dict())
    FW = tf.prepare(W); SC = tf.prepare_screen(FW[0])
    for mode, label in ((2, "head_only"), (5, "tail_at_a_quarter_of_positions")):
        jobs.append((L, "reference_engine", label, lambda p, W=W, heads=heads, ew=ew, eb=eb, a=a, off=off, mode=mode:
                     ti.generate_escape(p, NEW, m, mode, *W, heads, ew, eb, a, off, *IDX)))
        jobs.append((L, "fast_engine", label, lambda p, FW=FW, heads=heads, ew=ew, eb=eb, a=a, off=off, mode=mode, SC=SC:
                     tf.generate_escape_fast(p, NEW, m, mode, *FW, heads, ew, eb, a, off, *E, *SC)))
for _, _, _, fn in jobs:
    fn(ev[:PROMPT])
best = {(L, e, l): 1e9 for L, e, l, _ in jobs}
tails = {}
for rep in range(3):
    for L, e, l, fn in jobs:
        t0 = time.perf_counter()
        res = [fn(ev[s:s + PROMPT]) for s in starts]
        best[(L, e, l)] = min(best[(L, e, l)], time.perf_counter() - t0)
        tails[(L, e, l)] = sum(int(r[1]) for r in res) / (len(starts) * NEW)
R = {"machine": machine, "threads": 1, "weights": "untrained (normal, std 0.05, seed 0): speed only", "d": d, "T": T, "m": m,
     "prompt_tokens": PROMPT, "new_tokens": NEW, "sequences": len(starts), "runs": []}
for L, e, l, _ in jobs:
    b = best[(L, e, l)]
    R["runs"].append({"local_layers": L, "engine": e, "tail_policy": l, "tail_evaluations_per_new_token": tails[(L, e, l)],
                      "madds_per_token_core": L * 12 * d * d, "new_tokens_per_s": len(starts) * NEW / b,
                      "us_per_token": 1e6 * b / (len(starts) * NEW)})
    print(R["runs"][-1], flush=True)
json.dump(R, open(os.path.join(ROOT, "results", f"p5_plain_depth_speed_{TAG}.json"), "w"), indent=1)
