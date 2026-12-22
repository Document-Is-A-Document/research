"""EXP-n1c (worker n1): same-session decoding speed of the fast lane alone and of the lagged fast lane, and the cost
of the heavy passes, on ONE CPU thread. Cloud CPU child container, NOT target hardware.

  OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 python experiments/n1_decode_timing.py OUT name=fast_s0,P8_s0,S8_s0
         [teacher=28M prompts=50 new=100 prompt_len=16 rounds=3 teacher_alone=20 machine=...]
     each name: a run of experiments/n1_train.py (results/n1_<name>.json + data/ckpt/n1_<name>.pt)
Protocol (results/worker_w7_notes.md): greedy, batch 1, key/value cache, `new` tokens after the first `prompt_len`
tokens of each of the first `prompts` evaluation stories; the clock covers the prompt too. Models are timed
interleaved (round r: every model once), best and median over rounds are reported.
For a lagged model each prompt is first decoded by the real two-lane system (lagged_infer.FastLane.generate_two_lane:
the heavy model reads the GENERATED tokens, one pass per block of K). That gives the text, the time of the heavy
passes and their number. The fast lane is then timed alone in one compiled call per prompt, fed the heavy states
recorded in the first step (FastLane.replay; it must reproduce the same tokens): this is the per-token critical
path of the pipelined family. tokens/s reported:
  fast_lane        new tokens / fast-lane seconds (family P: the heavy lane is off the critical path)
  both_on_one_cpu  new tokens / (fast-lane + heavy-lane seconds) (family S on a machine without a second device)
Out: results/n1_decode_timing_<OUT>.json
"""
import json, os, sys, time

OUT = sys.argv[1]
A = dict(name="fast_s0", teacher="28M", prompts=50, new=100, prompt_len=16, rounds=3, teacher_alone=20, screen=1,
         machine="cloud CPU child container, not target hardware; 1 thread")
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(float(v)) if isinstance(A[k], (int, float)) else v
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import n1_common as nc  # noqa: E402
from lagged_lm import LaggedHead  # noqa: E402
from lagged_infer import FastLane  # noqa: E402
from heavy_lane import load_published  # noqa: E402

torch.set_num_threads(1)
V = nc.tok_info()["compact_vocab"]
cmap = nc.load_map()
ev = nc.load_eval().astype(np.int64)
P, NEW, NP = int(A["prompt_len"]), int(A["new"]), int(A["prompts"])
seps = np.flatnonzero(ev == nc.SEP)
prompts = []
for a, b in zip(seps[:-1] + 1, seps[1:]):
    if b - a >= P:
        prompts.append(ev[a:a + P].copy())
    if len(prompts) == NP:
        break
from tokenizers import Tokenizer  # noqa: E402
from huggingface_hub import hf_hub_download  # noqa: E402
tk = Tokenizer.from_file(hf_hub_download("openai-community/gpt2", "tokenizer.json", local_dir=os.path.join(ROOT, "models", "gpt2-tokenizer")))
nbytes = lambda t: len(tk.decode([int(cmap[v]) for v in t if v != nc.UNK], skip_special_tokens=False).encode("utf-8"))

names = A["name"].split(",")
hf_model, trunk = load_published(A["teacher"], ROOT)
IDX = None
M = {}
for nm in names:
    R = json.load(open(os.path.join(ROOT, "results", f"n1_{nm}.json")))
    a = R["args"]
    if IDX is None:
        IDX = [np.array(x) for x in nc.cached_index(int(a["n_index"]), V)]
    dg = R["heavy_state_dim"]
    assert dg in (0, trunk.d), "one heavy model per timing session"
    model = LaggedHead(V, int(a["d"]), int(a["L"]), int(a["T"]), int(a["m"]), IDX, dg, bool(int(a["prior"])), int(a["max_stale"]),
                       adapter=a["adapter"], param=a.get("param", "scaled")).eval()
    model.load_state_dict(torch.load(os.path.join(ROOT, "data", "ckpt", f"n1_{nm}.pt"), map_location="cpu")["model"])
    fl = FastLane(model, IDX, screen=bool(int(A["screen"])))
    M[nm] = dict(fl=fl, fam=a["fam"], K=int(a["K"]), d=int(a["d"]), L=int(a["L"]), bits_per_byte=R.get("eval", {}).get("all_eval_stories", {}).get("bits_per_byte_excl_first_token"))
    fl.generate_two_lane(prompts[0], 4, M[nm]["K"], M[nm]["fam"], trunk, cmap); fl.replay(prompts[0], 4)          # compile
print("models", names, "prompts", len(prompts), flush=True)

RES = {"args": A, "machine": A["machine"], "prompt_tokens": P, "new_tokens": NEW, "sequences": len(prompts), "models": {}}
# ---- step 1: the real two-lane decoding (text, heavy-lane time) ------------------------------------------------------
for nm in names:
    m = M[nm]
    outs = [m["fl"].generate_two_lane(p, NEW, m["K"], m["fam"], trunk, cmap) for p in prompts]
    m["outs"] = outs
    gen = [o["tokens"][P:] for o in outs]
    RES["models"][nm] = {"family": m["fam"], "K": m["K"], "d": m["d"], "L": m["L"], "eval_bits_per_byte": m["bits_per_byte"],
                         "generated_utf8_bytes": int(sum(nbytes(g) for g in gen)),
                         "tail_evaluations_per_new_token": sum(o["tail_evaluations"] for o in outs) / (len(prompts) * NEW),
                         "heavy_passes": int(sum(o["heavy_passes"] for o in outs)), "heavy_tokens": int(sum(o["heavy_tokens"] for o in outs)),
                         "heavy_seconds_two_lane_run": float(sum(o["heavy_seconds"] for o in outs)),
                         "fast_seconds_two_lane_run_incl_python_per_block": float(sum(o["fast_seconds"] for o in outs)),
                         "sample": tk.decode([int(cmap[v]) for v in outs[0]["tokens"] if v != nc.UNK])}
    print(nm, {k: v for k, v in RES["models"][nm].items() if k != "sample"}, flush=True)
# ---- step 2: fast lane alone, one compiled call per prompt, interleaved rounds ----------------------------------------
T_ = {nm: [] for nm in names}
for r in range(int(A["rounds"])):
    for nm in names:
        m = M[nm]
        tot = 0.0; same = True
        for p, o in zip(prompts, m["outs"]):
            toks, tails, dt = m["fl"].replay(p, NEW, o["injection"] if m["fam"] != "none" else None)
            tot += dt; same &= bool(np.array_equal(toks, o["tokens"]))
        assert same, f"replay of {nm} does not reproduce the two-lane text"
        T_[nm].append(tot)
    print("round", r, {nm: round(len(prompts) * NEW / T_[nm][-1]) for nm in names}, flush=True)
for nm in names:
    e = RES["models"][nm]
    n_new = len(prompts) * NEW
    best, med = min(T_[nm]), float(np.median(T_[nm]))
    e.update(replay_reproduces_two_lane_text=True, fast_lane_seconds_rounds=T_[nm],
             fast_lane_tokens_per_s_best=n_new / best, fast_lane_tokens_per_s_median=n_new / med,
             fast_lane_bytes_per_s_best=e["generated_utf8_bytes"] / best,
             both_on_one_cpu_tokens_per_s=n_new / (best + e["heavy_seconds_two_lane_run"]),
             heavy_seconds_per_pass=(e["heavy_seconds_two_lane_run"] / e["heavy_passes"]) if e["heavy_passes"] else 0.0)
# ---- the heavy model alone on this CPU thread (PyTorch, key/value cache, its own output layer) -------------------------
n_alone = min(int(A["teacher_alone"]), len(prompts))
if n_alone:
    W = hf_model.lm_head.weight.detach()
    t0 = time.perf_counter()
    for p in prompts[:n_alone]:
        c = trunk.new_cache()
        h = trunk.extend(torch.as_tensor(cmap[p]), c)[-1]
        for _ in range(NEW):
            nxt = int((W @ h).argmax())
            h = trunk.extend(torch.tensor([nxt]), c)[-1]
    dt = time.perf_counter() - t0
    RES["heavy_model_alone"] = {"model": f"roneneldan/TinyStories-{A['teacher']}", "loop": "own PyTorch forward, key/value cache, greedy, full 50,257-token output layer",
                                "sequences": n_alone, "new_tokens_per_s": n_alone * NEW / dt}
    print("heavy alone", RES["heavy_model_alone"], flush=True)
json.dump(RES, open(os.path.join(ROOT, "results", f"n1_decode_timing_{OUT}.json"), "w"), indent=1)
print(json.dumps({nm: {k: v for k, v in e.items() if k not in ("sample", "fast_lane_seconds_rounds")} for nm, e in RES["models"].items()}, indent=1))
