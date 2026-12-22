"""Worker v1, item 2 (anomaly AN3): does a speculative verification pass get disproportionately more expensive
between k = 2 and k = 4 draft tokens on a CPU?

ONE process, everything interleaved. A "pass at k" is what implementations/spec_decode.py does at every step: the
model is run over n = 1 + k new positions (the token not yet in the cache plus k draft tokens) on top of a KV cache,
and the arg-max of every position is taken. Earlier numbers (results/exp03c_loop_*.json, key pass_seconds_by_k)
came from spec_decode.measure_alpha: each k timed as one block of 12 consecutive passes, k ascending, one thread
count per process, so drift and warm-up were confounded with k.

  python experiments/v1_an3_pass_time.py [model_dir] [machine label] [key=value ...]
     rounds=30          rounds of part A (every (threads, k, variant) combination is timed once per round)
     cache=200          tokens in the fixed KV cache of part A
     ks=0,1,2,3,4,5,6,7,8,12,16
     threads=1,4        thread counts, switched inside the process with torch.set_num_threads
     other_caches=50,400   part B: the full pass also on caches of these lengths (rounds_b rounds)
     rounds_b=12
     op_reps=30         part C: repetitions per (shape, n, threads) of the single matrix products
     loop_prompts=24    part D: test prompts decoded by the real loop for every k of loop_ks, interleaved per prompt
     loop_ks=0,2,4,8,16
     out=results/v1_an3_pass_time.json

Part A (the question). Per round, for each thread count (order alternates between rounds), after one untimed pass,
for each k in an order rotated by one every round, four timings:
     full/crop   model(x, past_key_values=cache) + arg-max of all positions; the SAME cache object is cropped back to
                 `cache` tokens after the pass (exactly what the loop and measure_alpha do)
     full/copy   the same pass on a fresh deep copy of the pristine cache (copy and discard are not timed): the cache
                 is bit-for-bit the same object state for every k
     body        the transformer stack only (model.model), cropped cache
     head        the vocabulary projection + arg-max on the hidden states of that pass
  Wall time and process CPU time of each pass are recorded; CPU/wall is the number of busy cores during the pass,
  i.e. the threading actually obtained (verified from inside the process, not assumed).
Part B: full/crop on other cache lengths (does the cost of a position depend on the cache?).
Part C: the matrix products a pass consists of (torch.nn.functional.linear with the model's own weight matrices of
        each shape, input of n rows), per shape, n and thread count: where a step, if any, comes from.
Part D: the real loop (spec_decode.decode with the suffix stores of EXP-03) with a wrapper that records positions
        fed, cache length, wall and CPU seconds of every model call: is a pass in the loop as expensive as part A says?
Out: one JSON with every raw sample, medians, fits and the break-even table.
Every timing is of the machine this runs on (label passed in); nothing here is a quality number.
"""
import copy, gzip, json, os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from hf_compat import load_causal_lm, crop_cache, cache_len, versions  # noqa: E402
import spec_decode  # noqa: E402
from suffix_store import SuffixStore  # noqa: E402

pos = [a for a in sys.argv[1:] if "=" not in a]
opt = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
model_dir = pos[0] if pos else "models/SmolLM2-135M-Instruct"
machine = pos[1] if len(pos) > 1 else "unlabelled"
name = os.path.basename(model_dir.rstrip("/"))
ROUNDS = int(opt.get("rounds", 30))
CACHE = int(opt.get("cache", 200))
KS = [int(x) for x in opt.get("ks", "0,1,2,3,4,5,6,7,8,12,16").split(",")]
THREADS = [int(x) for x in opt.get("threads", "1,4").split(",")]
OTHER = [int(x) for x in opt.get("other_caches", "50,400").split(",") if x]
ROUNDS_B = int(opt.get("rounds_b", 12))
OP_REPS = int(opt.get("op_reps", 30))
LOOP_PROMPTS = int(opt.get("loop_prompts", 24))
LOOP_KS = [int(x) for x in opt.get("loop_ks", "0,2,4,8,16").split(",") if x]
out_path = os.path.join(ROOT, opt.get("out", "results/v1_an3_pass_time.json"))

with gzip.open(os.path.join(ROOT, "results", f"exp03_gen_{name}.json.gz"), "rt") as f:
    G = json.load(f)
model = load_causal_lm(os.path.join(ROOT, model_dir), torch.float32)
cfg = model.config
text = []
for it in G["test"]:                                   # real model text (prompt + its own greedy answer), concatenated
    text += it["prompt"] + it["gen"]
    if len(text) >= max([CACHE] + OTHER) + max(KS) + 1:
        break
KMAX = max(KS)

R = {"what": "AN3: pass time against draft length k, one process, interleaved; see experiments/v1_an3_pass_time.py",
     "model": name, "machine": machine, "cache_tokens": CACHE, "ks": KS, "threads_tested": THREADS, "rounds": ROUNDS,
     "cpus_visible": os.cpu_count(), "affinity": sorted(os.sched_getaffinity(0)),
     "omp_num_threads_env": os.environ.get("OMP_NUM_THREADS"), "torch_parallel_info": torch.__config__.parallel_info(),
     "blas": [ln.strip() for ln in torch.__config__.show().splitlines() if "BLAS" in ln or "LAPACK" in ln or "MKL" in ln][:6],
     "model_shape": {"hidden": cfg.hidden_size, "layers": cfg.num_hidden_layers, "intermediate": cfg.intermediate_size,
                     "heads": cfg.num_attention_heads, "kv_heads": getattr(cfg, "num_key_value_heads", None), "vocab": cfg.vocab_size,
                     "parameters": int(sum(p.numel() for p in model.parameters()))}}
R.update(versions())


def save():
    with open(out_path + ".tmp", "w") as f:
        json.dump(R, f, indent=1)
    os.replace(out_path + ".tmp", out_path)


def loadavg():
    return float(open("/proc/loadavg").read().split()[0])


@torch.no_grad()
def make_cache(n):
    return model(torch.tensor([text[:n]]), use_cache=True).past_key_values


def timed(fn):
    c0 = time.process_time(); t0 = time.perf_counter()
    r = fn()
    t1 = time.perf_counter(); c1 = time.process_time()
    return r, t1 - t0, c1 - c0


@torch.no_grad()
def full_pass(x, cache):
    o = model(x, past_key_values=cache, use_cache=True)
    o.logits[0].argmax(-1).tolist()
    return o


@torch.no_grad()
def body_pass(x, cache):
    return model.model(x, past_key_values=cache, use_cache=True)


@torch.no_grad()
def head_pass(h):
    return model.lm_head(h)[0].argmax(-1).tolist()


# ---------------------------------------------------------------------------------------------------------------------
# Part A
# ---------------------------------------------------------------------------------------------------------------------
pristine = make_cache(CACHE)
work = copy.deepcopy(pristine)
assert cache_len(work) == CACHE
X = {k: torch.tensor([text[CACHE:CACHE + 1 + k]]) for k in KS}
VARIANTS = ("full_crop", "full_copy", "body", "head")
S = {str(t): {v: {str(k): {"wall": [], "cpu": []} for k in KS} for v in VARIANTS} for t in THREADS}
for th in THREADS:                                     # warm-up of every code path at every thread count, untimed
    torch.set_num_threads(th)
    for k in KS:
        work = crop_cache(full_pass(X[k], work).past_key_values, 1 + k)
t_start = time.time(); la = []
for r in range(ROUNDS):
    for th in (THREADS if r % 2 == 0 else THREADS[::-1]):
        torch.set_num_threads(th)
        assert torch.get_num_threads() == th
        work = crop_cache(full_pass(X[0], work).past_key_values, 1)          # untimed pass after the switch
        order = KS[r % len(KS):] + KS[:r % len(KS)]
        for k in order:
            rec = S[str(th)]
            o, w, c = timed(lambda: full_pass(X[k], work))
            work = crop_cache(o.past_key_values, 1 + k); assert cache_len(work) == CACHE
            rec["full_crop"][str(k)]["wall"].append(w); rec["full_crop"][str(k)]["cpu"].append(c)
            fresh = copy.deepcopy(pristine)
            o, w, c = timed(lambda: full_pass(X[k], fresh))
            del o, fresh
            rec["full_copy"][str(k)]["wall"].append(w); rec["full_copy"][str(k)]["cpu"].append(c)
            o, w, c = timed(lambda: body_pass(X[k], work))
            h = o.last_hidden_state
            work = crop_cache(o.past_key_values, 1 + k)
            rec["body"][str(k)]["wall"].append(w); rec["body"][str(k)]["cpu"].append(c)
            _, w, c = timed(lambda: head_pass(h))
            rec["head"][str(k)]["wall"].append(w); rec["head"][str(k)]["cpu"].append(c)
    la.append(loadavg())
    if r % 5 == 4:
        print("part A round", r + 1, "of", ROUNDS, round(time.time() - t_start), "s, load", la[-1], flush=True)
R["part_A_seconds"] = time.time() - t_start
R["part_A_load_average_1min_by_round"] = la
R["part_A_samples_seconds"] = S


def summarise(samples):
    """samples: {k: {"wall": [...], "cpu": [...]}} -> medians, quartiles, busy cores, linear fit over n = 1 + k."""
    ks = sorted(int(k) for k in samples)
    med = {k: float(np.median(samples[str(k)]["wall"])) for k in ks}
    out = {"median_ms": {str(k): 1e3 * med[k] for k in ks},
           "q25_ms": {str(k): 1e3 * float(np.percentile(samples[str(k)]["wall"], 25)) for k in ks},
           "q75_ms": {str(k): 1e3 * float(np.percentile(samples[str(k)]["wall"], 75)) for k in ks},
           "min_ms": {str(k): 1e3 * float(np.min(samples[str(k)]["wall"])) for k in ks},
           "busy_cores_cpu_over_wall": {str(k): float(np.sum(samples[str(k)]["cpu"]) / np.sum(samples[str(k)]["wall"])) for k in ks},
           "repeats": len(samples[str(ks[0])]["wall"])}
    n = np.array([1 + k for k in ks], dtype=np.float64); t = np.array([med[k] for k in ks])
    A_ = np.stack([np.ones_like(n), n], 1)
    (f, p), *_ = np.linalg.lstsq(A_, t, rcond=None)
    res = t - A_ @ np.array([f, p])
    out["fit_all_k"] = {"fixed_ms": 1e3 * f, "per_position_ms": 1e3 * p, "max_abs_residual_ms": 1e3 * float(np.abs(res).max()),
                        "residual_ms_by_k": {str(k): 1e3 * float(x) for k, x in zip(ks, res)}}
    if 0 in med:
        out["ratio_to_one_token_pass"] = {str(k): med[k] / med[0] for k in ks}
        out["alpha_by_k"] = {str(k): (med[k] / med[0] - 1) / k for k in ks if k}
        out["increment_ms_per_added_position"] = {f"{a}->{b}": 1e3 * (med[b] - med[a]) / (b - a) for a, b in zip(ks[:-1], ks[1:])}
    # paired ratio per round (same round, same thread count): removes drift between rounds
    if 0 in med:
        w0 = np.array(samples["0"]["wall"])
        out["paired_ratio_to_one_token_pass_median_q25_q75"] = {
            str(k): [float(np.percentile(np.array(samples[str(k)]["wall"]) / w0, q)) for q in (50, 25, 75)] for k in ks}
    return out


R["part_A"] = {t: {v: summarise(S[t][v]) for v in VARIANTS} for t in S}
save()
for t in S:
    print(f"threads={t}  median ms by k (full pass, cropped cache):",
          {k: round(v, 1) for k, v in R["part_A"][t]["full_crop"]["median_ms"].items()}, flush=True)

# ---------------------------------------------------------------------------------------------------------------------
# Part B: other cache lengths
# ---------------------------------------------------------------------------------------------------------------------
SB = {}
for C in OTHER:
    cache_c = make_cache(C)
    Xc = {k: torch.tensor([text[C:C + 1 + k]]) for k in KS}
    SB[str(C)] = {str(t): {str(k): {"wall": [], "cpu": []} for k in KS} for t in THREADS}
    for r in range(ROUNDS_B):
        for th in (THREADS if r % 2 == 0 else THREADS[::-1]):
            torch.set_num_threads(th)
            cache_c = crop_cache(full_pass(Xc[0], cache_c).past_key_values, 1)
            for k in KS[r % len(KS):] + KS[:r % len(KS)]:
                o, w, c = timed(lambda: full_pass(Xc[k], cache_c))
                cache_c = crop_cache(o.past_key_values, 1 + k); assert cache_len(cache_c) == C
                SB[str(C)][str(th)][str(k)]["wall"].append(w); SB[str(C)][str(th)][str(k)]["cpu"].append(c)
    del cache_c
R["part_B_samples_seconds"] = SB
R["part_B"] = {C: {t: summarise(SB[C][t]) for t in SB[C]} for C in SB}
save()
print("part B done", flush=True)

# ---------------------------------------------------------------------------------------------------------------------
# Part C: the matrix products of one pass, shape by shape
# ---------------------------------------------------------------------------------------------------------------------
layer0 = model.model.layers[0]
mods = {"q_proj": layer0.self_attn.q_proj, "k_proj": layer0.self_attn.k_proj, "v_proj": layer0.self_attn.v_proj,
        "o_proj": layer0.self_attn.o_proj, "gate_proj": layer0.mlp.gate_proj, "up_proj": layer0.mlp.up_proj,
        "down_proj": layer0.mlp.down_proj, "lm_head": model.lm_head}
NL = cfg.num_hidden_layers
SC = {}
NS_C = [1 + k for k in KS]
with torch.no_grad():
    for nm, m in mods.items():
        W = m.weight
        SC[nm] = {"shape_out_in": list(W.shape), "per_pass_multiplicity": 1 if nm == "lm_head" else NL,
                  "by_threads": {str(t): {str(n): [] for n in NS_C} for t in THREADS}}
        xs = {n: torch.randn(1, n, W.shape[1]) for n in NS_C}
        for rep in range(OP_REPS + 2):
            for th in (THREADS if rep % 2 == 0 else THREADS[::-1]):
                torch.set_num_threads(th)
                F.linear(xs[1], W)
                for n in NS_C[rep % len(NS_C):] + NS_C[:rep % len(NS_C)]:
                    t0 = time.perf_counter()
                    F.linear(xs[n], W)
                    dt = time.perf_counter() - t0
                    if rep >= 2:
                        SC[nm]["by_threads"][str(th)][str(n)].append(dt)
R["part_C_note"] = ("one torch.nn.functional.linear call on the weight matrix of layer 0 (or the output layer), input [1, n, d_in]; "
                    "the weights of one matrix fit in the cache here and are re-used by consecutive calls, unlike in a real pass, "
                    "where every matrix of the model is streamed from memory once per pass: this part shows kernel behaviour, not pass cost")
R["part_C"] = {nm: {"shape_out_in": v["shape_out_in"], "per_pass_multiplicity": v["per_pass_multiplicity"],
                    "median_us": {t: {n: 1e6 * float(np.median(x)) for n, x in d.items()} for t, d in v["by_threads"].items()}}
               for nm, v in SC.items()}
save()
print("part C done", flush=True)

# ---------------------------------------------------------------------------------------------------------------------
# Part D: the real loop, every model call traced
# ---------------------------------------------------------------------------------------------------------------------
if LOOP_PROMPTS and LOOP_KS:
    SEP, TAIL, MAX_N, EOS, MAX_NEW = G["vocab"] + 7, 16, 16, G["eos"], G["max_new"]
    seq = []
    for d in G["store"]:
        seq += d["prompt"][-TAIL:] + d["gen"] + [SEP]
    store = SuffixStore(np.asarray(seq, dtype=np.int64), SEP, max_n=MAX_N)

    class Traced:
        """callable with the interface spec_decode.decode uses; records every model call."""
        def __init__(self, m):
            self.m, self.log = m, []

        def __call__(self, inp, past_key_values=None, use_cache=True):
            c = cache_len(past_key_values)
            c0 = time.process_time(); t0 = time.perf_counter()
            out = self.m(inp, past_key_values=past_key_values, use_cache=use_cache)
            t1 = time.perf_counter(); c1 = time.process_time()
            self.log.append((int(inp.shape[1]), int(c), t1 - t0, c1 - c0))
            return out

    tr = Traced(model)
    tests = G["test"][:LOOP_PROMPTS]
    D = {str(t): {str(k): {"tokens": 0, "passes": 0, "drafted": 0, "wall": 0.0, "model_seconds_decode": 0.0, "draft_seconds": 0.0,
                           "mismatch_vs_reference": 0, "calls": []} for k in LOOP_KS} for t in THREADS}
    t_start = time.time()
    for i, it in enumerate(tests):
        for th in (THREADS if i % 2 == 0 else THREADS[::-1]):
            torch.set_num_threads(th)
            for k in LOOP_KS[i % len(LOOP_KS):] + LOOP_KS[:i % len(LOOP_KS)]:
                tr.log = []
                t0 = time.perf_counter()
                g, p, dr, a, b = spec_decode.decode(tr, it["prompt"], k, store=store, use_store=True, use_ctx=True, dev="cpu",
                                                    eos=EOS, max_new=MAX_NEW, max_n=MAX_N)
                w = time.perf_counter() - t0
                rec = D[str(th)][str(k)]
                rec["tokens"] += len(g); rec["passes"] += p; rec["drafted"] += dr; rec["wall"] += w
                rec["model_seconds_decode"] += a; rec["draft_seconds"] += b
                rec["mismatch_vs_reference"] += int(g != it["gen"])
                rec["calls"] += [[i] + list(x) for x in tr.log]
        if i % 4 == 3:
            print("part D prompt", i + 1, "of", len(tests), round(time.time() - t_start), "s", flush=True)
    R["part_D_seconds"] = time.time() - t_start
    R["part_D_note"] = ("calls: [prompt index, positions fed, cache length before the call, wall seconds, process CPU seconds] for every "
                        "model call of spec_decode.decode; the first call of a prompt (cache length 0) processes the whole prompt")
    summ = {}
    for t in D:
        summ[t] = {}
        g0 = D[t].get("0")
        for k, rec in D[t].items():
            calls = np.array([c for c in rec["calls"] if c[2] > 0], dtype=np.float64)      # passes on a cache (not the prompt pass)
            first = np.array([c for c in rec["calls"] if c[2] == 0], dtype=np.float64)
            s = {"prompts": len(tests), "tokens": rec["tokens"], "passes": rec["passes"], "tokens_per_pass": rec["tokens"] / rec["passes"],
                 "drafted_positions_per_pass": rec["drafted"] / rec["passes"], "prompts_differing_from_reference": rec["mismatch_vs_reference"],
                 "wall_seconds": rec["wall"], "tok_per_s": rec["tokens"] / rec["wall"],
                 "mean_ms_per_pass_on_cache": 1e3 * float(calls[:, 3].mean()), "median_ms_per_pass_on_cache": 1e3 * float(np.median(calls[:, 3])),
                 "mean_positions_fed_per_pass_on_cache": float(calls[:, 1].mean()), "mean_cache_length": float(calls[:, 2].mean()),
                 "busy_cores_cpu_over_wall": float(calls[:, 4].sum() / calls[:, 3].sum()),
                 "seconds_in_prompt_passes": float(first[:, 3].sum()), "seconds_in_passes_on_cache": float(calls[:, 3].sum()),
                 "draft_seconds": rec["draft_seconds"],
                 "by_positions_fed": {str(int(n)): {"passes": int((calls[:, 1] == n).sum()),
                                                    "median_ms": 1e3 * float(np.median(calls[calls[:, 1] == n, 3])),
                                                    "mean_cache_length": float(calls[calls[:, 1] == n, 2].mean())}
                                      for n in np.unique(calls[:, 1])}}
            if g0 is not None:
                s["speedup_vs_plain_greedy_same_prompts_same_threads"] = (rec["tokens"] / rec["wall"]) / (g0["tokens"] / g0["wall"])
            summ[t][k] = s
        # one regression over all passes on a cache, all k: seconds = F + P * positions + Q * cache length
        allc = np.array([c for rec in D[t].values() for c in rec["calls"] if c[2] > 0], dtype=np.float64)
        A_ = np.stack([np.ones(len(allc)), allc[:, 1], allc[:, 2] / 100.0], 1)
        coef, *_ = np.linalg.lstsq(A_, allc[:, 3], rcond=None)
        summ[t]["regression_all_passes"] = {"passes": int(len(allc)), "fixed_ms": 1e3 * coef[0], "per_position_ms": 1e3 * coef[1],
                                            "per_100_cache_tokens_ms": 1e3 * coef[2],
                                            "rms_residual_ms": 1e3 * float(np.sqrt(((A_ @ coef - allc[:, 3]) ** 2).mean()))}
    R["part_D"] = summ
    R["part_D_calls"] = {t: {k: rec["calls"] for k, rec in D[t].items()} for t in D}
    save()
    for t in summ:
        print("threads", t, {k: (round(v["tokens_per_pass"], 2), round(v["mean_ms_per_pass_on_cache"], 1), round(v.get("speedup_vs_plain_greedy_same_prompts_same_threads", 0), 3))
                             for k, v in summ[t].items() if k != "regression_all_passes"}, summ[t]["regression_all_passes"], flush=True)
print("done", out_path)
