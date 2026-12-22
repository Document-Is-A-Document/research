"""EXP-n1d (worker n1): laptop throughput of the two-lane configurations, modelled from the measured hardware
constants of MATHEMATICAL_RESULTS.md M0. EVERY NUMBER PRODUCED HERE IS AN ESTIMATE, not a measurement.

  python experiments/n1_estimate.py [r_fast=<tokens/s of the CPU fast lane> timing=<results/n1_decode_timing_*.json>]

Model (M1/M2, one stream):
  a GPU pass that evaluates F flops and reads W bytes of weights takes  t = max(F / P_gpu, W / B_gpu) + tau_gpu
  P_gpu = 1.78e12 flop/s (fp32), B_gpu = 179e9 bytes/s, tau_gpu = 83e-6 s per call with the result read back.
  Dense model alone, one token per pass:  F = 2 (N_core + V d),  W = 4 (N_core + V d)  (fp32, every weight read once
  per token, attention over the cache ignored as elsewhere in the repository).
  Heavy lane of the two-lane system, one pass per block of K tokens, trunk only (no output layer):
       t_heavy(K) = max(K * 2 N_core / P_gpu, 4 N_core / B_gpu) + tau_gpu
  Family P (pipelined): the heavy pass over block j-2 has a whole block time to finish, so the stream runs at
       r_P(K) = min(r_fast, K / t_heavy(K))
  Family S (synchronous): the heavy pass sits between two blocks:
       r_S(K) = K / (K / r_fast + t_heavy(K))
  r_fast is the fast lane's single-thread CPU rate; the value used is a CLOUD-CPU measurement of this project
  (not the laptop's CPU), which is a second reason every output is an estimate.
Out: results/n1_laptop_estimate.json
"""
import glob, json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = dict(r_fast=0.0, timing="")
for kv in sys.argv[1:]:
    k, v = kv.split("=", 1)
    A[k] = float(v) if k == "r_fast" else v
P_GPU, B_GPU, TAU, TAU_ASYNC = 1.78e12, 179e9, 83e-6, 36e-6
V_PUB = 50257
# published GPT-Neo TinyStories models: d, layers -> core multiply-adds per token L (4 d^2 + 2 d 4d) = 12 L d^2
PUB = {"1M": (64, 8), "3M": (128, 8), "8M": (256, 8), "28M": (512, 8), "33M": (768, 4)}


def core_madds(d, L):
    return 12 * L * d * d


def dense_alone(d, L, V=V_PUB):
    n = core_madds(d, L) + V * d
    t = max(2 * n / P_GPU, 4 * n / B_GPU) + TAU
    return {"madds_per_token": n, "flop_bound_tok_s": P_GPU / (2 * n), "bandwidth_bound_tok_s": B_GPU / (4 * n),
            "call_bound_tok_s": 1 / TAU, "tokens_per_s": 1 / t}


def t_heavy(d, L, K):
    n = core_madds(d, L)
    return max(K * 2 * n / P_GPU, 4 * n / B_GPU) + TAU


src = "argument r_fast"
r_fast = A["r_fast"]
timing = None
if not r_fast:
    cand = [A["timing"]] if A["timing"] else sorted(glob.glob(os.path.join(ROOT, "results", "n1_decode_timing_*.json")))
    if cand:
        timing = json.load(open(cand[-1]))
        fl = {k: v for k, v in timing["models"].items() if v["d"] == 128}
        r_fast = float(sorted(v["fast_lane_tokens_per_s_median"] for v in fl.values())[len(fl) // 2])
        src = f"median over the d=128 models of {os.path.basename(cand[-1])} (median of rounds; cloud CPU, 1 thread, exact greedy)"
assert r_fast > 0, "give r_fast=... or run experiments/n1_decode_timing.py first"
R = {"LABEL": "ESTIMATE - modelled from the hardware constants of M0, nothing here was measured on the laptop",
     "constants_M0": {"P_gpu_flop_s_fp32": P_GPU, "B_gpu_bytes_s": B_GPU, "tau_gpu_s_readback": TAU},
     "r_fast_tokens_per_s": r_fast, "r_fast_source": src,
     "dense_models_alone_on_the_gpu_one_token_per_pass": {k: dense_alone(*v) for k, v in PUB.items()},
     "two_lane": {}}
for heavy in ("28M", "8M"):
    d, L = PUB[heavy]
    rows = {}
    for K in (1, 2, 4, 8, 16, 32):
        th = t_heavy(d, L, K)
        rows[K] = {"t_heavy_pass_us": th * 1e6, "heavy_lane_capacity_tok_s": K / th,
                   "heavy_pass_limited_by": "arithmetic" if K * 2 * core_madds(d, L) / P_GPU > 4 * core_madds(d, L) / B_GPU else "weight bandwidth",
                   "P_tokens_per_s": min(r_fast, K / th), "P_limited_by": "fast lane (CPU)" if r_fast <= K / th else "heavy lane (GPU)",
                   "S_tokens_per_s": K / (K / r_fast + th),
                   "gpu_flop_per_token": 2 * core_madds(d, L), "gpu_utilisation_P": min(r_fast, K / th) * 2 * core_madds(d, L) / P_GPU}
    R["two_lane"][heavy] = {"heavy_trunk_madds_per_position": core_madds(d, L), "by_K": rows,
                            "heavy_model_alone_tokens_per_s": dense_alone(d, L)["tokens_per_s"]}
json.dump(R, open(os.path.join(ROOT, "results", "n1_laptop_estimate.json"), "w"), indent=1)
print("ESTIMATE (not measured). r_fast =", round(r_fast), "tok/s:", src)
print("dense alone on the GPU, tok/s:", {k: round(v["tokens_per_s"]) for k, v in R["dense_models_alone_on_the_gpu_one_token_per_pass"].items()})
for heavy in R["two_lane"]:
    print("heavy lane", heavy, "| K: P tok/s, S tok/s, heavy capacity")
    for K, e in R["two_lane"][heavy]["by_K"].items():
        print("  ", K, round(e["P_tokens_per_s"]), round(e["S_tokens_per_s"]), round(e["heavy_lane_capacity_tok_s"]), e["P_limited_by"])
