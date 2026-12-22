"""EXP-08d: how much a LENIENT verifier would raise tokens per large-model pass (proxy from the stored per-token data).

Exact speculation accepts a drafted token only if it is the target's argmax. A lenient ("typical acceptance") verifier
accepts the drafter's token x when the target gives it at least tau times the probability of its own best token:
P_L(x) >= tau * max P_L.  tau = 1 is exact greedy verification.  The output is then no longer the target's greedy text;
the per-token price is reported as the target's log-probability given up, log2(max P_L / P_L(x)), averaged over ALL tokens.

Inputs: data/gap/ts_<MODEL>.npz (08a): top-8 ids and probabilities of every model at every scored token.
P_L(x) is known when x is among the target's 8 best tokens; otherwise it is below the 8th probability and x is rejected
(for tau >= 0.1 this loses nothing unless the 8th probability exceeds tau * max, which is counted and reported).
Teacher-forced on human-written text: a proxy, as in 08b (no text is generated here, so quality is NOT measured).
  python experiments/08d_lenient_acceptance.py  ->  results/exp08d_lenient_acceptance.json
"""
import json, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = {m: dict(np.load(os.path.join(ROOT, "data", "gap", f"ts_{m}.npz"))) for m in ("1M", "3M", "8M", "28M", "33M")}
story = D["1M"]["story"]; N = len(story)
start = np.r_[0, np.flatnonzero(np.diff(story)) + 1]


def spec(acc, k):
    passes = tokens = 0
    for a, b in zip(start, np.r_[start[1:], N]):
        ag = acc[a:b]; n = len(ag); t = 0
        while t < n:
            j = 0
            while j < k and t + j < n and ag[t + j]:
                j += 1
            tokens += min(j + 1, n - t); t += j + 1; passes += 1
    return tokens / passes


R = {"tokens": int(N), "pairs": {}}
for S, L in (("1M", "28M"), ("3M", "28M"), ("8M", "28M"), ("1M", "8M"), ("3M", "8M"), ("28M", "33M")):
    xs = D[S]["top"][:, 0]; tl = D[L]["top"]; pl = D[L]["ptop"].astype(np.float64)
    hit = tl == xs[:, None]; inl = hit.any(1); rank = np.where(inl, hit.argmax(1), 8)
    p_x = np.where(inl, pl[np.arange(N), np.minimum(rank, 7)], 0.0); pmax = pl[:, 0]
    rows = {}
    for tau in (1.0, 0.7, 0.5, 0.3, 0.2, 0.1):
        acc = (rank == 0) | (inl & (p_x >= tau * pmax))
        undecidable = (~inl) & (pl[:, 7] >= tau * pmax)             # x outside the stored top-8 but could have passed
        price = np.where(acc & (rank != 0), np.log2(pmax / np.maximum(p_x, 1e-12)), 0.0)
        rows[str(tau)] = {"acceptance": float(acc.mean()), "accepted_non_argmax_share": float((acc & (rank != 0)).mean()),
                          "target_bits_given_up_per_token": float(price.mean()),
                          "undecidable_share": float(undecidable.mean()),
                          "tokens_per_pass_k4": spec(acc, 4), "tokens_per_pass_k8": spec(acc, 8), "tokens_per_pass_k16": spec(acc, 16),
                          "tokens_per_pass_k32": spec(acc, 32)}
    R["pairs"][f"{S}->{L}"] = rows
    print(f"{S}->{L}: " + " | ".join(f"tau={t}: acc {r['acceptance']:.3f} tok/pass(k16) {r['tokens_per_pass_k16']:.2f} price {r['target_bits_given_up_per_token']:.3f}b" for t, r in rows.items()))
json.dump(R, open(os.path.join(ROOT, "results", "exp08d_lenient_acceptance.json"), "w"), indent=1)
