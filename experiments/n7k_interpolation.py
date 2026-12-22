"""n7k: are the count-and-cache mixers and the tiny two-level transformers complementary? A diagnostic, not a model.

  python experiments/n7k_interpolation.py
Per-token probabilities of two models (saved by n7b / n7i / n7d for the same 321,472 scored WikiText-103 test tokens)
are interpolated linearly: P = w * P_a + (1 - w) * P_b. The weight is fitted on the FIRST half of the scored test
tokens (grid of 0.025) and the mixture is scored on the SECOND half. The mixture of two proper distributions is a
proper distribution; its cost would be the sum of both models' costs. Nothing is trained here; the fit uses test
tokens, so this is only a measure of how much the two models know that the other does not.
Out: results/n7_interpolation_diagnostic_v2.json
"""
import json, math, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LP = os.path.join(ROOT, "data", "n7_lp")
BITS = 1 / math.log(2)
load = lambda n: np.load(os.path.join(LP, n + "_test.npy")).astype(np.float64)
TWO = {"L0": "two_n7_esc64_prior_L0", "d64L1": "two_n7_esc64_prior_d64L1", "L1": "two_n7_esc64_prior_L1", "L2": "two_n7_esc64_prior"}
MIX = ["w_base", "w_c8", "w_c8s", "bs_base", "bs_c", "bs4_c"]
PAIRS = [(m, t) for m in MIX for t in TWO] + [("bs_c", "w_c8s"), ("bs_base", "w_base")]
R = {"note": "linear interpolation of per-token probabilities, WikiText-103 test; weight fitted on the first half of the scored tokens, "
             "bits/token on the second half; a diagnostic of complementarity, not a trained model", "pairs": {}}
for a, b in PAIRS:
    fa, fb = a, TWO.get(b, b)
    if not (os.path.exists(os.path.join(LP, fa + "_test.npy")) and os.path.exists(os.path.join(LP, fb + "_test.npy"))):
        continue
    la, lb = load(fa), load(fb)
    n = min(len(la), len(lb))
    la, lb = la[:n], lb[:n]
    h = n // 2
    pa, pb = np.exp(la), np.exp(lb)
    grid = np.arange(0, 1.0001, 0.025)
    fit = [-np.log(w * pa[:h] + (1 - w) * pb[:h]).mean() for w in grid]
    w = float(grid[int(np.argmin(fit))])
    R["pairs"][f"{a}+{b}"] = {"weight_on_first_model_fit_on_first_half": w,
                              "second_half_bits_mixture": float(-np.log(w * pa[h:] + (1 - w) * pb[h:]).mean() * BITS),
                              "second_half_bits_first_model": float(-la[h:].mean() * BITS),
                              "second_half_bits_second_model": float(-lb[h:].mean() * BITS)}
    r = R["pairs"][f"{a}+{b}"]
    r["gain_over_the_better_model_bits"] = min(r["second_half_bits_first_model"], r["second_half_bits_second_model"]) - r["second_half_bits_mixture"]
    print(f"{a}+{b}", {k: round(v, 4) for k, v in r.items()}, flush=True)
json.dump(R, open(os.path.join(ROOT, "results", "n7_interpolation_diagnostic_v2.json"), "w"), indent=1)
