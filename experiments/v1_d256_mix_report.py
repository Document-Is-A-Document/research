"""Worker v1, item 1 (V-D256-MIX): the d = 256 table next to worker a1's d = 128 table, the change of every margin
with width (paired over test blocks), and multiply-adds per token for each side.

  python experiments/v1_d256_mix_report.py [wide=v1_clean_tokens_d256] [narrow=a1_clean_tokens] [out=v1_d256_mix] [extra=name1,name2]
In : results/<narrow>.json, results/<narrow>_lp.npz   worker a1's analysis at d = 128 (committed)
     results/<wide>.json, results/<wide>_lp.npz       the same analysis (experiments/a1_clean_tokens.py) at d = 256
     results/exp04g_<run>.json, results/exp04e_<run>.json of the runs named inside those files
     extra: further analyses of the same kind (other seeds / budgets at the wide width); each is tabulated, and the
            first one is also averaged with <wide> as a two-seed mean
Out: results/<out>.json and a markdown report on stdout.
Positive margin = the two-level model is better (fewer bits). Mixture = w * count tier + (1 - w) * full softmax of
the same core, w fitted on validation only (in the analysis files). Bootstrap: paired over blocks of 2,000
consecutive test tokens, 2,000 resamples, seed 0 (test-sampling uncertainty only; one training seed per model).
Hardware-independent.
"""
import json, math, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from overlap_mask import load_masks  # noqa: E402

A = dict(wide="v1_clean_tokens_d256", narrow="a1_clean_tokens", out="v1_d256_mix", extra="")
for kv in sys.argv[1:]:
    k, v = kv.split("=", 1)
    A[k] = v
LN2 = math.log(2)
res = lambda n: os.path.join(ROOT, "results", n)
MODELS = ["two_level", "full_softmax", "kn4", "kn5", "mix_kn4", "mix_kn5"]
OTHERS = MODELS[1:]
mixf = lambda w, a, b: np.logaddexp(np.log(max(w, 1e-12)) + a, np.log(max(1 - w, 1e-12)) + b)


def load(name):
    J = json.load(open(res(name + ".json")))
    z = np.load(res(name + "_lp.npz"))
    W = J["mixture_weight_on_count_tier_fitted_on_validation"]
    lp = {k: z[f"test_{k}"].astype(np.float64) for k in ("two_level", "full_softmax", "kn4", "kn5")}
    for o in (4, 5):
        lp[f"mix_kn{o}"] = mixf(W[f"mix_kn{o}"], lp[f"kn{o}"], lp["full_softmax"])
    two = json.load(open(res(f"exp04g_{J['two_level_run']}.json")))
    full = json.load(open(res(f"exp04e_{J['full_softmax_run']}.json")))
    return {"J": J, "lp": lp, "two": two, "full": full, "need_tail": np.unpackbits(z["test_two_level_need_tail"])[:len(lp["two_level"])].astype(bool),
            "in_list": np.unpackbits(z["test_two_level_in_shortlist"])[:len(lp["two_level"])].astype(bool)}


RUNS = {"narrow": load(A["narrow"]), "wide": load(A["wide"])}
EXTRA = [x for x in A["extra"].split(",") if x]
for x in EXTRA:
    RUNS[x] = load(x)
N = len(RUNS["wide"]["lp"]["two_level"])
assert all(len(r["lp"]["two_level"]) == N for r in RUNS.values()), "all analyses must score the same test tokens"
n_ov = int(RUNS["wide"]["J"]["overlap_n"])
cover = load_masks(res("a1_overlap_masks_wt103_bpe8k.npz"))[f"test_n{n_ov}"][1:1 + N]
SUB = {"all": np.ones(N, dtype=bool), "clean": ~cover, "inside_spans": cover}

BLOCK, NBOOT = 2000, 2000
rng = np.random.default_rng(0)
blk = np.arange(N) // BLOCK
nb = int(blk.max()) + 1
draws = rng.integers(0, nb, size=(NBOOT, nb))


def boot(per_token, m):
    num = np.bincount(blk, weights=per_token * m, minlength=nb); den = np.bincount(blk, weights=m.astype(np.float64), minlength=nb)
    bs = num[draws].sum(1) / den[draws].sum(1)
    return {"bits": float(per_token[m].mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}


adv = lambda r, other: (r["lp"]["two_level"] - r["lp"][other]) / LN2          # per-token advantage of the two-level model, bits


def cost(r):
    """multiply-adds per token, KV cache, attention over the cache ignored (the repository's convention)."""
    a = r["two"]["args"]; d, L, m, V = int(a["d"]), int(a["L"]), int(a["m"]), int(r["two"]["vocab"])
    core, head, vd = L * 12 * d * d, (m + 1) * d, V * d
    t = r["two"]["test"]
    return {"d": d, "layers": L, "core_parameters": int(r["two"]["core_params"]), "core": core, "head_m_plus_1_times_d": head, "vocabulary_product_V_times_d": vd,
            "two_level_exact_greedy": core + head + t["frac_positions_greedy_needs_tail"] * vd,
            "two_level_sampling_expected": core + head + t["mean_p_escape"] * vd,
            "two_level_head_only_approximate": core + head,
            "two_level_probability_of_a_given_token": core + head + (1 - t["true_token_in_shortlist"]) * vd,
            "full_softmax_or_mixture_every_token": core + vd,
            "tail_needed_exact_greedy": t["frac_positions_greedy_needs_tail"], "mean_p_escape": t["mean_p_escape"],
            "true_token_in_list": t["true_token_in_shortlist"],
            "mixture_extra": "one count-table lookup chain per token (order-4 or order-5 Kneser-Ney: no multiply-adds counted); to rank the "
                             "vocabulary under the mixture the count probabilities of all tokens the context has seen are needed as well"}


R = {"what": "V-D256-MIX: two-level short-list model against a plain mixture of the same core's full softmax with the count tier; see experiments/v1_d256_mix_report.py",
     "scored_test_tokens": N, "subsets": {k: int(v.sum()) for k, v in SUB.items()}, "overlap_n": n_ov,
     "bootstrap": {"block_tokens": BLOCK, "resamples": NBOOT, "seed": 0}, "runs": {}}
for key, r in RUNS.items():
    a2, af = r["two"]["args"], r["full"]["args"]
    R["runs"][key] = {
        "analysis_file": {"narrow": A["narrow"], "wide": A["wide"]}.get(key, key) + ".json",
        "two_level_run": r["J"]["two_level_run"], "full_softmax_run": r["J"]["full_softmax_run"],
        "d": int(a2["d"]), "layers": int(a2["L"]), "seed": int(a2["seed"]), "gradient_tokens": float(a2["tokens"]), "lr": float(a2["lr"]),
        "same_settings_for_full_softmax": bool(int(af["d"]) == int(a2["d"]) and int(af["L"]) == int(a2["L"]) and float(af["tokens"]) == float(a2["tokens"])
                                               and int(af["seed"]) == int(a2["seed"]) and float(af["lr"]) == float(a2["lr"])),
        "index_tokens": int(r["J"]["index_tokens"]), "full_softmax_train_from_token": int(r["full"]["train_from_token"]),
        "mixture_weight_on_count_tier": r["J"]["mixture_weight_on_count_tier_fitted_on_validation"],
        "validation_bits": {"two_level": r["two"]["valid"]["bits_per_token"], "full_softmax": r["full"]["valid"]["bits_per_token"]},
        "train_seconds": {"two_level": r["two"].get("train_seconds"), "full_softmax": r["full"].get("train_seconds", r["full"].get("train_seconds_original_run"))},
        "bits_per_token": {s: {k: float(-r["lp"][k][m].mean() / LN2) for k in MODELS} for s, m in SUB.items()},
        "margin": {s: {o: boot(adv(r, o), m) for o in OTHERS} for s, m in SUB.items()},
        "top1_exact_greedy": r["two"]["test"]["top1_acc_exact_greedy"],
        "multiply_adds_per_token": cost(r)}
# where the margin comes from: positions whose true token is in the 64-candidate list, and the others
for key, r in RUNS.items():
    il = r["in_list"]
    R["runs"][key]["by_list_membership"] = {
        "share_true_token_in_list": float(il.mean()),
        "bits_per_token_in_list_positions": {k: float(-r["lp"][k][il].mean() / LN2) for k in MODELS},
        "bits_per_token_out_of_list_positions": {k: float(-r["lp"][k][~il].mean() / LN2) for k in MODELS},
        "margin_contribution_bits_in_list": {o: float(adv(r, o)[il].sum() / N) for o in OTHERS},
        "margin_contribution_bits_out_of_list": {o: float(adv(r, o)[~il].sum() / N) for o in OTHERS},
        "clean_tokens": {"margin_contribution_bits_in_list": {o: float(adv(r, o)[il & SUB["clean"]].sum() / SUB["clean"].sum()) for o in OTHERS},
                         "margin_contribution_bits_out_of_list": {o: float(adv(r, o)[~il & SUB["clean"]].sum() / SUB["clean"].sum()) for o in OTHERS}}}
# change of every margin from the narrow to the wide core, paired over the same test blocks
R["margin_change_wide_minus_narrow"] = {s: {o: boot(adv(RUNS["wide"], o) - adv(RUNS["narrow"], o), m) for o in OTHERS} for s, m in SUB.items()}
# what the wider core buys each model
R["gain_from_width_bits"] = {s: {k: boot((RUNS["wide"]["lp"][k] - RUNS["narrow"]["lp"][k]) / LN2, m) for k in ("two_level", "full_softmax", "mix_kn4", "mix_kn5")}
                             for s, m in SUB.items()}
if EXTRA:
    x = EXTRA[0]
    mean_adv = lambda o: 0.5 * (adv(RUNS["wide"], o) + adv(RUNS[x], o))
    R["two_run_mean_wide"] = {"runs": [A["wide"], x],
                              "margin": {s: {o: boot(mean_adv(o), m) for o in OTHERS} for s, m in SUB.items()},
                              "margin_change_vs_narrow": {s: {o: boot(mean_adv(o) - adv(RUNS["narrow"], o), m) for o in OTHERS} for s, m in SUB.items()},
                              "difference_between_the_two_runs": {s: {o: boot(adv(RUNS["wide"], o) - adv(RUNS[x], o), m) for o in OTHERS} for s, m in SUB.items()},
                              "bits_per_token_each_run": {k: [float(-RUNS[q]["lp"][k].mean() / LN2) for q in ("wide", x)] for k in ("two_level", "full_softmax", "mix_kn4", "mix_kn5")}}
json.dump(R, open(res(A["out"] + ".json"), "w"), indent=1)

# ---- markdown --------------------------------------------------------------------------------------------------------
f3 = lambda x: f"{x:.3f}"
lab_of = lambda r: f"d = {r['d']}, {r['gradient_tokens'] / 1e6:.0f}M tokens, seed {r['seed']}"
ci = lambda v: f"{v['bits']:+.3f} [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]"
names = {"two_level": "Two-level", "full_softmax": "Full softmax", "kn4": "Count tier 4", "kn5": "Count tier 5", "mix_kn4": "Full softmax + tier 4", "mix_kn5": "Full softmax + tier 5"}
print("| Core | Test tokens | Count | " + " | ".join(names[k] for k in MODELS) + " |")
print("|---|---|---|" + "---|" * len(MODELS))
for key, r in R["runs"].items():
    for s in SUB:
        print(f"| {lab_of(r)} ({r['two_level_run']}) | {s} | {R['subsets'][s]:,} | " + " | ".join(f3(r["bits_per_token"][s][k]) for k in MODELS) + " |")
print()
print("| Margin of the two-level model against | Core | All tokens | Clean tokens | Inside the spans |")
print("|---|---|---|---|---|")
for o in OTHERS:
    for key, r in R["runs"].items():
        print(f"| {names[o]} | {lab_of(r)} ({key}) | " + " | ".join(ci(r["margin"][s][o]) for s in SUB) + " |")
    print(f"| {names[o]} | change, wide minus narrow | " + " | ".join(ci(R["margin_change_wide_minus_narrow"][s][o]) for s in SUB) + " |")
print()
print("| What the wider core buys (bits/token, + = wide better) | All | Clean |")
print("|---|---|---|")
for k in ("two_level", "full_softmax", "mix_kn4", "mix_kn5"):
    print(f"| {names[k]} | {ci(R['gain_from_width_bits']['all'][k])} | {ci(R['gain_from_width_bits']['clean'][k])} |")
print()
print("| Multiply-adds per token | " + " | ".join(f"{lab_of(r)} ({key})" for key, r in R["runs"].items()) + " |")
print("|---|" + "---|" * len(R["runs"]))
for lab, k in (("core", "core"), ("head, (m+1)·d", "head_m_plus_1_times_d"), ("vocabulary product, V·d", "vocabulary_product_V_times_d"),
               ("two-level, exact greedy (tail when needed)", "two_level_exact_greedy"), ("two-level, sampling (tail with probability P(ESC))", "two_level_sampling_expected"),
               ("two-level, head-only (approximate)", "two_level_head_only_approximate"),
               ("full softmax / mixture, every token", "full_softmax_or_mixture_every_token")):
    print(f"| {lab} | " + " | ".join(f"{r['multiply_adds_per_token'][k]:,.0f}" for r in R["runs"].values()) + " |")
print("| mixture ÷ two-level exact greedy | " + " | ".join(f"{r['multiply_adds_per_token']['full_softmax_or_mixture_every_token'] / r['multiply_adds_per_token']['two_level_exact_greedy']:.2f}" for r in R["runs"].values()) + " |")
print("| tail needed, exact greedy (teacher-forced test positions) | " + " | ".join(f"{100 * r['multiply_adds_per_token']['tail_needed_exact_greedy']:.1f}%" for r in R["runs"].values()) + " |")
print()
print("| Core | Positions | Share | " + " | ".join(names[k] for k in MODELS) + " | margin vs mixture 4: contribution | vs mixture 5: contribution |")
print("|---|---|---|" + "---|" * (len(MODELS) + 2))
for key, r in R["runs"].items():
    b = r["by_list_membership"]
    for lab, kk, sh in (("true token in the list", "in_list", b["share_true_token_in_list"]), ("true token not in the list", "out_of_list", 1 - b["share_true_token_in_list"])):
        print(f"| {lab_of(r)} ({key}) | {lab} | {100 * sh:.1f}% | " + " | ".join(f3(b[f"bits_per_token_{kk}_positions"][k]) for k in MODELS)
              + f" | {b[f'margin_contribution_bits_{kk}']['mix_kn4']:+.3f} | {b[f'margin_contribution_bits_{kk}']['mix_kn5']:+.3f} |")
if EXTRA:
    print("\ntwo-run mean at the wide width:", {s: {o: ci(v) for o, v in d_.items()} for s, d_ in R["two_run_mean_wide"]["margin"].items() if s != "inside_spans"})
    print("change vs narrow:", {s: {o: ci(v) for o, v in d_.items()} for s, d_ in R["two_run_mean_wide"]["margin_change_vs_narrow"].items() if s != "inside_spans"})
    print("difference between the two runs:", {s: {o: ci(v) for o, v in d_.items()} for s, d_ in R["two_run_mean_wide"]["difference_between_the_two_runs"].items() if s != "inside_spans"})
