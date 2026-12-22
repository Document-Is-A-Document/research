"""Worker a1, item 2: headline WikiText-103 numbers on identical positions and on the test tokens OUTSIDE the
verbatim train/test overlap spans (audit findings 4 and 5).

  python experiments/a1_clean_tokens.py [two=a1_esc64_prior] [full=a1_d128L2_dense_g80] [out=a1_clean_tokens] [n=32]
In : data/dump/exp04g_<two>_{valid,test}.npz, data/dump/exp04e_<full>_{valid,test}.npz   (dump=1 of 04g / 04e)
     results/exp04g_<two>.json (index_tokens), data/tok/wt103_bpe8k_*.npy, results/a1_overlap_masks_wt103_bpe8k.npz
Out: results/<out>.json         every number below
     results/<out>_lp.npz       the per-position natural-log probabilities of all four models on validation and test
                                (float32; element i belongs to token split[i+1]) so any subset can be re-scored
Models, all scored on the SAME token positions (every token the neural evaluation scores: split[1 : 1+N]):
  two_level     the 04g checkpoint (shortlist head + escape + neural tail)
  full_softmax  the 04e checkpoint (same core, plain softmax)
  kn4, kn5      interpolated Kneser-Ney of order 4 / 5 on exactly the index slice of the two-level model
                (the first index_tokens tokens of train); the first 3 positions of a split use the longest
                available context
  mix_kn4, mix_kn5   w * kn + (1 - w) * full_softmax, w fitted on ALL scored VALIDATION tokens (grid of 0.01),
                     never on test. (For the record the old protocol, w fitted on the first half of test and
                     reported on the second half, is also stored.)
Subsets of test: all; outside / inside the n-token overlap spans (implementations/overlap_mask.py; n = 32, and
16 / 64 as a sensitivity check); first / second half of the scored tokens; halves restricted to clean tokens.
Differences come with a 95% interval from a paired bootstrap over blocks of 2,000 consecutive test tokens
(sampling uncertainty of the test set only; every model is one training seed).
Hardware-independent (probabilities only). Memory: the order-5 count model on 108 M tokens peaks near 6-7 GB;
one count model at a time.
"""
import gc, json, math, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from ngram import KneserNey  # noqa: E402
from overlap_mask import load_masks, overlap_mask  # noqa: E402

A = dict(two="a1_esc64_prior", full="a1_d128L2_dense_g80", out="a1_clean_tokens", n="32")
for kv in sys.argv[1:]:
    k, v = kv.split("=", 1)
    A[k] = v
N_MAIN = int(A["n"])
LN2 = math.log(2)
meta = json.load(open(os.path.join(ROOT, "results", f"exp04g_{A['two']}.json")))
V, n_index = int(meta["vocab"]), int(meta["index_tokens"])
ld = lambda s: np.load(os.path.join(ROOT, "data", "tok", f"wt103_bpe8k_{s}.npy"))
train = ld("train")
SPL = {"valid": ld("validation"), "test": ld("test")}
dump = lambda exp, name, s: np.load(os.path.join(ROOT, "data", "dump", f"{exp}_{name}_{s}.npz"))

LP = {s: {} for s in SPL}                    # LP[split][model] = natural-log prob of split[i+1], i = 0..N-1
EXTRA = {}
for s in SPL:
    z = dump("exp04g", A["two"], s)
    LP[s]["two_level"] = z["lp"].astype(np.float64)
    EXTRA[s] = {k: z[k] for k in ("in_shortlist", "need_tail", "p_escape", "exact_ok", "head_ok")}
    LP[s]["full_softmax"] = dump("exp04e", A["full"], s)["lp"].astype(np.float64)
    assert len(LP[s]["two_level"]) == len(LP[s]["full_softmax"]), "the two dumps must score the same positions"
NS = {s: len(LP[s]["two_level"]) for s in SPL}
print("scored tokens", NS, "index tokens", n_index, flush=True)


def kn_lp(kn, tok, n_scored, order):
    """log P(tok[i+1] | history) for i = 0..n_scored-1; positions with fewer than order-1 context tokens use what exists."""
    pos = np.arange(1, n_scored + 1)
    out = np.empty(n_scored)
    full = pos >= order - 1
    out[full] = kn.logprob(tok, pos[full])[0]
    for p in pos[~full]:
        out[p - 1] = kn.logprob(tok, np.array([p]), order=int(p) + 1)[0][0]
    return out


secs = {}
for order in (4, 5):
    t0 = time.time()
    cache = {s: os.path.join(ROOT, "data", "dump", f"a1_kn{order}_idx{n_index}_{s}_{NS[s]}.npy") for s in SPL}
    if all(os.path.exists(c) for c in cache.values()):          # the count tiers do not depend on the neural runs
        for s in SPL:
            LP[s][f"kn{order}"] = np.load(cache[s])
        secs[f"kn{order}_loaded_from_cache"] = True
    else:
        kn = KneserNey(train[:n_index], order, V)
        for s in SPL:
            LP[s][f"kn{order}"] = kn_lp(kn, SPL[s], NS[s], order)
            np.save(cache[s], LP[s][f"kn{order}"])
        secs[f"kn{order}_build_and_score_seconds"] = round(time.time() - t0, 1)
        del kn
        gc.collect()
    print("kn", order, {s: round(float(-LP[s][f'kn{order}'].mean() / LN2), 4) for s in SPL}, secs, flush=True)

# ---- mixtures: weight on validation only ---------------------------------------------------------------------------
GRID = np.round(np.arange(0.0, 1.0001, 0.01), 2)
mixf = lambda w, a, b: np.logaddexp(np.log(max(w, 1e-12)) + a, np.log(max(1 - w, 1e-12)) + b)
fit = lambda a, b: float(min(GRID, key=lambda w: -mixf(w, a, b).mean()))
W = {}
for order in (4, 5):
    w = fit(LP["valid"][f"kn{order}"], LP["valid"]["full_softmax"])
    W[f"mix_kn{order}"] = w
    for s in SPL:
        LP[s][f"mix_kn{order}"] = mixf(w, LP[s][f"kn{order}"], LP[s]["full_softmax"])
MODELS = ["two_level", "full_softmax", "kn4", "kn5", "mix_kn4", "mix_kn5"]

# ---- subsets ---------------------------------------------------------------------------------------------------------
mpath = os.path.join(ROOT, "results", "a1_overlap_masks_wt103_bpe8k.npz")
MASKS = load_masks(mpath) if os.path.exists(mpath) else {}
def cover(split, n):
    key = f"{'validation' if split == 'valid' else 'test'}_n{n}"
    if key not in MASKS:
        MASKS[key] = overlap_mask(train, SPL[split], n)
    return MASKS[key][1:1 + NS[split]]                       # flag of the token scored at lp[i] (token i+1)


vocab = json.load(open(os.path.join(ROOT, "data", "tok", "bpe8k_tokenizer.json"), encoding="utf-8"))["model"]["vocab"]
tok_bytes = np.zeros(V, dtype=np.int64)
for t_, i_ in vocab.items():
    tok_bytes[i_] = len(t_)                                  # byte-level BPE: one character of the token string per byte
info = json.load(open(os.path.join(ROOT, "results", "exp04a_tokenize_bpe8k.json")))
bytes_check = {s: int(tok_bytes[SPL[s]].sum()) for s in SPL}

SUB = {}
for s in SPL:
    N = NS[s]; half = N // 2
    idx = np.arange(N)
    cv = cover(s, N_MAIN)
    SUB[s] = {"all": np.ones(N, dtype=bool), f"clean_n{N_MAIN}": ~cv, f"inside_spans_n{N_MAIN}": cv,
              "first_half": idx < half, "second_half": idx >= half,
              f"first_half_clean_n{N_MAIN}": (idx < half) & ~cv, f"second_half_clean_n{N_MAIN}": (idx >= half) & ~cv}
    for n in (16, 64):
        if n != N_MAIN:
            SUB[s][f"clean_n{n}"] = ~cover(s, n)

bits = lambda lp, m: float(-lp[m].mean() / LN2)
R = {"note": "bits/token on identical positions; see the docstring of experiments/a1_clean_tokens.py. Hardware-independent.",
     "two_level_run": A["two"], "full_softmax_run": A["full"], "index_tokens": n_index, "overlap_n": N_MAIN,
     "scored_tokens": NS, "mixture_weight_on_count_tier_fitted_on_validation": W,
     "bytes_per_token_check": {s: {"sum_of_token_byte_lengths": bytes_check[s],
                                   "utf8_bytes_in_tokenize_log": info["splits"]["validation" if s == "valid" else "test"]["utf8_bytes"]} for s in SPL},
     **secs, "splits": {}}
for s in SPL:
    tb = tok_bytes[SPL[s][1:1 + NS[s]]]
    R["splits"][s] = {}
    for name, m in SUB[s].items():
        row = {"tokens": int(m.sum()), "share_of_scored_tokens": float(m.mean()), "bytes_per_token": float(tb[m].mean()),
               "bits_per_token": {k: bits(LP[s][k], m) for k in MODELS}}
        row["bits_per_byte"] = {k: float(-LP[s][k][m].sum() / LN2 / tb[m].sum()) for k in MODELS}
        e = EXTRA[s]
        row["two_level_diagnostics"] = {"true_token_in_shortlist": float(e["in_shortlist"][m].mean()),
                                        "exact_greedy_needs_tail": float(e["need_tail"][m].mean()), "mean_p_escape": float(e["p_escape"][m].mean()),
                                        "top1_exact_greedy": float(e["exact_ok"][m].mean()), "top1_head_only": float(e["head_ok"][m].mean())}
        R["splits"][s][name] = row

# ---- margins of the two-level model, with a paired block bootstrap on test ----------------------------------------
BLOCK, NBOOT = 2000, 2000
rng = np.random.default_rng(0)
N = NS["test"]
blk = np.arange(N) // BLOCK
nb = int(blk.max()) + 1
draws = rng.integers(0, nb, size=(NBOOT, nb))


def margin(other, m):
    """bits(other) - bits(two_level) on subset m: positive = the two-level model is better."""
    d = (LP["test"]["two_level"] - LP["test"][other]) / LN2                 # per-token advantage in bits
    num = np.bincount(blk, weights=d * m, minlength=nb); den = np.bincount(blk, weights=m.astype(np.float64), minlength=nb)
    bs = num[draws].sum(1) / den[draws].sum(1)
    return {"bits": float(d[m].mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}


R["two_level_margin_bits_positive_means_two_level_better"] = {
    name: {o: margin(o, m) for o in MODELS[1:]} for name, m in SUB["test"].items()}
R["bootstrap"] = {"block_tokens": BLOCK, "resamples": NBOOT, "seed": 0,
                  "what": "paired over blocks of consecutive test tokens; test-sampling uncertainty only, one training seed per model"}

# ---- variants kept for the record ----------------------------------------------------------------------------------
cvv = SUB["valid"][f"clean_n{N_MAIN}"]; cvt = SUB["test"][f"clean_n{N_MAIN}"]
R["weight_fitted_on_clean_validation_tokens"] = {}
for order in (4, 5):
    w = fit(LP["valid"][f"kn{order}"][cvv], LP["valid"]["full_softmax"][cvv])
    R["weight_fitted_on_clean_validation_tokens"][f"mix_kn{order}"] = {
        "weight": w, "test_clean_bits": bits(mixf(w, LP["test"][f"kn{order}"], LP["test"]["full_softmax"]), cvt)}
# old protocol of 04e / w1: positions 5.. only, weight from the first half of test, reported on the second half
R["old_protocol_weight_from_first_half_of_test"] = {}
for order in (4, 5):
    lk, lm, l2 = LP["test"][f"kn{order}"][4:], LP["test"]["full_softmax"][4:], LP["test"]["two_level"][4:]
    hlf = len(lm) // 2
    w = float(min(np.linspace(0, 1, 21), key=lambda w: -mixf(w, lk[:hlf], lm[:hlf]).mean()))
    R["old_protocol_weight_from_first_half_of_test"][f"mix_kn{order}"] = {
        "weight": w, "second_half_bits_mix": float(-mixf(w, lk[hlf:], lm[hlf:]).mean() / LN2),
        "second_half_bits_two_level": float(-l2[hlf:].mean() / LN2), "second_half_bits_full_softmax": float(-lm[hlf:].mean() / LN2),
        "second_half_bits_kn": float(-lk[hlf:].mean() / LN2)}
# the oracle weight on test (NOT a reportable number; shows how little the validation fit loses)
R["oracle_weight_on_test_not_reportable"] = {f"mix_kn{o}": {"weight": fit(LP["test"][f"kn{o}"], LP["test"]["full_softmax"]),
                                                            "test_all_bits": bits(mixf(fit(LP["test"][f"kn{o}"], LP["test"]["full_softmax"]),
                                                                                       LP["test"][f"kn{o}"], LP["test"]["full_softmax"]), SUB["test"]["all"])}
                                             for o in (4, 5)}
json.dump(R, open(os.path.join(ROOT, "results", A["out"] + ".json"), "w"), indent=1)
np.savez_compressed(os.path.join(ROOT, "results", A["out"] + "_lp.npz"),
                    **{f"{s}_{k}": LP[s][k].astype(np.float32) for s in SPL for k in ("two_level", "full_softmax", "kn4", "kn5")},
                    **{f"{s}_two_level_{k}": np.packbits(EXTRA[s][k]) for s in SPL for k in ("in_shortlist", "need_tail")})

# ---- table -----------------------------------------------------------------------------------------------------------
print("\nmixture weights (validation):", W)
hdr = ["subset", "tokens"] + MODELS
print(" | ".join(hdr))
for name in SUB["test"]:
    r = R["splits"]["test"][name]
    print(" | ".join([name, str(r["tokens"])] + [f"{r['bits_per_token'][k]:.3f}" for k in MODELS]))
print("\ntwo-level margin (bits, + = two-level better), 95% block-bootstrap interval")
for name in ("all", f"clean_n{N_MAIN}", f"inside_spans_n{N_MAIN}"):
    print(name, {o: (round(v["bits"], 3), [round(x, 3) for x in v["ci95"]]) for o, v in R["two_level_margin_bits_positive_means_two_level_better"][name].items()})
