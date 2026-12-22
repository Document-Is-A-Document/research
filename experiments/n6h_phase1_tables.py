"""N6 phase 1 tables (worker n6): everything is computed from the per-position log-probabilities saved by
n6c_working_set.py and n6d_full_baseline.py, so every row is on identical positions.

For every working-set run: bits/token on all scored positions and on the positions OUTSIDE the verbatim train/test
overlap spans (32-token windows of the split that occur in train; mask of worker a1,
results/a1_overlap_masks_wt103_bpe8k.npz), the difference to the full index on the same positions, the loaded
fraction in tokens and in table bytes (per-shard Kneser-Ney tables, n6g_shard_bytes.py), and the load traffic.
Also: per-article differences with a bootstrap interval over articles, mixtures with a small fixed model and with a
document cache (weights fitted on validation, reported on test), and the load traffic near and away from article starts.

  python experiments/n6h_phase1_tables.py
Out: results/n6h_phase1_tables.json, results/n6h_phase1_tables.md
"""
import glob, json, math, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from overlap_mask import load_masks  # noqa: E402
from cache_lm import cache_probs, mix  # noqa: E402

LN2 = math.log(2)
LP = os.path.join(ROOT, "data", "n6", "lp")
masks = load_masks(os.path.join(ROOT, "results", "a1_overlap_masks_wt103_bpe8k.npz"))
Q = {s: np.load(os.path.join(ROOT, "data", "tok", f"wt103_bpe8k_{s}.npy")) for s in ("validation", "test")}
ART = {s: np.load(os.path.join(ROOT, "data", "n6", f"articles_{s}.npy")) for s in ("validation", "test")}
FULL = {s: np.load(os.path.join(LP, f"full_{s}.npz"))["lp"].astype(np.float64) for s in ("validation", "test")}
POS = {s: np.arange(5, len(Q[s])) for s in Q}
CLEAN = {s: ~masks[f"{s}_n32"][POS[s]] for s in Q}
bits = lambda lp: float(-lp.mean() / LN2)
gb = json.load(open(os.path.join(ROOT, "results", "n6g_shard_bytes.json"))) if os.path.exists(os.path.join(ROOT, "results", "n6g_shard_bytes.json")) else None
ENT = {}


def shard_bytes(K):
    if K not in ENT:
        e = np.load(os.path.join(ROOT, "data", "n6", f"shard_kn_entries_K{K}.npy"))
        ENT[K] = 12 * e[:, :5].sum(1) + 24 * e[:, 5:].sum(1)
    return ENT[K]


def article_of(split):
    a = np.zeros(len(Q[split]), dtype=np.int64)
    b = ART[split]
    for i in range(len(b) - 1):
        a[b[i]:b[i + 1]] = i
    return a[POS[split]]


def boot(delta, art, n=2000, seed=0):
    """mean per-token difference with a 95% interval from resampling whole articles."""
    rng = np.random.default_rng(seed)
    na = int(art.max()) + 1
    s = np.bincount(art, weights=delta, minlength=na); c = np.bincount(art, minlength=na)
    idx = rng.integers(0, na, size=(n, na))
    m = s[idx].sum(1) / c[idx].sum(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


runs = {}
for f in sorted(glob.glob(os.path.join(ROOT, "results", "n6c_*.json"))):
    r = json.load(open(f))
    if "name" not in r:
        continue
    if r["name"].startswith("dbg") or int(r["args"].get("limit", 0)) or r["args"].get("corpus", "wt103") != "wt103":
        continue
    z = np.load(os.path.join(LP, r["name"] + ".npz"))
    split = r["args"]["split"]
    lp = z["lp"].astype(np.float64)[POS[split]]
    full = FULL[split][POS[split]]
    cl = CLEAN[split]
    row = {"name": r["name"], "split": split, "K": r["args"]["K"], "f": float(r["args"]["f"]), "sel": r["args"]["sel"], "bb": float(r["args"]["bb"]),
           "W": int(r["args"]["W"]), "reset": int(r["args"]["reset"]), "keep": float(r["args"]["keep"]) if r["args"]["sel"] == "sticky" else 1.0,
           "block": int(r["args"]["block"]), "seed": int(r["args"]["seed"]), "lag": int(r["args"].get("lag", 0)),
           "bits_all": bits(lp), "bits_outside_overlap": bits(lp[cl]), "bits_inside_overlap": bits(lp[~cl]),
           "delta_vs_full_all": bits(lp) - bits(full), "delta_vs_full_outside_overlap": bits(lp[cl]) - bits(full[cl]),
           "loaded_fraction_tokens": r["mean_loaded_fraction"], "mean_shards_loaded": r["mean_shards_loaded"],
           "new_tokens_per_block": r["mean_tokens_loaded_new_per_block_after_first"],
           "new_tokens_per_scored_token": r["mean_tokens_loaded_new_per_block_after_first"] / int(r["args"]["block"]),
           "new_shards_per_block": r["mean_shards_loaded_new_per_block_after_first"],
           "frac_hit_5gram": r["frac_hit_level"]["5"], "frac_hit_4gram_or_more": r["frac_hit_level"]["5"] + r["frac_hit_level"]["4"]}
    if split == "test":
        art = article_of(split)
        d = (full - lp) / LN2                               # per-token bits: run minus full
        row["delta_vs_full_ci95_over_articles"] = boot(d, art)
        per = np.bincount(art, weights=d) / np.bincount(art)
        row["articles_better_than_full"] = int((per < 0).sum()); row["articles"] = int(len(per))
        row["per_article_delta_min_median_max"] = [float(per.min()), float(np.median(per)), float(per.max())]
    if gb is not None and "sel" in z.files and os.path.exists(os.path.join(ROOT, "data", "n6", f"shard_kn_entries_K{r['args']['K']}.npy")):
        sb = shard_bytes(r["args"]["K"])
        sel, nsel = z["sel"], z["nsel"]
        per_block = np.array([sb[sel[j, :nsel[j]]].sum() for j in range(len(nsel))], dtype=np.float64)
        row["loaded_bytes_shards_mean"] = float(per_block.mean())
        row["loaded_fraction_bytes_vs_whole_index_table"] = float(per_block.mean() / gb["whole_index_bytes"])
        if row["bb"] > 0:
            row["loaded_fraction_bytes_note"] = "selected shards only; the backbone's own table is not included"
    if "tok_added" in z.files and r["args"]["sel"] != "random":
        blk = int(r["args"]["block"])
        ta = z["tok_added"].astype(np.float64)
        since = np.zeros(len(ta), dtype=np.int64)          # blocks since the last article start
        starts = set((ART[split][:-1] // blk).tolist())
        c = 10 ** 9
        for j in range(len(ta)):
            c = 0 if j in starts else c + 1
            since[j] = c
        near = (since <= 8 * 64 // blk) & (np.arange(len(ta)) > 0)
        far = (since > 8 * 64 // blk)
        row["new_tokens_per_scored_token_first_576_tokens_of_article"] = float(ta[near].mean() / blk) if near.any() else None
        row["new_tokens_per_scored_token_later"] = float(ta[far].mean() / blk) if far.any() else None
        row["frac_blocks_with_a_load_later"] = float((ta[far] > 0).mean()) if far.any() else None
    runs[r["name"]] = row

# ---- mixtures: weights fitted on validation, reported on test ----------------------------------------------------
def lpv(name, split):
    return np.load(os.path.join(LP, name + ".npz"))["lp"].astype(np.float64)[POS[split]]


def fit2(a, b):
    """lambda maximising the likelihood of lam * exp(a) + (1 - lam) * exp(b) on a grid."""
    best = (None, 1e9)
    for lam in np.linspace(0, 1, 41):
        v = bits(np.logaddexp(a + np.log(max(lam, 1e-300)), b + np.log(max(1 - lam, 1e-300))))
        if v < best[1]:
            best = (float(lam), v)
    return best


MIX = []
pairs = [("v_K1024_f01_st2_W1024r", "v_K1024_f01_rand0", "t_sel_f01", "t_rand_f01_s0"),
         ("v_K1024_f05_st2_W1024r", "v_K1024_f01_rand0", "t_sel_f05", "t_rand_f01_s0"),
         ("v_K1024_f05_st2_W1024r", "v_K1024_f05_rand0", "t_sel_f05", "t_rand_f05_s0"),
         ("v_K1024_f05_st2_W1024r", "full", "t_sel_f05", "full"),
         ("v_K1024_f01_st2_W1024r", "full", "t_sel_f01", "full")]
for va, vb, ta, tb in pairs:
    try:
        A_, B_ = lpv(va, "validation"), (FULL["validation"][POS["validation"]] if vb == "full" else lpv(vb, "validation"))
        lam, vbits = fit2(A_, B_)
        a, b = lpv(ta, "test"), (FULL["test"][POS["test"]] if tb == "full" else lpv(tb, "test"))
        m = np.logaddexp(a + np.log(max(lam, 1e-300)), b + np.log(max(1 - lam, 1e-300)))
        cl = CLEAN["test"]
        full = FULL["test"][POS["test"]]
        MIX.append({"selected_model": ta, "second_model": tb, "weight_of_selected_fitted_on_validation": lam, "validation_bits": vbits,
                    "test_bits_all": bits(m), "test_bits_outside_overlap": bits(m[cl]),
                    "delta_vs_full_all": bits(m) - bits(full), "delta_vs_full_outside_overlap": bits(m[cl]) - bits(full[cl]),
                    "loaded_fraction_tokens": runs[ta]["loaded_fraction_tokens"] + (1.0 if tb == "full" else runs[tb]["loaded_fraction_tokens"])})
    except FileNotFoundError:
        pass

# ---- document cache: (1 - a - b) P_base + a P_unigram_cache + b P_bigram_cache, window 1024 with reset at headings ----
CACHE = []
cp = {s: cache_probs(Q[s].astype(np.int64), 1024, ART[s][:-1].astype(np.int64)) for s in Q}
cpp = {s: tuple(x[POS[s]] for x in cp[s]) for s in Q}
grid = [0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]
for vb, tb in (("full", "full"), ("v_K1024_f05_rand0", "t_rand_f05_s0"), ("v_K1024_f01_rand0", "t_rand_f01_s0"),
               ("v_K1024_f05_st2_W1024r", "t_sel_f05"), ("v_K1024_f01_st2_W1024r", "t_sel_f01")):
    try:
        B_ = FULL["validation"][POS["validation"]] if vb == "full" else lpv(vb, "validation")
        best = (0.0, 0.0, bits(B_))
        for l1 in grid:
            for l2 in grid:
                if l1 + l2 < 0.9:
                    v = bits(mix(B_, *cpp["validation"], l1, l2))
                    if v < best[2]:
                        best = (l1, l2, v)
        b = FULL["test"][POS["test"]] if tb == "full" else lpv(tb, "test")
        m = mix(b, *cpp["test"], best[0], best[1])
        cl = CLEAN["test"]; full = FULL["test"][POS["test"]]
        CACHE.append({"base_model": tb, "unigram_cache_weight": best[0], "bigram_cache_weight": best[1], "validation_bits": best[2],
                      "test_bits_base": bits(b), "test_bits_with_cache": bits(m), "gain_from_cache": bits(b) - bits(m),
                      "test_bits_with_cache_outside_overlap": bits(m[cl]), "delta_vs_full_without_cache_all": bits(m) - bits(full)})
    except FileNotFoundError:
        pass

OUT = {"note": "all rows on identical positions (5..end of the split); overlap = positions inside 32-token windows that occur verbatim in the train split",
       "full_index": {s: {"bits_all": bits(FULL[s][POS[s]]), "bits_outside_overlap": bits(FULL[s][POS[s]][CLEAN[s]]),
                          "bits_inside_overlap": bits(FULL[s][POS[s]][~CLEAN[s]]),
                          "positions": int(len(POS[s])), "positions_outside_overlap": int(CLEAN[s].sum())} for s in Q},
       "runs": runs, "mixtures": MIX, "cache": CACHE, "shard_bytes": gb}
json.dump(OUT, open(os.path.join(ROOT, "results", "n6h_phase1_tables.json"), "w"), indent=1)

L = []
for split in ("test", "validation"):
    fi = OUT["full_index"][split]
    L.append(f"### {split}: full index {fi['bits_all']:.4f} bits/token on all {fi['positions']} positions, {fi['bits_outside_overlap']:.4f} outside overlap spans ({fi['positions_outside_overlap']} positions), {fi['bits_inside_overlap']:.4f} inside\n")
    L.append("| run | K | selection | RAM budget f | loaded (tokens) | loaded (table bytes) | bits all | vs full | bits outside overlap | vs full | index tokens loaded per text token | articles better than full |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in sorted((r for r in runs.values() if r["split"] == split), key=lambda r: (r["sel"] == "random", r["K"] != "1024", r["f"], r["name"])):
        selname = "random shards" if r["sel"] == "random" else f"topic, W={r['W']}{', reset' if r['reset'] else ''}, keep={r['keep']:g}, every {r['block']}" + (f", backbone {r['bb']:g}" if r["bb"] else "") + (f", set arrives {r['lag']} block(s) late" if r["lag"] else "")
        by = f"{100 * r['loaded_fraction_bytes_vs_whole_index_table']:.2f}%" if "loaded_fraction_bytes_vs_whole_index_table" in r else "-"
        ab = f"{r['articles_better_than_full']}/{r['articles']}" if "articles" in r else "-"
        L.append(f"| {r['name']} | {r['K']} | {selname} | {100 * r['f']:g}% | {100 * r['loaded_fraction_tokens']:.2f}% | {by} | {r['bits_all']:.4f} | {r['delta_vs_full_all']:+.4f} | "
                 f"{r['bits_outside_overlap']:.4f} | {r['delta_vs_full_outside_overlap']:+.4f} | {r['new_tokens_per_scored_token']:.0f} | {ab} |")
    L.append("")
L.append("### mixtures (weight fitted on validation, test numbers)\n")
L.append("| selected model | second model | weight of selected | loaded (tokens) | test bits all | vs full | outside overlap | vs full |")
L.append("|---|---|---|---|---|---|---|---|")
for m in MIX:
    L.append(f"| {m['selected_model']} | {m['second_model']} | {m['weight_of_selected_fitted_on_validation']:.3f} | {100 * m['loaded_fraction_tokens']:.2f}% | {m['test_bits_all']:.4f} | {m['delta_vs_full_all']:+.4f} | {m['test_bits_outside_overlap']:.4f} | {m['delta_vs_full_outside_overlap']:+.4f} |")
L.append("\n### document cache on top (weights fitted on validation, test numbers)\n")
L.append("| base model | unigram / bigram cache weight | test bits base | with cache | gain | with cache, outside overlap | with cache vs full index without cache |")
L.append("|---|---|---|---|---|---|---|")
for c in CACHE:
    L.append(f"| {c['base_model']} | {c['unigram_cache_weight']:g} / {c['bigram_cache_weight']:g} | {c['test_bits_base']:.4f} | {c['test_bits_with_cache']:.4f} | {c['gain_from_cache']:.4f} | {c['test_bits_with_cache_outside_overlap']:.4f} | {c['delta_vs_full_without_cache_all']:+.4f} |")
open(os.path.join(ROOT, "results", "n6h_phase1_tables.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
