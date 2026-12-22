"""N6 phase 2 tables (worker n6): the two-level models trained by n6e_paged_two_level.py (full index, random shards,
paged working set), the full-softmax model of the same core, and the count tier, all on the same test positions, on
all of them and on those outside the verbatim train/test overlap spans.

  python experiments/n6j_phase2_tables.py [dense=n6_dense_d128L2]
Reads results/n6e_*.json, data/n6/lp/n6e_*_{test,validation}.npz (per-position ln P, written by n6e), the dense
checkpoint data/ckpt/<dense>.pt (scored here with the same windows), and the count-tier arrays of phase 1.
Out: results/n6j_phase2_tables.json, results/n6j_phase2_tables.md
"""
import glob, json, math, os, sys
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from overlap_mask import load_masks  # noqa: E402
from tiny_lm import LM  # noqa: E402

A = dict(dense="n6_dense_d128L2")
for kv in sys.argv[1:]:
    k, v = kv.split("=", 1)
    A[k] = v
LN2 = math.log(2)
LP = os.path.join(ROOT, "data", "n6", "lp")
masks = load_masks(os.path.join(ROOT, "results", "a1_overlap_masks_wt103_bpe8k.npz"))
info = json.load(open(os.path.join(ROOT, "results", "exp04a_tokenize_bpe8k.json")))
bits = lambda lp: float(-np.asarray(lp, dtype=np.float64).mean() / LN2)
T, half = 128, 64


def positions(n):
    """predicted stream positions scored by the 04g/n6e evaluation (windows of 128, stride 64, second half)."""
    out = []
    for s in range(0, n - T - 1, half):
        out.append(np.arange(s + 1 + (0 if s == 0 else half), s + 1 + T))
    return np.concatenate(out)


Q = {s: np.load(os.path.join(ROOT, "data", "tok", f"wt103_bpe8k_{s}.npy")) for s in ("validation", "test")}
POSN = {s: positions(len(Q[s])) for s in Q}
CLEAN = {s: ~masks[f"{s}_n32"][POSN[s]] for s in Q}

rows, LPS = [], {}
for f in sorted(glob.glob(os.path.join(ROOT, "results", "n6e_*.json"))):
    r = json.load(open(f))
    if "test" not in r or r["name"].startswith("dbg"):
        continue
    n = r["name"]
    z = {s: np.load(os.path.join(LP, f"n6e_{n}_{s}.npz")) for s in ("validation", "test")}
    for s in z:
        assert np.array_equal(z[s]["pos"], POSN[s])
    LPS[n] = {s: z[s]["lp"].astype(np.float64) for s in z}
    lp, cl = LPS[n]["test"], CLEAN["test"]
    a = r["args"]
    rows.append({"name": n, "mode": a["mode"], "f": float(a["f"]) if a["mode"] != "full" else 1.0, "bb": float(a["bb"]), "seed": int(a["seed"]),
                 "index_tokens_loaded_mean": r["mean_loaded_tokens_test"], "loaded_fraction_tokens": r["mean_loaded_fraction_test"],
                 "loaded_table_bytes_mean": r["mean_loaded_table_bytes_test"], "groups_loaded_mean": r["mean_groups_loaded_test"],
                 "test_bits_all": bits(lp), "test_bits_outside_overlap": bits(lp[cl]), "test_bits_inside_overlap": bits(lp[~cl]),
                 "valid_bits_all": bits(LPS[n]["validation"]),
                 "bits_per_byte_test": bits(lp) / info["splits"]["test"]["bytes_per_token"],
                 "true_token_in_list": r["test"]["true_token_in_shortlist"], "top1_exact": r["test"]["top1_acc_exact_greedy"],
                 "top1_head_only": r["test"]["top1_acc_head_only_greedy"], "tail_needed": r["test"]["frac_positions_greedy_needs_tail"],
                 "table_rows_read_per_position": r["test"]["table_rows_read_per_position"],
                 "prior_scale_a": r["prior_scale_a"], "train_seconds": r.get("train_seconds"), "train_seconds_in_list_lookup": r.get("train_seconds_in_list_lookup"),
                 "threads": r["threads"], "step0_untrained_bits": r.get("step0_untrained_bits")})

# one-table size of the whole index in the same row layout (the 'full' run holds exactly one group)
full_bytes = next((r["loaded_table_bytes_mean"] for r in rows if r["mode"] == "full"), None)
for r in rows:
    r["ram_fraction_vs_one_table"] = r["loaded_table_bytes_mean"] / full_bytes if full_bytes else None

# ---- full-softmax model of the same core, scored on the same windows ----------------------------------------------
dense = None
ck = os.path.join(ROOT, "data", "ckpt", f"{A['dense']}.pt")
if os.path.exists(ck):
    meta = json.load(open(os.path.join(ROOT, "results", f"exp04e_{A['dense']}.json")))
    a = meta["args"]
    model = LM(info["vocab"], int(a["d"]), int(a["L"]), int(a["T"]), 0, 0)
    model.load_state_dict(torch.load(ck, map_location="cpu"))
    model.eval()
    lpd = {}
    with torch.no_grad():
        for s in Q:
            arr = torch.from_numpy(Q[s].astype(np.int64))
            starts = list(range(0, len(arr) - T - 1, half))
            out = []
            for b in range(0, len(starts), 32):
                st = starts[b:b + 32]
                x = torch.stack([arr[i:i + T] for i in st]); y = torch.stack([arr[i + 1:i + T + 1] for i in st])
                l = torch.log_softmax(model(x), -1).gather(2, y[..., None])[..., 0]
                for i, s0 in enumerate(st):
                    out.append(l[i, (0 if s0 == 0 else half):].double().numpy())
            lpd[s] = np.concatenate(out)
    LPS["dense"] = lpd
    cl = CLEAN["test"]
    dense = {"name": A["dense"], "test_bits_all": bits(lpd["test"]), "test_bits_outside_overlap": bits(lpd["test"][cl]),
             "valid_bits_all": bits(lpd["validation"]), "test_bits_reported_by_04e": meta["test"]["bits_per_token"] if "test" in meta else None,
             "train_seconds": meta.get("train_seconds"), "gradient_tokens": a["tokens"], "train_from": a.get("train_from")}

# ---- count tier (phase 1) on the same positions --------------------------------------------------------------------
count = {}
for label, fn in (("full index", "full_test"), ("selected 5%", "t_sel_f05"), ("selected 20%", "t_sel_f20"), ("selected 1%", "t_sel_f01"),
                  ("random shards 5%", "t_rand_f05_s0"), ("random shards 20%", "t_rand_f20_s0")):
    p = os.path.join(LP, fn + ".npz")
    if os.path.exists(p):
        ok = POSN["test"] >= 5                           # the count tier is scored from position 5 on
        lp = np.load(p)["lp"].astype(np.float64)[POSN["test"]]
        count[label] = {"test_bits_all": bits(lp[ok]), "test_bits_outside_overlap": bits(lp[ok & CLEAN["test"]])}

# ---- ensembles of two trained models (probabilities mixed; weight fitted on validation) -----------------------------
ens = []


def fit(a, b):
    best = (0.0, 1e9)
    for lam in np.linspace(0, 1, 41):
        v = bits(np.logaddexp(a + np.log(max(lam, 1e-300)), b + np.log(max(1 - lam, 1e-300))))
        if v < best[1]:
            best = (float(lam), v)
    return best[0]


for a, b in (("paged_f05", "full"), ("paged_f01", "full"), ("paged_f20", "full"), ("boost_f05", "full"), ("paged_f05", "dense"), ("full", "dense"), ("rand_f05", "dense")):
    if a in LPS and b in LPS:
        lam = fit(LPS[a]["validation"], LPS[b]["validation"])
        m = np.logaddexp(LPS[a]["test"] + np.log(max(lam, 1e-300)), LPS[b]["test"] + np.log(max(1 - lam, 1e-300)))
        ens.append({"model_a": a, "model_b": b, "weight_of_a_fitted_on_validation": lam, "test_bits_all": bits(m),
                    "test_bits_outside_overlap": bits(m[CLEAN["test"]])})

OUT = {"positions_scored_test": int(len(POSN["test"])), "positions_outside_overlap_test": int(CLEAN["test"].sum()),
       "two_level_runs": rows, "full_softmax_same_core": dense, "count_tier_same_positions": count, "ensembles": ens}
json.dump(OUT, open(os.path.join(ROOT, "results", "n6j_phase2_tables.json"), "w"), indent=1)
L = [f"Test positions scored: {OUT['positions_scored_test']} ({OUT['positions_outside_overlap_test']} outside the overlap spans). d=128, 2 layers, m=64, 20M gradient tokens from the last 20% of train, index = first 80%.\n",
     "| model | index in RAM (tokens) | index tables in RAM | vs one table | test bits/token | outside overlap | bits/byte | top-1 | true token in list | tail needed | table rows read per token | train s (lookup s) |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|"]
order = {"full": 0, "paged": 1, "random": 2, "boost": 3}
for r in sorted(rows, key=lambda r: (order[r["mode"]], -r["f"], r["seed"])):
    label = {"full": "two-level, whole index (one table)", "paged": f"two-level, paged working set f={100 * r['f']:g}%" + (f" (backbone {100 * r['bb']:g}%)" if r["bb"] else ""),
             "random": f"two-level, fixed random shards f={100 * r['f']:g}%",
             "boost": f"two-level, whole index + selected shards f={100 * r['f']:g}% with boosted counts"}[r["mode"]] + (f", seed {r['seed']}" if r["seed"] else "")
    L.append(f"| {label} | {100 * r['loaded_fraction_tokens']:.2f}% | {r['loaded_table_bytes_mean'] / 1e6:.0f} MB | {100 * (r['ram_fraction_vs_one_table'] or 0):.1f}% | {r['test_bits_all']:.4f} | {r['test_bits_outside_overlap']:.4f} | "
             f"{r['bits_per_byte_test']:.4f} | {100 * r['top1_exact']:.2f}% | {100 * r['true_token_in_list']:.2f}% | {100 * r['tail_needed']:.1f}% | {r['table_rows_read_per_position']:.0f} | "
             f"{(r['train_seconds'] or 0):.0f} ({(r['train_seconds_in_list_lookup'] or 0):.0f}) |")
if dense:
    L.append(f"| full softmax, same core, no index ({dense['name']}) | 0 | 0 | 0 | {dense['test_bits_all']:.4f} | {dense['test_bits_outside_overlap']:.4f} | {dense['test_bits_all'] / info['splits']['test']['bytes_per_token']:.4f} | - | - | - | 0 | {(dense['train_seconds'] or 0):.0f} |")
for k, v in count.items():
    L.append(f"| count tier only, Kneser-Ney 5, {k} | | | | {v['test_bits_all']:.4f} | {v['test_bits_outside_overlap']:.4f} | | | | | | |")
L.append("\n| ensemble (probabilities mixed, weight from validation) | weight of the first | test bits/token | outside overlap |")
L.append("|---|---|---|---|")
for e in ens:
    L.append(f"| {e['model_a']} + {e['model_b']} | {e['weight_of_a_fitted_on_validation']:.3f} | {e['test_bits_all']:.4f} | {e['test_bits_outside_overlap']:.4f} |")
open(os.path.join(ROOT, "results", "n6j_phase2_tables.md"), "w").write("\n".join(L) + "\n")
print("\n".join(L))
