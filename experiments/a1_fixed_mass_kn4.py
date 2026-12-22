"""Worker a1, item 5 (audit finding 6): the fixed-mass ablation done properly. Bengio's form with the list mass
taken from the SAME order-4 count model that supplies the list, against the learned escape, at equal tail.

  python experiments/a1_fixed_mass_kn4.py [fixed=a1_tail_bi64_fixedmass] [esc=a1_tail_bi64] [neural=a1_esc64_prior] [out=a1_fixed_mass_kn4]
In : data/ckpt/<fixed>.pt  (04j tail=bigram fixed_mass=1: the network only ranks inside the list)
     data/ckpt/<esc>.pt    (04j tail=bigram fixed_mass=0: list + learned escape, count tail)
     results/exp04j_<fixed>.json, results/exp04j_<esc>.json (cross-check), data/dump/exp04g_<neural>_*.npz (optional)
Out: results/<out>.json, data/dump/<out>_{valid,test}.npz

No new training is needed for a new mass or tail (see implementations/bengio_fixed_mass.py): in both arms the
count quantities are constants of the position, so the trained networks are combined after the fact with
  mass  M2 = sum_S q2(s | x_t)        Kneser-Ney BIGRAM (the earlier, mis-specified arm of EXP-04j)
        M4 = sum_S p4(s | x_t-2..t)   the interpolated Kneser-Ney order-4 model whose successor lists ARE the list
  tail  bigram renormalised outside the list, or the order-4 model renormalised outside the list.
"fixed_mass_order4__tail_order4" is Bengio, Ducharme & Vincent's model exactly: one count model gives the list,
its mass and everything outside it; the network only redistributes the list's mass inside the list.
Same windows and scored positions as 04g / 04j (T = 128, stride 64). Hardware-independent (probabilities only).
"""
import json, math, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from bengio_fixed_mass import index_from_kn, list_mass_and_true, window_contexts, head_outputs, score_forms  # noqa: E402
from escape_tail_lm import TailHead, build_tail_table  # noqa: E402
from ngram import KneserNey  # noqa: E402
from overlap_mask import load_masks  # noqa: E402

A = dict(fixed="a1_tail_bi64_fixedmass", esc="a1_tail_bi64", neural="a1_esc64_prior", out="a1_fixed_mass_kn4")
for kv in sys.argv[1:]:
    k, v = kv.split("=", 1)
    A[k] = v
LN2 = math.log(2)
mf = json.load(open(os.path.join(ROOT, "results", f"exp04j_{A['fixed']}.json")))
me = json.load(open(os.path.join(ROOT, "results", f"exp04j_{A['esc']}.json")))
a = mf["args"]
assert int(mf["index_tokens"]) == int(me["index_tokens"]) and int(a["m"]) == int(me["args"]["m"])
assert int(a["fixed_mass"]) == 1 and int(me["args"]["fixed_mass"]) == 0 and me["args"]["tail"] != "neural"
V, d, L, T, M_ = int(mf["vocab"]), int(a["d"]), int(a["L"]), int(a["T"]), int(a["m"])
n_index = int(mf["index_tokens"])
ld = lambda s: np.load(os.path.join(ROOT, "data", "tok", f"wt103_bpe8k_{s}.npy"))
train = ld("train")[:n_index]
SPL = {"valid": ld("validation"), "test": ld("test")}
t0 = time.time()
kn = KneserNey(train, 4, V, keep_successors=True)
IDX = index_from_kn(kn, V)
TAB = build_tail_table(train, V, "bigram", M_ + 1)
del train
print("count model, index, bigram table", round(time.time() - t0), "s", flush=True)


def load(name, fixed):
    mdl = TailHead(V, d, L, T, M_, IDX, TAB, 0, True, fixed)
    mdl.load_state_dict(torch.load(os.path.join(ROOT, "data", "ckpt", f"{name}.pt"), map_location="cpu"))
    return mdl.eval()


net_fixed, net_esc = load(A["fixed"], True), load(A["esc"], False)

KEYS = ("in_list", "r_in", "lc_in", "lesc", "lq2y", "mass2", "M4", "p4y", "fixed_head_top1", "esc_head_top1")
P = {}
for sname, arr_np in SPL.items():
    t0 = time.time()
    arr = torch.from_numpy(arr_np.astype(np.int64)); half = T // 2
    starts = list(range(0, len(arr) - T - 1, half))
    acc = {k: [] for k in KEYS}
    for b in range(0, len(starts), 128):
        st = starts[b:b + 128]
        x = torch.stack([arr[s:s + T] for s in st]); y = torch.stack([arr[s + 1:s + T + 1] for s in st])
        of, oe = head_outputs(net_fixed, x, y), head_outputs(net_esc, x, y)
        assert np.array_equal(of["cand"], oe["cand"])
        ctx, clen = window_contexts(x.numpy())
        sel = np.zeros((len(st), T), dtype=bool)                      # the scored positions (as evaluate() in 04g / 04j)
        for i, s in enumerate(st):
            sel[i, (0 if s == 0 else half):] = True
        M4, p4y = list_mass_and_true(kn, ctx[sel], clen[sel], of["cand"][sel], y.numpy()[sel])
        acc["in_list"].append(of["in_list"][sel]); acc["r_in"].append(of["r_in"][sel])
        acc["lc_in"].append(oe["lc_in"][sel]); acc["lesc"].append(oe["lesc"][sel])
        acc["lq2y"].append(of["lq2y"][sel]); acc["mass2"].append(of["mass2"][sel])
        acc["M4"].append(M4); acc["p4y"].append(p4y)
        acc["fixed_head_top1"].append(of["head_top1"][sel]); acc["esc_head_top1"].append(oe["head_top1"][sel])
    P[sname] = {k: np.concatenate(v) for k, v in acc.items()}
    print(sname, len(P[sname]["M4"]), "positions", round(time.time() - t0), "s", flush=True)
    os.makedirs(os.path.join(ROOT, "data", "dump"), exist_ok=True)
    np.savez_compressed(os.path.join(ROOT, "data", "dump", f"{A['out']}_{sname}.npz"), **P[sname])

MASKS = load_masks(os.path.join(ROOT, "results", "a1_overlap_masks_wt103_bpe8k.npz"))
bits = lambda lp, m=None: float(-(lp if m is None else lp[m]).mean() / LN2)
R = {"note": "see the docstring of experiments/a1_fixed_mass_kn4.py and implementations/bengio_fixed_mass.py. Hardware-independent.",
     "fixed_mass_network": A["fixed"], "learned_escape_network": A["esc"], "index_tokens": n_index, "m": M_, "splits": {}}
BLOCK, NBOOT = 2000, 2000
for sname in SPL:
    p = P[sname]
    N = len(p["M4"])
    F = score_forms(p["in_list"], p["r_in"], p["lc_in"], p["lesc"], p["lq2y"], p["mass2"], p["M4"], p["p4y"])
    F["count_model_order4_alone"] = np.log(p["p4y"])
    F["count_model_bigram_alone"] = p["lq2y"]
    npz = os.path.join(ROOT, "data", "dump", f"exp04g_{A['neural']}_{sname}.npz")
    if os.path.exists(npz):
        z = np.load(npz)
        if len(z["lp"]) == N:
            F["learned_escape__tail_neural (04g model)"] = z["lp"].astype(np.float64)
    cover = MASKS[f"{'validation' if sname == 'valid' else 'test'}_n32"][1:1 + N]
    inl = p["in_list"]
    sub = {"all": np.ones(N, dtype=bool), "clean_n32": ~cover, "inside_spans_n32": cover}
    row = {"tokens_scored": N,
           "bits_per_token": {s_: {k: bits(v, m_) for k, v in F.items()} for s_, m_ in sub.items()},
           "list_statistics": {s_: {"true_token_in_list": float(inl[m_].mean()),
                                    "mean_list_mass_order4_model": float(p["M4"][m_].mean()),
                                    "mean_list_mass_bigram": float(p["mass2"][m_].mean()),
                                    "mean_learned_list_mass_1_minus_p_escape": float((1 - np.exp(p["lesc"][m_])).mean()),
                                    "head_top1_fixed_mass_network": float(p["fixed_head_top1"][m_].mean()),
                                    "head_top1_learned_escape_network": float(p["esc_head_top1"][m_].mean())} for s_, m_ in sub.items()},
           # where the bits go: contribution of in-list and of tail positions to bits/token (all tokens)
           "bits_per_token_from_in_list_positions": {k: float(-v[inl].sum() / N / LN2) for k, v in F.items()},
           "bits_per_token_from_tail_positions": {k: float(-v[~inl].sum() / N / LN2) for k, v in F.items()},
           "cross_check": {"fixed_mass_bigram__tail_bigram_vs_exp04j_json": [bits(F["fixed_mass_bigram__tail_bigram"]), mf[sname]["bits_per_token"]],
                           "learned_escape__tail_bigram_vs_exp04j_json": [bits(F["learned_escape__tail_bigram"]), me[sname]["bits_per_token"]]}}
    assert abs(row["cross_check"]["fixed_mass_bigram__tail_bigram_vs_exp04j_json"][0] - mf[sname]["bits_per_token"]) < 2e-3, row["cross_check"]
    assert abs(row["cross_check"]["learned_escape__tail_bigram_vs_exp04j_json"][0] - me[sname]["bits_per_token"]) < 2e-3, row["cross_check"]
    # what the learned escape is worth over the fixed mass at equal tail (positive = learned escape better), paired block bootstrap
    rng = np.random.default_rng(0)
    blk = np.arange(N) // BLOCK; nb = int(blk.max()) + 1
    draws = rng.integers(0, nb, size=(NBOOT, nb))
    def gain(fx, le, m_):
        dlt = (F[le] - F[fx]) / LN2
        num = np.bincount(blk, weights=dlt * m_, minlength=nb); den = np.bincount(blk, weights=m_.astype(np.float64), minlength=nb)
        bs = num[draws].sum(1) / den[draws].sum(1)
        return {"bits": float(dlt[m_].mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]}
    row["learned_escape_gain_over_fixed_mass_bits"] = {
        s_: {"bigram_tail__mass_from_order4_model": gain("fixed_mass_order4__tail_bigram", "learned_escape__tail_bigram", m_),
             "order4_tail__mass_from_order4_model (Bengio's original)": gain("fixed_mass_order4__tail_order4", "learned_escape__tail_order4", m_),
             "bigram_tail__mass_from_BIGRAM (the earlier arm, mis-specified)": gain("fixed_mass_bigram__tail_bigram", "learned_escape__tail_bigram", m_)}
        for s_, m_ in sub.items()}
    R["splits"][sname] = row
    print(sname, json.dumps({k: round(v, 4) for k, v in row["bits_per_token"]["all"].items()}, indent=1))
    print(sname, "clean", json.dumps({k: round(v, 4) for k, v in row["bits_per_token"]["clean_n32"].items()}))
    print(sname, json.dumps(row["list_statistics"]["all"]))
    print(sname, json.dumps(row["learned_escape_gain_over_fixed_mass_bits"]["all"]))
R["bootstrap"] = {"block_tokens": BLOCK, "resamples": NBOOT, "seed": 0}
json.dump(R, open(os.path.join(ROOT, "results", A["out"] + ".json"), "w"), indent=1)
