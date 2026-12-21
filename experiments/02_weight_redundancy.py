"""EXP-02 - Do trained weights contain exploitable redundancy beyond quantisation? (nodes B1, B2, B3, A4)

For every 2-D weight matrix of a pretrained model:
  * spectrum: stable rank, fraction of rank needed for 90% / 99% of energy
  * scalar quantisation at b bits: order-0 entropy H_b, relative MSE D_b, and the gap to the
    Gaussian rate-distortion bound R(D) = 0.5*log2(1/D)  (gap ~0.25 bit = already near-optimal
    for an i.i.d. Gaussian source, i.e. nothing left for seed/PRNG/VQ schemes to find)
  * zstd-19 on the quantised symbols (does a context model find structure order-0 misses?)
  * zstd-19 on raw fp16 bytes (lossless baseline, ZipNN-style)
  * excess kurtosis
  * cross-layer: Pearson correlation of same-role matrices in adjacent layers, and overlap of
    their top-32 residual-stream singular subspaces vs the random expectation 32/d
Run:  .venv/Scripts/python.exe experiments/02_weight_redundancy.py [model_dir]
Out:  results/exp02_weight_redundancy_<model>.json
"""
import json, os, re, sys, time
import numpy as np, torch, zstandard
from safetensors.torch import load_file

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
mdir = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "models", "SmolLM2-135M-Instruct")
name = os.path.basename(mdir.rstrip("/\\"))
sd = load_file(os.path.join(mdir, "model.safetensors"))
dev = "cuda" if torch.cuda.is_available() else "cpu"
rng = np.random.default_rng(0)
zc = zstandard.ZstdCompressor(level=19)
t0 = time.time()


def role(k):
    m = re.search(r"layers\.(\d+)\.(.*)\.weight", k)
    return (int(m.group(1)), m.group(2)) if m else (None, k)


def quant_stats(w, bits):
    """uniform mid-rise quantiser on [-c*sigma, c*sigma], c chosen to minimise MSE."""
    s = w.std(); best = None
    L = 2 ** bits
    for c in np.linspace(1.5, 6.0, 10):
        step = 2 * c * s / L
        q = np.clip(np.floor(w / step), -L // 2, L // 2 - 1)
        mse = float(((q + 0.5) * step - w).var() + ((q + 0.5) * step - w).mean() ** 2)
        if best is None or mse < best[0]:
            best = (mse, q.astype(np.int16), c)
    mse, q, c = best
    cnt = np.bincount((q - q.min()).ravel().astype(np.int64))
    p = cnt[cnt > 0] / q.size
    H = float(-(p * np.log2(p)).sum())
    D = mse / float(s ** 2)
    sym = (q - q.min()).astype(np.uint8)
    z = len(zc.compress(sym.tobytes())) * 8 / q.size
    return {"bits": bits, "entropy": H, "rel_mse": D, "gauss_rd_bits": 0.5 * np.log2(1 / D),
            "gap_to_rd": H - 0.5 * np.log2(1 / D), "zstd_bits": z, "clip_sigma": float(c)}


rows, by_role = [], {}
for k, v in sd.items():
    if v.ndim != 2 or min(v.shape) < 64:
        continue
    W = v.float()
    layer, r = role(k)
    S = torch.linalg.svdvals(W.to(dev)).cpu().numpy().astype(np.float64)
    e = S ** 2; ce = np.cumsum(e) / e.sum()
    w = W.numpy().ravel()
    if w.size > 4_000_000:
        w = w[rng.choice(w.size, 4_000_000, replace=False)]
    raw16 = v.to(torch.float16).numpy().tobytes()
    if len(raw16) > 8_000_000:
        raw16 = raw16[:8_000_000]
    row = {"name": k, "layer": layer, "role": r, "shape": list(v.shape),
           "stable_rank_frac": float(e.sum() / e[0] / len(S)),
           "rank_frac_90": float((np.searchsorted(ce, 0.90) + 1) / len(S)),
           "rank_frac_99": float((np.searchsorted(ce, 0.99) + 1) / len(S)),
           "excess_kurtosis": float(((w - w.mean()) ** 4).mean() / w.var() ** 2 - 3),
           "fp16_zstd_bits": len(zc.compress(raw16)) * 8 / (len(raw16) / 2),
           "quant": [quant_stats(w, b) for b in (2, 3, 4, 6, 8)]}
    rows.append(row)
    if layer is not None:
        by_role.setdefault(r, {})[layer] = W

# cross-layer structure
cross = {}
for r, d in by_role.items():
    cors, ovl_in, ovl_out, rnd_in, rnd_out = [], [], [], [], []
    ls = sorted(d)
    for a, b in zip(ls[:-1], ls[1:]):
        A, B = d[a].to(dev), d[b].to(dev)
        if A.shape != B.shape:
            continue
        cors.append(float(torch.corrcoef(torch.stack([A.flatten(), B.flatten()]))[0, 1]))
        Ua, _, Vha = torch.linalg.svd(A, full_matrices=False)
        Ub, _, Vhb = torch.linalg.svd(B, full_matrices=False)
        rr = 32
        ovl_out.append(float((Ua[:, :rr].T @ Ub[:, :rr]).pow(2).sum() / rr)); rnd_out.append(rr / A.shape[0])
        ovl_in.append(float((Vha[:rr] @ Vhb[:rr].T).pow(2).sum() / rr)); rnd_in.append(rr / A.shape[1])
    if cors:
        cross[r] = {"adjacent_weight_corr_mean": float(np.mean(cors)), "adjacent_weight_corr_absmax": float(np.max(np.abs(cors))),
                    "top32_input_subspace_overlap": float(np.mean(ovl_in)), "random_expectation_in": float(np.mean(rnd_in)),
                    "top32_output_subspace_overlap": float(np.mean(ovl_out)), "random_expectation_out": float(np.mean(rnd_out))}

# summary weighted by parameter count
tot = sum(np.prod(r["shape"]) for r in rows)
def wavg(f): return float(sum(f(r) * np.prod(r["shape"]) for r in rows) / tot)
summary = {"model": name, "matrices": len(rows), "params_analysed": int(tot), "seconds": round(time.time() - t0, 1),
           "stable_rank_frac": wavg(lambda r: r["stable_rank_frac"]),
           "rank_frac_for_90pct_energy": wavg(lambda r: r["rank_frac_90"]),
           "rank_frac_for_99pct_energy": wavg(lambda r: r["rank_frac_99"]),
           "excess_kurtosis": wavg(lambda r: r["excess_kurtosis"]),
           "fp16_lossless_zstd_bits_per_weight": wavg(lambda r: r["fp16_zstd_bits"]),
           "quant": [{"bits": b, "entropy": wavg(lambda r: r["quant"][i]["entropy"]),
                      "zstd_bits": wavg(lambda r: r["quant"][i]["zstd_bits"]),
                      "rel_mse": wavg(lambda r: r["quant"][i]["rel_mse"]),
                      "gap_to_gaussian_rd_bits": wavg(lambda r: r["quant"][i]["gap_to_rd"])}
                     for i, b in enumerate((2, 3, 4, 6, 8))],
           "cross_layer": cross}
json.dump({"summary": summary, "matrices": rows}, open(os.path.join(ROOT, "results", f"exp02_weight_redundancy_{name}.json"), "w"), indent=1)
print(json.dumps(summary, indent=1))
