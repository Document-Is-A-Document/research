"""n7d: per-token log-probabilities of the two-level baselines trained here (04g checkpoints), so that they can be
reported on exactly the token subsets used for the context-mixing head: all scored test tokens, the tokens outside
the verbatim train/test overlap spans (M20 item 5; implementations/overlap_mask.py, n = 32), and the two halves.
Also the count-only Kneser-Ney model of the index (per-token values saved by n7a) on the same scored tokens.

  python experiments/n7d_two_level_eval.py n7_esc64_prior_L0 n7_esc64_prior_d64L1 n7_esc64_prior_L1
Out: results/n7_two_level_eval.json, data/n7_lp/two_<name>_test.npy
The evaluation loop is 04g's evaluate() (same windows, same scored tokens); its mean reproduces the 04g JSON.
"""
import json, math, os, sys
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from escape_lm import Head, build_index  # noqa: E402

names = sys.argv[1:]
torch.set_num_threads(4)
info = json.load(open(os.path.join(ROOT, "results", "exp04a_tokenize_bpe8k.json")))
V = info["vocab"]
train = np.load(os.path.join(ROOT, "data", "tok", "wt103_bpe8k_train.npy"), mmap_mode="r")
test = np.load(os.path.join(ROOT, "data", "tok", "wt103_bpe8k_test.npy"))
BITS = 1 / math.log(2)
T = 128; half = 64
cache = os.path.join(ROOT, "data", "idx_cache_bpe8k_0.8.npz")
if os.path.exists(cache):
    z = np.load(cache)
    IDX = [z[f"a{i}"] for i in range(len(z.files))]
else:
    IDX = build_index(np.ascontiguousarray(train[:int(len(train) * 0.8)]), V)
    np.savez(cache, **{f"a{i}": a for i, a in enumerate(IDX)})
mp = os.path.join(ROOT, "data", "n7_overlap_mask_wt103_test_n32.npy")
if not os.path.exists(mp):
    from overlap_mask import overlap_mask
    np.save(mp, overlap_mask(train, test, n=32))
out_path = os.path.join(ROOT, "results", "n7_two_level_eval.json")
R = json.load(open(out_path)) if os.path.exists(out_path) else {"note": "WikiText-103 test, 04g evaluation windows; bits/token", "models": {}}


def subsets(lp):
    n = len(lp)
    mask = np.load(mp)[1:1 + n]
    b = lambda x: float(-x.mean() * BITS)
    return {"tokens_scored": int(n), "bits_per_token": b(lp), "outside_overlap_spans": b(lp[~mask]), "inside_overlap_spans": b(lp[mask]),
            "frac_inside_overlap_spans": float(mask.mean()), "first_half": b(lp[:n // 2]), "second_half": b(lp[n // 2:])}


@torch.no_grad()
def per_token(model, arr):
    model.eval()
    arr = torch.from_numpy(arr.astype(np.int64))
    starts = list(range(0, len(arr) - T - 1, half))
    lps = []
    for b in range(0, len(starts), 128):
        st = starts[b:b + 128]
        x = torch.stack([arr[s:s + T] for s in st]); y = torch.stack([arr[s + 1:s + T + 1] for s in st])
        lp = model.logp(x, y)[0]
        for i, s in enumerate(st):
            lps.append(lp[i, (0 if s == 0 else half):].double().numpy())
    return np.concatenate(lps)


for n in names:
    meta = json.load(open(os.path.join(ROOT, "results", f"exp04g_{n}.json")))
    a = meta["args"]
    model = Head(V, int(a["d"]), int(a["L"]), int(a["T"]), int(a["m"]), IDX, int(a["mem_in"]), bool(int(a["prior"])))
    model.load_state_dict(torch.load(os.path.join(ROOT, "data", "ckpt", f"{n}.pt"), map_location="cpu"))
    lp = per_token(model, test)
    os.makedirs(os.path.join(ROOT, "data", "n7_lp"), exist_ok=True)
    np.save(os.path.join(ROOT, "data", "n7_lp", f"two_{n}_test.npy"), lp.astype(np.float32))
    R["models"][n] = dict(subsets(lp), d=int(a["d"]), L=int(a["L"]), m=int(a["m"]), bits_per_token_in_04g_json=meta["test"]["bits_per_token"])
    print(n, R["models"][n], flush=True)
    json.dump(R, open(out_path, "w"), indent=1)
kp = os.path.join(ROOT, "data", "n7_kn5_wt103_f0.8_test_lp.npy")
if os.path.exists(kp):                                         # Kneser-Ney order 5: values for target positions 5..end
    kn = np.load(kp).astype(np.float64)
    n_sc = len(np.load(mp)) - 1
    n_sc = min(n_sc, (len(range(0, len(test) - T - 1, half)) - 1) * half + T)
    lp = np.full(n_sc, np.nan)
    lp[4:] = kn[:n_sc - 4]                                     # scored row k is target position k + 1
    mask = np.load(mp)[1:1 + n_sc]
    v = ~np.isnan(lp)
    b = lambda x: float(-x.mean() * BITS)
    R["kneser_ney_order5_same_index"] = {"tokens_scored": int(v.sum()), "note": "the first 4 scored tokens have no order-5 value and are left out",
                                         "bits_per_token": b(lp[v]), "outside_overlap_spans": b(lp[v & ~mask]), "inside_overlap_spans": b(lp[v & mask]),
                                         "first_half": b(lp[4:n_sc // 2]), "second_half": b(lp[n_sc // 2:])}
    print("KN5", R["kneser_ney_order5_same_index"], flush=True)
json.dump(R, open(out_path, "w"), indent=1)
