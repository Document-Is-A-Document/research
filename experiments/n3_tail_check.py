"""Worker n3: frozen-model probe of TAIL priors (validation only; no training of the core).

The two-level model pays ~11.8 bits for every token that is not among its 64 candidates, about half of its loss.
Question: does a count prior over the whole vocabulary, read from a dense table row chosen by a context key, lower
the cost of the tail softmax, and is a NEURAL key (sub-code of the key model's state) a better row address than a
literal one (the current token, the previous token)?

  tail softmax over V \\ S of [ E_w.h + sum_k b_k * log P_k(w | key_k) ],  P_k = (count + alpha * unigram) / (total + alpha)
Tables are counted on the index split only. The scales b_k are fitted on the first half of the validation tail
positions (coordinate grid) and the result is reported on the second half. The frozen model is the 04g baseline.

  python experiments/n3_tail_check.py base=n3_esc64_prior.pt key=kd pq=t64 index_frac=0.8 alpha=4
Out: results/n3_tail_check.json
"""
import json, math, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from escape_lm import batch_shortlists  # noqa: E402
from escape_keyed_lm import KeyedHead, NeuralKeyFn  # noqa: E402
from n3_common import DN3, T, V, eval_batches, load_ckpt, load_key_model, load_literal_index, load_pq, load_tokens  # noqa: E402
from neural_key import parse_levels  # noqa: E402

A = dict(base="n3_esc64_prior.pt", key="kd", pq="t64", index_frac=0.8, alpha=4.0, limit=0)
for kv in sys.argv[1:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(float(v)) if isinstance(A[k], (int, float)) else v
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
LN2 = math.log(2)
train, valid, test = load_tokens()
n_index = int(len(train) * float(A["index_frac"]))
tok = train[:n_index].astype(np.int64)
t0 = time.time()
pq = load_pq(A["key"], A["pq"])
codes = np.load(os.path.join(DN3, f"codes_{A['key']}_{A['pq']}.npy"), mmap_mode="r")
uni = np.bincount(tok, minlength=V).astype(np.float64); uni /= uni.sum()


def table(keys, nkeys):
    """log of the smoothed next-token distribution of every key row: float32 [nkeys, V]."""
    c = np.bincount(keys * V + tok[1:], minlength=nkeys * V).reshape(nkeys, V).astype(np.float64)
    return np.log((c + float(A["alpha"]) * uni[None, :]) / (c.sum(1, keepdims=True) + float(A["alpha"]))).astype(np.float32)


TABLES = {
    "token x[t]": table(tok[:-1], V),
    "token x[t-1]": table(np.r_[0, tok[:-2]], V),
    "code c0": table(np.asarray(codes[:n_index - 1, 0]).astype(np.int64), pq.K[0]),
    "code c1": table(np.asarray(codes[:n_index - 1, 1]).astype(np.int64), pq.K[1]),
}
print("tables", {k: v.shape for k, v in TABLES.items()}, round(time.time() - t0), "s", flush=True)
names = list(TABLES)
IDX = load_literal_index(A["index_frac"])
model = KeyedHead(V, 128, 2, T, 64, IDX, c=0)
sd = load_ckpt(A["base"]); own = model.state_dict()
for k, v in sd.items():
    if k == "off":
        own["off"][:4] = v
    else:
        own[k] = v
model.load_state_dict(own); model.eval()
keyfn = NeuralKeyFn(load_key_model(A["key"]), pq, parse_levels("c0;c1"))
BS = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
# statistics per (table, b): sum of tail log-prob of the true token, for the fit half and the report half
S1 = {(n, b): [0.0, 0.0] for n in names for b in BS}
cnt = [0, 0]
esc_sum = [0.0, 0.0]
Z, LPS, KEYS, YS, HALF = [], [], [], [], []
n_val = len(valid) if not int(A["limit"]) else int(A["limit"])
with torch.no_grad():
    for x, y, sls in eval_batches(valid, 64, T, int(A["limit"])):
        cand = torch.from_numpy(batch_shortlists(x.numpy(), 64, V, *IDX)[0])
        h = model.lm.hidden(x)
        z = h @ model.lm.emb.weight.t()
        hit = (cand == y[..., None]).any(-1)
        zt = z.scatter(2, cand, float("-inf"))
        cd = keyfn.codes(x.numpy()).reshape(x.shape[0], T, 2)
        for i, sl in enumerate(sls):
            tail = (~hit[i, sl]).nonzero()[:, 0] + sl.start
            if len(tail) == 0:
                continue
            Z.append(zt[i, tail].half()); YS.append(y[i, tail])
            prev = torch.cat([x[i, :1], x[i, :-1]])
            KEYS.append(torch.stack([x[i, tail], prev[tail], torch.from_numpy(cd[i, tail.numpy(), 0].astype(np.int64)),
                                     torch.from_numpy(cd[i, tail.numpy(), 1].astype(np.int64))], 1))
print("tail positions", sum(len(a) for a in YS), round(time.time() - t0), "s", flush=True)
Z = torch.cat(Z).float(); YS = torch.cat(YS); KEYS = torch.cat(KEYS)
n = len(YS); half = n // 2
TT = {k: torch.from_numpy(v) for k, v in TABLES.items()}
col = {"token x[t]": 0, "token x[t-1]": 1, "code c0": 2, "code c1": 3}


def tail_bits(scales, lo, hi, chunk=4096):
    """mean bits of the true token under the tail softmax with the given prior scales {table: b}, positions lo..hi."""
    tot = 0.0
    for i in range(lo, hi, chunk):
        zz = Z[i:i + chunk][:hi - i].clone()
        for name, b in scales.items():
            if b:
                zz += b * TT[name][KEYS[i:i + chunk][:hi - i, col[name]]]
        lp = torch.log_softmax(zz.double(), -1).gather(1, YS[i:i + chunk][:hi - i, None])[:, 0]
        tot += float(lp.sum())
    return -tot / (hi - lo) / LN2


def prior_only_bits(name, lo, hi, chunk=4096):
    tot = 0.0
    for i in range(lo, hi, chunk):
        pr = TT[name][KEYS[i:i + chunk][:hi - i, col[name]]].double()
        pr = pr.masked_fill(torch.isinf(Z[i:i + chunk][:hi - i]), float("-inf"))
        tot += float(torch.log_softmax(pr, -1).gather(1, YS[i:i + chunk][:hi - i, None])[:, 0].sum())
    return -tot / (hi - lo) / LN2


R = {"args": A, "what": "bits per TAIL token (true token not among the 64 literal candidates) of the tail softmax, validation; "
     "scales fitted on the first half of the tail positions, numbers on the second half", "tail_positions": n,
     "frozen_model_tail_bits_second_half": tail_bits({}, half, n), "rows": []}
print("frozen model tail softmax:", R["frozen_model_tail_bits_second_half"], flush=True)
for name in names:
    R["rows"].append({"prior": name, "prior_alone_bits": prior_only_bits(name, half, n)})
    print(R["rows"][-1], flush=True)
SETS = [["token x[t]"], ["code c0"], ["code c1"], ["token x[t-1]"], ["token x[t]", "token x[t-1]"], ["code c0", "code c1"],
        ["token x[t]", "code c0"], ["token x[t]", "token x[t-1]", "code c0", "code c1"]]
for st in SETS:
    sc = {nm: 0.0 for nm in st}
    best = tail_bits(sc, 0, half)
    for sweep in range(2):                                 # coordinate search over the grid
        for nm in st:
            for b in BS:
                trial = dict(sc); trial[nm] = b
                v = tail_bits(trial, 0, half)
                if v < best - 1e-6:
                    best, sc = v, trial
    row = {"priors": st, "scales_fitted_first_half": sc, "tail_bits_first_half": best, "tail_bits_second_half": tail_bits(sc, half, n)}
    row["gain_bits_per_tail_token"] = R["frozen_model_tail_bits_second_half"] - row["tail_bits_second_half"]
    R["rows"].append(row); print(row, round(time.time() - t0), "s", flush=True)
    json.dump(R, open(os.path.join(ROOT, "results", "n3_tail_check.json"), "w"), indent=1)
