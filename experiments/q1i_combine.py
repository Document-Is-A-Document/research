"""Q1i (worker q1): combined head at full positions for an already trained two-exit model (no retraining).

At a position that runs the core, the cheap head has been evaluated anyway (the gate needs it). The combined head
replaces the full exit's candidate and ESC scores by  alpha * full + (1 - alpha) * cheap  and keeps the full exit's
tail: one proper two-level distribution, same exact-greedy rule, 65 extra multiply-adds.

  python experiments/q1i_combine.py NAME [alphas=0.4,0.5,0.6,0.7,0.8,0.9] [threads=2] [sample=300000]
alpha is chosen on a sample of the held-out TRAIN slice (stories that do not occur in the index slice), never on the
evaluation set. Then the evaluation set and the whole held-out slice are scored with it.
Out: results/q1_<NAME>c.json (the fields of a q1a_train.py result, "checkpoint": NAME, "comb_alpha"),
     data/q1/<NAME>c_{eval,held}.npz -> experiments/q1b_curves.py <NAME>c ref=... gives the curve cheap exit vs combined head.
"""
import json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tinystories_common as tc  # noqa: E402
import gated_tools as gt  # noqa: E402
from gated_lm import cand_logits  # noqa: E402

NAME = sys.argv[1]
A = dict(alphas="0.4,0.5,0.6,0.7,0.8,0.9", threads=2, sample=300000)
for kv_ in sys.argv[2:]:
    k, v = kv_.split("=", 1)
    A[k] = type(A[k])(float(v)) if isinstance(A[k], (int, float)) else v
torch.set_num_threads(int(A["threads"]))
model, meta = gt.load_model(NAME)
MA = meta["args"]
assert MA.get("data", "ts") == "ts" and int(MA["exits"]) == 2 and not int(MA.get("summ", 0)) and MA["kv"] != "mix"
T, m = int(MA["T"]), int(MA["m"])
inf = tc.info()
SEP, NBYTES = inf["sep_id"], inf["eval"]["utf8_bytes_story_text"]
n_index, n_grad, n_held = int(MA["n_index"]), int(MA["n_grad"]), int(MA["n_held"])
tr = np.load(os.path.join(tc.TOK, "ts_bpe8k_train.npy"), mmap_mode="r")
CH = 100_000                                                   # the held-out slice of q1a_train.py
nch = max(1, n_held // CH); h0 = n_index + n_grad; stride = (len(tr) - h0 - CH) // max(1, nch - 1) if nch > 1 else 0
held = np.concatenate([tr[h0 + i * stride:h0 + i * stride + CH] for i in range(nch)]).astype(np.int64)
ev = tc.load_eval().astype(np.int64)
fp = os.path.join(ROOT, "data", "q1", f"held_flags_{n_index}_{n_grad}_{n_held}.npy")
novel = np.load(fp) == 0 if os.path.exists(fp) else np.ones(len(held) - 1, dtype=bool)
alphas = [float(a) for a in A["alphas"].split(",")]


@torch.no_grad()
def alpha_scan(arr, mask):
    """mean log-probability of the targets `mask` under the combined head for every alpha (one model pass)."""
    arr = torch.from_numpy(arr)
    n = len(arr) - 1
    starts, los = gt.windows(n, T)
    tot = np.zeros(len(alphas) + 1); cnt = 0
    for b in range(0, len(starts), 32):
        st, lo = starts[b:b + 32], los[b:b + 32]
        x = torch.stack([arr[s:s + T] for s in st]); y = torch.stack([arr[s + 1:s + T + 1] for s in st])
        cand, feat, lev = model.shortlists(x)
        N = x.shape[0] * T
        hs = model.hidden(x, lev[..., 0]).reshape(N, 2, model.d)
        c2, f2, l2 = cand.reshape(N, m), feat.reshape(N, m), lev.reshape(N, m)
        a_, off, escs = model._head_params()
        zc = cand_logits(model.lm.emb.weight, hs, c2) + a_.view(1, 2, 1) * f2[:, None, :] + (F.one_hot(l2, 4).float() @ off.t()).permute(0, 2, 1)
        z = torch.cat([zc, torch.stack([escs[k](hs[:, k]) for k in range(2)], 1)], -1)        # raw head scores [N,2,m+1]
        yv = y.reshape(N); hit = c2 == yv[:, None]; ins = hit.any(-1)
        ltF = model.tail_logprobs(hs[:, 1:], c2)[:, 0].gather(1, yv[:, None])[:, 0]           # the full exit's tail
        sel = torch.zeros(x.shape[0], T, dtype=torch.bool)
        for i, (s, l) in enumerate(zip(st, lo)):
            sel[i, l:] = torch.from_numpy(mask[s + l:s + T])
        sel = sel.reshape(N)
        for j, al in enumerate([1.0] + alphas):
            hd = torch.log_softmax(al * z[:, 1] + (1 - al) * z[:, 0], -1)
            lp = torch.where(ins, (hd[:, :m] * hit).sum(-1), hd[:, m] + ltF)
            tot[j] += float(lp[sel].double().sum())
        cnt += int(sel.sum())
    return tot / cnt


t0 = time.time()
ns = int(A["sample"])
scan = alpha_scan(held[:ns + 1], novel[:ns])
bits = {str(a): float(-v / math.log(2)) for a, v in zip([1.0] + alphas, scan)}
best = min(bits, key=bits.get)
model.comb_alpha = float(best)
R = dict(meta)
R.update(name=NAME + "c", checkpoint=NAME, comb_alpha=float(best), comb_alpha_scan_held_bits_per_token=bits, comb_alpha_scan_tokens=ns,
         comb_note="combined head at full positions (experiments/q1i_combine.py): the 'full' exit below is alpha * full + (1 - alpha) * cheap head scores "
                   "with the full exit's tail; alpha chosen on held-out train stories that do not occur in the index slice; no retraining")
for k in [k for k in R if k.startswith("eval") or k.startswith("held")]:
    del R[k]
for sname, arr in (("eval", ev), ("held", held)):
    S = gt.score_stream(model, arr, T)
    R[sname] = gt.run_summary(S, R["exit_names"], SEP, NBYTES if sname == "eval" else 0)
    if sname == "eval":
        R["eval_note"] = gt.SUBSET_NOTE["all"]
        for sub_name, (mask, nb) in gt.eval_subsets(S, SEP).items():
            if sub_name != "all":
                R[f"eval_{sub_name}"] = gt.run_summary(gt.sub(S, mask), R["exit_names"], SEP, nb)
                R[f"eval_{sub_name}"]["note"] = gt.SUBSET_NOTE[sub_name]
    np.savez(os.path.join(ROOT, "data", "q1", f"{NAME}c_{sname}.npz"), **S)
R["eval"]["bytes_per_content_token"] = NBYTES / R["eval"]["full"]["content_tokens"]
R["eval_seconds"] = time.time() - t0
json.dump(R, open(os.path.join(ROOT, "results", f"q1_{NAME}c.json"), "w"), indent=1)
print(NAME + "c", "alpha scan (held-out bits/token; 1.0 = full exit alone):", {k: round(v, 4) for k, v in bits.items()}, "-> alpha", best)
print("clean bits/byte: cheap", round(R["eval_clean"]["cheap"]["bits_per_byte_excl_first_token"], 4), "combined", round(R["eval_clean"]["full"]["bits_per_byte_excl_first_token"], 4),
      "(full exit alone:", round(meta["eval_clean"]["full"]["bits_per_byte_excl_first_token"], 4), ")  strict:", round(R["eval_strict"]["full"]["bits_per_byte_excl_first_token"], 4))
