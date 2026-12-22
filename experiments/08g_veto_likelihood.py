"""EXP-08g: the veto sampler of 08f as a probability model: what does leniency cost in bits per byte on real text?

The sampler "the draft model S samples x; the critic L accepts x if P_L(x) >= tau * max P_L, otherwise draws from P_L"
has the exact next-token distribution
    q(x) = P_S(x) * [x in A] + (1 - P_S(A)) * P_L(x),      A = { x : P_L(x) >= tau * max P_L },
so its bits/byte on the clean evaluation stories can be compared with the critic's and the draft model's own
(teacher-forced, temperature 1; the same convention and tokens as M22(e) / M23). P_S(A) is the acceptance.
Also reported at temperature T < 1 for both models (then the reference is the critic at that temperature).

  python experiments/08g_veto_likelihood.py SMALL LARGE [threads=4]  ->  results/exp08g_veto_likelihood_<S>_<L>.json
Hardware-independent.
"""
import json, math, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S_, L_ = sys.argv[1], sys.argv[2]
A = dict(threads=4)
for kv in sys.argv[3:]:
    k, v = kv.split("=", 1); A[k] = int(v)
torch.set_num_threads(A["threads"])
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
cache = os.path.join(ROOT, "models", "hf")
tok = AutoTokenizer.from_pretrained("EleutherAI/gpt-neo-125M", cache_dir=cache)
mS = AutoModelForCausalLM.from_pretrained(f"roneneldan/TinyStories-{S_}", cache_dir=cache).eval()
mL = AutoModelForCausalLM.from_pretrained(f"roneneldan/TinyStories-{L_}", cache_dir=cache).eval()
stories = json.load(open(os.path.join(ROOT, "data", "tinystories", "eval_stories.json")))
ids = [tok(s, add_special_tokens=False)["input_ids"] for s in stories]
NB = sum(len(s.encode("utf-8")) for s in stories)
order = np.argsort([len(x) for x in ids], kind="stable")
TAUS = (1.0, 0.5, 0.3, 0.1, 0.03, 0.01)
TEMPS = (1.0, 0.7)
LN2 = math.log(2)
tot = {T: {"S": 0.0, "L": 0.0, "n": 0, **{tau: {"bits": 0.0, "acc": 0.0} for tau in TAUS}} for T in TEMPS}
PAD = tok.eos_token_id; t0 = time.time()
with torch.no_grad():
    batches, cur = [], []
    for i in order:
        if cur and (len(cur) + 1) * (len(ids[i]) + 1) > 1024:
            batches.append(cur); cur = []
        cur.append(int(i))
    batches.append(cur)
    for b, bi in enumerate(batches):
        ml = max(len(ids[i]) for i in bi)
        x = torch.full((len(bi), ml), PAD, dtype=torch.long); mask = torch.zeros((len(bi), ml - 1), dtype=torch.bool)
        for r, i in enumerate(bi):
            x[r, :len(ids[i])] = torch.tensor(ids[i]); mask[r, :len(ids[i]) - 1] = True
        zS, zL = mS(input_ids=x).logits[:, :-1], mL(input_ids=x).logits[:, :-1]
        tgt = x[:, 1:]
        for T in TEMPS:
            pS, pL = torch.softmax(zS / T, -1), torch.softmax(zL / T, -1)
            pSx, pLx = pS.gather(2, tgt[..., None])[..., 0], pL.gather(2, tgt[..., None])[..., 0]
            mx = pL.max(-1).values
            d = tot[T]
            d["S"] += float(-torch.log(pSx[mask].double()).sum() / LN2); d["L"] += float(-torch.log(pLx[mask].double()).sum() / LN2)
            d["n"] += int(mask.sum())
            for tau in TAUS:
                inA = pL >= (tau * mx)[..., None]
                acc = (pS * inA).sum(-1)                               # P_S(A)
                q = pSx * inA.gather(2, tgt[..., None])[..., 0] + (1 - acc) * pLx
                d[tau]["bits"] += float(-torch.log(q[mask].double().clamp_min(1e-300)).sum() / LN2); d[tau]["acc"] += float(acc[mask].double().sum())
        if b % 40 == 0:
            print(b, len(batches), round(time.time() - t0), "s", flush=True)
R = {"small": S_, "large": L_, "utf8_bytes": NB, "temperatures": {}}
for T in TEMPS:
    d = tot[T]
    row = {"tokens": d["n"], "bits_per_byte_draft_model": d["S"] / NB, "bits_per_byte_critic": d["L"] / NB, "veto": {}}
    for tau in TAUS:
        a = d[tau]["acc"] / d["n"]
        row["veto"][str(tau)] = {"acceptance": a, "bits_per_byte": d[tau]["bits"] / NB, "bits_per_byte_minus_critic": (d[tau]["bits"] - d["L"]) / NB,
                                 "tokens_per_critic_pass_long_drafts_independence": 1 / (1 - a)}
    R["temperatures"][str(T)] = row
    print(f"{S_}->{L_} T={T}: draft {row['bits_per_byte_draft_model']:.4f} critic {row['bits_per_byte_critic']:.4f} | " +
          " | ".join(f"tau={t}: acc {v['acceptance']:.3f} b/byte {v['bits_per_byte']:.4f} ({v['bits_per_byte_minus_critic']:+.4f})" for t, v in row["veto"].items()))
json.dump(R, open(os.path.join(ROOT, "results", f"exp08g_veto_likelihood_{S_}_{L_}.json"), "w"), indent=1)
