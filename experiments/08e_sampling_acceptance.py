"""EXP-08e: acceptance of EXACT speculative sampling between published TinyStories models.

Speculative sampling (Leviathan et al. 2023; Chen et al. 2023) keeps the target's distribution exactly: a drafted token
x ~ P_S is accepted with probability min(1, P_L(x)/P_S(x)), so the per-token acceptance is 1 - TV(P_S, P_L). Greedy
speculation (the project's results so far) is the temperature-0 case. Measured here, teacher-forced on the clean evaluation
stories (a proxy: in real decoding the context is the target's own sample): mean 1 - TV at temperatures 1.0 and 0.7 (both
models at the same temperature), and the expected tokens per target pass for drafts of k tokens under the usual
independence approximation AND from the empirical per-position acceptance sequence (runs simulated with fixed random numbers).

  python experiments/08e_sampling_acceptance.py SMALL LARGE [threads=4] [temps=1.0,0.7,0.5]  ->  results/exp08e_sampling_acceptance_<S>_<L>.json
Hardware-independent.
"""
import json, math, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S_, L_ = sys.argv[1], sys.argv[2]
A = dict(threads=4, temps="1.0,0.7,0.5")
for kv in sys.argv[3:]:
    k, v = kv.split("=", 1); A[k] = type(A[k])(v)
torch.set_num_threads(A["threads"])
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
cache = os.path.join(ROOT, "models", "hf")
tok = AutoTokenizer.from_pretrained("EleutherAI/gpt-neo-125M", cache_dir=cache)
mS = AutoModelForCausalLM.from_pretrained(f"roneneldan/TinyStories-{S_}", cache_dir=cache).eval()
mL = AutoModelForCausalLM.from_pretrained(f"roneneldan/TinyStories-{L_}", cache_dir=cache).eval()
stories = json.load(open(os.path.join(ROOT, "data", "tinystories", "eval_stories.json")))
ids = [tok(s, add_special_tokens=False)["input_ids"] for s in stories]
order = np.argsort([len(x) for x in ids], kind="stable")
TEMPS = tuple(float(t) for t in A["temps"].split(","))
acc = {T: [None] * len(ids) for T in TEMPS}; agree = [None] * len(ids)
PAD = tok.eos_token_id; t0 = time.time()
with torch.no_grad():
    batches, cur = [], []
    for i in order:
        if cur and (len(cur) + 1) * (len(ids[i]) + 1) > 1536:
            batches.append(cur); cur = []
        cur.append(int(i))
    batches.append(cur)
    for b, bi in enumerate(batches):
        ml = max(len(ids[i]) for i in bi)
        x = torch.full((len(bi), ml), PAD, dtype=torch.long)
        for r, i in enumerate(bi):
            x[r, :len(ids[i])] = torch.tensor(ids[i])
        zS, zL = mS(input_ids=x).logits, mL(input_ids=x).logits
        ag = zS.argmax(-1) == zL.argmax(-1)
        a = {T: torch.minimum(torch.softmax(zS / T, -1), torch.softmax(zL / T, -1)).sum(-1) for T in TEMPS}
        for r, i in enumerate(bi):
            n = len(ids[i])
            for T in TEMPS:
                acc[T][i] = a[T][r, :n - 1].double().numpy()
            agree[i] = ag[r, :n - 1].numpy()
        if b % 40 == 0:
            print(b, len(batches), round(time.time() - t0), "s", flush=True)
rng = np.random.default_rng(0)


def spec(seqs, k):                                   # seqs: per story, acceptance probability per position (or 0/1)
    passes = tokens = 0
    for p in seqs:
        u = rng.random(len(p)) < p; n = len(p); t = 0
        while t < n:
            j = 0
            while j < k and t + j < n and u[t + j]:
                j += 1
            tokens += min(j + 1, n - t); t += j + 1; passes += 1
    return tokens / passes


R = {"small": S_, "large": L_, "tokens": int(sum(len(a) for a in agree)), "greedy_agreement": float(np.concatenate(agree).mean()),
     "tokens_per_pass_greedy": {str(k): spec([a.astype(float) for a in agree], k) for k in (4, 8, 16)}, "temperatures": {}}
for T in TEMPS:
    allp = np.concatenate(acc[T]); m = float(allp.mean())
    R["temperatures"][str(T)] = {"mean_acceptance_1_minus_TV": m,
                                 "tokens_per_pass_independence_formula": {str(k): (1 - m ** (k + 1)) / (1 - m) for k in (4, 8, 16)},
                                 "tokens_per_pass_simulated": {str(k): spec(acc[T], k) for k in (4, 8, 16)},
                                 "share_positions_acceptance_below_0.5": float((allp < 0.5).mean()),
                                 "share_positions_acceptance_above_0.9": float((allp > 0.9).mean())}
json.dump(R, open(os.path.join(ROOT, "results", f"exp08e_sampling_acceptance_{S_}_{L_}" + ("" if A["temps"] == "1.0,0.7,0.5" else "_T" + A["temps"].replace(",", "_")) + ".json"), "w"), indent=1)
print(f"{S_}->{L_}: greedy agreement {R['greedy_agreement']:.3f}, tokens/pass greedy k=4/8/16 {[round(v, 2) for v in R['tokens_per_pass_greedy'].values()]}")
for T in TEMPS:
    r = R["temperatures"][str(T)]
    print(f"  T={T}: 1-TV {r['mean_acceptance_1_minus_TV']:.3f}; tokens/pass simulated k=4/8/16 {[round(v, 2) for v in r['tokens_per_pass_simulated'].values()]}"
          f" (formula {[round(v, 2) for v in r['tokens_per_pass_independence_formula'].values()]}); acc<0.5 at {r['share_positions_acceptance_below_0.5']:.2f}, >0.9 at {r['share_positions_acceptance_above_0.9']:.2f}")
