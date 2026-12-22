"""EXP-08c: the ceiling of per-token gating between a small and a large published TinyStories model.

  python experiments/08c_gate_ceiling.py SMALL LARGE [threads=4]      e.g. 1M 28M
Both models are run teacher-forced on the clean evaluation stories (as 08a). Per scored token:
  g    = log2 P_L(x) - log2 P_S(x)          realised gain of the large model on the token that occurred
  kl   = KL(P_L || P_S) in bits             the gain EXPECTED if the large model is right; known only after running L
  feats of the small model alone            entropy, top-1..4 probabilities, margin, position in story
Gates compared (bits/byte when L is used on the fraction f with the highest score, S elsewhere):
  outcome oracle (g)   - needs the answer; not realisable
  KL oracle            - needs L's output at every token; the ceiling of any gate that predicts "where L would differ"
  learned gate         - a small MLP on S's features trained to predict kl on the first half of the stories, evaluated
                         on the second half (all curves below are reported on that second half)
  S entropy, random
Out: results/exp08c_gate_ceiling_<SMALL>_<LARGE>.json.  Hardware-independent.
"""
import json, math, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S_, L_ = sys.argv[1], sys.argv[2]
A = dict(threads=4)
for kv in sys.argv[3:]:
    k, v = kv.split("=", 1); A[k] = int(v)
torch.set_num_threads(A["threads"]); torch.manual_seed(0)
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402
cache = os.path.join(ROOT, "models", "hf")
tok = AutoTokenizer.from_pretrained("EleutherAI/gpt-neo-125M", cache_dir=cache)
mS = AutoModelForCausalLM.from_pretrained(f"roneneldan/TinyStories-{S_}", cache_dir=cache).eval()
mL = AutoModelForCausalLM.from_pretrained(f"roneneldan/TinyStories-{L_}", cache_dir=cache).eval()
stories = json.load(open(os.path.join(ROOT, "data", "tinystories", "eval_stories.json")))
ids = [tok(s, add_special_tokens=False)["input_ids"] for s in stories]
nbytes_story = np.array([len(s.encode("utf-8")) for s in stories])
order = np.argsort([len(x) for x in ids], kind="stable")
LN2 = math.log(2)
rec = {k: [None] * len(ids) for k in ("g", "kl", "bS", "bL", "feat", "agree")}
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
        lS = torch.log_softmax(mS(input_ids=x).logits, -1); lL = torch.log_softmax(mL(input_ids=x).logits, -1)
        pL = lL.exp(); kl = (pL * (lL - lS)).sum(-1) / LN2
        pS = lS.exp(); ent = -(pS * lS).sum(-1) / LN2
        top = pS.topk(4, -1).values
        ag = lS.argmax(-1) == lL.argmax(-1)
        for r, i in enumerate(bi):
            n = len(ids[i]); tgt = torch.tensor(ids[i][1:])[:, None]
            bs = -lS[r, :n - 1].gather(1, tgt)[:, 0] / LN2; bl = -lL[r, :n - 1].gather(1, tgt)[:, 0] / LN2
            rec["bS"][i] = bs.double().numpy(); rec["bL"][i] = bl.double().numpy(); rec["g"][i] = (bs - bl).double().numpy()
            rec["kl"][i] = kl[r, :n - 1].double().numpy(); rec["agree"][i] = ag[r, :n - 1].numpy()
            pos = torch.arange(1, n, dtype=torch.float32)
            rec["feat"][i] = torch.stack([ent[r, :n - 1], top[r, :n - 1, 0], top[r, :n - 1, 1], top[r, :n - 1, 2], top[r, :n - 1, 3],
                                          top[r, :n - 1, 0] - top[r, :n - 1, 1], torch.log1p(pos) / 6.0], 1).numpy()
        if b % 40 == 0:
            print(b, len(batches), round(time.time() - t0), "s", flush=True)
half = len(ids) // 2
cat = lambda k, sl: np.concatenate([rec[k][i] for i in sl])
tr, te = range(0, half), range(half, len(ids))
Xtr, ytr = torch.from_numpy(cat("feat", tr)).float(), torch.from_numpy(cat("kl", tr)).float()
Xte = torch.from_numpy(cat("feat", te)).float()
net = torch.nn.Sequential(torch.nn.Linear(7, 64), torch.nn.GELU(), torch.nn.Linear(64, 64), torch.nn.GELU(), torch.nn.Linear(64, 1))
opt = torch.optim.Adam(net.parameters(), lr=2e-3)
for ep in range(30):                                    # regress log(1 + kl): heavy-tailed target
    perm = torch.randperm(len(Xtr))
    for j in range(0, len(Xtr), 4096):
        ix = perm[j:j + 4096]
        loss = ((net(Xtr[ix])[:, 0] - torch.log1p(ytr[ix])) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
with torch.no_grad():
    score_learned = net(Xte)[:, 0].numpy()
g, klv, bS, bL, agree = cat("g", te), cat("kl", te), cat("bS", te), cat("bL", te), cat("agree", te)
NB = nbytes_story[half:].sum(); N = len(g); G = g.sum()
rng = np.random.default_rng(0)
scores = {"outcome_oracle": g, "kl_oracle": klv, "learned_gate_on_small_features": score_learned, "small_entropy": Xte[:, 0].numpy(),
          "random": rng.random(N)}
FR = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7]
R = {"small": S_, "large": L_, "stories_eval_half": len(ids) - half, "tokens_eval_half": int(N), "utf8_bytes_eval_half": int(NB),
     "bits_per_byte_small": bS.sum() / NB, "bits_per_byte_large": bL.sum() / NB, "mean_kl_bits_per_token": float(klv.mean()),
     "realised_gap_bits_per_token": float(g.mean()), "greedy_agreement": float(agree.mean()), "gates": {}}
for name, sc in scores.items():
    od = np.argsort(-sc, kind="stable"); c = np.cumsum(g[od]); row = {}
    for f in FR:
        n = int(round(f * N)); row[str(f)] = {"bits_per_byte": (bS.sum() - c[n - 1]) / NB, "share_of_gap_closed": c[n - 1] / G,
                                               "agreement_on_tokens_left_to_small": float(agree[od[n:]].mean())}
    for x in (0.01, 0.02, 0.05):
        need = np.searchsorted(c, G - x * NB) + 1
        row[f"fraction_needed_for_within_{x}_bits_per_byte"] = float(min(need, N) / N)
    R["gates"][name] = row
json.dump(R, open(os.path.join(ROOT, "results", f"exp08c_gate_ceiling_{S_}_{L_}.json"), "w"), indent=1)
print(f"{S_}->{L_}: {R['bits_per_byte_small']:.4f} -> {R['bits_per_byte_large']:.4f}; KL {R['mean_kl_bits_per_token']:.3f} bits/token, realised gap {R['realised_gap_bits_per_token']:.3f}")
for name in scores:
    print(f"  {name:32s}", " ".join(f"f={f}:{R['gates'][name][str(f)]['share_of_gap_closed']:.2f}" for f in FR),
          "| need for 0.01/0.02/0.05:", [round(R['gates'][name][f'fraction_needed_for_within_{x}_bits_per_byte'], 2) for x in (0.01, 0.02, 0.05)])
