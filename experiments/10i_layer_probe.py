"""EXP-10i (worker p10): which layer of the target is the most useful input for a draft head?

Linear probe, cheap.  For a sample of store prompts the target is run teacher-forced over (prompt + own answer)
and the hidden state of several layers is kept at the answer positions.  For each layer l, ridge regression
     [state of layer l at position q (, final state at q), embedding of token q+1]  ->  final state at q+1
is fitted on 400 prompts and scored on 150 other (held-out) store prompts: standardised MSE, and how often the
argmax of the predicted state through the frozen output projection equals the target's token at q+1.
Layer 0 = embedding output, layer L = output of block L; "final" = after the last RMSNorm (what the head predicts).

  python experiments/10i_layer_probe.py [model] [n_fit] [n_eval]
Out: results/exp10i_layer_probe_<model>.json
"""
import gzip, json, os, sys, time
import numpy as np
import torch
from transformers import AutoModelForCausalLM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
name = sys.argv[1] if len(sys.argv) > 1 else "SmolLM2-135M-Instruct"
n_fit = int(sys.argv[2]) if len(sys.argv) > 2 else 400
n_eval = int(sys.argv[3]) if len(sys.argv) > 3 else 150
G = json.load(gzip.open(os.path.join(ROOT, "results", f"exp03_gen_{name}.json.gz"), "rt"))
hold = json.load(open(os.path.join(ROOT, "data", "p10", name, "heldout_split.json")))
vs = set(hold["val_docs"])
rng = np.random.default_rng(5)
train_ids = [j for j in range(len(G["store"])) if j not in vs]
fit_ids = sorted(rng.choice(train_ids, n_fit, replace=False).tolist())
ev_ids = sorted(rng.choice(hold["val_docs"], n_eval, replace=False).tolist())
model = AutoModelForCausalLM.from_pretrained(os.path.join(ROOT, "models", name), dtype=torch.float32).eval()
W = model.lm_head.weight.detach()
nL = model.config.num_hidden_layers
layers = sorted(set([0, nL // 4, nL // 2, (2 * nL) // 3, (5 * nL) // 6, nL - 4, nL - 2, nL - 1, nL]))
t0 = time.time()


@torch.inference_mode()
def collect(ids):
    H = {l: [] for l in layers}; Fin = []; Tok = []; Lab = []; Y = []
    for j in ids:
        d = G["store"][j]
        seq = d["prompt"] + d["gen"]
        P, T = len(d["prompt"]), len(d["gen"])
        if T < 3:
            continue
        out = model.model(input_ids=torch.tensor([seq]), output_hidden_states=True)
        hs = out.hidden_states                                  # hs[l]: input of block l (l = nL: output of the last block)
        fin = out.last_hidden_state[0]
        q = torch.arange(P - 1, P + T - 2)                      # states predicting y[0 .. T-2]; q + 1 predicts y[1 .. T-1]
        for l in layers:
            H[l].append(hs[l][0, q].half())
        Fin.append(fin[q].half()); Y.append(fin[q + 1].half())
        Tok.append(torch.tensor(seq)[q + 1]); Lab.append(torch.tensor(seq)[q + 2])
    cat = lambda x: torch.cat(x).float().numpy()
    return {l: cat(v) for l, v in H.items()}, cat(Fin), torch.cat(Tok).numpy(), torch.cat(Lab).numpy(), cat(Y)


Hf, Ff, Tf, Lf, Yf = collect(fit_ids)
He, Fe, Te, Le, Ye = collect(ev_ids)
print("positions fit / eval", len(Tf), len(Te), f"{time.time() - t0:.0f}s", flush=True)
emb = W.numpy()
es = 1.0 / np.sqrt((emb ** 2).mean())
my, sy = Yf.mean(0), Yf.std(0) + 1e-3


def ridge(parts_f, parts_e, lam=10.0):
    Xf = np.concatenate(parts_f + [np.ones((len(Tf), 1), np.float32)], 1).astype(np.float64)
    Xe = np.concatenate(parts_e + [np.ones((len(Te), 1), np.float32)], 1).astype(np.float64)
    B = np.linalg.solve(Xf.T @ Xf + lam * np.eye(Xf.shape[1]), Xf.T @ ((Yf - my) / sy).astype(np.float64))
    P = (Xe @ B).astype(np.float32)
    mse = float(((P - (Ye - my) / sy) ** 2).mean())
    pred = ((P * sy + my) @ emb.T).argmax(1)
    return mse, float((pred == Le).mean())


def z(a_f, a_e):
    m, s = a_f.mean(0), a_f.std(0) + 1e-3
    return (a_f - m) / s, (a_e - m) / s


Ef, Ee = emb[Tf] * es, emb[Te] * es
zf, ze = z(Ff, Fe)
R = {"model": name, "fit_prompts": len(fit_ids), "eval_prompts": len(ev_ids), "fit_positions": int(len(Tf)), "eval_positions": int(len(Te)),
     "note": "ridge (lambda 10) probes; eval prompts are held-out store prompts; agreement = argmax through the frozen output projection",
     "token_only": dict(zip(("std_mse", "agreement"), ridge([Ef], [Ee]))),
     "final_only": dict(zip(("std_mse", "agreement"), ridge([zf], [ze]))),
     "final+token": dict(zip(("std_mse", "agreement"), ridge([zf, Ef], [ze, Ee]))), "layers": {}}
print("token only", R["token_only"], "final+token", R["final+token"], flush=True)
for l in layers:
    a, b = z(Hf[l], He[l])
    e = {"layer+token": dict(zip(("std_mse", "agreement"), ridge([a, Ef], [b, Ee]))),
         "layer+final+token": dict(zip(("std_mse", "agreement"), ridge([a, zf, Ef], [b, ze, Ee])))}
    R["layers"][str(l)] = e
    print("layer", l, e, flush=True)
R["seconds"] = time.time() - t0
json.dump(R, open(os.path.join(ROOT, "results", f"exp10i_layer_probe_{name}.json"), "w"), indent=1)
