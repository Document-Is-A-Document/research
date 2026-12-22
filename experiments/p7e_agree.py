"""p7e: the tiny two-level model trained for AGREEMENT with a target (drafter e of task p7).

  python experiments/p7e_agree.py TARGET [base=tiny40M epochs=4 lr=1e-3 bs=48 threads=4 holdout=512 n_docs=0 seed=0 machine=...]
Data   : the target's own greedy outputs on train-file prompts (experiments/p7c_selfgen.py). Every generated token is,
         by construction, the target's greedy token given the text before it, and the contexts are the kind the drafter
         meets when it drafts for this target (the target's own text, not human text). Documents are rewritten in the
         file layout the tiny model and its count index use (NL NL -> NL, NL EOT -> SEP; see p7_replay.Layout).
Model  : the likelihood-trained tiny model (experiments/p7b_tiny_gpt2c.py), same architecture, same count index,
         fine-tuned with cross-entropy on the generated positions only (the 16 prompt tokens are human text: context, no loss).
Leak safety (M17): the count index is train[:2e8]; the prompts of these documents start at stream position >= 2.6e8 and
         the generated text is in no index. The last `holdout` documents are not trained on; agreement on them is the
         curve. Nothing here touches the validation-file prompts the replay is reported on.
Out: data/ckpt/p7_tinyA_<TARGET>.pt, results/p7_tiny_tinyA_<TARGET>.json
"""
import json, math, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import p7_common as pc  # noqa: E402
import p7_tiny as pt  # noqa: E402

TARGET = sys.argv[1]
A = dict(base="tiny40M", epochs=4.0, lr=1e-3, bs=48, threads=4, holdout=512, n_docs=0, seed=0, suffix="", machine="unlabelled")
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(float(v)) if isinstance(A[k], (int, float)) else v
torch.set_num_threads(int(A["threads"]))
torch.manual_seed(int(A["seed"])); np.random.seed(int(A["seed"]))
base = json.load(open(os.path.join(ROOT, "results", f"p7_tiny_{A['base']}.json")))["args"]
VT, d, L, T, M_, n_index = int(base["VT"]), int(base["d"]), int(base["L"]), int(base["T"]), int(base["m"]), int(base["n_index"])
cmap, inv = pc.compact_maps()
NLC = int(inv[pc.NL])


def to_file_layout(doc, ended):
    """compact ids of prompt + output in the target's layout -> file layout (as Layout.to_D, plus SEP for a finished story)."""
    out, pending = [], False
    n = len(doc)
    for i, c in enumerate(doc):
        c = int(c)
        if c == NLC:
            if pending:
                pending = False
                continue
            if ended and i == n - 2:                 # the NL of the closing "NL EOT"
                continue
            out.append(c); pending = True
        elif c == 0:
            out.append(0)
        else:
            out.append(c if c < VT else 1); pending = False
    return out


z = np.load(os.path.join(ROOT, "data", "p7", f"selfgen_{TARGET}.npz"))
docs, lens, ended = z["docs"], z["lens"], z["ended"]
if int(A["n_docs"]):
    docs, lens, ended = docs[:int(A["n_docs"])], lens[:int(A["n_docs"])], ended[:int(A["n_docs"])]
N = len(lens)
X = np.zeros((N, T + 1), dtype=np.int64); Wm = np.zeros((N, T), dtype=np.float32)
for i in range(N):
    s = [0] + to_file_layout(docs[i, :lens[i]], bool(ended[i]))          # SEP + prompt + output
    s = s[:T + 1]
    X[i, :len(s)] = s
    Wm[i, pc.PROMPT:len(s) - 1] = 1.0                                    # targets X[i, 17:] = the generated tokens
TL = int((X != 0).any(0).nonzero()[0].max()) + 2 if N else T + 1      # longest sequence (+1): shorter windows, same model
TL = min(T + 1, max(TL, pc.PROMPT + 3))
X, Wm = X[:, :TL], Wm[:, :TL - 1]
H = int(A["holdout"])
Xtr, Wtr, Xho, Who = torch.from_numpy(X[:N - H]), torch.from_numpy(Wm[:N - H]), torch.from_numpy(X[N - H:]), torch.from_numpy(Wm[N - H:])
IDX = pt.cached_index(n_index, VT)
model = pt.make_model(VT, d, L, T, M_, IDX, True)
model.load_state_dict(torch.load(os.path.join(ROOT, "data", "ckpt", f"p7_{A['base']}.pt"), map_location="cpu"))
dense = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(dense, lr=A["lr"], betas=(0.9, 0.98), weight_decay=0.01)
BS = int(A["bs"])
steps = int(A["epochs"] * (N - H) / BS); warm = min(100, max(1, steps // 10))
lr_at = lambda s: A["lr"] * (s + 1) / warm if s < warm else A["lr"] * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))


@torch.no_grad()
def evaluate(Xe, We, limit=0):
    model.eval()
    if limit:
        Xe, We = Xe[:limit], We[:limit]
    nll = agree = agree_head = insl = n = 0.0
    for b in range(0, len(Xe), 64):
        x, y, w = Xe[b:b + 64, :-1], Xe[b:b + 64, 1:], We[b:b + 64]
        lp, in_sl, pesc, ht, et, need = model.logp(x, y)
        nll -= float((lp * w).sum()); n += float(w.sum())
        agree += float(((et == y).float() * w).sum()); agree_head += float(((ht == y).float() * w).sum())
        insl += float((in_sl.float() * w).sum())
    model.train()
    return {"bits_per_token": nll / n / math.log(2), "agreement_exact_greedy": agree / n, "agreement_head_only": agree_head / n,
            "target_token_in_shortlist": insl / n, "positions": int(n)}


NAME = f"tinyA_{TARGET}{A['suffix']}"
out_path = os.path.join(ROOT, "results", f"p7_tiny_{NAME}.json")
ckpt = os.path.join(ROOT, "data", "ckpt", f"p7_{NAME}.pt")
R = {"name": NAME, "target": f"roneneldan/TinyStories-{TARGET}", "args": {**base, **{k: A[k] for k in ("base", "epochs", "lr", "bs", "threads", "holdout", "seed")}},
     "train_docs": N - H, "holdout_docs": H, "train_label_tokens": int(Wtr.sum()), "holdout_label_tokens": int(Who.sum()), "steps": steps,
     "curve": []}
e0 = evaluate(Xho, Who); t0e = evaluate(Xtr, Wtr, 512)
R["step0_base_model"] = {"holdout": e0, "train_first_512_docs": t0e}
print("base model:", "holdout", e0, "train", t0e, flush=True)
g = torch.Generator().manual_seed(int(A["seed"]))
perm = torch.randperm(N - H, generator=g)
t0 = time.time(); run = 0.0
for s in range(steps):
    for gr in opt.param_groups:
        gr["lr"] = lr_at(s)
    j = (s * BS) % (N - H)
    if j + BS > N - H:
        perm = torch.randperm(N - H, generator=g); j = 0
    ix = perm[j:j + BS]
    x, y, w = Xtr[ix, :-1], Xtr[ix, 1:], Wtr[ix]
    loss = -(model.logp(x, y)[0] * w).sum() / w.sum()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(dense, 1.0)
    opt.step()
    run = loss.item() if s == 0 else 0.98 * run + 0.02 * loss.item()
    if s % 100 == 0 or s == steps - 1:
        row = {"step": s, "docs_seen": (s + 1) * BS, "train_bits": run / math.log(2), "seconds": time.time() - t0}
        if s % 200 == 0 or s == steps - 1:
            row["holdout"] = evaluate(Xho, Who)
        R["curve"].append(row)
        print(row, flush=True)
        json.dump(R, open(out_path, "w"), indent=1)
R["train_seconds"] = time.time() - t0
torch.save(model.state_dict(), ckpt)
R["machine"] = A["machine"]
R["eval"] = {"holdout": evaluate(Xho, Who), "train_first_512_docs": evaluate(Xtr, Wtr, 512)}
R["prior_scale_a"] = float(model.a.item())
print("final", R["eval"], flush=True)
json.dump(R, open(out_path, "w"), indent=1)
