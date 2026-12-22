"""n7f: a tiny transformer core under the context-mixing head (implementations/cm_core.py). Quality only.

  python experiments/n7f_core_plus_mixer.py NAME mixer=w_c8s d=128 L=1 tokens=2e7 [lr=3e-3 bs=64 seed=0 threads=4 machine=...]
The mixer (a finished n7b run: its index, cache / skip settings and weights) is frozen; the core, the ESCAPE unit and
one scale are trained with 04g's optimiser, schedule, batch and token budget on the same gradient split (windows
sampled as in 04g, every position scored). Evaluation: 04g's windows, the same 321,472 test tokens, plus the subsets
of n7b. Leak safety: index = first 80% of train, gradient data = last 20% (both for the mixer and for the core).
Out: results/n7_core_<NAME>.json, data/ckpt/n7_core_<NAME>.pt
"""
import json, math, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import cm_data  # noqa: E402
import cm_index as ci  # noqa: E402
import cm_head as ch  # noqa: E402
import cm_train as cmt  # noqa: E402
from cm_core import CoreMix  # noqa: E402

NAME = sys.argv[1]
A = dict(mixer="w_c8s", d=128, L=1, tokens=2e7, lr=3e-3, bs=64, T=128, seed=0, threads=4, machine="cloud CPU child container, not target hardware")
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(float(v)) if isinstance(A[k], (int, float)) else v
d, L, T, BS = int(A["d"]), int(A["L"]), int(A["T"]), int(A["bs"])
half = T // 2
torch.set_num_threads(int(A["threads"]))
torch.manual_seed(int(A["seed"])); np.random.seed(int(A["seed"]))
MX = json.load(open(os.path.join(ROOT, "results", f"n7_cm_{A['mixer']}.json")))
a = MX["args"]
assert a["data"] == "wt103"
D = cm_data.load("wt103", index_frac=float(a["index_frac"]), grad_from=float(a["grad_from"]), need_index=False)
V = D["V"]
idx = ci.load_cm_index(cm_data.index_dir(D["tag"], int(a["N"])), mmap=True)
z = np.load(os.path.join(ROOT, "data", "ckpt", f"n7_cm_{A['mixer']}.npz"))
W = {k: z[k] for k in cmt.WKEYS}; fl = z["fl"]; cfg = z["cfg"]
skip = None
if int(a["skip"]):
    import cm_skip
    skip = cm_skip.load_skip(cm_skip.skip_dir(D["tag"]))
feat = ch.Features(idx, cfg, skip)
mixer = ch.from_arrays(W, fl, V, int(a["m"]), int(a["N"]), int(a["h2bits"]), int(a["h3bits"]), bool(int(a["cache"])), bool(int(a["skip"])))
model = CoreMix(V, d, L, T, mixer)
BITS = 1 / math.log(2)
grad = D["grad"]
grad_t = torch.from_numpy(grad)
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=A["lr"], betas=(0.9, 0.98), weight_decay=0.01)
steps = int(A["tokens"] / (BS * T)); warm = min(500, steps // 10)
lr_at = lambda s: A["lr"] * (s + 1) / warm if s < warm else A["lr"] * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))


@torch.no_grad()
def evaluate(arr, limit=0):
    model.eval()
    if limit:
        arr = arr[:limit]
    at = torch.from_numpy(arr)
    starts = np.arange(0, len(arr) - T - 1, half, dtype=np.int64)
    acc = {k: [] for k in ("lp", "in_head", "pesc", "head_ok", "exact_ok", "need_tail")}
    for b in range(0, len(starts), 64):
        st = starts[b:b + 64]
        x = torch.stack([at[s:s + T] for s in st]); y = torch.stack([at[s + 1:s + T + 1] for s in st])
        r = model.logp(x, feat.batch(arr, st, T, 0))
        for i, s in enumerate(st):
            sl = slice(i * T + (0 if s == 0 else half), (i + 1) * T)
            yy = y[i, (0 if s == 0 else half):]
            acc["lp"].append(r["lp"][sl].numpy()); acc["in_head"].append(r["in_head"][sl].numpy()); acc["pesc"].append(r["pesc"][sl].numpy())
            acc["head_ok"].append((r["head_tok"][sl] == yy).numpy()); acc["exact_ok"].append((r["exact_tok"][sl] == yy).numpy())
            acc["need_tail"].append(r["need_tail"][sl].numpy())
    model.train()
    return {k: np.concatenate(v) for k, v in acc.items()}


def summarise(c, sel=None):
    s = slice(None) if sel is None else sel
    lp = c["lp"][s]
    return {"bits_per_token": float(-lp.mean() * BITS), "tokens_scored": int(len(lp)), "true_token_in_head": float(c["in_head"][s].mean()),
            "mean_p_escape": float(c["pesc"][s].mean()), "top1_acc_exact_greedy": float(c["exact_ok"][s].mean()),
            "top1_acc_head_only_greedy": float(c["head_ok"][s].mean()), "frac_positions_tail_compared": float(c["need_tail"][s].mean())}


n_core = sum(p.numel() for n, p in model.named_parameters() if ".blocks." in n or ".nf." in n)
R = {"name": NAME, "args": A, "mixer_run": A["mixer"], "mixer_test_bits_per_token": MX["test"]["bits_per_token"], "vocab": V,
     "core_params": int(n_core), "trained_params": int(sum(p.numel() for p in params)), "mixer_params_frozen": MX["mixer_params"],
     "index_bytes": MX["index_bytes"], "steps": steps, "threads": torch.get_num_threads(), "curve": []}
out_path = os.path.join(ROOT, "results", f"n7_core_{NAME}.json")
print(NAME, "core", n_core, "trained", R["trained_params"], "steps", steps, flush=True)
t0 = time.time(); g = torch.Generator().manual_seed(int(A["seed"])); run = 0.0
for s in range(steps):
    for gr in opt.param_groups:
        gr["lr"] = lr_at(s)
    ix = torch.randint(0, len(grad_t) - T - 1, (BS,), generator=g)
    x = torch.stack([grad_t[i:i + T] for i in ix])
    r = model.logp(x, feat.batch(grad, ix.numpy(), T, 0))
    loss = r["nll_head"].mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    full = float(-r["lp"].mean())
    run = full if s == 0 else 0.98 * run + 0.02 * full
    if s % 250 == 0 or s == steps - 1:
        row = {"step": s, "tokens": (s + 1) * BS * T, "train_bits": run * BITS, "seconds": time.time() - t0}
        if s % 1000 == 0 or s == steps - 1:
            row["valid_bits_first40k"] = summarise(evaluate(D["evals"]["validation"], 40000))["bits_per_token"]
        R["curve"].append(row)
        print(row, f"{(s + 1) * BS * T / max(row['seconds'], 1e-9):.0f} tok/s", flush=True)
        json.dump(R, open(out_path, "w"), indent=1)
R["train_seconds"] = time.time() - t0
R["alpha"] = float(model.alpha.item())
os.makedirs(os.path.join(ROOT, "data", "ckpt"), exist_ok=True)
torch.save({k: v for k, v in model.state_dict().items()}, os.path.join(ROOT, "data", "ckpt", f"n7_core_{NAME}.pt"))
for name in ("validation", "test"):
    arr = D["evals"][name]
    c = evaluate(arr)
    R[name] = summarise(c)
    n = len(c["lp"])
    R[name]["first_half"] = summarise(c, slice(0, n // 2)); R[name]["second_half"] = summarise(c, slice(n // 2, n))
    if name == "test":
        mask = np.load(os.path.join(ROOT, "data", "n7_overlap_mask_wt103_test_n32.npy"))[1:1 + n]
        R[name]["outside_overlap_spans"] = summarise(c, ~mask); R[name]["inside_overlap_spans"] = summarise(c, mask)
    print(name, {k: v for k, v in R[name].items() if not isinstance(v, dict)}, flush=True)
    json.dump(R, open(out_path, "w"), indent=1)
