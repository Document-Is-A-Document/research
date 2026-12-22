"""n7l: a tiny transformer core under the bitwise context-mixing model (implementations/cm_bit_core.py). Quality only.

  python experiments/n7l_core_bit.py NAME mixer=bs_c d=64 L=1 tokens=2e7 [lr=3e-3 bs=64 seed=0 threads=4 machine=...]
The mixer (a finished n7i run: its index, code tree, cache settings and weights) is FROZEN; the core, one vector and one
bias per tree node and one scale are trained with 04g's optimiser, schedule, batch and token budget on the same
gradient split (windows sampled as in 04g, every position scored). Training starts exactly at the mixer (node vectors
and biases 0, scale 1). Evaluation: 04g's windows, the same 321,472 test tokens, plus the subsets of n7i.
Leak safety: index = first 80% of train, gradient data = last 20% (both for the mixer and for the core).
No decoder exists for this model and no top-1 is computed (it needs the best-first search with the core's term).
Out: results/n7_corebit_<NAME>.json, data/ckpt/n7_corebit_<NAME>.pt, data/n7_lp/corebit_<NAME>_<split>.npy
"""
import json, math, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import cm_data  # noqa: E402
import cm_index as ci  # noqa: E402
import cm_bit as cb  # noqa: E402
from cm_bit_core import CoreBit  # noqa: E402

NAME = sys.argv[1]
A = dict(mixer="bs_c", d=64, L=1, tokens=2e7, lr=3e-3, bs=64, T=128, seed=0, threads=4, machine="cloud CPU child container, not target hardware")
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(float(v)) if isinstance(A[k], (int, float)) else v
d, L, T, BS = int(A["d"]), int(A["L"]), int(A["T"]), int(A["bs"])
half = T // 2
torch.set_num_threads(int(A["threads"]))
torch.manual_seed(int(A["seed"])); np.random.seed(int(A["seed"]))
MX = json.load(open(os.path.join(ROOT, "results", f"n7_bit_{A['mixer']}.json")))
a = MX["args"]
assert a["data"] == "wt103"
N = int(a["N"])
D = cm_data.load("wt103", index_frac=float(a["index_frac"]), grad_from=float(a["grad_from"]), need_index=False)
V = D["V"]
idx = ci.load_cm_index(cm_data.index_dir(D["tag"], N), mmap=True)
assert idx["index_tokens"] == D["n_index"] and D["grad_start"] >= idx["index_tokens"], "index and gradient data must be disjoint"
suffix = "" if a["code"] == "id" else "_" + a["code"]
bidx = cb.load_bit_index(os.path.join(ROOT, "data", f"cm_bit_{D['tag']}_N{N}{suffix}"), mmap=True)
M = cb.BitModel(idx, bidx, cache=int(a["cache"]), use=tuple(u for u in a["use"].split(",") if u),
                lam=(float(a["lam0"]), float(a["lam1"]), float(a["lam2"])), CB=int(a.get("cb", 6)), CD=int(a.get("cd", 6)))
M.Wt[:] = np.load(os.path.join(ROOT, "data", "ckpt", f"n7_bit_{A['mixer']}.npz"))["Wt"]
model = CoreBit(V, M.B, d, L, T)
BITS = 1 / math.log(2)
grad = D["grad"]
grad_t = torch.from_numpy(grad)
params = list(model.parameters())
opt = torch.optim.AdamW(params, lr=A["lr"], betas=(0.9, 0.98), weight_decay=0.01)
steps = int(A["tokens"] / (BS * T)); warm = min(500, steps // 10)
lr_at = lambda s: A["lr"] * (s + 1) / warm if s < warm else A["lr"] * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))


def tens(arr, starts):
    nodes, zs, bits = M.paths(arr, starts, T, 0)
    return torch.from_numpy(nodes), torch.from_numpy(zs), torch.from_numpy(bits)


@torch.no_grad()
def evaluate(arr, limit=0):
    """log P of the tokens 04g scores (all of the first window, the second half of the others), in stream order."""
    model.eval()
    if limit:
        arr = arr[:limit]
    at = torch.from_numpy(arr)
    starts = np.arange(0, len(arr) - T - 1, half, dtype=np.int64)
    out = []
    for b in range(0, len(starts), 64):
        st = starts[b:b + 64]
        x = torch.stack([at[s:s + T] for s in st])
        lp = model.logp(x, *tens(arr, st)).numpy().reshape(len(st), T)
        for i, s in enumerate(st):
            out.append(lp[i, (0 if s == 0 else half):])
    model.train()
    return np.concatenate(out)


def summarise(lp, sel=None):
    x = lp if sel is None else lp[sel]
    return {"bits_per_token": float(-x.mean() * BITS), "tokens_scored": int(len(x))}


n_core = sum(p.numel() for n, p in model.named_parameters() if ".blocks." in n or ".nf." in n)
R = {"name": NAME, "args": A, "mixer_run": A["mixer"], "mixer_test_bits_per_token": MX["test"]["bits_per_token"],
     "mixer_validation_bits_per_token": MX["validation"]["bits_per_token"], "vocab": V, "core_params": int(n_core),
     "trained_params": int(sum(p.numel() for p in params)), "mixer_params_frozen": MX["mixer_params"],
     "index_bytes": MX["bit_lists_bytes"] + MX["context_tables_bytes"], "steps": steps, "threads": torch.get_num_threads(), "curve": []}
out_path = os.path.join(ROOT, "results", f"n7_corebit_{NAME}.json")
print(NAME, "core", n_core, "trained", R["trained_params"], "steps", steps, flush=True)
# check: before any step the model is the mixer
v0 = evaluate(D["evals"]["validation"], 40000)
R["step0_valid_bits_first40k"] = summarise(v0)["bits_per_token"]
print("step 0 (= the frozen mixer): validation first 40k", R["step0_valid_bits_first40k"], flush=True)
t0 = time.time(); g = torch.Generator().manual_seed(int(A["seed"])); run = 0.0
for s in range(steps):
    for gr in opt.param_groups:
        gr["lr"] = lr_at(s)
    ix = torch.randint(0, len(grad_t) - T - 1, (BS,), generator=g)
    x = torch.stack([grad_t[i:i + T] for i in ix])
    lp = model.logp(x, *tens(grad, ix.numpy()))
    loss = -lp.mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    full = float(loss.detach())
    run = full if s == 0 else 0.98 * run + 0.02 * full
    if s % 250 == 0 or s == steps - 1:
        row = {"step": s, "tokens": (s + 1) * BS * T, "train_bits": run * BITS, "seconds": time.time() - t0}
        if s % 500 == 0 or s == steps - 1:
            row["valid_bits_first40k"] = summarise(evaluate(D["evals"]["validation"], 40000))["bits_per_token"]
        R["curve"].append(row)
        print(row, f"{(s + 1) * BS * T / max(row['seconds'], 1e-9):.0f} tok/s", flush=True)
        json.dump(R, open(out_path, "w"), indent=1)
R["train_seconds"] = time.time() - t0
R["alpha"] = float(model.alpha.item())
os.makedirs(os.path.join(ROOT, "data", "ckpt"), exist_ok=True)
torch.save({k: v for k, v in model.state_dict().items()}, os.path.join(ROOT, "data", "ckpt", f"n7_corebit_{NAME}.pt"))
for name in ("validation", "test"):
    lp = evaluate(D["evals"][name])
    np.save(os.path.join(ROOT, "data", "n7_lp", f"corebit_{NAME}_{name}.npy"), lp.astype(np.float32))
    R[name] = summarise(lp)
    n = len(lp)
    R[name]["first_half"] = summarise(lp, slice(0, n // 2)); R[name]["second_half"] = summarise(lp, slice(n // 2, n))
    if name == "test":
        mask = np.load(os.path.join(ROOT, "data", "n7_overlap_mask_wt103_test_n32.npy"))[1:1 + n]
        R[name]["outside_overlap_spans"] = summarise(lp, ~mask); R[name]["inside_overlap_spans"] = summarise(lp, mask)
    print(name, {k: v for k, v in R[name].items() if not isinstance(v, dict)}, flush=True)
    json.dump(R, open(out_path, "w"), indent=1)
