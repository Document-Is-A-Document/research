"""Worker v1 (AN5, WikiText side): is "running training loss above validation loss" evidence that a two-level
WikiText run does not overfit (M18(b))? Score the FINAL model of an experiments/04g_escape_softmax.py run under ONE
protocol on text the optimiser saw and on text it did not see.

  python experiments/v1_wt_protocol_check.py NAME [last_batches=200] [fresh_windows=4000] [threads=1] [bs=64]
In : data/ckpt/<NAME>.pt, results/exp04g_<NAME>.json   (the index is rebuilt from the first index_frac of train: ~2 min, ~5.5 GB)
Out: results/v1_wt_protocol_check_<NAME>.json
Scored (implementations/v1_scoring.py), bits/token:
  validation, evaluation protocol (windows of T, stride T/2, second half charged; 06d's plan, which also covers the tail)
  validation, training protocol (random windows, every position; split into positions 0-63 and 64-127)
  gradient data, training protocol: the windows of the last `last_batches` training batches (replayed from the seed),
      and fresh random windows, whose tokens are split by how often a training window charged them (0, 1, 2, 3+ times)
The training windows are replayed with the sampler of 04g (torch.Generator seeded with the run's seed); 04g keeps no
step log, so the replay cannot be checked against a record here (the same replay is verified against the step log of
the TinyStories run in experiments/v1_an5_gap.py).
Hardware-independent.
"""
import json, math, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import v1_scoring as vs  # noqa: E402
from escape_lm import Head, build_index  # noqa: E402

NAME = sys.argv[1]
A = dict(last_batches=200, fresh_windows=4000, threads=1, bs=64)
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = int(float(v))
torch.set_num_threads(A["threads"])
LN2 = math.log(2)
meta = json.load(open(os.path.join(ROOT, "results", f"exp04g_{NAME}.json")))
a = meta["args"]
d, L, T, M_, BS, SEED = int(a["d"]), int(a["L"]), int(a["T"]), int(a["m"]), int(a["bs"]), int(a["seed"])
V = int(meta["vocab"])
HALF = T // 2
ld = lambda s: np.load(os.path.join(ROOT, "data", "tok", f"wt103_{a['tok']}_{s}.npy"))
train, valid = ld("train"), ld("validation")
n_index = int(len(train) * float(a["index_frac"]))
n_grad0 = int(len(train) * (float(a["grad_from"]) if float(a["grad_from"]) >= 0 else float(a["index_frac"])))
t0 = time.time()
IDX = build_index(train[:n_index], V)
grad = np.ascontiguousarray(train[n_grad0:]).astype(np.int64)
del train
model = Head(V, d, L, T, M_, IDX, int(a["mem_in"]), bool(int(a["prior"])))
model.load_state_dict(torch.load(os.path.join(ROOT, "data", "ckpt", f"{NAME}.pt"), map_location="cpu"))
model.eval()
steps = int(meta["steps"])
g = torch.Generator().manual_seed(SEED)
IX = torch.stack([torch.randint(0, len(grad) - T - 1, (BS,), generator=g) for _ in range(steps)]).numpy()       # the sampler of 04g, replayed
cov = np.zeros(len(grad) + 1, dtype=np.int32)
np.add.at(cov, IX.reshape(-1) + 1, 1); np.add.at(cov, IX.reshape(-1) + 1 + T, -1)
seen = np.cumsum(cov)[:len(grad)]                           # times token j of the gradient data was a charged target


def se(x, block):
    nb = len(x) // block
    m = np.asarray(x[:nb * block], dtype=np.float64).reshape(nb, block).mean(1)
    return float(m.std(ddof=1) / math.sqrt(nb)) if nb > 1 else None


def summ(bits, block=2000):
    return {"tokens": int(len(bits)), "bits_per_token": float(np.mean(bits)), "standard_error": se(bits, block)}


def windows(arr_np, starts):
    W = vs.score_windows(model, torch.from_numpy(arr_np), starts, bs=A["bs"], with_index_stats=False)
    return -W["lp"].astype(np.float64) / LN2                # [windows, T]


def tp(arr_np, starts):
    b = windows(arr_np, starts)
    return b, {"windows": int(len(starts)), "all_positions": summ(b.reshape(-1), 16 * T), "positions_0_63": summ(b[:, :HALF].reshape(-1), 16 * HALF),
               "positions_64_127": summ(b[:, HALF:].reshape(-1), 16 * HALF)}


R = {"what": "one-protocol check of seen against unseen text for a two-level WikiText run; see experiments/v1_wt_protocol_check.py",
     "run": NAME, "args_of_run": a, "steps": steps, "gradient_tokens_available": int(len(grad)), "tokens_trained": int(steps * BS * T),
     "passes_over_gradient_data": steps * BS * T / len(grad),
     "share_of_gradient_tokens_charged_at_least_once": float((seen > 0).mean()), "mean_times_charged": float(seen.mean()),
     "running_training_loss_printed_at_last_step_bits": meta["curve"][-1]["train_bits"], "validation_bits_04g": meta["valid"]["bits_per_token"],
     "step_0": {"train_batch_bits": meta["curve"][0]["train_bits"], "valid_first40k_bits": meta["curve"][0].get("valid_bits")}}
va = valid.astype(np.int64)
S = vs.score_stream(model, torch.from_numpy(va), bs=A["bs"], with_index_stats=False)
R["validation_evaluation_protocol"] = summ(-S["lp"].astype(np.float64) / LN2)
rng = torch.Generator().manual_seed(SEED + 4321)
_, R["validation_training_protocol"] = tp(va, torch.randint(0, len(va) - T - 1, (A["fresh_windows"],), generator=rng).numpy())
_, R["last_training_batches_training_protocol"] = tp(grad, IX[-A["last_batches"]:].reshape(-1))
R["last_training_batches_training_protocol"]["batches"] = A["last_batches"]
fs = torch.randint(0, len(grad) - T - 1, (A["fresh_windows"],), generator=rng).numpy()
b, R["fresh_gradient_windows_training_protocol"] = tp(grad, fs)
cnt = seen[fs[:, None] + 1 + np.arange(T)[None]]             # times each charged token of the fresh windows was charged in training
hi = b[:, HALF:]; ch = cnt[:, HALF:]
R["fresh_gradient_windows_positions_64_127_by_times_charged_in_training"] = {
    lab: {"tokens": int(m.sum()), "share": float(m.mean()), "bits_per_token": float(hi[m].mean()) if m.any() else None}
    for lab, m in (("0", ch == 0), ("1", ch == 1), ("2", ch == 2), ("3+", ch >= 3))}
never = ch == 0
R["generalisation_gap_positions_64_127"] = {
    "seen_at_least_once_minus_never_seen_bits": (float(hi[~never].mean() - hi[never].mean()) if never.any() and (~never).any() else None),
    "validation_minus_fresh_gradient_windows_bits": R["validation_training_protocol"]["positions_64_127"]["bits_per_token"]
    - R["fresh_gradient_windows_training_protocol"]["positions_64_127"]["bits_per_token"],
    "validation_minus_never_seen_gradient_tokens_bits": (R["validation_training_protocol"]["positions_64_127"]["bits_per_token"] - float(hi[never].mean())) if never.any() else None}
R["convention_effect_bits"] = {k: R[k]["all_positions"]["bits_per_token"] - R[k]["positions_64_127"]["bits_per_token"]
                               for k in ("validation_training_protocol", "last_training_batches_training_protocol", "fresh_gradient_windows_training_protocol")}
R["seconds"] = time.time() - t0
json.dump(R, open(os.path.join(ROOT, "results", f"v1_wt_protocol_check_{NAME}.json"), "w"), indent=1)
print(json.dumps(R, indent=1))
