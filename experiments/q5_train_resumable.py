"""Task q5: experiments/06d_tinystories_escape.py with checkpoint/resume (the cloud container was restarted in the
middle of a 67-minute run once). Same model, data split, optimiser, schedule, batch stream, logging and final
evaluation as 06d (the code below is 06d's, two-level model only), and the same output files:
    results/exp06_ts_<NAME>.json, data/ckpt/ts_<NAME>.pt
plus data/ckpt/ts_<NAME>.state.pt: model + optimiser + step + batch-generator state + curve, every save_every steps.

  python experiments/q5_train_resumable.py NAME d=128 L=2 m=64 prior=1 tokens=4e7 n_index=2e8 n_grad=6e7 threads=4 [save_every=250]
        [resume_from_weights=STEP] [machine=...]

On start:
  * state file present                  -> continue exactly where it stopped (optimiser moments, batch stream, curve);
  * else resume_from_weights=STEP and data/ckpt/ts_<NAME>.pt present (a 06d checkpoint, which holds weights only)
                                        -> continue from those weights at step STEP: learning-rate schedule and batch
                                           stream are at step STEP, the AdamW moments start from zero. The results file
                                           records this under "resumed".
  * else                                -> a fresh run, identical to 06d.
Evaluation: see 06d (fixed TinyStories evaluation stream, every token after the leading separator scored once).
SMALL SCALE, CPU-trained. Quality numbers are hardware-independent; training speed is of the machine it ran on.
"""
import json, math, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tinystories_common as tc  # noqa: E402
from escape_lm import Head  # noqa: E402

NAME = sys.argv[1]
A = dict(d=128, L=2, m=64, prior=1, tokens=2e7, seed=0, lr=3e-3, bs=64, T=128, n_index=2e8, n_grad=6e7, threads=3,
         save_every=250, resume_from_weights=-1, machine="unlabelled")
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(float(v)) if isinstance(A[k], (int, float)) else v
d, L, T, BS, M_ = int(A["d"]), int(A["L"]), int(A["T"]), int(A["bs"]), int(A["m"])
torch.set_num_threads(int(A["threads"]))
torch.manual_seed(int(A["seed"])); np.random.seed(int(A["seed"]))
inf = tc.info()
V, SEP, NBYTES = inf["vocab"], inf["sep_id"], inf["eval"]["utf8_bytes_story_text"]
n_index, n_grad = int(A["n_index"]), int(A["n_grad"])
_, train = tc.load_train(n_index, n_grad)
ev = tc.load_eval().astype(np.int64)
IDX = tc.cached_index(n_index, V)
index_bytes = sum(a.nbytes for a in IDX)
model = Head(V, d, L, T, M_, IDX, 0, bool(int(A["prior"])))
core_named = [(n, p) for n, p in model.named_parameters() if ".blocks." in n or ".nf." in n]
dense = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(dense, lr=A["lr"], betas=(0.9, 0.98), weight_decay=0.01)
steps = int(A["tokens"] / (BS * T)); warm = min(500, steps // 10)
lr_at = lambda s: A["lr"] * (s + 1) / warm if s < warm else A["lr"] * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
train_t = torch.from_numpy(train.astype(np.int64))


def logp(x, y):
    lp, in_sl, pesc, ht, et, need = model.logp(x, y)
    return lp, et, ht, in_sl.float(), pesc, need.float()


@torch.no_grad()
def evaluate(arr, limit=0):
    model.eval()
    arr = torch.from_numpy(arr)
    if limit:
        arr = arr[:limit]
    n = len(arr) - 1
    half = T // 2
    starts = list(range(0, n - T + 1, half))
    covered = starts[-1] + T
    lo_of = {s: (0 if s == 0 else half) for s in starts}
    if covered < n:
        starts.append(n - T); lo_of[n - T] = covered - (n - T)
    outs = [np.zeros(n) for _ in range(6)]
    for b in range(0, len(starts), 128):
        st = starts[b:b + 128]
        x = torch.stack([arr[s:s + T] for s in st]); y = torch.stack([arr[s + 1:s + T + 1] for s in st])
        res = logp(x, y)
        res = (res[0].double(), (res[1] == y).double(), (res[2] == y).double(), res[3].double(), res[4].double(), res[5].double())
        for i, s in enumerate(st):
            lo = lo_of[s]
            for o, r in zip(outs, res):
                o[s + lo:s + T] = r[i, lo:].numpy()
    model.train()
    tg = arr[1:].numpy()
    R_ = tc.split_bits(outs[0], tg, SEP, NBYTES, arr[:-1].numpy()) if not limit else {"bits_per_token_all": float(-outs[0].mean() / math.log(2))}
    cont = tg != SEP
    R_.update(top1_acc_exact_greedy_all=float(outs[1].mean()), top1_acc_exact_greedy_content=float(outs[1][cont].mean()),
              top1_acc_head_only_greedy_content=float(outs[2][cont].mean()),
              true_token_in_shortlist=float(outs[3].mean()), mean_p_escape=float(outs[4].mean()),
              frac_positions_greedy_needs_tail=float(outs[5].mean()))
    return R_


n_core = sum(p.numel() for _, p in core_named)
n_total = sum(p.numel() for p in model.parameters() if p.requires_grad)
A_out = dict(A); A_out["full"] = 0; A_out["eval_only"] = 0
R = {"name": NAME, "args": A_out, "vocab": V, "core_params": int(n_core), "total_trainable_params": int(n_total),
     "embedding_params": int(V * d + T * d), "shortlist_index_bytes": int(index_bytes), "index_tokens": n_index,
     "gradient_train_tokens_available": int(len(train)), "steps": steps, "threads": torch.get_num_threads(),
     "madds_per_token_core": int(L * 12 * d * d), "madds_per_token_full_softmax": int(V * d),
     "madds_per_token_head": int((M_ + 1) * d), "curve": [],
     "script": "experiments/q5_train_resumable.py (06d with checkpoint/resume)", "resumed": []}
out_path = os.path.join(ROOT, "results", f"exp06_ts_{NAME}.json")
ckpt = os.path.join(ROOT, "data", "ckpt", f"ts_{NAME}.pt")
state_path = os.path.join(ROOT, "data", "ckpt", f"ts_{NAME}.state.pt")
os.makedirs(os.path.dirname(ckpt), exist_ok=True)
g = torch.Generator().manual_seed(int(A["seed"]))
start, run, elapsed0 = 0, 0.0, 0.0
if os.path.exists(state_path):
    S = torch.load(state_path, map_location="cpu", weights_only=False)
    model.load_state_dict(S["model"]); opt.load_state_dict(S["opt"]); g.set_state(S["gen"])
    start, run, elapsed0 = S["step"], S["run"], S["elapsed"]
    R["curve"], R["resumed"] = S["curve"], S["resumed"] + [{"at_step": start, "kind": "full state (optimiser moments and batch stream restored)"}]
elif int(A["resume_from_weights"]) >= 0 and os.path.exists(ckpt):
    start = int(A["resume_from_weights"])
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    for _ in range(start):                                    # put the batch stream where step `start` expects it
        torch.randint(0, len(train_t) - T - 1, (BS,), generator=g)
    old = json.load(open(out_path)) if os.path.exists(out_path) else {"curve": []}
    R["curve"] = [r for r in old.get("curve", []) if r["step"] < start]
    run = R["curve"][-1]["train_bits"] * math.log(2) if R["curve"] else 0.0
    elapsed0 = R["curve"][-1]["seconds"] if R["curve"] else 0.0
    R["resumed"] = [{"at_step": start, "kind": "weights only (a 06d checkpoint): AdamW moments restarted from zero; "
                                               "learning-rate schedule and batch stream continue at this step; "
                                               "'seconds' of later curve rows = seconds of the first part up to its last logged row + this part"}]
print(NAME, "core", n_core, "total", n_total, "steps", steps, "start", start, flush=True)


def save_state(step_next):
    tmp = state_path + ".tmp"
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "gen": g.get_state(), "step": step_next, "run": run,
                "elapsed": elapsed0 + time.time() - t0, "curve": R["curve"], "resumed": R["resumed"]}, tmp)
    os.replace(tmp, state_path)
    tmp = ckpt + ".tmp"
    torch.save(model.state_dict(), tmp)
    os.replace(tmp, ckpt)


t0 = time.time()
for s in range(start, steps):
    for gr in opt.param_groups:
        gr["lr"] = lr_at(s)
    ix = torch.randint(0, len(train_t) - T - 1, (BS,), generator=g)
    x = torch.stack([train_t[i:i + T] for i in ix]); y = torch.stack([train_t[i + 1:i + T + 1] for i in ix])
    loss = -logp(x, y)[0].mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(dense, 1.0)
    opt.step()
    run = loss.item() if (s == 0 or run == 0.0) else 0.98 * run + 0.02 * loss.item()
    if s % 250 == 0 or s == steps - 1:
        el = elapsed0 + time.time() - t0
        row = {"step": s, "tokens": (s + 1) * BS * T, "train_bits": run / math.log(2), "seconds": el}
        if s % 1000 == 0 or s == steps - 1:
            row["eval_first40k_bits"] = evaluate(ev, 40000)["bits_per_token_all"]     # progress only, not used for any choice
        R["curve"].append(row)
        print(row, f"{(s + 1 - start) * BS * T / max(time.time() - t0, 1e-9):.0f} tok/s", flush=True)
        json.dump(R, open(out_path, "w"), indent=1)
    if (s + 1) % int(A["save_every"]) == 0 and s + 1 < steps:
        save_state(s + 1)
R["train_seconds"] = elapsed0 + time.time() - t0
torch.save(model.state_dict(), ckpt)
R["machine"] = A["machine"]
R["prior_scale_a"] = float(model.a.item()); R["prior_offsets_by_context_order_0_to_3"] = model.off.tolist()
t1 = time.time()
E = evaluate(ev)
E["bytes_per_content_token"] = NBYTES / E["content_tokens"]
E["expected_output_madds_exact_greedy"] = (M_ + 1) * d + E["frac_positions_greedy_needs_tail"] * V * d
E["expected_output_madds_sampling"] = (M_ + 1) * d + E["mean_p_escape"] * V * d
E["full_softmax_madds"] = V * d
R["eval"] = E; R["eval_seconds"] = time.time() - t1
print("eval", E, flush=True)
json.dump(R, open(out_path, "w"), indent=1)
if os.path.exists(state_path):
    os.remove(state_path)                                     # finished: the weights file is the result
