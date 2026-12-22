"""EXP-06d: the two-level shortlist model of EXP-04g (implementations/escape_lm.py, unchanged) on TinyStories, and the
same core with a full softmax (implementations/tiny_lm.py; full=1) as the same-core baseline (worker w7).

  python experiments/06d_tinystories_escape.py NAME d=128 L=2 m=64 prior=1 tokens=2e7 n_index=2e8 n_grad=6e7 [full=0 T=128 seed=0 lr=3e-3 bs=64 threads=3 machine=...]
     [state_every=0 resume=0]  optional exact resume after an interruption (added by worker q9; off by default)
     n_index: the successor index is built from train[:n_index]; gradient training samples windows from
              train[n_index : n_index+n_grad] (disjoint, see M17). full=1: no index, ordinary softmax over 8,192.
     device=cpu|cuda|auto (default cpu = the behaviour before worker r2 added the option); the candidate lookup
              stays on the CPU. eval_bs: evaluation windows per batch (default 128). GPU and CPU runs are not
              bit-identical.
Out: results/exp06_ts_<NAME>.json, data/ckpt/ts_<NAME>.pt
Evaluation: the fixed TinyStories evaluation stream (SEP story SEP ... SEP), every token after the leading separator
is scored once (windows of T, stride T/2, second half scored, so each scored token has >= T/2 tokens of context
except at the very start; a final window covers the tail). bits/byte = bits / UTF-8 bytes of the story texts.
SMALL SCALE, CPU-trained. Quality numbers are hardware-independent; training speed is of the machine it ran on.
"""
import json, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tinystories_common as tc  # noqa: E402
from escape_lm import Head  # noqa: E402
from tiny_lm import LM  # noqa: E402
from gpu_info import cuda_memory  # noqa: E402

NAME = sys.argv[1]
A = dict(d=128, L=2, m=64, prior=1, tokens=2e7, seed=0, lr=3e-3, bs=64, T=128, n_index=2e8, n_grad=6e7, full=0, threads=3,
         eval_only=0, machine="unlabelled", device="cpu", eval_bs=128, state_every=0, resume=0)
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(float(v)) if isinstance(A[k], (int, float)) else v
d, L, T, BS, M_, FULL = int(A["d"]), int(A["L"]), int(A["T"]), int(A["bs"]), int(A["m"]), bool(int(A["full"]))
torch.set_num_threads(int(A["threads"]))
torch.manual_seed(int(A["seed"])); np.random.seed(int(A["seed"]))
inf = tc.info()
V, SEP, NBYTES = inf["vocab"], inf["sep_id"], inf["eval"]["utf8_bytes_story_text"]
n_index, n_grad = int(A["n_index"]), int(A["n_grad"])
_, train = tc.load_train(n_index, n_grad)
ev = tc.load_eval().astype(np.int64)
if FULL:
    IDX, index_bytes = None, 0
    model = LM(V, d, L, T)
    nn.init.normal_(model.emb.weight, std=0.02); nn.init.normal_(model.pos.weight, std=0.02)
    core_named = [(n, p) for n, p in model.named_parameters() if n.startswith("blocks.") or n.startswith("nf.")]
else:
    IDX = tc.cached_index(n_index, V)
    index_bytes = sum(a.nbytes for a in IDX)
    model = Head(V, d, L, T, M_, IDX, 0, bool(int(A["prior"])))
    core_named = [(n, p) for n, p in model.named_parameters() if ".blocks." in n or ".nf." in n]
dev = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if A["device"] == "auto" else A["device"])
model.to(dev)                                    # initialised on the CPU (same initial weights as a CPU run), then moved
dense = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(dense, lr=A["lr"], betas=(0.9, 0.98), weight_decay=0.01)
steps = int(A["tokens"] / (BS * T)); warm = min(500, steps // 10)
lr_at = lambda s: A["lr"] * (s + 1) / warm if s < warm else A["lr"] * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
train_t = torch.from_numpy(train.astype(np.int64))


def logp(x, y):
    """log P(y) and (exact-greedy token, head-only-greedy token, in-shortlist, P(esc), needs-tail)."""
    if FULL:
        z = model(x)
        lp = torch.log_softmax(z, -1).gather(2, y[..., None])[..., 0]
        am = z.argmax(-1)
        zero = torch.zeros_like(lp)
        return lp, am, am, zero, zero, zero
    lp, in_sl, pesc, ht, et, need = model.logp(x, y)
    return lp, et, ht, in_sl.float(), pesc, need.float()


@torch.no_grad()
def evaluate(arr, limit=0):
    model.eval()
    arr = torch.from_numpy(arr)
    if limit:
        arr = arr[:limit]
    n = len(arr) - 1                                        # targets arr[1:], n of them
    half = T // 2
    starts = list(range(0, n - T + 1, half))
    covered = starts[-1] + T
    lo_of = {s: (0 if s == 0 else half) for s in starts}
    if covered < n:                                         # tail: one more window, only the uncovered positions scored
        starts.append(n - T); lo_of[n - T] = covered - (n - T)
    outs = [np.zeros(n) for _ in range(6)]
    EB = int(A["eval_bs"])
    for b in range(0, len(starts), EB):
        st = starts[b:b + EB]
        x = torch.stack([arr[s:s + T] for s in st]); y = torch.stack([arr[s + 1:s + T + 1] for s in st])
        res = [o.cpu() for o in logp(x.to(dev), y.to(dev))]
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
              top1_acc_head_only_greedy_content=float(outs[2][cont].mean()))
    if not FULL:
        R_.update(true_token_in_shortlist=float(outs[3].mean()), mean_p_escape=float(outs[4].mean()),
                  frac_positions_greedy_needs_tail=float(outs[5].mean()))
    return R_


n_core = sum(p.numel() for _, p in core_named)
n_total = sum(p.numel() for p in model.parameters() if p.requires_grad)
R = {"name": NAME, "args": A, "vocab": V, "core_params": int(n_core), "total_trainable_params": int(n_total),
     "embedding_params": int(V * d + T * d), "shortlist_index_bytes": int(index_bytes), "index_tokens": 0 if FULL else n_index,
     "gradient_train_tokens_available": int(len(train)), "steps": steps, "threads": torch.get_num_threads(),
     "device": str(dev), "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None, "torch": torch.__version__,
     "madds_per_token_core": int(L * 12 * d * d), "madds_per_token_full_softmax": int(V * d),
     "madds_per_token_head": 0 if FULL else int((M_ + 1) * d), "curve": []}
R.update(cuda_memory("start", dev))
out_path = os.path.join(ROOT, "results", f"exp06_ts_{NAME}.json")
ckpt = os.path.join(ROOT, "data", "ckpt", f"ts_{NAME}.pt")
print(NAME, "core", n_core, "total", n_total, "steps", steps, flush=True)
if int(A["eval_only"]):
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    if os.path.exists(out_path):
        R["curve"] = json.load(open(out_path)).get("curve", [])
    R["note"] = "final metrics recomputed from the saved checkpoint with eval_only=1"
    steps = 0
t0 = time.time(); g = torch.Generator().manual_seed(int(A["seed"])); run = 0.0
# Optional exact resume (worker q9; both options default to off = the behaviour above is unchanged): with
# state_every=N the full training state (model, optimiser, batch-sampler generator, running loss, curve, elapsed
# seconds) is saved every N steps; with resume=1 a run restarts from that state, e.g. after a container restart.
state_path = os.path.join(ROOT, "data", "ckpt", f"ts_{NAME}.state.pt")
STATE_EVERY, start = int(A["state_every"]), 0
if steps and int(A["resume"]) and os.path.exists(state_path):
    S_ = torch.load(state_path, map_location="cpu", weights_only=False)
    model.load_state_dict(S_["model"]); opt.load_state_dict(S_["opt"]); g.set_state(S_["gen"])
    run, start, R["curve"] = S_["run"], S_["step"] + 1, S_["curve"]
    R["resumed_after_steps"] = S_.get("resumed_after_steps", []) + [S_["step"]]
    t0 = time.time() - S_["seconds"]
    print("resumed after step", S_["step"], flush=True)
for s in range(start, steps):
    for gr in opt.param_groups:
        gr["lr"] = lr_at(s)
    ix = torch.randint(0, len(train_t) - T - 1, (BS,), generator=g)
    x = torch.stack([train_t[i:i + T] for i in ix]); y = torch.stack([train_t[i + 1:i + T + 1] for i in ix])
    loss = -logp(x.to(dev), y.to(dev))[0].mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(dense, 1.0)
    opt.step()
    run = loss.item() if s == 0 else 0.98 * run + 0.02 * loss.item()
    if s % 250 == 0 or s == steps - 1:
        el = time.time() - t0
        row = {"step": s, "tokens": (s + 1) * BS * T, "train_bits": run / math.log(2), "seconds": el}
        if s % 1000 == 0 or s == steps - 1:
            row["eval_first40k_bits"] = evaluate(ev, 40000)["bits_per_token_all"]     # progress only, not used for any choice
        R["curve"].append(row)
        print(row, f"{(s + 1) * BS * T / max(el, 1e-9):.0f} tok/s", flush=True)
        json.dump(R, open(out_path, "w"), indent=1)
    if s % 1000 == 999:
        os.makedirs(os.path.dirname(ckpt), exist_ok=True)
        torch.save({k: v.cpu() for k, v in model.state_dict().items()}, ckpt)                # so a run cut short by the deadline can still be evaluated
    if STATE_EVERY and s % STATE_EVERY == STATE_EVERY - 1:
        os.makedirs(os.path.dirname(state_path), exist_ok=True)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "gen": g.get_state(), "run": run, "step": s,
                    "curve": R["curve"], "seconds": time.time() - t0, "resumed_after_steps": R.get("resumed_after_steps", [])},
                   state_path + ".tmp")
        os.replace(state_path + ".tmp", state_path)
if steps:
    R["train_seconds"] = time.time() - t0
    os.makedirs(os.path.dirname(ckpt), exist_ok=True)
    torch.save({k: v.cpu() for k, v in model.state_dict().items()}, ckpt)
R["machine"] = A["machine"]
R.update(cuda_memory("end", dev))
if not FULL:
    R["prior_scale_a"] = float(model.a.item()); R["prior_offsets_by_context_order_0_to_3"] = model.off.tolist()
t1 = time.time()
E = evaluate(ev)
E["bytes_per_content_token"] = NBYTES / E["content_tokens"]
if not FULL:
    E["expected_output_madds_exact_greedy"] = (M_ + 1) * d + E["frac_positions_greedy_needs_tail"] * V * d
    E["expected_output_madds_sampling"] = (M_ + 1) * d + E["mean_p_escape"] * V * d
E["full_softmax_madds"] = V * d
R["eval"] = E; R["eval_seconds"] = time.time() - t1
print("eval", E, flush=True)
json.dump(R, open(out_path, "w"), indent=1)
