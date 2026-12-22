"""Task p5: a global trunk that runs once every K tokens + the tiny two-level local decoder, on TinyStories.
Model: implementations/trunk_lm.py. Data split, index, evaluation stream and bits/byte conventions: as 06d (worker w7).

  python experiments/p5_trunk_train.py NAME K=4 D=256 Lt=4 d=128 L=2 m=64 T=256 tokens=4e7 n_index=2e8 n_grad=6e7 \
         [prior=1 seed=0 lr=3e-3 lr_trunk=0 bs=0 threads=4 dense_loss=0 full_eval_at=... resume=0 eval_only=0 machine=...]
     K=0            no trunk: the tiny model of 06d (use T=128 for the reference run)
     inj_scale, gate, detach_in    how the trunk's vector enters the local decoder (see trunk_lm.TrunkHead)
     aux=w          add w times the trunk-only auxiliary loss to the training loss (training only; see TrunkHead)
     grad_dedup=1   drop from the gradient slice every story that also occurs in the index slice (see the code)
     stop_after=N   pilot: run the first N steps of the schedule given by tokens=..., then stop (no final evaluation)
     bs=0           batch = 8192 // T windows, i.e. 8,192 tokens per step as in 06d
     lr_trunk=0     the trunk (and its two projections) use lr; otherwise their own peak learning rate
     dense_loss=1   train with Head.logp as 06d does (full V x d product everywhere) instead of logp_train (same loss)
     full_eval_at   comma-separated gradient-token counts at which the whole evaluation set is scored (evaluation
                    points along a long run; nothing is chosen from them)
     resume=1       continue from data/ckpt/p5_<NAME>.pt (model, optimiser, step, sampler state); kill -USR1 saves
                    such a checkpoint and exits; a number in logs/p5_<NAME>.threads changes the thread count of a
                    running job
Out: results/p5_ts_<NAME>.json, data/ckpt/p5_<NAME>.pt
Leak safety (M17): index = train[:n_index]; gradient windows from train[n_index:n_index+n_grad]; "dev" = the last
400,000 tokens of the train stream (never in the index, never in gradient data), used for every choice between
configurations. The evaluation set is scored for reporting only.
Evaluation as 06d: windows of T, stride T/2, second half scored (every scored token has >= T/2 >= 64 tokens of
context, except in the first window), a final window for the tail; bits/byte = bits / UTF-8 bytes of the stories.
SMALL SCALE, CPU-trained. Quality numbers are hardware-independent; training speed is of the machine it ran on.
"""
import json, math, os, sys, time

NAME = sys.argv[1]
A = dict(K=4, D=256, Lt=4, d=128, L=2, m=64, prior=1, tokens=4e7, seed=0, lr=3e-3, lr_trunk=0.0, bs=0, T=256, n_index=2e8,
         n_grad=6e7, threads=4, dense_loss=0, full_eval_at="", resume=0, eval_only=0, dev=4e5, inj_scale=1.0, gate=0, detach_in=0,
         aux=0.0, stop_after=0, grad_dedup=0, machine="unlabelled")
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(float(v)) if isinstance(A[k], (int, float)) else v
os.environ.setdefault("NUMBA_NUM_THREADS", str(max(4, int(A["threads"]))))
import signal  # noqa: E402
import numba  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tinystories_common as tc  # noqa: E402
from trunk_lm import TrunkHead  # noqa: E402

K, D, Lt, d, L, T, M_ = (int(A[k]) for k in ("K", "D", "Lt", "d", "L", "T", "m"))
BS = int(A["bs"]) or 8192 // T
torch.set_num_threads(int(A["threads"])); numba.set_num_threads(int(A["threads"]))
torch.manual_seed(int(A["seed"])); np.random.seed(int(A["seed"]))
inf = tc.info()
V, SEP, NBYTES = inf["vocab"], inf["sep_id"], inf["eval"]["utf8_bytes_story_text"]
n_index, n_grad, n_dev = int(A["n_index"]), int(A["n_grad"]), int(A["dev"])
stream = np.load(os.path.join(tc.TOK, "ts_bpe8k_train.npy"), mmap_mode="r")
assert n_index + n_grad + n_dev <= len(stream), "index + gradient data would overlap the dev slice"
train = np.ascontiguousarray(stream[n_index:n_index + n_grad])            # uint16
grad_dedup_info = None
if int(A["grad_dedup"]):
    # The raw train stream repeats stories: about 11% of the stories of the gradient slice also occur in the index slice,
    # and at those positions the count features contain the target (the leak of M17). grad_dedup=1 drops every story of
    # the gradient slice whose token sequence is a story of train[:n_index] (and the two partial stories at the ends).
    import hashlib
    _h = lambda a: hashlib.blake2b(a.tobytes(), digest_size=10).digest()
    _idx = np.ascontiguousarray(stream[:n_index]); _c = np.flatnonzero(_idx == SEP)
    _seen = {_h(_idx[a + 1:b]) for a, b in zip(_c[:-1], _c[1:])}
    del _idx
    _c = np.flatnonzero(train == SEP)
    _keep = [train[a + 1:b + 1] for a, b in zip(_c[:-1], _c[1:]) if _h(train[a + 1:b]) not in _seen]     # story + its separator
    grad_dedup_info = {"stories_in_slice": int(len(_c) - 1), "stories_kept": len(_keep), "tokens_before": int(len(train)),
                       "tokens_after": int(sum(len(k) for k in _keep))}
    train = np.concatenate(_keep)
    del _seen, _keep
    print("grad_dedup", grad_dedup_info, flush=True)
dev = np.ascontiguousarray(stream[len(stream) - n_dev:]).astype(np.int64)
ev = tc.load_eval().astype(np.int64)
IDX = tc.cached_index(n_index, V)
index_bytes = sum(a.nbytes for a in IDX)
model = TrunkHead(V, d, L, T, M_, IDX, K, D, Lt, bool(int(A["prior"])), float(A["inj_scale"]), bool(int(A["gate"])), bool(int(A["detach_in"])),
                  bool(float(A["aux"])) and not int(A["eval_only"]))
trunk_params = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("head.")]
local_params = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("head.")]
dense = local_params + trunk_params
lr_local, lr_trunk = A["lr"], (A["lr_trunk"] or A["lr"])
opt = torch.optim.AdamW([{"params": local_params, "peak": lr_local}] + ([{"params": trunk_params, "peak": lr_trunk}] if trunk_params else []),
                        lr=lr_local, betas=(0.9, 0.98), weight_decay=0.01)
steps = int(A["tokens"] / (BS * T)); warm = min(500, steps // 10)
sched = lambda s: (s + 1) / warm if s < warm else 0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm)))
full_eval_steps = sorted({min(steps - 1, int(float(v) / (BS * T))) for v in A["full_eval_at"].split(",") if v})


def batch(ix):
    w = np.stack([train[i:i + T + 1] for i in ix]).astype(np.int64)
    return torch.from_numpy(w[:, :-1]), torch.from_numpy(w[:, 1:])


@torch.no_grad()
def evaluate(arr, limit=0, nbytes=None, win=32):
    """06d's evaluate (same windows, same six per-token outputs), any T. nbytes: UTF-8 bytes for bits/byte."""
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
    for b in range(0, len(starts), win):
        st = starts[b:b + win]
        x = torch.stack([arr[s:s + T] for s in st]); y = torch.stack([arr[s + 1:s + T + 1] for s in st])
        lp, in_sl, pesc, ht, et, need = model.logp(x, y)
        res = (lp.double(), (et == y).double(), (ht == y).double(), in_sl.double(), pesc.double(), need.double())
        for i, s in enumerate(st):
            lo = lo_of[s]
            for o, r in zip(outs, res):
                o[s + lo:s + T] = r[i, lo:].numpy()
    model.train()
    tg = arr[1:].numpy()
    R_ = tc.split_bits(outs[0], tg, SEP, nbytes, arr[:-1].numpy()) if nbytes else {"bits_per_token_all": float(-outs[0].mean() / math.log(2))}
    cont = tg != SEP
    R_.update(top1_acc_exact_greedy_all=float(outs[1].mean()), top1_acc_exact_greedy_content=float(outs[1][cont].mean()),
              top1_acc_head_only_greedy_content=float(outs[2][cont].mean()), true_token_in_shortlist=float(outs[3].mean()),
              mean_p_escape=float(outs[4].mean()), frac_positions_greedy_needs_tail=float(outs[5].mean()))
    return R_


def full_eval():
    E = evaluate(ev, nbytes=NBYTES)
    E["bytes_per_content_token"] = NBYTES / E["content_tokens"]
    E["madds"] = model.madds(E["frac_positions_greedy_needs_tail"])
    E["madds_per_token_exact_greedy"] = E["madds"]["total_per_token"]
    E["madds_per_byte_exact_greedy"] = E["madds"]["total_per_token"] / E["bytes_per_content_token"]
    return E


n_local_core = sum(p.numel() for n, p in model.named_parameters() if ".blocks." in n and n.startswith("head.") or n.startswith("head.lm.nf."))
n_trunk = sum(p.numel() for p in trunk_params)
n_total = sum(p.numel() for p in dense)
R = {"name": NAME, "args": A, "vocab": V, "local_core_params": int(n_local_core), "trunk_params_incl_projections": int(n_trunk),
     "total_trainable_params": int(n_total), "shortlist_index_bytes": int(index_bytes), "index_tokens": n_index,
     "gradient_train_tokens_available": int(len(train)), "dev_tokens": int(len(dev)), "steps": steps, "batch_windows": BS,
     "threads": torch.get_num_threads(), "madds_analytic": model.madds(0.0), "grad_dedup": grad_dedup_info,
     "curve": [], "evals_along_the_way": []}
out_path = os.path.join(ROOT, "results", f"p5_ts_{NAME}.json")
ckpt = os.path.join(ROOT, "data", "ckpt", f"p5_{NAME}.pt")
os.makedirs(os.path.dirname(ckpt), exist_ok=True)
print(NAME, "local core", n_local_core, "trunk", n_trunk, "total", n_total, "steps", steps, "bs", BS, flush=True)
g = torch.Generator().manual_seed(int(A["seed"]))
s0, run, elapsed0 = 0, 0.0, 0.0
if int(A["eval_only"]) or int(A["resume"]):
    ck = torch.load(ckpt, map_location="cpu")
    model.load_compat(ck["model"])
    if os.path.exists(out_path):
        old = json.load(open(out_path))
        R["curve"], R["evals_along_the_way"] = old.get("curve", []), old.get("evals_along_the_way", [])
    if int(A["eval_only"]):
        R["note"] = "final metrics recomputed from the saved checkpoint with eval_only=1"
        steps = 0
    else:
        opt.load_state_dict(ck["opt"]); g.set_state(ck["gen"]); s0, run, elapsed0 = ck["step"] + 1, ck["run"], ck["elapsed"]
        R["curve"] = [r for r in R["curve"] if r["step"] < s0]
        R["evals_along_the_way"] = [r for r in R["evals_along_the_way"] if r["step"] < s0]
        R["resumed_at_step"] = s0
        print("resumed at step", s0, flush=True)


def save(s):
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "gen": g.get_state(), "step": s, "run": run,
                "elapsed": elapsed0 + time.time() - t0}, ckpt + ".tmp")
    os.replace(ckpt + ".tmp", ckpt)


# Operating a long run on a shared 4-core machine without losing work:
#   logs/p5_<NAME>.threads   a file holding a number: the run switches to that many threads (checked every 20 steps)
#   kill -USR1 <pid>         save a resumable checkpoint after the current step and exit (continue with resume=1)
stop_flag = []
signal.signal(signal.SIGUSR1, lambda *_: stop_flag.append(1))
threads_file = os.path.join(ROOT, "logs", f"p5_{NAME}.threads")
t0 = time.time()
for s in range(s0, steps):
    if s % 20 == 0 and os.path.exists(threads_file):
        try:
            nt = max(1, min(int(open(threads_file).read().strip()), numba.config.NUMBA_NUM_THREADS))
            if nt != torch.get_num_threads():
                torch.set_num_threads(nt); numba.set_num_threads(nt)
                print("threads ->", nt, "at step", s, flush=True)
        except ValueError:
            pass
    f = sched(s)
    for gr in opt.param_groups:
        gr["lr"] = gr["peak"] * f
    x, y = batch(torch.randint(0, len(train) - T - 1, (BS,), generator=g).tolist())
    if float(A["aux"]) and K:
        lp_, _, lpa_ = model.logp_train(x, y, aux=True)
        loss = -lp_.mean()
        aux_loss = -lpa_.mean()
        total = loss + float(A["aux"]) * aux_loss
    else:
        loss = -(model.logp(x, y)[0] if int(A["dense_loss"]) else model.logp_train(x, y)[0]).mean()
        total = loss
    opt.zero_grad(set_to_none=True)
    total.backward()
    torch.nn.utils.clip_grad_norm_(dense, 1.0)
    opt.step()
    run = loss.item() if s == 0 else 0.98 * run + 0.02 * loss.item()
    if s % 250 == 0 or s == steps - 1:
        el = elapsed0 + time.time() - t0
        row = {"step": s, "tokens": (s + 1) * BS * T, "train_bits": run / math.log(2), "seconds": el}
        if float(A["aux"]) and K:
            row["aux_bits_this_step"] = aux_loss.item() / math.log(2)
        if K and model.gate is not None:
            row["gate"] = float(model.gate.item())
        if s % 1000 == 0 or s == steps - 1:
            row["dev_first100k_bits"] = evaluate(dev, 100000)["bits_per_token_all"]
            row["eval_first40k_bits"] = evaluate(ev, 40000)["bits_per_token_all"]      # progress only, not used for any choice
        R["curve"].append(row)
        print(row, f"{(s + 1 - s0) * BS * T / max(time.time() - t0, 1e-9):.0f} tok/s", flush=True)
        json.dump(R, open(out_path, "w"), indent=1)
    if s in full_eval_steps and s != steps - 1:
        E = full_eval()
        R["evals_along_the_way"].append({"step": s, "tokens": (s + 1) * BS * T, "seconds": elapsed0 + time.time() - t0,
                                         "dev_bits_per_token": evaluate(dev)["bits_per_token_all"], "eval": E})
        print("eval at", (s + 1) * BS * T, "tokens:", E["bits_per_byte_excl_first_token"], "bits/byte", flush=True)
        json.dump(R, open(out_path, "w"), indent=1)
        torch.save({"model": model.state_dict()}, ckpt.replace(".pt", f"_at{(s + 1) * BS * T // 1000000}M.pt"))
    if s % 500 == 499:
        save(s)                                            # so a run cut short can be resumed or evaluated
    if stop_flag:
        save(s)
        json.dump(R, open(out_path, "w"), indent=1)
        print("SIGUSR1: saved at step", s, "- resume with resume=1", flush=True)
        sys.exit(0)
    if int(A["stop_after"]) and s + 1 >= int(A["stop_after"]):
        R["stopped_after_steps"] = s + 1                   # pilot: the first steps of the full schedule, then stop
        save(s)
        json.dump(R, open(out_path, "w"), indent=1)
        sys.exit(0)
if steps:
    R["train_seconds"] = elapsed0 + time.time() - t0
    save(steps - 1)
R["machine"] = A["machine"]
R["prior_scale_a"] = float(model.head.a.item()); R["prior_offsets_by_context_order_0_to_3"] = model.head.off.tolist()
if K:
    R["injection_weight_rms"] = float(model.effective_proj().pow(2).mean().sqrt())
    R["gate"] = float(model.gate.item()) if model.gate is not None else None
t1 = time.time()
R["dev"] = evaluate(dev)
R["eval"] = full_eval(); R["eval_seconds"] = time.time() - t1
print("dev", R["dev"]["bits_per_token_all"], "eval", R["eval"], flush=True)
json.dump(R, open(out_path, "w"), indent=1)
