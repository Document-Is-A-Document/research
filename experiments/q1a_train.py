"""Q1a (worker q1): train the two-exit ("surprisal-gated") two-level short-list model, or the plain two-level
model with the same fast loss (exits=1: the same model, initialisation and batches as experiments/06d).

  python experiments/q1a_train.py NAME d=128 L=1 exits=2 exit_layer=0 kv=std tokens=4e7 [m=64 prior=1 seed=0 lr=3e-3
         bs=64 T=128 n_index=2e8 n_grad=6e7 n_held=1.5e6 cemb=1 cctx=0 clev=1 wc=1.0 threads=4 machine=... data=ts]
     exits=1          plain two-level model (escape_lm.Head; checkpoint loadable by tiny_infer.load_escape)
     exits=2          + cheap exit after `exit_layer` layers (0: token embedding + count features only)
     kv=std|static|mix   where later positions get their keys/values from (implementations/gated_lm.py)
     wc               weight of the cheap exit's loss (the full exit's weight is 1); both at every position
     data=ts          TinyStories: index = train[:n_index] (cached), gradient windows from train[n_index:n_index+n_grad],
                      held-out slice = n_held tokens in 100k-token chunks spread over train[n_index+n_grad:]
                      (never trained on, never in the index)
     data=wt          WikiText-103 as experiments/04g: index = first 80% of train, gradient = the rest except its last
                      n_held tokens, which are the held-out slice
Out: results/q1_<NAME>.json, data/ckpt/q1_<NAME>.pt, data/q1/<NAME>_{eval,held}.npz (per-position scores of both
exits and the cheap gate features; input of experiments/q1b_curves.py).
Leak safety (M17): index, gradient data, held-out slice and evaluation set are disjoint; nothing is tuned on the
evaluation set. SMALL SCALE, CPU-trained; quality numbers are hardware-independent.
"""
import json, math, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tinystories_common as tc  # noqa: E402
from gated_lm import GatedHead  # noqa: E402
import gated_tools as gt  # noqa: E402

NAME = sys.argv[1]
A = dict(d=128, L=2, m=64, prior=1, tokens=4e7, seed=0, lr=3e-3, bs=64, T=128, n_index=2e8, n_grad=6e7, n_held=1.5e6, threads=4,
         exits=2, exit_layer=0, kv="std", cemb=1, cctx=0, clev=1, wc=1.0, mixsig=1.0, eval_only=0, dump=1, machine="unlabelled",
         data="ts")
for kv_ in sys.argv[2:]:
    k, v = kv_.split("=", 1)
    A[k] = type(A[k])(float(v)) if isinstance(A[k], (int, float)) else v
d, L, T, BS, M_, K = int(A["d"]), int(A["L"]), int(A["T"]), int(A["bs"]), int(A["m"]), int(A["exits"])
torch.set_num_threads(int(A["threads"]))
import numba  # noqa: E402
numba.set_num_threads(min(int(A["threads"]), numba.config.NUMBA_NUM_THREADS))
torch.manual_seed(int(A["seed"])); np.random.seed(int(A["seed"]))

# ------------------------------------------------------------------------------------------------- data
n_index, n_grad, n_held = int(A["n_index"]), int(A["n_grad"]), int(A["n_held"])
if A["data"] == "ts":
    inf = tc.info()
    V, SEP, NBYTES = inf["vocab"], inf["sep_id"], inf["eval"]["utf8_bytes_story_text"]
    tr = np.load(os.path.join(tc.TOK, "ts_bpe8k_train.npy"), mmap_mode="r")
    assert n_index + n_grad + n_held <= len(tr)
    train = np.ascontiguousarray(tr[n_index:n_index + n_grad])
    # held-out slice of the TRAIN stream: chunks of 100k tokens spread evenly over everything after the gradient data
    # (the corpus is not homogeneous along its length: 40k-token slices differ by up to 1 bit/token at initialisation)
    CH = 100_000
    nch = max(1, n_held // CH); h0 = n_index + n_grad; stride = (len(tr) - h0 - CH) // max(1, nch - 1) if nch > 1 else 0
    held_starts = [h0 + i * stride for i in range(nch)]
    held = np.concatenate([tr[a:a + CH] for a in held_starts]).astype(np.int64)
    index_sample = np.ascontiguousarray(tr[n_index // 2:n_index // 2 + 1_000_000]).astype(np.int64)
    ev = tc.load_eval().astype(np.int64)
    IDX = tc.cached_index(n_index, V)
    split = {"index": [0, n_index], "gradient": [n_index, n_index + n_grad], "held_out_chunk_starts": held_starts, "held_out_chunk_tokens": CH}
else:
    from escape_lm import build_index
    info = json.load(open(os.path.join(ROOT, "results", "exp04a_tokenize_bpe8k.json")))
    V, SEP = info["vocab"], -1
    ld = lambda s: np.load(os.path.join(ROOT, "data", "tok", f"wt103_bpe8k_{s}.npy"))
    tr, ev = ld("train"), ld("test").astype(np.int64)
    NBYTES = len(ev) * info["splits"]["test"]["bytes_per_token"]
    n_index = int(len(tr) * 0.8)
    IDX = build_index(tr[:n_index], V)
    train = np.ascontiguousarray(tr[n_index:len(tr) - n_held])
    held = np.ascontiguousarray(tr[len(tr) - n_held:]).astype(np.int64)
    index_sample = np.ascontiguousarray(tr[n_index // 2:n_index // 2 + 1_000_000]).astype(np.int64)
    split = {"index": [0, n_index], "gradient": [n_index, len(tr) - n_held], "held_out": [len(tr) - n_held, len(tr)]}
    A["n_index"], A["n_grad"] = n_index, len(train)
index_bytes = sum(a.nbytes for a in IDX)

model = GatedHead(V, d, L, T, M_, IDX, bool(int(A["prior"])), exits=K, exit_layer=int(A["exit_layer"]), kv=A["kv"],
                  cemb=int(A["cemb"]), cctx=int(A["cctx"]), clev=int(A["clev"]))
dense = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(dense, lr=A["lr"], betas=(0.9, 0.98), weight_decay=0.01)
steps = int(A["tokens"] / (BS * T)); warm = min(500, steps // 10)
lr_at = lambda s: A["lr"] * (s + 1) / warm if s < warm else A["lr"] * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
train_t = torch.from_numpy(train.astype(np.int64))
gm = torch.Generator().manual_seed(int(A["seed"]) + 12345)          # gate patterns for kv="mix" (separate stream)


def mix_mask(model, x, sl, rho=None):
    """training-time gate pattern for kv="mix": a noisy count-confidence gate. A position runs the core when the log
    share of its first candidate plus N(0, mixsig) noise is among the rho*T smallest of its sequence, rho ~ U(0,1)
    per sequence: every operating point from 'never' to 'always' is seen, hard positions more often than easy ones."""
    B_, T_ = x.shape
    s = sl[1][..., 0] + float(A["mixsig"]) * torch.randn(x.shape, generator=gm)
    r = torch.rand(B_, generator=gm) if rho is None else torch.full((B_,), float(rho))
    kth = (r * (T_ + 1)).long().clamp(0, T_)                             # number of positions that run the core
    srt = torch.cat([torch.sort(s, dim=1).values, torch.full((B_, 1), float("inf"))], 1)
    return s < srt.gather(1, kth[:, None])


def quick(arr, limit=40000):
    S = gt.score_stream(model, arr, T, limit=limit, hidden=False, mask_fn=(lambda mo, x, sl: mix_mask(mo, x, sl, 0.5)) if A["kv"] == "mix" else None)
    return [float(-S["lp"][:, k].mean() / math.log(2)) for k in range(K)]


core_named = [(n, p) for n, p in model.named_parameters() if n.startswith("lm.blocks.") or n.startswith("lm.nf.")]
n_core = sum(p.numel() for _, p in core_named)
n_total = sum(p.numel() for p in model.parameters() if p.requires_grad)
n_cheap = sum(p.numel() for n, p in model.named_parameters() if n.startswith("c_") and p.requires_grad)
R = {"name": NAME, "args": A, "vocab": V, "core_params": int(n_core), "total_trainable_params": int(n_total),
     "cheap_exit_params": int(n_cheap), "embedding_params": int(V * d + T * d), "shortlist_index_bytes": int(index_bytes),
     "index_tokens": n_index, "stream_split": split, "gradient_train_tokens_available": int(len(train)), "steps": steps,
     "threads": torch.get_num_threads(), "madds_per_token": gt.madds(d, L, M_, V, A["kv"] if A["kv"] != "mix" else "static", int(A["exit_layer"]), K),
     "exit_names": ["cheap", "full"] if K == 2 else ["full"], "curve": []}
out_path = os.path.join(ROOT, "results", f"q1_{NAME}.json")
ckpt = os.path.join(ROOT, "data", "ckpt", f"q1_{NAME}.pt")
os.makedirs(os.path.dirname(ckpt), exist_ok=True); os.makedirs(os.path.join(ROOT, "data", "q1"), exist_ok=True)
print(NAME, "core", n_core, "total", n_total, "cheap", n_cheap, "steps", steps, flush=True)
if int(A["eval_only"]):
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    if os.path.exists(out_path):
        old = json.load(open(out_path)); R["curve"] = old.get("curve", []); R["train_seconds"] = old.get("train_seconds")
    R["note"] = "final metrics recomputed from the saved checkpoint with eval_only=1"
    steps = 0


def window_bits(src, n_batches=10, seed=777):
    """training-style loss (random windows, every position) on another part of the stream, in bits per token."""
    gg = torch.Generator().manual_seed(seed); tot = torch.zeros(K)
    src = torch.from_numpy(np.asarray(src).astype(np.int64)) if not torch.is_tensor(src) else src
    with torch.no_grad():
        for _ in range(n_batches):
            ix = torch.randint(0, len(src) - T - 1, (BS,), generator=gg)
            x = torch.stack([src[i:i + T] for i in ix]); y = torch.stack([src[i + 1:i + T + 1] for i in ix])
            sl = model.shortlists(x)
            tot += -model(x, y, mix_mask(model, x, sl) if A["kv"] == "mix" else None, sl=sl).mean((0, 1))
    return [float(v) / math.log(2) / n_batches for v in tot]


if steps:
    # leak check (M17) before any update: gradient data and held-out data must look alike to the untrained model
    # (both outside the index); windows from inside the index are shown for contrast
    R["step0_bits"] = {"gradient_windows": window_bits(train_t), "held_out_windows": window_bits(held), "index_windows": window_bits(index_sample)}
    print("step0", R["step0_bits"], flush=True)
t0 = time.time(); g = torch.Generator().manual_seed(int(A["seed"])); run = np.zeros(K)
for s in range(steps):
    for gr in opt.param_groups:
        gr["lr"] = lr_at(s)
    ix = torch.randint(0, len(train_t) - T - 1, (BS,), generator=g)
    x = torch.stack([train_t[i:i + T] for i in ix]); y = torch.stack([train_t[i + 1:i + T + 1] for i in ix])
    sl = model.shortlists(x)
    fm = mix_mask(model, x, sl) if A["kv"] == "mix" else None
    lk = -model(x, y, fm, sl=sl).mean((0, 1))                          # [K] nats; cheap exit first when K == 2
    loss = lk[-1] + (float(A["wc"]) * lk[0] if K == 2 else 0.0)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(dense, 1.0)
    opt.step()
    lkn = lk.detach().numpy()
    run = lkn.copy() if s == 0 else 0.98 * run + 0.02 * lkn
    if s % 250 == 0 or s == steps - 1:
        el = time.time() - t0
        row = {"step": s, "tokens": (s + 1) * BS * T, "train_bits": [float(v) / math.log(2) for v in run], "seconds": el}
        if s % 1000 == 0 or s == steps - 1:
            row["held_first40k_bits"] = quick(held)                      # held-out TRAIN slice (leak check at step 0)
            row["eval_first40k_bits"] = quick(ev)                        # progress only, not used for any choice
        R["curve"].append(row)
        print(row, f"{(s + 1) * BS * T / max(el, 1e-9):.0f} tok/s", flush=True)
        json.dump(R, open(out_path, "w"), indent=1)
    if s % 1000 == 999:
        torch.save(model.state_dict(), ckpt)                             # a run cut short can still be evaluated
if steps:
    R["train_seconds"] = time.time() - t0
    torch.save(model.state_dict(), ckpt)
    R["end_bits"] = {"gradient_windows": window_bits(train_t, 20), "held_out_windows": window_bits(held, 20), "index_windows": window_bits(index_sample, 20)}
    print("end", R["end_bits"], flush=True)
R["machine"] = A["machine"]
R["prior_scale_a"] = float(model.a.item()); R["prior_offsets_by_context_order_0_to_3"] = model.off.tolist()
if K == 2:
    R["cheap_prior_scale_a"] = float(model.c_a.item()); R["cheap_prior_offsets"] = model.c_off.tolist()

# ------------------------------------------------------------------------------------------ final scoring
t1 = time.time()
for sname, arr in (("eval", ev), ("held", held)):
    if A["kv"] == "mix":
        # pattern-dependent full exit: summary numbers at the two extremes; the curve is computed by q1b with real gates
        for rho, tag in ((1.0, "allfull"), (0.0, "allskip")):
            S = gt.score_stream(model, arr, T, mask_fn=lambda mo, x, sl: torch.full(x.shape, rho > 0.5), hidden=False)
            R[f"{sname}_{tag}"] = [float(-S["lp"][:, k].mean() / math.log(2)) for k in range(K)]
        S = gt.score_stream(model, arr, T, mask_fn=lambda mo, x, sl: torch.ones(x.shape, dtype=torch.bool))
    else:
        S = gt.score_stream(model, arr, T)
    E = {}
    for k, en in enumerate(R["exit_names"]):
        if A["data"] == "ts":
            e = gt.bits_summary(S["lp"][:, k], S, SEP, NBYTES if sname == "eval" else 1)
            if sname != "eval":
                e = {kk: vv for kk, vv in e.items() if "byte" not in kk}
            cont = S["y"] != SEP
        else:
            bits = -S["lp"][:, k].astype(np.float64) / math.log(2)
            e = {"tokens_scored": int(len(bits)), "bits_per_token_all": float(bits.mean()),
                 "bits_per_byte": float(bits.sum() / NBYTES) if sname == "eval" else None}
            cont = np.ones(len(bits), dtype=bool)
        e.update(top1_acc_exact_greedy_all=float(S["ok_exact"][:, k].mean()), top1_acc_exact_greedy_content=float(S["ok_exact"][cont, k].mean()),
                 top1_acc_head_only_greedy_content=float(S["ok_head"][cont, k].mean()), mean_p_escape=float(np.exp(S["lpesc"][:, k]).mean()),
                 frac_positions_greedy_needs_tail=float(S["need_tail"][:, k].mean()), frac_positions_tail_wins=float(S["tail_wins"][:, k].mean()),
                 mean_top_candidate_prob=float(np.exp(S["lp1"][:, k]).mean()))
        E[en] = e
    E["true_token_in_shortlist"] = float(S["in_sl"].mean())
    if K == 2:
        dl = (S["lp"][:, 1] - S["lp"][:, 0]).astype(np.float64) / math.log(2)
        E["mean_gain_of_full_exit_bits"] = float(dl.mean()); E["frac_positions_full_exit_better"] = float((dl > 0).mean())
    R[sname] = E
    if int(A["dump"]):
        np.savez(os.path.join(ROOT, "data", "q1", f"{NAME}_{sname}.npz"), **S)
    print(sname, json.dumps(E)[:1500], flush=True)
if A["data"] == "ts":
    R["eval"]["bytes_per_content_token"] = NBYTES / R["eval"][R["exit_names"][-1]]["content_tokens"]
R["eval_seconds"] = time.time() - t1
json.dump(R, open(out_path, "w"), indent=1)
