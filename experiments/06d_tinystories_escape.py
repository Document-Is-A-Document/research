"""EXP-06d: the two-level shortlist model of EXP-04g (implementations/escape_lm.py, unchanged) on TinyStories, and the
same core with a full softmax (implementations/tiny_lm.py; full=1) as the same-core baseline (worker w7).

  python experiments/06d_tinystories_escape.py NAME d=128 L=2 m=64 prior=1 tokens=2e7 n_index=2e8 n_grad=6e7 [full=0 T=128 seed=0 lr=3e-3 bs=64 threads=3 machine=...]
     n_index: the successor index is built from train[:n_index]; gradient training samples windows from
              train[n_index : n_index+n_grad] (disjoint, see M17). full=1: no index, ordinary softmax over 8,192.
Out: results/exp06_ts_<NAME>.json, data/ckpt/ts_<NAME>.pt
Evaluation: the fixed TinyStories evaluation stream (SEP story SEP ... SEP), every token after the leading separator
is scored once (windows of T, stride T/2, second half scored, so each scored token has >= T/2 tokens of context
except at the very start; a final window covers the tail). bits/byte = bits / UTF-8 bytes of the story texts.
Long runs (added by worker p4, all off by default so earlier commands behave as before):
  eval_every=N   every N training tokens: evaluate on the FULL evaluation set, append the result to "evals" in the
                 results file, save data/ckpt/ts_<NAME>_tok<tokens>.pt and a resume state data/ckpt/ts_<NAME>_resume.pt
  grad_all=1     (full=1 only) gradient data = the whole train stream (no index is involved, nothing must be held
                 out for it); n_index / n_grad are ignored
  holdout=H      (with grad_all=1) the LAST H tokens of the train stream are excluded from the gradient data and
                 scored at every evaluation point ("holdout_bits_per_token"): the slice for tuning, never the eval set
  resume=1       continue from data/ckpt/ts_<NAME>_resume.pt (same arguments) after an interruption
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

NAME = sys.argv[1]
A = dict(d=128, L=2, m=64, prior=1, tokens=2e7, seed=0, lr=3e-3, bs=64, T=128, n_index=2e8, n_grad=6e7, full=0, threads=3,
         eval_only=0, machine="unlabelled",
         eval_every=0, grad_all=0, holdout=0, resume=0)
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(float(v)) if isinstance(A[k], (int, float)) else v
d, L, T, BS, M_, FULL = int(A["d"]), int(A["L"]), int(A["T"]), int(A["bs"]), int(A["m"]), bool(int(A["full"]))
torch.set_num_threads(int(A["threads"]))
torch.manual_seed(int(A["seed"])); np.random.seed(int(A["seed"]))
inf = tc.info()
V, SEP, NBYTES = inf["vocab"], inf["sep_id"], inf["eval"]["utf8_bytes_story_text"]
n_index, n_grad = int(A["n_index"]), int(A["n_grad"])
GRAD_ALL, HOLD_N, EVAL_EVERY = bool(int(A["grad_all"])), int(A["holdout"]), int(A["eval_every"])
hold = None
if GRAD_ALL:
    assert FULL, "grad_all=1 is only for full=1 (a two-level model must not train on its index positions)"
    _tr = np.load(os.path.join(tc.TOK, "ts_bpe8k_train.npy"), mmap_mode="r")
    train = np.ascontiguousarray(_tr[:len(_tr) - HOLD_N]).astype(np.int32)
    if HOLD_N:
        hold = np.ascontiguousarray(_tr[len(_tr) - HOLD_N:]).astype(np.int64)
    del _tr
else:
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
dense = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(dense, lr=A["lr"], betas=(0.9, 0.98), weight_decay=0.01)
steps = int(A["tokens"] / (BS * T)); warm = min(500, steps // 10)
lr_at = lambda s: A["lr"] * (s + 1) / warm if s < warm else A["lr"] * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
train_t = torch.from_numpy(train if GRAD_ALL else train.astype(np.int64))   # grad_all: int32 (1.8 GB), cast per batch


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
     "madds_per_token_core": int(L * 12 * d * d), "madds_per_token_full_softmax": int(V * d),
     "madds_per_token_head": 0 if FULL else int((M_ + 1) * d), "curve": []}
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
s0 = 0
resume_path = os.path.join(ROOT, "data", "ckpt", f"ts_{NAME}_resume.pt")
if EVAL_EVERY:
    R["evals"] = []
    R["gradient_data"] = ("whole train stream minus the last %d tokens (held out for tuning)" % HOLD_N) if GRAD_ALL else "train[n_index:n_index+n_grad]"
if int(A["resume"]) and steps and os.path.exists(resume_path):
    rs = torch.load(resume_path, map_location="cpu")
    model.load_state_dict(rs["model"]); opt.load_state_dict(rs["opt"]); g.set_state(rs["gen"])
    s0, run = rs["step"] + 1, rs["run"]
    old = json.load(open(out_path))
    R["curve"] = [r for r in old.get("curve", []) if r["step"] < s0]
    R["evals"] = [e for e in old.get("evals", []) if e["step"] < s0]
    R["resumed_at_steps"] = old.get("resumed_at_steps", []) + [s0]
    t0 = time.time() - rs["seconds"]                      # "seconds" keeps counting training time across the restart
    print("resumed at step", s0, flush=True)
for s in range(s0, steps):
    for gr in opt.param_groups:
        gr["lr"] = lr_at(s)
    ix = torch.randint(0, len(train_t) - T - 1, (BS,), generator=g)
    x = torch.stack([train_t[i:i + T] for i in ix]).long(); y = torch.stack([train_t[i + 1:i + T + 1] for i in ix]).long()
    loss = -logp(x, y)[0].mean()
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
        torch.save(model.state_dict(), ckpt)                # so a run cut short by the deadline can still be evaluated
    if EVAL_EVERY and s != steps - 1 and ((s + 1) * BS * T) // EVAL_EVERY > (s * BS * T) // EVAL_EVERY:
        te = time.time()
        E_ = evaluate(ev)
        E_.update(step=s, tokens=(s + 1) * BS * T, seconds=te - t0, lr=lr_at(s), train_bits=run / math.log(2))
        if hold is not None:
            E_["holdout_bits_per_token"] = evaluate(hold, len(hold))["bits_per_token_all"]
        E_["eval_seconds"] = time.time() - te
        R["evals"].append(E_)
        print("EVAL", {k: E_[k] for k in ("tokens", "seconds", "bits_per_byte_excl_first_token", "bits_per_byte_content",
                                          "top1_acc_exact_greedy_content")}, E_.get("holdout_bits_per_token"), flush=True)
        json.dump(R, open(out_path, "w"), indent=1)
        os.makedirs(os.path.dirname(ckpt), exist_ok=True)
        torch.save(model.state_dict(), ckpt[:-3] + f"_tok{(s + 1) * BS * T}.pt")
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "gen": g.get_state(), "step": s, "run": run,
                    "seconds": time.time() - t0}, resume_path + ".tmp")
        os.replace(resume_path + ".tmp", resume_path)
if steps:
    R["train_seconds"] = time.time() - t0
    os.makedirs(os.path.dirname(ckpt), exist_ok=True)
    torch.save(model.state_dict(), ckpt)
R["machine"] = A["machine"]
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
if hold is not None:
    R["holdout_bits_per_token_final"] = evaluate(hold, len(hold))["bits_per_token_all"]
if EVAL_EVERY and steps:
    R["evals"].append(dict(E, step=steps - 1, tokens=steps * BS * T, seconds=R["train_seconds"], lr=lr_at(steps - 1),
                           train_bits=run / math.log(2), final=True,
                           **({"holdout_bits_per_token": R["holdout_bits_per_token_final"]} if hold is not None else {})))
print("eval", E, flush=True)
json.dump(R, open(out_path, "w"), indent=1)
