"""Worker b1: trainer for the two-level TinyStories model with a DENSE core (the loop of 06d, same model, same
random streams, same schedule) or a core whose products are table lookups (implementations/lookup_lm.py).

  python experiments/b1_train.py NAME d=256 L=2 tokens=4e7 [seed=0 threads=1 machine=...]
        [lut=ff|ff+att|ffadd|ffpair|...  C=32 Ch=0 Catt=0 K=16 est=soft|ste qbits=0]      lookup products (see lookup_lm.parse_spec)
        [init=CKPT start_tokens=3e7 kmeans=1 seq=0]     start from a checkpoint (dense or lookup); with kmeans=1 the
                                                        prototypes are k-means centres of the layer inputs on training
                                                        windows (post-hoc route); the schedule and the batch stream
                                                        continue at start_tokens of `tokens`
        [snap=2e7,3e7]                                  keep checkpoints at these token counts
        [eval_only=1 deploy=8]                          evaluate a saved checkpoint (deploy: integer tables as the engine)
Out: results/b1_<NAME>.json, data/ckpt/b1_<NAME>.pt (+ _tok<N>.pt snapshots)

Data split (M17): index = clean train[:n_index], gradient windows from train[n_index : n_index+n_grad], development
slice = train[dev_at : dev_at+dev_n] (beyond both; every choice in this task is made on it), evaluation = the clean
evaluation stream, reported on all stories and on the strict subset (b1_common.clean_strict).
Evaluation convention = 06d / p0: windows of T, stride T/2, second half scored; bits/byte excl. the first token.
SMALL SCALE, CPU-trained. Quality numbers are hardware-independent; training speed is of the machine it ran on.
"""
import json, math, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tinystories_common as tc  # noqa: E402
import b1_common as bc  # noqa: E402
from escape_lm import Head  # noqa: E402

NAME = sys.argv[1]
A = dict(d=128, L=2, m=64, prior=1, tokens=4e7, seed=0, lr=3e-3, bs=64, T=128, n_index=2e8, n_grad=6e7, threads=1,
         eval_only=0, machine="unlabelled", eval_bs=32, lut="", C=32, Ch=0, Catt=0, K=16, est="soft", qbits=0, init="",
         start_tokens=0.0, snap="", kmeans=0, seq=0, deploy=-1, dev_at=3e8, dev_n=2e5, reseed_until=0.3, learn_beta=1,
         calib_batches=8, out="", fastloss=1)
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(float(v)) if isinstance(A[k], (int, float)) else v
d, L, T, BS, M_ = int(A["d"]), int(A["L"]), int(A["T"]), int(A["bs"]), int(A["m"])
torch.set_num_threads(int(A["threads"]))
torch.manual_seed(int(A["seed"])); np.random.seed(int(A["seed"]))
inf = tc.info()
V, SEP, NBYTES = inf["vocab"], inf["sep_id"], inf["eval"]["utf8_bytes_story_text"]
n_index, n_grad = int(A["n_index"]), int(A["n_grad"])
train = bc.grad_slice(n_index, n_grad)                      # uint16 memory map, shared between processes
ev = tc.load_eval().astype(np.int64)
IDX = bc.shared_index(n_index, V)
index_bytes = sum(a.nbytes for a in IDX)
model = Head(V, d, L, T, M_, IDX, 0, bool(int(A["prior"])))   # same construction and random stream as 06d
LUT = bool(A["lut"])
if LUT:
    import lookup_lm as ll
    cfg = ll.parse_spec(A["lut"], int(A["C"]), int(A["Ch"]), int(A["K"]), A["est"], int(A["qbits"]), int(A["Catt"]))
    ll.convert(model.lm, cfg)
    for _, q in ll.quantisers(model):
        q.learn_beta = bool(int(A["learn_beta"]))
load_report = None
if A["init"]:
    sd = torch.load(A["init"] if os.path.isabs(A["init"]) else os.path.join(ROOT, A["init"]), map_location="cpu")
    res = model.load_state_dict(sd, strict=False)
    load_report = {"missing": list(res.missing_keys), "unexpected": list(res.unexpected_keys)}
    assert not res.unexpected_keys, res.unexpected_keys
    assert all((".pq" in k) or k.endswith(".qs") or k.endswith("qready") for k in res.missing_keys), res.missing_keys
    print("loaded", A["init"], load_report, flush=True)
params = [p for p in model.parameters() if p.requires_grad]
no_wd = [p for n, p in model.named_parameters() if p.requires_grad and (n.endswith(".P") or n.endswith("log_beta") or n.endswith(".qs"))]
ids = {id(p) for p in no_wd}
groups = [{"params": [p for p in params if id(p) not in ids], "weight_decay": 0.01}]
if no_wd:
    groups.append({"params": no_wd, "weight_decay": 0.0})
opt = torch.optim.AdamW(groups, lr=A["lr"], betas=(0.9, 0.98), weight_decay=0.01)
steps = int(A["tokens"] / (BS * T)); warm = min(500, steps // 10)
s0 = int(A["start_tokens"] / (BS * T))
lr_at = lambda s: A["lr"] * (s + 1) / warm if s < warm else A["lr"] * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
rewarm = 100 if s0 else 0                                   # fresh optimiser after a restart: 100 steps of ramp on top


def batch(ix):
    t = torch.from_numpy(np.stack([train[i:i + T + 1] for i in ix.tolist()]).astype(np.int64))
    return t[:, :-1], t[:, 1:]


def logp(x, y):
    lp, in_sl, pesc, ht, et, need = model.logp(x, y)
    return lp, et, ht, in_sl.float(), pesc, need.float()


def train_logp(x, y):
    """the training loss term: Head.logp, or (default) the same value and gradient computed more cheaply."""
    return bc.fast_logp(model, x, y) if int(A["fastloss"]) else model.logp(x, y)[0]


@torch.no_grad()
def score(arr, limit=0):
    """per-token arrays over a stream (06d.evaluate): log P, exact-greedy hit, head-only hit, in short-list,
    P(escape), tail needed; every token after the first is scored once."""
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
    EB = int(A["eval_bs"])
    for b in range(0, len(starts), EB):
        st = starts[b:b + EB]
        x = torch.stack([arr[s:s + T] for s in st]); y = torch.stack([arr[s + 1:s + T + 1] for s in st])
        res = logp(x, y)
        res = (res[0].double(), (res[1] == y).double(), (res[2] == y).double(), res[3].double(), res[4].double(), res[5].double())
        for i, s in enumerate(st):
            lo = lo_of[s]
            for o, r in zip(outs, res):
                o[s + lo:s + T] = r[i, lo:].numpy()
    model.train()
    return outs, arr.numpy()


def evaluate_full():
    outs, arr = score(ev)
    tg = arr[1:]
    whole = tc.split_bits(outs[0], tg, SEP, NBYTES, arr[:-1])
    extra = {"top1_acc_exact_greedy": outs[1], "top1_acc_head_only_greedy": outs[2], "true_token_in_shortlist": outs[3],
             "mean_p_escape": outs[4], "frac_positions_greedy_needs_tail": outs[5]}
    G = bc.clean_strict(arr, SEP, outs[0], extra)
    assert abs(G["all"]["bits_per_byte_excl_first_token"] - whole["bits_per_byte_excl_first_token"]) < 1e-9
    return {"all": G["all"], "strict": G["strict"], "whole_set_as_06d": whole}


def dev_bits():
    outs, _ = score(DEV)
    return float(-outs[0].mean() / math.log(2))


DEV = bc.dev_stream(int(A["dev_at"]), int(A["dev_n"]))
assert int(A["dev_at"]) >= n_index + n_grad, "the development slice must lie beyond the index and gradient slices"
core_named = [(n, p) for n, p in model.named_parameters() if ".blocks." in n or ".nf." in n]
n_core = sum(p.numel() for _, p in core_named)
n_total = sum(p.numel() for p in params)
R = {"name": NAME, "args": A, "vocab": V, "core_params": int(n_core), "total_trainable_params": int(n_total),
     "embedding_params": int(V * d + T * d), "shortlist_index_bytes": int(index_bytes), "index_tokens": n_index,
     "gradient_train_tokens_available": int(len(train)), "steps": steps, "start_step": s0, "threads": torch.get_num_threads(),
     "torch": torch.__version__, "lookup_cfg": cfg if LUT else None, "load_report": load_report,
     "dev_slice": [int(A["dev_at"]), int(A["dev_n"])], "curve": []}
out_name = A["out"] or (NAME if not int(A["eval_only"]) else NAME + "_eval" + (f"_dep{int(A['deploy'])}" if int(A["deploy"]) >= 0 else ""))
out_path = os.path.join(ROOT, "results", f"b1_{out_name}.json")
ckpt = os.path.join(ROOT, "data", "ckpt", f"b1_{NAME}.pt")
os.makedirs(os.path.dirname(ckpt), exist_ok=True)
print(NAME, "core", n_core, "total", n_total, "steps", steps, "from", s0, flush=True)
g = torch.Generator().manual_seed(int(A["seed"]))
if LUT and int(A["kmeans"]):
    cg = torch.Generator().manual_seed(1234 + int(A["seed"]))
    cb = [batch(torch.randint(0, len(train) - T - 1, (BS,), generator=cg))[0] for _ in range(int(A["calib_batches"]))]
    t0 = time.time()
    R["kmeans_rel_sq_err"] = ll.fit_prototypes(model, model.lm.hidden, cb, sequential=bool(int(A["seq"])), seed=int(A["seed"]))
    R["kmeans_seconds"] = time.time() - t0
    print("k-means", R["kmeans_rel_sq_err"], round(R["kmeans_seconds"], 1), "s", flush=True)
if int(A["eval_only"]):
    if not A["init"]:
        model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    steps = s0 = 0
snaps = sorted(int(float(x)) for x in A["snap"].split(",") if x)
for _ in range(s0):                                         # continue the batch stream of the run we restart from
    torch.randint(0, len(train) - T - 1, (BS,), generator=g)
t0 = time.time(); run = 0.0
pqs = [q for _, q in ll.quantisers(model)] if LUT else []
for s in range(s0, steps):
    lr = lr_at(s) * (min(1.0, (s - s0 + 1) / rewarm) if rewarm else 1.0)
    for gr in opt.param_groups:
        gr["lr"] = lr
    x, y = batch(torch.randint(0, len(train) - T - 1, (BS,), generator=g))
    loss = -train_logp(x, y).mean()
    aux = [q.aux for q in pqs if q.aux is not None]
    tot = loss + sum(aux) if aux else loss
    opt.zero_grad(set_to_none=True)
    tot.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    run = loss.item() if s == s0 else 0.98 * run + 0.02 * loss.item()
    if pqs and s % 100 == 99 and s < A["reseed_until"] * steps and not A["init"]:
        nre = sum(q.reseed() for q in pqs)
        if nre:
            R.setdefault("reseeded", []).append([s, nre])
    if s % 250 == 0 or s == steps - 1:
        el = time.time() - t0
        row = {"step": s, "tokens": (s + 1) * BS * T, "train_bits": run / math.log(2), "seconds": el}
        if s % 1000 == 0 or s == steps - 1:
            row["eval_first40k_bits"] = float(-score(ev, 40000)[0][0].mean() / math.log(2))   # progress only, not used for any choice
        if s % 2000 == 0 or s == steps - 1:
            row["dev_bits"] = dev_bits()
        if LUT:
            row["lookup"] = ll.table_stats(model)
        R["curve"].append(row)
        print({k: v for k, v in row.items() if k != "lookup"}, f"{(s - s0 + 1) * BS * T / max(el, 1e-9):.0f} tok/s", flush=True)
        json.dump(R, open(out_path, "w"), indent=1)
    if s % 1000 == 999:
        torch.save(model.state_dict(), ckpt)                # so a run cut short by the deadline can still be evaluated
    if snaps and (s + 1) * BS * T >= snaps[0]:
        torch.save(model.state_dict(), ckpt.replace(".pt", f"_tok{snaps.pop(0)}.pt"))
if steps:
    R["train_seconds"] = time.time() - t0
    torch.save(model.state_dict(), ckpt)
R["machine"] = A["machine"]
R["prior_scale_a"] = float(model.a.item()); R["prior_offsets_by_context_order_0_to_3"] = model.off.tolist()
if LUT:
    R["lookup_final"] = ll.table_stats(model)
t1 = time.time()
if LUT and int(A["deploy"]) >= 0:
    ll.deploy(model, int(A["deploy"]))
    R["deploy_bits"] = int(A["deploy"])
R["dev_bits_per_token"] = dev_bits()
R["eval"] = evaluate_full()
R["eval_seconds"] = time.time() - t1
print("dev", R["dev_bits_per_token"], "eval all/strict", R["eval"]["all"]["bits_per_byte_excl_first_token"],
      R["eval"]["strict"]["bits_per_byte_excl_first_token"], flush=True)
json.dump(R, open(out_path, "w"), indent=1)
