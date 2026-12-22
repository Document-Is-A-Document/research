"""EXP-N4c: train and evaluate the two-level short-list student in GPT-2 compact tokens with a chosen successor index
(hard, raw, soft, mixed; built by n4b) and optional logit distillation from stored teacher distributions (task n4).

  python experiments/n4c_train.py NAME index=hard_50000000 [d=128 L=2 m=64 prior=1 tokens=4e7 n_grad=2e7 seed=0 lr=3e-3
         bs=64 T=128 threads=2 kd_w=0 kd_k=32 kd_eps=0.01 teacher=8M eval_only=0 machine=...]
Data (implementations/n4_common.py): gradient windows are sampled from train[GRAD_START : GRAD_START + n_grad] of the
compact stream (the same windows for every run with the same seed, bs, T, tokens, n_grad); every index is built
from train[: n_index] with n_index <= GRAD_START (disjoint, M17); the evaluation set is never used for a choice.
Loss: -(1 - kd_w) log P(y) + kd_w KL(teacher || student) (implementations/n4_head.py; kd_w=0: plain cross-entropy
computed with the vocabulary product only where the target is outside the list: same value and gradient as
escape_lm.Head.logp). Optimiser, schedule, sampling: as experiments/06d_tinystories_escape.py.
Leak check (COMMON.md): before training, the untrained model's loss on training windows, on held-out stream tokens
after the gradient region, and on the evaluation set (the count features dominate an untrained model).
Out: results/n4_run_<NAME>.json, data/ckpt/n4_<NAME>.pt, data/n4/eval_<NAME>.npz (per-token log-probabilities).
Evaluation as 06d (windows of T, stride T/2, second half scored: every token after the leading separator once),
reported on all evaluation stories and on the strict subset without near-duplicates.
SMALL SCALE, CPU-trained; timings are of a cloud CPU child container, not target hardware.
"""
import json, math, os, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAME = sys.argv[1]
A = dict(index="hard_50000000", d=128, L=2, m=64, prior=1, tokens=4e7, seed=0, lr=3e-3, bs=64, T=128, n_grad=2e7, threads=2,
         kd_w=0.0, kd_k=32, kd_eps=0.01, teacher="8M", eval_only=0, machine="unlabelled")
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(float(v)) if isinstance(A[k], (int, float)) else v
os.environ.setdefault("NUMBA_NUM_THREADS", str(int(A["threads"])))
import numpy as np  # noqa: E402
import torch  # noqa: E402
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import n4_common as nc  # noqa: E402
from n4_head import FastHead  # noqa: E402
from soft_index import index_stats, trim_index  # noqa: E402

d, L, T, BS, M_ = int(A["d"]), int(A["L"]), int(A["T"]), int(A["bs"]), int(A["m"])
KD_W, KD_K, KD_EPS = float(A["kd_w"]), int(A["kd_k"]), float(A["kd_eps"])
torch.set_num_threads(int(A["threads"]))
torch.manual_seed(int(A["seed"])); np.random.seed(int(A["seed"]))
inf = nc.info()
V, SEP = inf["compact_vocab"], 0
n_grad = int(A["n_grad"])
G0 = nc.GRAD_START
assert nc.train_stream()[G0 - 1] == 0
train = nc.load_slice(G0, n_grad)
held = nc.load_slice(G0 + n_grad, 40_000 + T + 1)            # stream tokens after the gradient region: never trained on
ev = nc.load_eval().astype(np.int64)
sid, nbytes, flags = nc.eval_story_info()
IDX = nc.load_index(A["index"])
model = FastHead(V, d, L, T, M_, IDX, 0, bool(int(A["prior"])))
core_named = [(n, p) for n, p in model.named_parameters() if ".blocks." in n or ".nf." in n]
dense = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(dense, lr=A["lr"], betas=(0.9, 0.98), weight_decay=0.01)
steps = int(A["tokens"] / (BS * T)); warm = min(500, max(1, steps // 10))
lr_at = lambda s: A["lr"] * (s + 1) / warm if s < warm else A["lr"] * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
train_t = torch.from_numpy(train.astype(np.int64))
store = None
if KD_W > 0:
    store = nc.TeacherStore(A["teacher"])
    assert store.covered(G0, G0 + n_grad), "teacher rows for the gradient region are missing (run n4a)"
    TI, TP = store.fetch(G0, G0 + n_grad)                    # memmaps (or one concatenated array) over the gradient region
ar_T = np.arange(T)


@torch.no_grad()
def evaluate(arr, limit=0, full=False):
    """arr: 1-D int64 stream. Every target arr[1:] scored once. full=False: log-probabilities only (fast path)."""
    model.eval()
    arr = torch.from_numpy(np.asarray(arr[:limit] if limit else arr).astype(np.int64))
    n = len(arr) - 1
    half = T // 2
    starts = list(range(0, n - T + 1, half))
    covered = starts[-1] + T
    lo_of = {s: (0 if s == 0 else half) for s in starts}
    if covered < n:
        starts.append(n - T); lo_of[n - T] = covered - (n - T)
    outs = [np.zeros(n) for _ in range(6 if full else 2)]
    for b in range(0, len(starts), 64):
        st = starts[b:b + 64]
        x = torch.stack([arr[s:s + T] for s in st]); y = torch.stack([arr[s + 1:s + T + 1] for s in st])
        if full:
            r = model.diagnostics(x, y)
            res = (r[0].double(), r[1].double(), r[2].double(), (r[3] == y).double(), (r[4] == y).double(), r[5].double())
        else:
            r = model.logp_fast(x, y)
            res = (r[0].double(), r[1].double())
        for i, s in enumerate(st):
            lo = lo_of[s]
            for o, q in zip(outs, res):
                o[s + lo:s + T] = q[i, lo:].numpy()
    model.train()
    return outs


def summarize(outs):
    """final metrics on all evaluation stories and on the strict subset."""
    lp, in_sl, pesc, head_ok, exact_ok, need = outs
    R_ = nc.bits_report(lp, ev, sid, nbytes, flags)
    tg, s = ev[1:], sid[1:]
    for name, ks in (("all", np.ones(len(nbytes), dtype=bool)), ("strict", flags == 0)):
        k = ks[s]
        cont = k & (tg != SEP)
        R_[name].update(top1_acc_exact_greedy_content=float(exact_ok[cont].mean()), top1_acc_head_only_greedy_content=float(head_ok[cont].mean()),
                        true_token_in_shortlist=float(in_sl[k].mean()), true_token_in_shortlist_content=float(in_sl[cont].mean()),
                        mean_p_escape=float(pesc[k].mean()), frac_positions_greedy_needs_tail=float(need[k].mean()),
                        bytes_per_content_token=float(nbytes[ks].sum() / cont.sum()),
                        mean_bits_when_in_list=float(-lp[k & (in_sl > 0)].mean() / math.log(2)),
                        mean_bits_when_outside_list=float(-lp[k & (in_sl == 0)].mean() / math.log(2)))
    return R_


n_core = sum(p.numel() for _, p in core_named)
n_total = sum(p.numel() for p in model.parameters() if p.requires_grad)
ist = index_stats(IDX)
ist_trim = index_stats(trim_index(IDX, M_))
R = {"name": NAME, "args": A, "vocab": V, "core_params": int(n_core), "total_trainable_params": int(n_total),
     "embedding_params": int(V * d + T * d), "index": A["index"], "index_stats": ist,
     "index_bytes_trimmed_to_m_per_context": ist_trim["bytes"], "index_entries_trimmed": ist_trim["entries"],
     "gradient_region": [G0, G0 + n_grad], "steps": steps, "threads": torch.get_num_threads(),
     "madds_per_token_core": int(L * 12 * d * d), "madds_per_token_full_softmax": int(V * d), "madds_per_token_head": int((M_ + 1) * d),
     "curve": []}
out_path = os.path.join(ROOT, "results", f"n4_run_{NAME}.json")
ckpt = os.path.join(ROOT, "data", "ckpt", f"n4_{NAME}.pt")
print(NAME, "index", A["index"], ist, "core", n_core, "total", n_total, "steps", steps, flush=True)
if int(A["eval_only"]):
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    if os.path.exists(out_path):
        old = json.load(open(out_path))
        R["curve"] = old.get("curve", []); R["leak_check_untrained"] = old.get("leak_check_untrained"); R["train_seconds"] = old.get("train_seconds")
    R["note"] = "final metrics recomputed from the saved checkpoint with eval_only=1"
    steps = 0
else:
    b2 = lambda o: float(-o[0].mean() / math.log(2))
    o_tr, o_he, o_ev = evaluate(train[:40_000 + 1]), evaluate(held[:40_000 + 1]), evaluate(ev, 40_000)
    lc = {"train_first_40k_bits": b2(o_tr), "heldout_stream_40k_bits": b2(o_he), "eval_first_40k_bits": b2(o_ev),
          "train_in_list": float(o_tr[1].mean()), "heldout_in_list": float(o_he[1].mean()), "eval_in_list": float(o_ev[1].mean())}
    R["leak_check_untrained"] = lc
    print("leak check (untrained model)", lc, flush=True)
t0 = time.time(); g = torch.Generator().manual_seed(int(A["seed"])); run = run_kl = 0.0; tail_frac = 0.0
for s in range(steps):
    for gr in opt.param_groups:
        gr["lr"] = lr_at(s)
    ix = torch.randint(0, len(train_t) - T - 1, (BS,), generator=g)
    x = torch.stack([train_t[i:i + T] for i in ix]); y = torch.stack([train_t[i + 1:i + T + 1] for i in ix])
    if KD_W > 0:
        rows = ix.numpy()[:, None] + ar_T[None, :]
        t_ids = torch.from_numpy(np.asarray(TI[rows, :KD_K]).astype(np.int64))
        t_p = torch.from_numpy(np.asarray(TP[rows, :KD_K]).astype(np.float32))
        lp, kl, _, tf = model.kd_loss(x, y, t_ids, t_p, KD_EPS)
        ce = -lp.mean(); klm = kl.mean()
        loss = (1 - KD_W) * ce + KD_W * klm
        tail_frac = tf if s == 0 else 0.98 * tail_frac + 0.02 * tf
        run_kl = klm.item() if s == 0 else 0.98 * run_kl + 0.02 * klm.item()
    else:
        ce = -model.logp_fast(x, y)[0].mean()
        loss = ce
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(dense, 1.0)
    opt.step()
    run = ce.item() if s == 0 else 0.98 * run + 0.02 * ce.item()
    if s % 250 == 0 or s == steps - 1:
        el = time.time() - t0
        row = {"step": s, "tokens": (s + 1) * BS * T, "train_bits": run / math.log(2), "seconds": el}
        if KD_W > 0:
            row.update(train_kl_bits=run_kl / math.log(2), frac_positions_with_tail_product=tail_frac)
        if s % 2000 == 0 or s == steps - 1:
            row["eval_first40k_bits"] = float(-evaluate(ev, 40_000)[0].mean() / math.log(2))   # progress only, not used for any choice
        R["curve"].append(row)
        print(row, f"{(s + 1) * BS * T / max(el, 1e-9):.0f} tok/s", flush=True)
        json.dump(R, open(out_path, "w"), indent=1)
    if s % 1000 == 999:
        os.makedirs(os.path.dirname(ckpt), exist_ok=True)
        torch.save(model.state_dict(), ckpt)
if steps:
    R["train_seconds"] = time.time() - t0
    os.makedirs(os.path.dirname(ckpt), exist_ok=True)
    torch.save(model.state_dict(), ckpt)
R["machine"] = A["machine"]
R["prior_scale_a"] = float(model.a.item()); R["prior_offsets_by_context_order_0_to_3"] = model.off.tolist()
t1 = time.time()
outs = evaluate(ev, full=True)
E = summarize(outs)
for k in ("all", "strict"):
    E[k]["expected_output_madds_exact_greedy"] = (M_ + 1) * d + E[k]["frac_positions_greedy_needs_tail"] * V * d
R["eval"] = E; R["eval_seconds"] = time.time() - t1
he = evaluate(held[:40_000 + 1])
R["heldout_stream_40k_bits_after_training"] = float(-he[0].mean() / math.log(2))
os.makedirs(nc.D4, exist_ok=True)
np.savez(os.path.join(nc.D4, f"eval_{NAME}.npz"), lp=outs[0].astype(np.float32), in_sl=outs[1].astype(np.uint8),
         need_tail=outs[5].astype(np.uint8), exact_ok=outs[4].astype(np.uint8))
print("eval all", E["all"], flush=True)
print("eval strict", E["strict"], flush=True)
json.dump(R, open(out_path, "w"), indent=1)
