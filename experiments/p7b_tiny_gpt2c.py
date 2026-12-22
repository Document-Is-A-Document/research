"""p7b: the two-level shortlist model of 06d (implementations/escape_lm.py, unchanged) trained on TinyStories in the
compacted GPT-2 tokenisation of 06h, so that it shares tokens with the published models and can draft for them.

  python experiments/p7b_tiny_gpt2c.py NAME [VT=8192 d=128 L=2 m=64 prior=1 tokens=4e7 n_index=2e8 n_grad=6e7 T=192 bs=48
                                              seed=0 lr=3e-3 threads=3 eval_only=0 machine=...]
Port of 06d; the differences:
  * tokens: data/tok/ts_gpt2c_train.npy (compact GPT-2 ids, frequency-sorted) cut to the VT most frequent ids ("tiny
    ids"; anything rarer becomes UNK = 1). The count index is over train[:n_index], gradient windows are sampled from
    train[n_index : n_index+n_grad] (disjoint, M17).
  * T = 192 instead of 128, so that SEP + 16 prompt tokens + 128 generated + a 32-token draft fit in one window and the
    drafter always sees the whole story so far (bs = 48 keeps the tokens per step near 06d's 8,192).
Evaluation: w7's evaluation stories in the same tokenisation (data/tok/ts_gpt2c_eval.npy), w7's conventions. UNK
targets are scored as the class UNK, which is NOT the probability of the token itself; their number is reported and
`bits_per_byte_unk_charged` adds log2(number of token types behind UNK) bits for each as an upper bound.
Out: results/p7_tiny_<NAME>.json, data/ckpt/p7_<NAME>.pt
"""
import json, math, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tinystories_common as tc  # noqa: E402
import p7_tiny as pt  # noqa: E402

NAME = sys.argv[1]
A = dict(VT=8192, d=128, L=2, m=64, prior=1, tokens=4e7, seed=0, lr=3e-3, bs=48, T=192, n_index=2e8, n_grad=6e7, threads=3,
         eval_only=0, machine="unlabelled")
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(float(v)) if isinstance(A[k], (int, float)) else v
d, L, T, BS, M_, VT = int(A["d"]), int(A["L"]), int(A["T"]), int(A["bs"]), int(A["m"]), int(A["VT"])
torch.set_num_threads(int(A["threads"]))
torch.manual_seed(int(A["seed"])); np.random.seed(int(A["seed"]))
NBYTES = tc.info()["eval"]["utf8_bytes_story_text"]
n_index, n_grad = int(A["n_index"]), int(A["n_grad"])
train = pt.load_stream("train", VT, n_index, n_index + n_grad)
ev_c = np.load(os.path.join(ROOT, "data", "tok", "ts_gpt2c_eval.npy")).astype(np.int64)
ev = np.where(ev_c < VT, ev_c, 1)
IDX = pt.cached_index(n_index, VT)
model = pt.make_model(VT, d, L, T, M_, IDX, bool(int(A["prior"])))
core_named = [(n, p) for n, p in model.named_parameters() if ".blocks." in n or ".nf." in n]
dense = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(dense, lr=A["lr"], betas=(0.9, 0.98), weight_decay=0.01)
steps = int(A["tokens"] / (BS * T)); warm = min(500, max(1, steps // 10))
lr_at = lambda s: A["lr"] * (s + 1) / warm if s < warm else A["lr"] * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
train_t = torch.from_numpy(train.astype(np.int64))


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
    for b in range(0, len(starts), 64):
        st = starts[b:b + 64]
        x = torch.stack([arr[s:s + T] for s in st]); y = torch.stack([arr[s + 1:s + T + 1] for s in st])
        lp, in_sl, pesc, ht, et, need = model.logp(x, y)
        res = (lp.double(), (et == y).double(), (ht == y).double(), in_sl.double(), pesc.double(), need.double())
        for i, s in enumerate(st):
            lo = lo_of[s]
            for o, r in zip(outs, res):
                o[s + lo:s + T] = r[i, lo:].numpy()
    model.train()
    tg = arr[1:].numpy()
    evaluate.last_lp = outs[0]
    R_ = tc.split_bits(outs[0], tg, 0, NBYTES, arr[:-1].numpy()) if not limit else {"bits_per_token_all": float(-outs[0].mean() / math.log(2))}
    cont = tg != 0
    R_.update(top1_acc_exact_greedy_all=float(outs[1].mean()), top1_acc_exact_greedy_content=float(outs[1][cont].mean()),
              top1_acc_head_only_greedy_content=float(outs[2][cont].mean()), true_token_in_shortlist=float(outs[3].mean()),
              mean_p_escape=float(outs[4].mean()), frac_positions_greedy_needs_tail=float(outs[5].mean()))
    return R_


n_core = sum(p.numel() for _, p in core_named)
n_total = sum(p.numel() for p in model.parameters() if p.requires_grad)
R = {"name": NAME, "args": A, "vocab_tiny": VT, "core_params": int(n_core), "total_trainable_params": int(n_total),
     "shortlist_index_bytes": int(sum(a.nbytes for a in IDX)), "index_tokens": n_index,
     "gradient_train_tokens_available": int(len(train)), "steps": steps, "threads": torch.get_num_threads(),
     "frac_gradient_tokens_unk": float((train == 1).mean()), "curve": []}
out_path = os.path.join(ROOT, "results", f"p7_tiny_{NAME}.json")
ckpt = os.path.join(ROOT, "data", "ckpt", f"p7_{NAME}.pt")
os.makedirs(os.path.dirname(ckpt), exist_ok=True)
print(NAME, "core", n_core, "total", n_total, "steps", steps, flush=True)
if int(A["eval_only"]):
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    if os.path.exists(out_path):
        old = json.load(open(out_path))
        R["curve"] = old.get("curve", [])
        for k_ in ("train_seconds", "threads", "machine"):          # keep the record of the training run
            if k_ in old:
                R[k_] = old[k_]
        if "machine" in old:
            A["machine"] = old["machine"]
    R["note"] = "final metrics recomputed from the saved checkpoint with eval_only=1"
    steps = 0
t0 = time.time(); g = torch.Generator().manual_seed(int(A["seed"])); run = 0.0
for s in range(steps):
    for gr in opt.param_groups:
        gr["lr"] = lr_at(s)
    ix = torch.randint(0, len(train_t) - T - 1, (BS,), generator=g)
    x = torch.stack([train_t[i:i + T] for i in ix]); y = torch.stack([train_t[i + 1:i + T + 1] for i in ix])
    loss = -model.logp(x, y)[0].mean()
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
        torch.save(model.state_dict(), ckpt)
if steps:
    R["train_seconds"] = time.time() - t0
    torch.save(model.state_dict(), ckpt)
R["machine"] = A["machine"]
R["prior_scale_a"] = float(model.a.item()); R["prior_offsets_by_context_order_0_to_3"] = model.off.tolist()
t1 = time.time()
E = evaluate(ev)
E["bytes_per_content_token"] = NBYTES / E["content_tokens"]
n_unk = int((ev[1:] == 1).sum())
cmap_len = len(np.load(os.path.join(ROOT, "data", "tok", "ts_gpt2c_map.npy")))
E["unk_targets"] = n_unk
E["token_types_behind_unk"] = int(cmap_len - VT + 1)
E["bits_per_byte_unk_charged_excl_first_token"] = E["bits_per_byte_excl_first_token"] + n_unk * math.log2(max(2, cmap_len - VT + 1)) / NBYTES
# the same score restricted to the evaluation stories that are NOT verbatim in the raw train file (parent's contamination
# notice; flags of experiments/06a1_eval_v1_flags.py, copied from branch main-io9rgj to data/p7/): clean = dup 0,
# strict = dup 0 and near 0. Convention as above (tokens 2.. of a story charged, bytes of the stories of the subset).
fp = os.path.join(ROOT, "data", "p7", "tinystories_eval_v1_flags.json")
if os.path.exists(fp):
    F = json.load(open(fp))
    bits = -evaluate.last_lp / math.log(2)                       # bits[j] = cost of token ev[j + 1]
    seps = np.flatnonzero(ev == 0)                               # SEP before story i at seps[i], after it at seps[i + 1]
    assert len(seps) == F["stories"] + 1
    per_story = np.array([bits[seps[i] + 1:seps[i + 1] - 1].sum() for i in range(F["stories"])])     # tokens 2.. of story i
    dupf, nearf = np.asarray(F["dup"]), np.asarray(F["near"])
    E["by_contamination_excl_first_token"] = {
        "all_stories_contaminated": {"stories": int(F["stories"]), "bits_per_byte": float(per_story.sum() / F["utf8_bytes"])},
        "clean_dup0": {"stories": int((dupf == 0).sum()), "bits_per_byte": float(per_story[dupf == 0].sum() / F["bytes_clean"])},
        "strict_dup0_near0": {"stories": int(((dupf == 0) & (nearf == 0)).sum()),
                              "bits_per_byte": float(per_story[(dupf == 0) & (nearf == 0)].sum() / F["bytes_strict"])},
        "memorised_dup1": {"stories": int((dupf == 1).sum()),
                           "bits_per_byte": float(per_story[dupf == 1].sum() / (F["utf8_bytes"] - F["bytes_clean"]))}}
    print("by contamination", E["by_contamination_excl_first_token"], flush=True)
R["eval"] = E; R["eval_seconds"] = time.time() - t1
print("eval", E, flush=True)
json.dump(R, open(out_path, "w"), indent=1)
