"""EXP-n1b (worker n1): the two-level short-list model (d=128, L=2, m=64, count prior) as a per-token fast lane that
receives a LAGGED state of a frozen heavy model at its input (implementations/lagged_lm.py), on CLEAN TinyStories in
GPT-2-compact tokens.

  python experiments/n1_train.py NAME fam=S|P|none K=8 teacher=28M [d=128 L=2 m=64 prior=1 tokens=4e7 seed=0 lr=3e-3
         bs=64 T=128 n_index=2e8 n_grad=2e7 n_slice=2e7 n_val=4e5 threads=1 adapter=linear state=final eval_only=0 resume=1 machine=...]
     inject    in (default) | out | both | none: where the block's projected state is added (input, final hidden state)
     state_drop  training only: share of the windows that get no heavy state (the fast lane must stay good on its own)
     mem=1     lagged attention memory: the heavy state of every position up to the lag source is an attention slot
     param     scaled (default) | plain: parametrisation of the projection, see lagged_lm.LaggedHead
     state     which heavy state: final (ln_f output, the default), tap6 / tap4 (residual stream after that block; only
               for K = 8, 16, 32), a concatenation such as final+tap6, or zero (CONTROL: the lag schedule and the
               staleness embedding, but the heavy state replaced by zeros: no heavy information at all)
     fam=none  the fast lane alone (exactly escape_lm.Head; K is ignored)
     fam=S     synchronous: while block j (K tokens, counted from the story start) is emitted the fast lane sees
               the heavy state at the last token of block j-1 (staleness 1..K)
     fam=P     pipelined: the heavy state at the last token of block j-2 (staleness K+1..2K)
     fam=F     fixed staleness K for every token (a measurement of the pure staleness effect, not a decoding schedule)
Data (M17): count index = train[:n_index]; gradient windows from whole stories after it (n_grad tokens, the same
slice for every run, heavy states from experiments/n1_teacher_states.py); a validation slice after that for progress
curves; the evaluation set is only scored at the end. Leak check: losses at step 0 on gradient, validation and
evaluation windows are written to the result file and must be close.
Training loss: LaggedHead.logp_sparse (same numbers as escape_lm.Head.logp, vocabulary product only where needed).
Evaluation as experiments/06d: every token after the leading separator scored once (windows of T, stride T/2, second
half scored), reported under the three conventions of n1_common.score on all evaluation stories and on the strict
subset (no near-duplicate flag), plus bits by staleness and per-story sums (for paired comparisons).
Out: results/n1_<NAME>.json, data/ckpt/n1_<NAME>.pt, data/n1/lp_<NAME>.npy (per-token natural-log probabilities).
"""
import json, math, os, sys, time

NAME = sys.argv[1]
A = dict(fam="none", K=1, teacher="28M", d=128, L=2, m=64, prior=1, tokens=4e7, seed=0, lr=3e-3, bs=64, T=128,
         n_index=2e8, n_grad=2e7, n_slice=2e7, n_val=4e5, threads=1, adapter="linear", eval_only=0, resume=1, max_stale=64, state="final",
         param="scaled", stop_after=0, val_every=1000, inject="in", mem=0, state_drop=0.0,
         machine="cloud CPU child container, not target hardware")
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(float(v)) if isinstance(A[k], (int, float)) else v
os.environ.setdefault("NUMBA_NUM_THREADS", str(int(A["threads"])))
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import n1_common as nc  # noqa: E402
from lagged_lm import LaggedHead, StateFeeder  # noqa: E402

d, L, T, BS, M_, K, FAM = int(A["d"]), int(A["L"]), int(A["T"]), int(A["bs"]), int(A["m"]), int(A["K"]), A["fam"]
torch.set_num_threads(int(A["threads"]))
torch.manual_seed(int(A["seed"])); np.random.seed(int(A["seed"]))
V = nc.tok_info()["compact_vocab"]
tr = nc.load_train()
# the gradient slice [g0, gs) and the validation slice [gs, v1) are fixed by n_slice; n_grad < n_slice uses a prefix of it
g0, gs, v1 = nc.slices(A["n_index"], max(A["n_slice"], A["n_grad"]), A["n_val"], tr)
g1 = gs if A["n_grad"] >= A["n_slice"] else nc.slices(A["n_index"], A["n_grad"], 0, tr)[1]
assert g0 >= int(A["n_index"]) and g1 <= gs
train = np.asarray(tr[g0:g1]).astype(np.int64)
val = np.asarray(tr[gs:v1]).astype(np.int64)
ev = nc.load_eval().astype(np.int64)
IDX = nc.cached_index(int(A["n_index"]), V)
index_bytes = int(sum(a.nbytes for a in IDX))
LAG = FAM in ("S", "P", "F")
CTL = A["state"] == "zero"                                     # control: the heavy state is replaced by zeros (staleness embedding kept)
if CTL:
    A["state"] = "final"                                       # (files are only used for their shape)
feed = {}
g_mean = g_std = None
dg = 0
if LAG:
    assert (2 if FAM == "P" else 1) * K <= int(A["max_stale"])
    assert FAM != "F" or A["state"] in ("final", "zero")       # fixed staleness needs the state of every position
    parts = A["state"].split("+")                              # "final" (ln_f output) and/or "tap<i>" (residual stream after block i)
    for nm, stream, lo, hi in (("grad", train, g0, g1), ("val", val, gs, v1), ("eval", ev, 0, len(ev))):
        meta = json.load(open(os.path.join(nc.N1, f"h_{A['teacher']}_{nm}.json")))
        if nm != "eval":                                       # the state file may cover a longer slice starting at lo
            assert meta["lo"] == lo and meta["n_index"] == int(A["n_index"]) and meta["tokens_done"] >= hi - lo, f"heavy states missing for {nm}"
            full = np.asarray(tr[meta["lo"]:meta["hi"]]) if meta["hi"] - meta["lo"] != hi - lo else stream
        else:
            full = stream
        assert meta.get("stories_longer_than_context", 0) == 0
        Gs, rms = [], []
        for part in parts:
            if part == "final":
                Gs.append(np.load(os.path.join(nc.N1, f"h_{A['teacher']}_{nm}.npy"), mmap_mode="r")); rms.append(None)
            else:
                assert part.startswith("tap") and int(part[3:]) in meta["taps"] and K % meta["tap_every"] == 0
                rowmap, n_rows = nc.tap_rows(full, meta["tap_every"])
                G = np.load(os.path.join(nc.N1, f"h_{A['teacher']}_{nm}_{part}.npy"), mmap_mode="r")
                assert G.shape[0] == n_rows
                Gs.append(G); rms.append(rowmap)
        src, stale = nc.lag_sources(stream, K, FAM)
        feed[nm] = StateFeeder(Gs, src, stale, int(A["max_stale"]), rms, nc.pred_story_start(stream))
    dg = feed["grad"].dg
    rs = np.random.RandomState(12345)                          # fixed statistics of the heavy state at lag-source positions
    pos = feed["grad"].src[rs.randint(0, len(train), 400_000)]
    pos = np.unique(pos[pos >= 0])[:200_000]
    sample = feed["grad"].rows(pos)
    g_mean, g_std = sample.mean(0), sample.std(0) + 1e-6
    rms_sample = sample[:4096].copy()
    del sample
MEM = bool(int(A["mem"])) and LAG
EXT = MEM or A["inject"] != "in"                                # extensions: output-side projection / lagged attention memory
model = LaggedHead(V, d, L, T, M_, IDX, dg, bool(int(A["prior"])), int(A["max_stale"]), g_mean, g_std, A["adapter"], A["param"],
                   A["inject"], MEM)
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=A["lr"], betas=(0.9, 0.98), weight_decay=0.01)
steps = int(A["tokens"] / (BS * T)); warm = min(500, steps // 10)
lr_at = lambda s: A["lr"] * (s + 1) / warm if s < warm else A["lr"] * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
train_t = torch.from_numpy(train)


DROP = float(A["state_drop"])                                  # training only: this share of the windows gets no heavy state
gdrop = torch.Generator().manual_seed(int(A["seed"]) + 7919)


def batch(stream_t, starts, nm, mode="normal", train=False):
    x = torch.stack([stream_t[s:s + T] for s in starts]); y = torch.stack([stream_t[s + 1:s + T + 1] for s in starts])
    inj = None
    if LAG:
        g_all = allowed = None
        if MEM:
            g, st, g_all, allowed = feed[nm].windows(starts, T, memory=True)
        else:
            g, st = feed[nm].windows(starts, T)
        if CTL:                                                # control run: schedule and staleness embedding, but no heavy information
            g = torch.zeros_like(g)
        if train and DROP > 0:                                 # state dropout: the fast lane must keep predicting well on its own
            drop = torch.rand(len(starts), generator=gdrop) < DROP
            st[drop] = 0
            if allowed is not None:
                allowed[drop] = False
        if mode == "removed":                                  # diagnostic: the fast lane is told there is no heavy state
            st = torch.zeros_like(st)
            allowed = None if allowed is None else torch.zeros_like(allowed)
        elif mode == "other_story":                            # diagnostic: heavy states of windows ~1,000 tokens away
            g = torch.roll(g, 16, 0)
            g_all = None if g_all is None else torch.roll(g_all, 16, 0)
        inj = model.inputs(g, st, g_all, allowed) if EXT else model.inject(g, st)
    return x, y, inj


@torch.no_grad()
def evaluate(arr, nm, limit=0, full=False, mode="normal"):
    """every target arr[1:] scored once. Returns per-target arrays (lp, exact-greedy correct, head-only correct,
    in short list, P(esc), tail needed); with limit only the mean bits of the first `limit` targets."""
    model.eval()
    at = torch.from_numpy(arr[:limit + 1] if limit else arr)
    n = len(at) - 1
    half = T // 2
    starts = list(range(0, n - T + 1, half))
    covered = starts[-1] + T
    lo_of = {s: (0 if s == 0 else half) for s in starts}
    if covered < n:
        starts.append(n - T); lo_of[n - T] = covered - (n - T)
    outs = [np.zeros(n) for _ in range(6)]
    for b in range(0, len(starts), 32):
        st = starts[b:b + 32]
        x, y, inj = batch(at, st, nm, mode)
        res = model.logp_sparse(x, y, inj, diagnostics=True)
        res = (res[0].double(), (res[4] == y).double(), (res[3] == y).double(), res[1].double(), res[2].double(), res[5].double())
        for i, s in enumerate(st):
            lo = lo_of[s]
            for o, r in zip(outs, res):
                o[s + lo:s + T] = r[i, lo:].numpy()
    model.train()
    return float(-outs[0].mean() / math.log(2)) if not full else outs


n_core = sum(p.numel() for n_, p in model.named_parameters() if ".blocks." in n_ or ".nf." in n_)
n_total = sum(p.numel() for p in params)
A["state"] = "zero" if CTL else A["state"]
R = {"name": NAME, "args": A, "vocab": V, "core_params": int(n_core), "total_trainable_params": int(n_total),
     "heavy_state_dim": dg, "adapter_params": int(sum(p.numel() for n_, p in model.named_parameters() if n_.startswith("proj.") or n_.startswith("stale."))),
     "shortlist_index_bytes": index_bytes, "index_tokens": int(A["n_index"]), "gradient_slice": [int(g0), int(g1)],
     "validation_slice": [int(gs), int(v1)], "gradient_tokens_available": int(len(train)), "steps": steps, "threads": int(A["threads"]),
     "madds_per_token_core": int(L * 12 * d * d), "madds_per_token_head": int((M_ + 1) * d), "madds_per_token_full_softmax": int(V * d),
     "madds_per_block_adapter": int(dg * d) if A["adapter"] == "linear" else int(dg * dg + dg * d), "curve": []}
out_path = os.path.join(ROOT, "results", f"n1_{NAME}.json")
ckpt = os.path.join(ROOT, "data", "ckpt", f"n1_{NAME}.pt")
os.makedirs(os.path.dirname(ckpt), exist_ok=True); os.makedirs(nc.N1, exist_ok=True)
print(NAME, "core", n_core, "total", n_total, "steps", steps, "grad slice", g0, g1, "val", v1 - gs, flush=True)
g = torch.Generator().manual_seed(int(A["seed"]))
s0 = 0; run = 0.0; t_prev = 0.0
if int(A["eval_only"]) or (int(A["resume"]) and os.path.exists(ckpt)):
    ck = torch.load(ckpt, map_location="cpu")
    model.load_state_dict(ck["model"])
    if os.path.exists(out_path):
        old = json.load(open(out_path))
        R["curve"] = [r for r in old.get("curve", []) if r["step"] < ck["step"]]
        R["step0"] = old.get("step0")
    if int(A["eval_only"]):
        s0 = steps; R["note"] = "final metrics recomputed from the saved checkpoint (eval_only=1)"
    else:
        opt.load_state_dict(ck["opt"]); g.set_state(ck["gen"]); s0, run, t_prev = ck["step"], ck["run"], ck["seconds"]
        R["resumed_at_step"] = int(s0)
        print("resumed at step", s0, flush=True)
if s0 == 0:
    # leak check (M17): before any update the loss on gradient windows, validation windows and evaluation windows must be close
    # (all three scored the same way: first 40k targets of the stream, windows of T, second half scored)
    R["step0"] = {"gradient_first40k_bits": evaluate(train, "grad", 40000), "validation_first40k_bits": evaluate(val, "val", 40000),
                  "eval_first40k_bits": evaluate(ev, "eval", 40000)}
    print("step0", R["step0"], flush=True)
t0 = time.time()
STOP = int(A["stop_after"]) or steps                           # pilot runs: the schedule of a full run, stopped early, no final evaluation
for s in range(s0, min(steps, STOP)):
    for gr in opt.param_groups:
        gr["lr"] = lr_at(s)
    ix = torch.randint(0, len(train_t) - T - 1, (BS,), generator=g).tolist()
    x, y, inj = batch(train_t, ix, "grad", train=True)
    loss = -model.logp_sparse(x, y, inj)[0].mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step()
    run = loss.item() if s == 0 else 0.98 * run + 0.02 * loss.item()
    if s % 250 == 0 or s == steps - 1:
        el = t_prev + time.time() - t0
        row = {"step": s, "tokens": (s + 1) * BS * T, "train_bits": run / math.log(2), "seconds": el}
        if s % int(A["val_every"]) == 0 or s == steps - 1:
            row["val_first40k_bits"] = evaluate(val, "val", 40000)        # validation slice of the train stream, not the evaluation set
            if LAG:
                with torch.no_grad():
                    row["rms_token_embedding"] = float(model.lm.emb.weight.pow(2).mean().sqrt())
                    row["rms_projected_heavy_state"] = float(model.project(torch.from_numpy(rms_sample)).pow(2).mean().sqrt())
        R["curve"].append(row)
        print(row, f"{(s + 1 - s0) * BS * T / max(time.time() - t0, 1e-9):.0f} tok/s", flush=True)
        json.dump(R, open(out_path, "w"), indent=1)
    if s % 500 == 499 or s == steps - 1:
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "gen": g.get_state(), "step": s + 1, "run": run,
                    "seconds": t_prev + time.time() - t0}, ckpt + ".tmp")
        os.replace(ckpt + ".tmp", ckpt)
if STOP < steps:
    print("stopped after", STOP, "steps (pilot)", flush=True)
    sys.exit(0)
if steps > s0:
    R["train_seconds"] = t_prev + time.time() - t0
R["machine"] = A["machine"]
R["prior_scale_a"] = float(model.a.item()); R["prior_offsets_by_context_order_0_to_3"] = model.off.tolist()

# ---- final evaluation ------------------------------------------------------------------------------------------
t1 = time.time()
lp, ok_exact, ok_head, in_sl, pesc, need = evaluate(ev, "eval", full=True)
np.save(os.path.join(nc.N1, f"lp_{NAME}.npy"), lp.astype(np.float32))
bits = -lp / math.log(2)
nb, strict = nc.eval_meta()
tgt, prev = ev[1:], ev[:-1]
content = tgt != nc.SEP
rest = content & (prev != nc.SEP)                                   # story tokens 2..
sid = nc.story_ids(ev)[1:]
E = {"all_eval_stories": nc.score(bits, ev, nb), "strict_subset_no_near_duplicates": nc.score(bits, ev, nb, strict),
     "tokens_scored": int(len(bits)), "bits_per_token_all": float(bits.mean()),
     "top1_exact_greedy_content": float(ok_exact[content].mean()), "top1_head_only_greedy_content": float(ok_head[content].mean()),
     "top1_exact_greedy_tokens_2_onward": float(ok_exact[rest].mean()),
     "true_token_in_shortlist": float(in_sl.mean()), "mean_p_escape": float(pesc.mean()),
     "frac_positions_greedy_needs_tail": float(need.mean()),
     "expected_output_madds_exact_greedy": (M_ + 1) * d + float(need.mean()) * V * d,
     "bytes_per_content_token": float(nb.sum() / content.sum()),
     "per_story_bits_tokens_2_onward": [round(float(v), 3) for v in np.bincount(sid[rest], weights=bits[rest], minlength=len(nb))]}
if LAG:
    st = feed["eval"].stale[:len(bits)]                              # staleness of the heavy state used for each target
    E["by_staleness_tokens_2_onward"] = {int(v): {"tokens": int(((st == v) & rest).sum()), "bits_sum": float(bits[(st == v) & rest].sum())}
                                         for v in np.unique(st[rest])}
    E["frac_tokens_2_onward_without_heavy_state"] = float((st[rest] == 0).mean())
R["eval"] = E; R["eval_seconds"] = time.time() - t1
# the whole validation slice (held-out stories of the train stream), story tokens 2.. : a second, independent estimate
vlp = evaluate(val, "val", full=True)[0]
np.save(os.path.join(nc.N1, f"lpval_{NAME}.npy"), vlp.astype(np.float32))
vrest = (val[1:] != nc.SEP) & (val[:-1] != nc.SEP)
R["validation_slice_eval"] = {"tokens_2_onward": int(vrest.sum()), "bits_per_token_tokens_2_onward": float(-vlp[vrest].mean() / math.log(2))}
# memorisation check: stories the model was trained on against held-out stories, scored the same way (all tokens)
R["seen_vs_unseen_first40k_bits"] = {"gradient_slice_seen_in_training": evaluate(train, "grad", 40000),
                                     "validation_slice_unseen": evaluate(val, "val", 40000)}
print("seen vs unseen", R["seen_vs_unseen_first40k_bits"], flush=True)
if LAG:
    # does the trained model use the heavy state? (first 40k validation targets, all tokens)
    with torch.no_grad():
        w = model.project(torch.from_numpy(feed["val"].rows(np.unique(feed["val"].src[feed["val"].src >= 0])[:20000])))
    R["heavy_state_use_val_first40k"] = {"bits_normal": evaluate(val, "val", 40000), "bits_heavy_state_removed": evaluate(val, "val", 40000, mode="removed"),
                                         "bits_heavy_state_of_another_story": evaluate(val, "val", 40000, mode="other_story"),
                                         "rms_token_embedding": float(model.lm.emb.weight.pow(2).mean().sqrt()),
                                         "rms_projected_heavy_state": float(w.pow(2).mean().sqrt()),
                                         "rms_staleness_embedding_rows_used": float(model.stale.weight[np.unique(feed["val"].stale)].pow(2).mean().sqrt())}
    print("heavy state use", R["heavy_state_use_val_first40k"], flush=True)
print("eval", {k: v for k, v in E.items() if k not in ("per_story_bits_tokens_2_onward", "by_staleness_tokens_2_onward")}, flush=True)
json.dump(R, open(out_path, "w"), indent=1)
