"""p6 steps 1, 3, 4: the two-level short-list model of EXP-06d (implementations/escape_lm.py, unchanged) on TinyStories
in the published models' tokens (GPT-2 BPE, compacted ids, 06h), trained with or without distillation from a
published model's stored top-k next-token distributions (experiments/p6_teacher.py).

  python experiments/p6_train.py NAME [w=0 d=128 L=2 m=64 prior=1 tokens=2e7 n_index=2e8 n_grad=2e7 teacher=28M k=64
                                 T=128 seed=0 lr=3e-3 bs=64 threads=2 chunk=2048 n_use=0 eval_only=0 machine=...]
     kd=head | headesc: the cheap distillation terms of distill_lm.head_only_terms (no full-vocabulary product per position)
     n_use > 0: sample windows only from the first n_use positions of the gradient slice (and require the teacher only there)
     index    = successor index over train[:n_index] of the gpt2c stream (cached, memory-mapped)
     gradient = windows sampled from the whole stories inside train[n_index : n_index+n_grad]  (disjoint, M17)
     dedup=1  : the raw train file repeats stories, so "disjoint positions" is not "disjoint text". With dedup=1 the
                index holds only the first occurrence of each story of the index slice and gradient windows come only
                from stories whose text occurs nowhere earlier in the file (experiments/p6_dedup.py). dedup=0 is the
                raw stream (kept for the record; superseded).
     loss     = (1-w) * CE(true token) + w * KL(teacher || student)   (implementations/distill_lm.py; temperature 1)
     w=0: plain training; same loss and gradient as 06d (the tail normaliser is only formed where the true token is
     outside the candidate list, which is where it has a gradient). Optimiser, schedule, batch as 06d.
Out: results/p6_<NAME>.json, data/ckpt/p6_<NAME>.pt  (data/ckpt/p6_<NAME>.resume.pt every 200 steps: rerunning the same
     command continues a run that was cut off, with the same random windows as an uninterrupted run)
Evaluation (as 06d): the fixed evaluation stream SEP story SEP ... SEP, every token after the leading separator
scored once (windows of T, stride T/2, second half scored). Reported: bits/byte and bits/token under the 06b
convention (story tokens 2.. only; first token and end marker not charged; bytes = all story bytes), top-1 on those
positions, and against the teacher's stored evaluation distributions: greedy agreement and KL.
Every evaluation number is also given for the stories that are NOT in the raw train file ("clean", the headline),
for those that in addition share no 120-character opening with a train story ("strict"), and for all 1,891 stories
("all_stories_contaminated": 602 of them are verbatim in the train file and hence in any index of it).
An evaluation token outside the compact vocabulary (UNK) is charged -log2 P(UNK) + log2(#GPT-2 tokens unseen in train).
SMALL SCALE, CPU-trained. Quality numbers are hardware-independent; training speed is of the machine it ran on.
"""
import json, math, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations")); sys.path.insert(0, os.path.join(ROOT, "experiments"))
import tinystories_gpt2c as tg  # noqa: E402
import tinystories_common as tc  # noqa: E402  (split_bits only)
import distill_lm as dl  # noqa: E402
from escape_lm import Head  # noqa: E402
import p6_teacher as pt  # noqa: E402

NAME = sys.argv[1]
A = dict(w=0.0, d=128, L=2, m=64, prior=1, tokens=2e7, seed=0, lr=3e-3, bs=64, T=128, n_index=2e8, n_grad=2e7, threads=2,
         chunk=2048, eval_only=0, teacher="28M", k=64, n_use=0, kd="full", dedup=0, machine="unlabelled")
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(float(v)) if isinstance(A[k], (int, float)) else v
d, L, T, BS, M_, W_ = int(A["d"]), int(A["L"]), int(A["T"]), int(A["bs"]), int(A["m"]), float(A["w"])
torch.set_num_threads(int(A["threads"]))
torch.manual_seed(int(A["seed"])); np.random.seed(int(A["seed"]))
inf = tg.info()
V, SEP, NBYTES = inf["compact_vocab"], 0, inf["eval"]["utf8_bytes_story_text"]
n_index, n_grad = int(A["n_index"]), int(A["n_grad"])
tr = tg.train_stream()
ga, gb = tg.grad_slice(n_index, n_grad, tr)
N_USE = int(A["n_use"]) or (gb - ga)
DEDUP, GPOS = bool(int(A["dedup"])), None
if DEDUP:                                                     # duplicate-free index and gradient stories (p6_dedup.py)
    GPOS = np.load(tg.dedup_paths(ga, gb)[1]).astype(np.int64)
    if int(A["n_use"]):
        GPOS = GPOS[:N_USE]
    train_t = np.asarray(tr[ga:gb])[GPOS]                     # kept stories, each with its separator, in stream order
    IDX = tg.cached_index_dedup(ga, V)
else:
    train_t = tr[ga:ga + N_USE]                               # uint16 view of the memory-mapped stream (no copy)
    IDX = tg.cached_index(n_index, V)
ev = tg.load_eval().astype(np.int64)
index_bytes = sum(a.nbytes for a in IDX)
model = Head(V, d, L, T, M_, IDX, 0, bool(int(A["prior"])))
core_named = [(n, p) for n, p in model.named_parameters() if ".blocks." in n or ".nf." in n]
dense = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(dense, lr=A["lr"], betas=(0.9, 0.98), weight_decay=0.01)
steps = int(A["tokens"] / (BS * T)); warm = min(500, steps // 10)
lr_at = lambda s: A["lr"] * (s + 1) / warm if s < warm else A["lr"] * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))

TD = None                                                     # teacher rows aligned with the gradient slice
if W_ > 0:
    ttag = pt.tag_of(A["teacher"], "train", n_grad, "story", A["k"])
    tmeta = json.load(open(os.path.join(pt.OUT, ttag + ".json")))
    assert tmeta["positions"] == gb - ga and tmeta["stream_offset"] == ga, "teacher file does not match the gradient slice"
    TD = pt.open_teacher(ttag)
    assert not np.isnan(np.asarray(TD["lpt"])[GPOS if DEDUP else slice(0, N_USE)]).any(), "teacher scoring of the gradient slice is incomplete"
TE = None                                                     # teacher rows aligned with ev[1:]
etag = pt.tag_of(A["teacher"], "eval", 0, "story", A["k"])
if os.path.exists(pt.paths(etag)["ids"]):
    TE = pt.open_teacher(etag)
    assert len(TE["lpt"]) == len(ev) - 1 and not np.isnan(np.asarray(TE["lpt"])).any()


def windows(arr, starts):
    """x, y [len(starts), T] (int64 tensors) for windows of a numpy array or tensor starting at `starts`."""
    w = torch.from_numpy(np.stack([np.asarray(arr[s:s + T + 1]) for s in starts]).astype(np.int64))
    return w[:, :-1].contiguous(), w[:, 1:].contiguous()


def teacher_rows(D, firsts, pos=None):
    """teacher rows for the targets of windows whose first TARGET has index f (f = s+1 in the gradient data, f = s
    for the evaluation stream, whose rows are aligned with ev[1:]). pos: row number of every gradient token when
    the gradient data is a subset of the scored slice (dedup=1)."""
    rows = [slice(f, f + T) if pos is None else pos[f:f + T] for f in firsts]
    ids = torch.from_numpy(np.stack([D["ids"][r] for r in rows]).astype(np.int64))
    p = torch.from_numpy(np.stack([D["p"][r] for r in rows]).astype(np.float32))
    rem = torch.from_numpy(np.stack([D["rem"][r] for r in rows]).astype(np.float32))
    return ids, p, rem


# evaluation stories: bytes, and the duplicate flags of the contamination notice (dup: verbatim in the raw train file;
# near: same first 120 normalised characters as a train story). Headline numbers are on the stories with dup = 0.
EV_BYTES = np.array([len(s_.encode("utf-8")) for s_ in json.load(open(os.path.join(ROOT, "data", "tinystories", "eval_stories.json")))])
STORY_OF = tg.eval_story_of(ev)
assert len(EV_BYTES) == STORY_OF.max() + 1 and int(EV_BYTES.sum()) == NBYTES
FLAGS = os.path.join(ROOT, "results", "tinystories_eval_v1_flags.json")
SUBSETS = {"all_stories_contaminated": np.ones(len(EV_BYTES), dtype=bool)}
if os.path.exists(FLAGS):
    fl = json.load(open(FLAGS))
    dup_, near_ = np.array(fl["dup"], dtype=bool), np.array(fl["near"], dtype=bool)
    SUBSETS.update(clean=~dup_, strict=~dup_ & ~near_, in_train_file=dup_)
    assert int(EV_BYTES[~dup_].sum()) == fl["bytes_clean"] and int(EV_BYTES[~dup_ & ~near_].sum()) == fl["bytes_strict"]


@torch.no_grad()
def evaluate(arr, limit=0, EB=8):
    model.eval()
    arr_t = torch.from_numpy(arr[:limit] if limit else arr)
    n = len(arr_t) - 1                                        # targets arr[1:], n of them
    half = T // 2
    starts = list(range(0, n - T + 1, half))
    covered = starts[-1] + T
    lo_of = {s: (0 if s == 0 else half) for s in starts}
    if covered < n:                                           # tail: one more window, only the uncovered positions scored
        starts.append(n - T); lo_of[n - T] = covered - (n - T)
    full = not limit
    kd = full and TE is not None
    O = np.zeros((8, n))                                      # lp, exact tok, head tok, in list, p_esc, needs tail, KL, CE check
    for b in range(0, len(starts), EB):
        st = starts[b:b + EB]
        x, y = windows(arr_t, st)
        lp, in_sl, pesc, ht, et, need = model.logp(x, y)
        res = [lp.double(), et.double(), ht.double(), in_sl.double(), pesc.double(), need.double()]
        if kd:
            ti, tp, trm = teacher_rows(TE, st)
            cand, feat, lev = dl.shortlists(model, x)
            N = x.numel()
            lq, _ = dl.logq(model, model.lm.hidden(x).reshape(N, -1), cand.view(N, M_), feat.view(N, M_), lev.view(N, M_),
                            torch.cat([y.reshape(N, 1), ti.view(N, -1)], 1), dense=True)
            res += [dl.kd_terms(lq[:, 1:], tp.view(N, -1), trm.view(N)).view(len(st), T).double(), -lq[:, 0].view(len(st), T).double()]
        for i, s in enumerate(st):
            lo = lo_of[s]
            for j, r in enumerate(res):
                O[j, s + lo:s + T] = r[i, lo:].numpy()
    model.train()
    pt._trim()                                                # return the evaluation buffers to the system
    if limit:
        return {"bits_per_token_all": float(-O[0].mean() / math.log(2))}
    tgt, prev = arr[1:], arr[:-1]
    unk = tgt == 1
    lp = O[0] - unk * tg.unk_extra_bits(V) * math.log(2)      # UNK target: spread over the unseen GPT-2 tokens
    R_ = tc.split_bits(lp, tgt, SEP, NBYTES, prev)
    is_sep = tgt == SEP
    rest = ~is_sep & ~((prev == SEP) & ~is_sep)               # story tokens 2.. : the positions 06b scores
    R_.update(unk_targets=int(unk.sum()), unk_extra_bits_each=tg.unk_extra_bits(V),
              bits_per_byte_excl_first_token_without_unk_charge=float(-O[0][rest].sum() / math.log(2) / NBYTES),
              tokens_2_onward=int(rest.sum()),
              top1_acc_exact_greedy_tokens_2_onward=float((O[1] == tgt)[rest].mean()),
              top1_acc_head_only_greedy_tokens_2_onward=float((O[2] == tgt)[rest].mean()),
              top1_acc_exact_greedy_content=float((O[1] == tgt)[~is_sep].mean()),
              true_token_in_shortlist=float(O[3].mean()), true_token_in_shortlist_tokens_2_onward=float(O[3][rest].mean()),
              mean_p_escape=float(O[4].mean()), frac_positions_greedy_needs_tail=float(O[5].mean()),
              bytes_per_content_token=NBYTES / int((~is_sep).sum()))
    bits = -lp / math.log(2)
    first = (prev == SEP) & ~is_sep
    if TE is not None:
        t1 = np.asarray(TE["ids"][:, 0]).astype(np.int64)
        tb = -np.asarray(TE["lpt"]).astype(np.float64) / math.log(2)
    R_["subsets"] = {}
    for name, ms in SUBSETS.items():                          # the same pass, restricted to the stories of the subset
        S = ms[STORY_OF]; r = rest & S; nb = int(EV_BYTES[ms].sum())
        Q = {"stories": int(ms.sum()), "utf8_bytes": nb, "tokens_2_onward": int(r.sum()),
             "bits_per_byte": float(bits[r].sum() / nb), "bits_per_token": float(bits[r].mean()),
             "top1_exact_greedy": float((O[1] == tgt)[r].mean()), "top1_head_only_greedy": float((O[2] == tgt)[r].mean()),
             "bits_per_byte_everything_charged": float(bits[S].sum() / nb),
             "mean_bits_first_token": float(bits[first & S].mean()), "mean_bits_end_of_story": float(bits[is_sep & S].mean()),
             "true_token_in_shortlist": float(O[3][r].mean()), "greedy_needs_tail": float(O[5][r].mean()),
             "mean_p_escape": float(O[4][r].mean()), "unk_targets": int((unk & r).sum()),
             "bytes_per_content_token": nb / int((~is_sep & S).sum())}
        if TE is not None:
            Q.update(teacher_bits_per_byte=float(tb[r].sum() / nb), teacher_bits_per_token=float(tb[r].mean()),
                     teacher_top1=float((t1 == tgt)[r].mean()), student_greedy_equals_teacher_greedy=float((O[1] == t1)[r].mean()),
                     kl_teacher_student_bits=float(O[6][r].mean() / math.log(2)))
        R_["subsets"][name] = Q
    if TE is not None:
        R_["teacher"] = {"model": A["teacher"], "teacher_bits_per_token_2_onward": float(tb[rest].mean()),
                         "teacher_top1_acc_tokens_2_onward": float((t1 == tgt)[rest].mean()),
                         "student_greedy_equals_teacher_greedy_tokens_2_onward": float((O[1] == t1)[rest].mean()),
                         "student_head_only_greedy_equals_teacher_greedy_tokens_2_onward": float((O[2] == t1)[rest].mean()),
                         "student_greedy_equals_teacher_greedy_all": float((O[1] == t1).mean()),
                         "both_correct_tokens_2_onward": float(((O[1] == tgt) & (t1 == tgt))[rest].mean()),
                         "kl_teacher_student_bits_tokens_2_onward": float(O[6][rest].mean() / math.log(2)),
                         "kl_teacher_student_bits_all": float(O[6].mean() / math.log(2)),
                         "max_abs_diff_logp_distill_code_vs_head_logp": float(np.abs(O[7] + O[0]).max())}
    return R_


n_core = sum(p.numel() for _, p in core_named)
n_total = sum(p.numel() for p in model.parameters() if p.requires_grad)
R = {"name": NAME, "args": A, "vocab": V, "tokenizer": "GPT-2 BPE, compact ids (06h)", "core_params": int(n_core),
     "total_trainable_params": int(n_total), "embedding_params": int(V * d + T * d), "shortlist_index_bytes": int(index_bytes),
     "index_tokens": n_index, "gradient_slice": [int(ga), int(gb)], "gradient_train_tokens_available": int(len(train_t)),
     "steps": steps, "threads": torch.get_num_threads(), "madds_per_token_core": int(L * 12 * d * d),
     "madds_per_token_full_softmax": int(V * d), "madds_per_token_head": int((M_ + 1) * d), "curve": [],
     "data": ("duplicate-free: index = first occurrences among the stories of train[:a]; gradient = stories of train[a:b] "
              "whose text occurs nowhere earlier in the train file (experiments/p6_dedup.py)") if DEDUP else
             "RAW stream (index slice has repeated stories; 11% of the gradient stories also occur in the index slice): superseded"}
out_path = os.path.join(ROOT, "results", f"p6_{NAME}.json")
ckpt = os.path.join(ROOT, "data", "ckpt", f"p6_{NAME}.pt")
print(NAME, "V", V, "core", n_core, "total", n_total, "steps", steps, "slice", ga, gb, flush=True)
if int(A["eval_only"]):
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    if os.path.exists(out_path):
        old = json.load(open(out_path))
        R["curve"] = old.get("curve", [])
        for k in ("train_seconds", "train_cpu_seconds", "step0", "restarts"):
            if k in old:
                R[k] = old[k]
    R["note"] = "final metrics recomputed from the saved checkpoint with eval_only=1"
    steps = 0
resume = os.path.join(ROOT, "data", "ckpt", f"p6_{NAME}.resume.pt")
if steps and os.path.exists(out_path) and "eval" in json.load(open(out_path)):
    print("already finished:", out_path); sys.exit(0)
start, el0, cpu0, RS = 0, 0.0, 0.0, None
if steps and os.path.exists(resume):                          # continue a run that was cut off (container restarts happen)
    RS = torch.load(resume, map_location="cpu", weights_only=False)
    model.load_state_dict(RS["model"]); opt.load_state_dict(RS["opt"])
    start, el0, cpu0 = RS["step"], RS["seconds"], RS["cpu_seconds"]
    R["curve"], R["step0"], R["restarts"] = RS["curve"], RS["step0"], RS["restarts"] + 1
    print("resumed at step", start, "after", round(el0), "s; restart number", R["restarts"], flush=True)
if steps and RS is None:                                      # leak check (M17): UNTRAINED model, gradient windows vs held-out
    g0 = torch.Generator().manual_seed(int(A["seed"]) + 12345)
    with torch.no_grad():
        x0, y0 = windows(train_t, [int(i) for i in torch.randint(0, len(train_t) - T - 1, (128,), generator=g0)])
        lp0 = torch.cat([model.logp(x0[i:i + 16], y0[i:i + 16])[0] for i in range(0, 128, 16)])
    R["step0"] = {"train_bits_128_windows_all_positions": float(-lp0.mean() / math.log(2)),
                  "train_bits_128_windows_second_half": float(-lp0[:, T // 2:].mean() / math.log(2)),
                  "eval_first40k_bits": evaluate(ev, 40000)["bits_per_token_all"],
                  "eval_last40k_bits": evaluate(ev[-40000:], 40000)["bits_per_token_all"]}
    print("untrained model:", R["step0"], flush=True)
t0 = time.time() - el0; c0 = time.process_time() - cpu0; g = torch.Generator().manual_seed(int(A["seed"]))
run = run_ce = run_kl = 0.0
if RS is not None:
    g.set_state(RS["generator"]); run, run_ce, run_kl = RS["run"]


def save_resume(step):
    os.makedirs(os.path.dirname(resume), exist_ok=True)
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "generator": g.get_state(),
                "run": (run, run_ce, run_kl), "curve": R["curve"], "step0": R.get("step0"), "restarts": R.get("restarts", 0),
                "seconds": time.time() - t0, "cpu_seconds": time.process_time() - c0}, resume + ".tmp")
    os.replace(resume + ".tmp", resume)


for s in range(start, steps):
    for gr in opt.param_groups:
        gr["lr"] = lr_at(s)
    ix = torch.randint(0, len(train_t) - T - 1, (BS,), generator=g)
    x, y = windows(train_t, [int(i) for i in ix])
    targs = teacher_rows(TD, [int(i) + 1 for i in ix], GPOS) if TD is not None else (None, None, None)
    opt.zero_grad(set_to_none=True)
    loss, ce, kl = dl.loss_backward(model, x, y, W_, *targs, chunk=int(A["chunk"]), mode=A["kd"])
    torch.nn.utils.clip_grad_norm_(dense, 1.0)
    opt.step()
    f = 1.0 if s == 0 else 0.02
    run, run_ce, run_kl = (1 - f) * run + f * loss, (1 - f) * run_ce + f * ce, (1 - f) * run_kl + f * kl
    if s % 250 == 0 or s == steps - 1:
        el = time.time() - t0
        row = {"step": s, "tokens": (s + 1) * BS * T, "train_loss_bits": run / math.log(2), "train_ce_bits": run_ce / math.log(2),
               "train_kl_bits": run_kl / math.log(2), "seconds": el}
        if s % 1000 == 0 or s == steps - 1:
            row["eval_first40k_bits"] = evaluate(ev, 40000)["bits_per_token_all"]     # progress only, not used for any choice
        R["curve"].append(row)
        print(row, f"{(s + 1) * BS * T / max(el, 1e-9):.0f} tok/s", flush=True)
        json.dump(R, open(out_path, "w"), indent=1)
    if s % 200 == 199:
        save_resume(s + 1)                                    # the state after step s: the run continues from here if cut off
    if s % 1000 == 999:
        os.makedirs(os.path.dirname(ckpt), exist_ok=True)
        torch.save(model.state_dict(), ckpt)                  # so a run cut short by the deadline can still be evaluated
if steps:
    R["train_seconds"] = time.time() - t0; R["train_cpu_seconds"] = time.process_time() - c0
    os.makedirs(os.path.dirname(ckpt), exist_ok=True)
    torch.save(model.state_dict(), ckpt)
    save_resume(steps)                                        # a restart during the final evaluation only repeats the evaluation
    json.dump(R, open(out_path, "w"), indent=1)
R["machine"] = A["machine"]
R["prior_scale_a"] = float(model.a.item()); R["prior_offsets_by_context_order_0_to_3"] = model.off.tolist()
t1 = time.time()
E = evaluate(ev)
E["expected_output_madds_exact_greedy"] = (M_ + 1) * d + E["frac_positions_greedy_needs_tail"] * V * d
E["full_softmax_madds"] = V * d
R["eval"] = E; R["eval_seconds"] = time.time() - t1
print("eval", json.dumps(E, indent=1), flush=True)
json.dump(R, open(out_path, "w"), indent=1)
