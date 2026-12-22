"""Worker v1, item 3 (anomaly AN5): why is the running training loss above the evaluation loss on TinyStories?

  python experiments/v1_an5_gap.py NAME [slice_tokens=1e6] [last_batches=1000] [fresh_windows=8000] [threads=4] [bs=64]
In : data/ckpt/ts_<NAME>.pt, results/exp06_ts_<NAME>.json (a 06d run with steplog=1),
     data/dump/exp06_ts_<NAME>_steplog.npz (per-step, per-position training loss and batch window starts)
Out: results/v1_an5_gap_<NAME>.json

The FINAL model is scored, with implementations/v1_scoring.py, on
  EVALUATION protocol (windows of T, stride T/2, second half charged: every charged token has >= T/2 + 1 tokens of
  context in its window; exactly 06d's evaluate):
     (a) the evaluation stories (all, and the strict subset without near-duplicates of train stories)
     (b) held-out parts of the TRAIN stream: right after the gradient slice, and the end of the stream
     (c) parts of the gradient slice itself (its first and its last slice_tokens), split into tokens that some
         training window covered and tokens no training window covered
     (-) a part of the index slice (control: text the count index contains)
  TRAINING protocol (random windows of T tokens, every position charged):
     (d) the windows of the last `last_batches` training batches (exactly the windows the optimiser saw)
     fresh random windows of the gradient slice, of the held-out train stream, and of the evaluation stream.
and the numbers the training run itself printed are recomputed from the step log (running average with decay 0.98,
plain mean over the last batches), so the gap "running training loss at the end minus evaluation loss" is written
as a chain of differences, each of which changes ONE thing:
     weights still moving / averaging -> short-context positions -> windows the optimiser saw vs fresh windows ->
     gradient slice vs later train text -> train text vs evaluation stories.
Per-slice extras: story-start tokens, end-of-story separators, loss by position in the window and by position in
the story, the index's coverage (true token in the 64-candidate list, a 3-token context found, P(ESC)), and the
share of tokens inside 32-token spans that occur verbatim in the index slice (implementations/overlap_mask.py).
Standard errors: standard deviation of the means of blocks of 2,000 consecutive tokens (or of 16 windows) / sqrt(blocks).
Hardware-independent (probabilities only).
"""
import json, math, os, sys, time
import numpy as np
import torch
import torch.nn as nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tinystories_common as tc  # noqa: E402
import v1_scoring as vs  # noqa: E402
from escape_lm import Head  # noqa: E402
from overlap_mask import overlap_mask  # noqa: E402

NAME = sys.argv[1]
A = dict(slice_tokens=1e6, last_batches=1000, fresh_windows=8000, threads=4, bs=64, overlap=1)
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(float(v))
N, NLAST, NFRESH, BSZ = int(A["slice_tokens"]), int(A["last_batches"]), int(A["fresh_windows"]), int(A["bs"])
torch.set_num_threads(int(A["threads"]))
LN2 = math.log(2)
meta = json.load(open(os.path.join(ROOT, "results", f"exp06_ts_{NAME}.json")))
a = meta["args"]
d, L, T, M_, BS, SEED = int(a["d"]), int(a["L"]), int(a["T"]), int(a["m"]), int(a["bs"]), int(a["seed"])
n_index, n_grad = int(a["n_index"]), int(a["n_grad"])
assert not int(a["full"]), "this analysis is for the two-level model"
inf = tc.info()
V, SEP = inf["vocab"], inf["sep_id"]
HALF = T // 2
t_start = time.time()

IDX = tc.cached_index(n_index, V)
model = Head(V, d, L, T, M_, IDX, 0, bool(int(a["prior"])))
model.load_state_dict(torch.load(os.path.join(ROOT, "data", "ckpt", f"ts_{NAME}.pt"), map_location="cpu"))
model.eval()
tr = np.load(os.path.join(tc.TOK, "ts_bpe8k_train.npy"), mmap_mode="r")
NTR = len(tr)
G0, G1 = n_index, n_index + n_grad
assert G1 + N + 1 <= NTR
ev = tc.load_eval().astype(np.int64)
LEAD = 4096                                              # tokens kept to the left of a slice to find story starts

R = {"what": "AN5: decomposition of (running training loss) - (evaluation loss); see experiments/v1_an5_gap.py",
     "run": NAME, "args_of_this_analysis": A, "T": T, "train_stream_tokens": int(NTR), "index_slice": [0, G0], "gradient_slice": [G0, G1],
     "eval_stream_tokens": int(len(ev)),
     "regularisation": {"dropout_modules_in_model": int(sum(isinstance(m, nn.Dropout) for m in model.modules())),
                        "weight_decay": 0.01, "gradient_clip": 1.0,
                        "note": "implementations/tiny_lm.py and escape_lm.py contain no dropout; train() and eval() mode give identical outputs (checked below)"}}

# train() / eval() mode give the same numbers (no dropout, no batch statistics)
xb = torch.from_numpy(np.asarray(tr[G0:G0 + T * 4 + 1]).astype(np.int64))
w_eval = vs.score_windows(model, xb, np.array([0, T, 2 * T]), with_index_stats=False)["lp"]
model.train()
w_train = vs.score_windows(model, xb, np.array([0, T, 2 * T]), with_index_stats=False)["lp"]
model.eval()
R["regularisation"]["max_abs_difference_train_mode_vs_eval_mode_nats"] = float(np.abs(w_eval - w_train).max())


def se_blocks(x, block):
    nb = len(x) // block
    if nb < 2:
        return float("nan")
    m = np.asarray(x[:nb * block], dtype=np.float64).reshape(nb, block).mean(1)
    return float(m.std(ddof=1) / math.sqrt(nb))


def describe(bits, tg, prev, since, wpos, S, sel=None, block=2000):
    """summary of a set of charged tokens. bits: bits per token; tg / prev: target and previous token; since: tokens
    since the last separator (1 = first token of a story, -1 unknown); wpos: offset in the window (context = wpos + 1)."""
    if sel is not None:
        bits, tg, prev, since, wpos = bits[sel], tg[sel], prev[sel], since[sel], wpos[sel]
        S = {k: v[sel] for k, v in S.items()}
    n = len(bits)
    if n == 0:
        return {"tokens": 0}
    is_sep = tg == SEP
    first = (prev == SEP) & ~is_sep
    visible = np.where(since > 0, np.minimum(since, wpos + 1), wpos + 1)     # tokens of the CURRENT story inside the window (incl. its separator)
    out = {"tokens": int(n), "bits_per_token": float(bits.mean()), "standard_error": se_blocks(bits, block),
           "end_of_story_separators": {"share": float(is_sep.mean()), "mean_bits": float(bits[is_sep].mean()) if is_sep.any() else None},
           "first_token_of_story": {"share": float(first.mean()), "mean_bits": float(bits[first].mean()) if first.any() else None},
           "bits_per_token_without_first_tokens_and_separators": float(bits[~is_sep & ~first].mean()),
           "contribution_of_first_tokens_bits": float(bits[first].sum() / n), "contribution_of_separators_bits": float(bits[is_sep].sum() / n),
           "true_token_in_list": float(S["in_list"].mean()), "mean_p_escape": float(S["p_esc"].mean()),
           "top1": float(S["top1"].mean()), "greedy_needs_tail": float(S["need_tail"].mean()),
           "three_token_context_found_in_index": float((S["longest_context"] == 3).mean()),
           "true_token_listed_under_three_token_context": float((S["level_of_true"] == 3).mean()),
           "bits_in_list_positions": float(bits[S["in_list"]].mean()) if S["in_list"].any() else None,
           "bits_out_of_list_positions": float(bits[~S["in_list"]].mean()) if (~S["in_list"]).any() else None}
    edges = [(0, 0), (1, 1), (2, 2), (3, 7), (8, 15), (16, 31), (32, 63), (64, 127)]
    out["by_window_position"] = {f"{lo}-{hi}": {"share": float(((wpos >= lo) & (wpos <= hi)).mean()),
                                                "bits": float(bits[(wpos >= lo) & (wpos <= hi)].mean())}
                                 for lo, hi in edges if ((wpos >= lo) & (wpos <= hi)).any()}
    sedges = [(1, 1), (2, 8), (9, 32), (33, 64), (65, 128), (129, 10 ** 9)]
    out["by_tokens_since_story_start"] = {f"{lo}-{hi if hi < 10 ** 9 else 'inf'}": {"share": float(((since >= lo) & (since <= hi)).mean()),
                                                                                   "bits": float(bits[(since >= lo) & (since <= hi)].mean())}
                                          for lo, hi in sedges if ((since >= lo) & (since <= hi)).any()}
    vedges = [(1, 1), (2, 8), (9, 32), (33, 64), (65, 128)]
    out["by_visible_tokens_of_current_story"] = {f"{lo}-{hi}": {"share": float(((visible >= lo) & (visible <= hi)).mean()),
                                                                "bits": float(bits[(visible >= lo) & (visible <= hi)].mean())}
                                                 for lo, hi in vedges if ((visible >= lo) & (visible <= hi)).any()}
    return out


def stream_slice(lo, n):
    """the evaluation protocol on targets tr[lo : lo + n], every charged token with >= HALF + 1 tokens of context."""
    left = min(lo, LEAD)
    raw = np.asarray(tr[lo - left:lo + n]).astype(np.int64)
    since = vs.tokens_since_sep(raw, SEP)[left:]
    arr = torch.from_numpy(raw[left - HALF - 1:])                       # HALF + 1 leading tokens: inputs before the first target
    S = vs.score_stream(model, arr, skip=HALF, bs=BSZ)
    tg = raw[left:]; prev = raw[left - 1:-1]
    assert len(S["lp"]) == n == len(tg)
    return -S["lp"].astype(np.float64) / LN2, tg, prev, since, S["window_pos"].astype(np.int64), S


def windows(arr_np, starts, base_since=None):
    """the training protocol: every position of the given windows of arr_np charged."""
    arr = torch.from_numpy(np.ascontiguousarray(arr_np).astype(np.int64))
    W = vs.score_windows(model, arr, starts, bs=BSZ)
    idx = starts[:, None] + 1 + np.arange(T)[None]                      # index of each target in arr_np
    tg = arr_np[idx].astype(np.int64); prev = arr_np[idx - 1].astype(np.int64)
    since = base_since[idx] if base_since is not None else np.full(idx.shape, -1)
    wpos = np.broadcast_to(np.arange(T)[None], idx.shape)
    flat = lambda x: np.ascontiguousarray(x).reshape(-1)
    return -flat(W["lp"]).astype(np.float64) / LN2, flat(tg), flat(prev), flat(since), flat(wpos), {k: flat(v) for k, v in W.items()}


def save():
    R["seconds"] = time.time() - t_start
    json.dump(R, open(os.path.join(ROOT, "results", f"v1_an5_gap_{NAME}.json"), "w"), indent=1)


# ---- what the training run recorded ----------------------------------------------------------------------------------
z = np.load(os.path.join(ROOT, "data", "dump", f"exp06_ts_{NAME}_steplog.npz"))
SL_loss, SL_ix = z["pos_loss"].astype(np.float64) / LN2, z["ix"]              # bits; [steps, T], [steps, BS]
steps = len(SL_ix)
g = torch.Generator().manual_seed(SEED)                                       # the sampler of 06d, replayed
replay = torch.stack([torch.randint(0, n_grad - T - 1, (BS,), generator=g) for _ in range(steps)]).numpy()
step_loss = SL_loss.mean(1)
run = vs.ema(step_loss, 0.98)
curve = {r["step"]: r["train_bits"] for r in meta["curve"]}
R["training_record"] = {
    "steps": int(steps), "tokens_trained": int(steps * BS * T), "window_starts_replayed_from_seed_identical_to_log": bool((replay == SL_ix).all()),
    "running_loss_ema098_at_last_step_bits": float(run[-1]),
    "running_loss_printed_by_06d_at_last_step_bits": float(meta["curve"][-1]["train_bits"]),
    "max_abs_difference_recomputed_vs_printed_running_loss": float(max(abs(run[s] - b) for s, b in curve.items())),
    f"mean_loss_last_{NLAST}_steps_bits": float(step_loss[-NLAST:].mean()),
    "standard_error_of_that_mean_over_steps": float(step_loss[-NLAST:].std(ddof=1) / math.sqrt(NLAST)),
    "standard_deviation_of_one_step_loss_bits": float(step_loss[-NLAST:].std(ddof=1)),
    "mean_loss_last_50_steps_bits": float(step_loss[-50:].mean()),
    f"training_time_loss_last_{NLAST}_steps_positions_0_63": float(SL_loss[-NLAST:, :HALF].mean()),
    f"training_time_loss_last_{NLAST}_steps_positions_64_127": float(SL_loss[-NLAST:, HALF:].mean()),
    f"training_time_loss_by_window_position_last_{NLAST}_steps": [float(x) for x in SL_loss[-NLAST:].mean(0)],
    "step_0": {"train_batch_bits": float(step_loss[0]), "positions_0_63": float(SL_loss[0, :HALF].mean()), "positions_64_127": float(SL_loss[0, HALF:].mean()),
               "eval_first40k_bits_printed_by_06d": meta["curve"][0].get("eval_first40k_bits")},
    "last_logged_eval_first40k_bits": [r["eval_first40k_bits"] for r in meta["curve"] if "eval_first40k_bits" in r][-1]}
# which tokens of the gradient slice did a training window cover (as a charged target)?
cov = np.zeros(n_grad + 1, dtype=np.int32)
np.add.at(cov, SL_ix.reshape(-1) + 1, 1); np.add.at(cov, SL_ix.reshape(-1) + 1 + T, -1)
seen_count = np.cumsum(cov)[:n_grad]                                           # times token j of the gradient slice was a charged target
R["training_record"]["share_of_gradient_slice_tokens_charged_at_least_once"] = float((seen_count > 0).mean())
R["training_record"]["mean_times_charged_given_charged"] = float(seen_count[seen_count > 0].mean())
save()
print("training record", {k: v for k, v in R["training_record"].items() if not isinstance(v, (list, dict))}, flush=True)

# ---- evaluation protocol ---------------------------------------------------------------------------------------------
SL = {}
# (a) evaluation stories, exactly as 06d
Sa = vs.score_stream(model, torch.from_numpy(ev), bs=BSZ)
bits_a = -Sa["lp"].astype(np.float64) / LN2
tg_a, prev_a = ev[1:], ev[:-1]
since_a = vs.tokens_since_sep(ev, SEP)[1:]
wpos_a = Sa["window_pos"].astype(np.int64)
SL["a_evaluation_stories"] = describe(bits_a, tg_a, prev_a, since_a, wpos_a, Sa)
R["check_against_06d"] = {"bits_per_token_all_here": float(bits_a.mean()), "bits_per_token_all_06d": meta["eval"]["bits_per_token_all"],
                          "difference": float(bits_a.mean() - meta["eval"]["bits_per_token_all"])}
sb = tc.split_bits(Sa["lp"].astype(np.float64), tg_a, SEP, inf["eval"]["utf8_bytes_story_text"], prev_a)
R["evaluation_set_bits_per_byte_excl_first_token_all_stories"] = sb["bits_per_byte_excl_first_token"]
# strict subset: stories that do not share their first 120 normalised characters with a train story
flags = json.load(open(os.path.join(ROOT, "data", "tinystories", "valid_clean_neardup_flags.json")))
stories = json.load(open(os.path.join(ROOT, "data", "tinystories", "eval_stories.json")))
story = np.cumsum(ev[:-1] == SEP) - 1                                          # story number of every target
n_st = int(story.max()) + 1
assert n_st == len(stories), (n_st, len(stories))
near = np.asarray(flags[:n_st]).astype(bool)
strict_tok = ~near[story]
SL["a_evaluation_stories_strict"] = describe(bits_a, tg_a, prev_a, since_a, wpos_a, Sa, sel=strict_tok)
nbytes = np.array([len(s.encode("utf-8")) for s in stories])
rest = (tg_a != SEP) & (prev_a != SEP)
R["evaluation_set_bits_per_byte_excl_first_token_strict_stories"] = float(bits_a[rest & strict_tok].sum() / nbytes[~near].sum())
R["evaluation_set_stories_all_strict"] = [int(n_st), int((~near).sum())]
save()
print("eval stories", SL["a_evaluation_stories"]["bits_per_token"], "strict", SL["a_evaluation_stories_strict"]["bits_per_token"],
      "bits/byte", R["evaluation_set_bits_per_byte_excl_first_token_all_stories"], R["evaluation_set_bits_per_byte_excl_first_token_strict_stories"], flush=True)

PIECES = {"b_heldout_train_right_after_gradient_slice": G1, "b_heldout_train_end_of_stream": NTR - N,
          "c_gradient_slice_first_part": G0, "c_gradient_slice_last_part": G1 - N, "x_index_slice_part": n_index // 2}
KEEP = {}
for nm, lo in PIECES.items():
    bits, tg, prev, since, wpos, S = stream_slice(lo, N)
    SL[nm] = describe(bits, tg, prev, since, wpos, S)
    SL[nm]["train_stream_range"] = [int(lo), int(lo + N)]
    if nm.startswith("c_"):
        seen = seen_count[lo - G0:lo - G0 + N] > 0
        SL[nm]["tokens_charged_in_training"] = describe(bits, tg, prev, since, wpos, S, sel=seen)
        SL[nm]["tokens_never_charged_in_training"] = describe(bits, tg, prev, since, wpos, S, sel=~seen)
    KEEP[nm] = bits
    R["evaluation_protocol"] = SL
    save()
    print(nm, round(SL[nm]["bits_per_token"], 4), "+-", round(SL[nm]["standard_error"], 4), round(time.time() - t_start), "s", flush=True)

# ---- training protocol -----------------------------------------------------------------------------------------------
TP = {}
grad = np.asarray(tr[G0:G1])
since_g = vs.tokens_since_sep(np.asarray(tr[G0 - LEAD:G1 + 1]).astype(np.int64), SEP)[LEAD:]
rng = torch.Generator().manual_seed(SEED + 12345)


def tp(nm, arr_np, starts, since_arr, block=16 * T):
    bits, tg, prev, since, wpos, S = windows(arr_np, starts, since_arr)
    TP[nm] = {"windows": int(len(starts)), "all_positions": describe(bits, tg, prev, since, wpos, S, block=block),
              "positions_0_63": describe(bits, tg, prev, since, wpos, S, sel=wpos < HALF, block=block // 2),
              "positions_64_127": describe(bits, tg, prev, since, wpos, S, sel=wpos >= HALF, block=block // 2),
              "bits_by_window_position": [float(x) for x in bits.reshape(-1, T).mean(0)]}
    R["training_protocol"] = TP
    save()
    print(nm, {k: round(TP[nm][k]["bits_per_token"], 4) for k in ("all_positions", "positions_0_63", "positions_64_127")}, round(time.time() - t_start), "s", flush=True)
    return bits.reshape(-1, T)


last_starts = SL_ix[-NLAST:].reshape(-1)
B_last = tp("d_windows_of_the_last_training_batches", grad, last_starts, since_g)
# the same windows, step by step: final model against the training-time loss of the step that used them
fin_step = B_last.reshape(NLAST, BS, T).mean((1, 2))
R["training_record"]["correlation_final_model_vs_training_time_step_loss_last_batches"] = float(np.corrcoef(fin_step, step_loss[-NLAST:])[0, 1])
R["training_record"]["final_model_minus_training_time_loss_by_quarter_of_the_last_batches_bits"] = [
    float((fin_step[i:i + NLAST // 4] - step_loss[-NLAST:][i:i + NLAST // 4]).mean()) for i in range(0, NLAST, NLAST // 4)]
fresh_g = torch.randint(0, n_grad - T - 1, (NFRESH,), generator=rng).numpy()
tp("fresh_windows_gradient_slice", grad, fresh_g, since_g)
del grad
held = np.asarray(tr[G1:min(NTR, G1 + n_grad)])
since_h = vs.tokens_since_sep(np.asarray(tr[G1 - LEAD:G1 + len(held)]).astype(np.int64), SEP)[LEAD:]
tp("fresh_windows_heldout_train_after_gradient_slice", held, torch.randint(0, len(held) - T - 1, (NFRESH,), generator=rng).numpy(), since_h)
del held
tp("fresh_windows_evaluation_stream", ev, torch.randint(0, len(ev) - T - 1, (NFRESH,), generator=rng).numpy(), vs.tokens_since_sep(ev, SEP))

# ---- verbatim 32-token spans shared with the index slice ------------------------------------------------------------
if int(A["overlap"]):
    idx_tok = np.asarray(tr[:n_index])
    parts = [("a_evaluation_stories", ev)] + [(nm, np.asarray(tr[lo:lo + N]).astype(np.int64)) for nm, lo in PIECES.items()]
    # one pass over the index slice for all pieces: they are concatenated (a window that straddles two pieces could only
    # match by accident; at most 31 window starts per junction are affected and their flags are cut back to the piece)
    m_all = overlap_mask(idx_tok, np.concatenate([p_ for _, p_ in parts]), n=32)
    OV, off = {}, 0
    for nm, arr_np in parts:
        m = m_all[off:off + len(arr_np)]; off += len(arr_np)
        OV[nm] = {"tokens": int(len(m)), "share_inside_32_token_spans_verbatim_in_index_slice": float(m.mean())}
        b_ = bits_a if nm == "a_evaluation_stories" else KEEP[nm]
        mm = m[1:] if nm == "a_evaluation_stories" else m                  # the evaluation stream's first token is not a target
        OV[nm]["bits_inside_spans"] = float(b_[mm].mean()) if mm.any() else None
        OV[nm]["bits_outside_spans"] = float(b_[~mm].mean()) if (~mm).any() else None
        print("overlap", nm, OV[nm], flush=True)
    R["verbatim_overlap_with_index_slice"] = OV
    del idx_tok

# ---- the chain -------------------------------------------------------------------------------------------------------
c_both = 0.5 * (SL["c_gradient_slice_first_part"]["bits_per_token"] + SL["c_gradient_slice_last_part"]["bits_per_token"])
chain = [("A running training loss printed at the last step (average with decay 0.98 over the last ~50 steps, weights of that time)", float(run[-1])),
         (f"B plain mean of the training-time losses of the last {NLAST} steps", float(step_loss[-NLAST:].mean())),
         (f"C FINAL model on the windows of those {NLAST} batches, every position charged (training protocol)", TP["d_windows_of_the_last_training_batches"]["all_positions"]["bits_per_token"]),
         ("D the same windows, only positions with >= 65 tokens of context (what the evaluation protocol charges)", TP["d_windows_of_the_last_training_batches"]["positions_64_127"]["bits_per_token"]),
         ("E fresh random windows of the gradient slice, positions with >= 65 tokens of context", TP["fresh_windows_gradient_slice"]["positions_64_127"]["bits_per_token"]),
         ("F gradient slice, contiguous text (first + last part), evaluation protocol", c_both),
         ("G held-out train text right after the gradient slice, evaluation protocol", SL["b_heldout_train_right_after_gradient_slice"]["bits_per_token"]),
         ("H evaluation stories, evaluation protocol (the number 06d reports)", SL["a_evaluation_stories"]["bits_per_token"])]
steps_, total = vs.telescope(chain)
meaning = ["averaging window: the last ~50 steps against the last %d" % NLAST,
           "the weights were still moving, and the final model has since trained on these very windows",
           "positions with fewer than 65 tokens of context (half of every training window)",
           "windows the optimiser saw against fresh windows of the same slice (memorisation of seen text)",
           "random windows against contiguous text of the same slice (should be sampling noise)",
           "gradient slice against later train text (how the train stream changes along its length)",
           "train-file text against the evaluation stories (validation file after de-duplication)"]
for s_, m_ in zip(steps_, meaning):
    s_["what_changes"] = m_
R["chain_bits_per_token"] = [{"quantity": n_, "bits_per_token": v_} for n_, v_ in chain]
R["chain_differences"] = steps_
R["gap_running_training_loss_minus_evaluation_loss_bits"] = total
R["cross_check_evaluation_stories_under_training_protocol"] = {
    "all_positions": TP["fresh_windows_evaluation_stream"]["all_positions"]["bits_per_token"],
    "positions_64_127": TP["fresh_windows_evaluation_stream"]["positions_64_127"]["bits_per_token"],
    "evaluation_protocol": SL["a_evaluation_stories"]["bits_per_token"]}
save()
print("\ngap", round(total, 4))
for c in chain:
    print(f"  {c[1]:.4f}  {c[0]}")
for s_ in steps_:
    print(f"  {s_['difference']:+.4f}  {s_['what_changes']}")
print("done", round(time.time() - t_start), "s")
