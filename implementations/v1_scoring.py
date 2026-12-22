"""Worker v1 (anomaly AN5): the two scoring protocols of the TinyStories pipeline as functions, with per-token
metadata, so that the same model can be scored on any slice of any stream under either protocol.

EVALUATION protocol (experiments/06d_tinystories_escape.py::evaluate): windows of T tokens with stride T/2 over a
contiguous stream, only the second half of each window is charged (every charged token has >= T/2 + 1 tokens of
context inside its window), except the first window, which is charged in full; a last window covers the tail.
TRAINING protocol (the training loop of 06d / 04g): windows of T tokens at given start positions, EVERY position
charged; position p of a window has p + 1 tokens of context.

eval_plan(n_targets, T)            -> starts, lo        windows of the evaluation protocol
tokens_since_sep(stream, sep)      -> for every index j: j - (index of the last separator before j), -1 if none
score_windows(model, arr, starts)  -> dict of [n_windows, T] arrays for an escape_lm.Head (log-probability, list
                                      membership, P(ESC), top-1, tail needed, longest matched context, ...)
score_stream(model, arr, skip=0)   -> the evaluation protocol on a contiguous stream: one value per target arr[1:]
ema(losses, decay)                 -> the running average printed by the training loop
telescope(named_values)            -> consecutive differences of a chain of numbers, with the check that they sum
                                      to last - first
"""
import numpy as np


def eval_plan(n_targets, T):
    """Windows of the evaluation protocol for targets 0..n_targets-1 (target j is the token after input j).
    Window s covers targets s..s+T-1 and charges offsets lo..T-1. Every target is charged exactly once."""
    assert n_targets >= T, "the stream must hold at least one window"
    half = T // 2
    starts = list(range(0, n_targets - T + 1, half))
    lo = [0 if s == 0 else half for s in starts]
    covered = starts[-1] + T
    if covered < n_targets:                                  # tail: one more window, only the uncovered targets charged
        starts.append(n_targets - T)
        lo.append(covered - (n_targets - T))
    return np.asarray(starts, dtype=np.int64), np.asarray(lo, dtype=np.int64)


def tokens_since_sep(stream, sep_id):
    """out[j] = j - i where i is the largest index < j with stream[i] == sep_id (1 = first token of a story);
    -1 where no separator precedes j in the array."""
    stream = np.asarray(stream)
    idx = np.arange(len(stream), dtype=np.int64)
    last = np.maximum.accumulate(np.where(stream == sep_id, idx, -1))      # last separator at an index <= j
    prev = np.concatenate([[-1], last[:-1]])                               # last separator at an index < j
    return np.where(prev >= 0, idx - prev, -1)


def ema(losses, decay=0.98):
    """run = loss_0, then run = decay * run + (1 - decay) * loss_s: the 'train_bits' average of the training loops."""
    out = np.empty(len(losses), dtype=np.float64)
    run = 0.0
    for s, x in enumerate(losses):
        run = float(x) if s == 0 else decay * run + (1 - decay) * float(x)
        out[s] = run
    return out


def telescope(named_values):
    """named_values: list of (name, value). Returns [{from, to, difference}], and asserts the differences sum to
    first - last (a decomposition of the gap between the first and the last number of the chain)."""
    steps = [{"from": a[0], "to": b[0], "difference": float(a[1] - b[1])} for a, b in zip(named_values[:-1], named_values[1:])]
    total = float(named_values[0][1] - named_values[-1][1])
    assert abs(sum(s["difference"] for s in steps) - total) < 1e-9
    return steps, total


def score_windows(model, arr, starts, bs=128, with_index_stats=True):
    """model: escape_lm.Head (eval mode is the caller's business); arr: 1-D int64 torch tensor; starts: window starts.
    Returns float32/bool arrays of shape [len(starts), T]; element [i, p] belongs to target arr[starts[i] + p + 1],
    which is predicted from arr[starts[i] : starts[i] + p + 1] (p + 1 tokens of context)."""
    import torch
    from escape_lm import batch_shortlists
    T = model.lm.pos.num_embeddings
    n = len(starts)
    out = {"lp": np.zeros((n, T), dtype=np.float32), "in_list": np.zeros((n, T), dtype=bool), "p_esc": np.zeros((n, T), dtype=np.float32),
           "top1": np.zeros((n, T), dtype=bool), "need_tail": np.zeros((n, T), dtype=bool)}
    if with_index_stats:
        out["longest_context"] = np.zeros((n, T), dtype=np.int8)       # 3, 2, 1 = tokens of context matched in the index; 0 = none
        out["level_of_true"] = np.full((n, T), -1, dtype=np.int8)      # context length under which the true token was listed; -1 = not listed
    with torch.no_grad():
        for b in range(0, n, bs):
            st = [int(s) for s in starts[b:b + bs]]
            x = torch.stack([arr[s:s + T] for s in st]); y = torch.stack([arr[s + 1:s + T + 1] for s in st])
            lp, in_sl, pesc, _, et, need = model.logp(x, y)
            sl = slice(b, b + len(st))
            out["lp"][sl] = lp.numpy(); out["in_list"][sl] = in_sl.numpy(); out["p_esc"][sl] = pesc.numpy()
            out["top1"][sl] = (et == y).numpy(); out["need_tail"][sl] = need.numpy()
            if with_index_stats:
                cand, _, lev = batch_shortlists(x.numpy(), model.m, model.V, *model.IDX)
                out["longest_context"][sl] = lev[:, :, 0]
                hit = cand == y.numpy()[..., None]
                out["level_of_true"][sl] = np.where(hit.any(-1), np.take_along_axis(lev, hit.argmax(-1)[..., None], -1)[..., 0], -1)
    return out


def score_stream(model, arr, skip=0, bs=128, with_index_stats=True):
    """Evaluation protocol of 06d on the contiguous stream arr (1-D int64 torch tensor): every target arr[1:] once.
    Returns 1-D arrays over the targets arr[1 + skip:], plus 'window_pos' (offset p of the target inside the window
    that charged it; p + 1 = tokens of context). skip > 0 drops the first targets (use skip >= T/2 with that many
    extra leading tokens so that no charged token has a short context)."""
    T = model.lm.pos.num_embeddings
    n = len(arr) - 1
    starts, lo = eval_plan(n, T)
    W = score_windows(model, arr, starts, bs, with_index_stats)
    out = {k: np.zeros(n, dtype=v.dtype) for k, v in W.items()}
    out["window_pos"] = np.zeros(n, dtype=np.int16)
    for i, (s, l) in enumerate(zip(starts, lo)):
        for k, v in W.items():
            out[k][s + l:s + T] = v[i, l:]
        out["window_pos"][s + l:s + T] = np.arange(l, T)
    return {k: v[skip:] for k, v in out.items()}
