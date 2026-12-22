"""Shared helpers of worker b1 (lookup-table core, IDEAS_ROUND3 N9).

shared_index(n_index, V)   the successor index of tinystories_common.cached_index as copy-on-write memory maps of
                           one .npy file per array (data/idx/b1_succ4_<n>_a<i>.npy), so that several training
                           processes share ONE copy in the page cache instead of 0.85 GB each. Same values.
grad_slice(n_index, n_grad) the gradient slice train[n_index : n_index+n_grad] as a uint16 memory map (no copy).
dev_stream(start, n)       a development slice of the train stream BEYOND the index and gradient slices
                           (train[start : start+n+1]); used for every choice made in this task, never the evaluation set.
clean_strict(arr, sep, lp) bits/byte on all clean evaluation stories and on the strict subset (no near-duplicate
                           of a train story), with worker p0's grouping code (implementations/p0_common.group_bits).
fast_logp(model, x, y)     log P(y) of escape_lm.Head.logp, same value and gradient, about 1.5x cheaper to train with.

  python implementations/b1_common.py prepare [n_index=2e8]     converts the cached index once (run before training jobs)
"""
import json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tinystories_common as tc  # noqa: E402
import p0_common as pc  # noqa: E402

N_ARR = 11


def _base(n_index):
    return os.path.join(ROOT, "data", "idx", f"b1_succ4_{n_index}")


def prepare_index(n_index, V):
    base = _base(n_index)
    if all(os.path.exists(f"{base}_a{i}.npy") for i in range(N_ARR)):
        return
    IDX = tc.cached_index(n_index, V)
    assert len(IDX) == N_ARR
    for i, a in enumerate(IDX):
        np.save(f"{base}_a{i}.tmp.npy", a)
        os.replace(f"{base}_a{i}.tmp.npy", f"{base}_a{i}.npy")


def shared_index(n_index, V):
    prepare_index(n_index, V)
    base = _base(n_index)
    # mode "c": private copy-on-write mapping; nothing writes, so the pages stay shared between processes
    return [np.asarray(np.load(f"{base}_a{i}.npy", mmap_mode="c")) for i in range(N_ARR)]


def train_stream():
    return np.load(os.path.join(tc.TOK, "ts_bpe8k_train.npy"), mmap_mode="r")


def grad_slice(n_index, n_grad):
    tr = train_stream()
    assert n_index + n_grad <= len(tr), f"train stream has only {len(tr)} tokens"
    return tr[n_index:n_index + n_grad]


def dev_stream(start, n):
    tr = train_stream()
    assert start + n + 1 <= len(tr)
    return np.ascontiguousarray(tr[start:start + n + 1]).astype(np.int64)


def eval_groups():
    """(UTF-8 bytes per evaluation story, {"all": mask, "strict": mask})."""
    D = os.path.join(ROOT, "data", "tinystories")
    ev = json.load(open(os.path.join(D, "eval_stories.json")))
    flags = json.load(open(os.path.join(D, "valid_clean_neardup_flags.json")))[:len(ev)]
    assert len(flags) == len(ev)
    sb = np.array([len(s.encode("utf-8")) for s in ev])
    return sb, {"all": np.ones(len(ev), bool), "strict": np.array([not f for f in flags])}


def clean_strict(arr, sep, lp_nat, extra=None):
    sb, M = eval_groups()
    return {g: pc.group_bits(arr, sep, lp_nat, sb, m, extra) for g, m in M.items()}


def fast_logp(model, x, y):
    """log P(y) of escape_lm.Head.logp (first return value): the SAME function and the same gradient
    (tests/test_lookup_lm.py), computed without the full-vocabulary product where it is not needed. The head's candidate
    scores come from the candidates' embedding rows; the tail (product with the whole embedding and a log-softmax over
    the vocabulary) is evaluated only at the positions whose target is outside the short list (about 8% of the
    positions on TinyStories). Measured at d=256, one thread, batch 64 x 128: 2.6 s per step against 3.9 s."""
    import torch
    from escape_lm import batch_shortlists
    cand, feat, lev = batch_shortlists(model._cpu_tokens(x), model.m, model.V, *model.IDX)
    cand, feat, lev = torch.from_numpy(cand), torch.from_numpy(feat), torch.from_numpy(lev)
    h = model.lm.hidden(x)
    E = model.lm.emb.weight
    zc = torch.einsum("btmd,btd->btm", E[cand], h) + model.a * feat + model.off[lev]
    head = torch.log_softmax(torch.cat([zc, model.esc(h)], -1), -1)
    hit = cand == y[..., None]
    in_sl = hit.any(-1)
    lp = (head[..., :model.m] * hit).sum(-1)
    out = ~in_sl
    z = (h[out] @ E.t()).scatter(1, cand[out], float("-inf"))
    lt = torch.log_softmax(z, -1).gather(1, y[out][:, None])[:, 0]
    return lp.masked_scatter(out, head[..., model.m][out] + lt)


def score_stream(model, arr, T, eval_bs=32, limit=0):
    """per-token natural-log probabilities of arr[1:] under an escape_lm.Head (the windowing of 06d.evaluate:
    windows of T, stride T/2, second half scored; every token after the first once). Returns (lp, arr used)."""
    import torch
    was = model.training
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
    out = np.zeros(n)
    with torch.no_grad():
        for b in range(0, len(starts), eval_bs):
            st = starts[b:b + eval_bs]
            x = torch.stack([arr[s:s + T] for s in st]); y = torch.stack([arr[s + 1:s + T + 1] for s in st])
            lp = model.logp(x, y)[0].double()
            for i, s in enumerate(st):
                lo = lo_of[s]
                out[s + lo:s + T] = lp[i, lo:].numpy()
    model.train(was)
    return out, arr.numpy()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "prepare":
        n = int(float(sys.argv[2].split("=")[1])) if len(sys.argv) > 2 else 200_000_000
        prepare_index(n, tc.info()["vocab"])
        print("index arrays ready:", _base(n))
