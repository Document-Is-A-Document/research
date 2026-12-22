"""Helpers for TinyStories in the published models' tokenisation with compacted ids ("gpt2c", made by
experiments/06h_tinystories_gpt2tok.py). Worker p6. Mirrors tinystories_common.py (which stays 8k-BPE only).

Streams: train = story SEP story SEP ...,  eval = SEP story SEP ... SEP;  compact id 0 = SEP (<|endoftext|>),
1 = UNK (evaluation tokens that never occur in the train file), 2.. = GPT-2 tokens by descending train frequency.
Split of the train stream (M17, no overlap):  index = train[:n_index];  gradient slice = whole stories after it.
"""
import json, os, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOK = os.path.join(ROOT, "data", "tok")
GPT2_VOCAB = 50257
GPT2_EOT, GPT2_NL = 50256, 198          # "<|endoftext|>", "\n"


def info():
    return json.load(open(os.path.join(ROOT, "results", "exp06h_tinystories_gpt2tok.json")))


def cmap():
    """int32 [Vc]: compact id -> GPT-2 id (cmap[0] = 50256, cmap[1] = -1 for UNK)."""
    return np.load(os.path.join(TOK, "ts_gpt2c_map.npy"))


def train_stream():
    return np.load(os.path.join(TOK, "ts_gpt2c_train.npy"), mmap_mode="r")


def load_eval():
    return np.load(os.path.join(TOK, "ts_gpt2c_eval.npy"))


def grad_slice(n_index, n_grad, tr=None):
    """(a, b): the gradient slice train[a:b] = the whole stories (each followed by its SEP) that lie inside
    train[n_index : n_index + n_grad]. train[a-1] == SEP and train[b-1] == SEP, so the slice starts at the first
    token of a story and ends with a separator. a >= n_index: disjoint from the index tokens train[:n_index]."""
    tr = train_stream() if tr is None else tr
    n_index, n_grad = int(n_index), int(n_grad)
    assert n_index >= 1 and n_index + n_grad <= len(tr)
    a = n_index
    while tr[a - 1] != 0:
        a += 1
    b = n_index + n_grad
    while tr[b - 1] != 0:
        b -= 1
    assert b > a
    return a, b


def story_bounds(seg):
    """seg = story SEP story SEP ... (ends with SEP). Returns (start, length) of every story, lengths exclude SEP."""
    seps = np.flatnonzero(np.asarray(seg) == 0)
    assert len(seps) and seps[-1] == len(seg) - 1
    starts = np.r_[0, seps[:-1] + 1]
    return starts.astype(np.int64), (seps - starts).astype(np.int64)


def _cached(d, make_tokens, V, label):
    from escape_lm import build_index
    if not os.path.exists(os.path.join(d, "done")):
        t0 = time.time()
        IDX = build_index(np.ascontiguousarray(make_tokens()), V)
        os.makedirs(d, exist_ok=True)
        for i, a in enumerate(IDX):
            np.save(os.path.join(d, f"a{i}.npy"), a)
        open(os.path.join(d, "done"), "w").write(str(len(IDX)))
        print("index built", label, "tokens", round(time.time() - t0), "s", round(sum(a.nbytes for a in IDX) / 1e9, 3), "GB", flush=True)
        del IDX
    n = int(open(os.path.join(d, "done")).read())
    return [np.load(os.path.join(d, f"a{i}.npy"), mmap_mode="r").view(np.ndarray) for i in range(n)]


def cached_index(n_index, V):
    """escape_lm.build_index over train[:n_index] of the gpt2c stream, cached as one .npy per array in
    data/idx/ts_gpt2c_succ4_<n>/ and returned memory-mapped (read-only), so that several processes share one copy."""
    return _cached(os.path.join(ROOT, "data", "idx", f"ts_gpt2c_succ4_{int(n_index)}"),
                   lambda: train_stream()[:int(n_index)], V, n_index)


def dedup_paths(a, b):
    """files written by experiments/p6_dedup.py for the gradient slice [a, b)."""
    return (os.path.join(TOK, f"ts_gpt2c_dedup_index_{int(a)}.npy"), os.path.join(TOK, f"ts_gpt2c_dedup_gradpos_{int(a)}_{int(b)}.npy"))


def cached_index_dedup(a, V):
    """the same index over the duplicate-free index stories of train[:a] (experiments/p6_dedup.py)."""
    return _cached(os.path.join(ROOT, "data", "idx", f"ts_gpt2c_succ4_dedup_{int(a)}"),
                   lambda: np.load(dedup_paths(a, 0)[0]), V, f"dedup {a}")


def eval_story_of(ev):
    """ev = SEP story SEP ... SEP. For every target ev[1:], the number (0-based) of the story it belongs to
    (a story's tokens and the separator that ends it)."""
    ev = np.asarray(ev)
    return np.cumsum(ev[:-1] == 0) - 1


def unk_extra_bits(V):
    """An evaluation token outside the compact vocabulary is scored as P(UNK) spread uniformly over the GPT-2
    tokens that never occur in the train file: -log2 P(UNK) + log2(number of such tokens)."""
    return float(np.log2(GPT2_VOCAB - (V - 1)))          # V-1 = SEP + the used tokens (UNK itself is not a GPT-2 token)
