"""Shared helpers for the TinyStories experiments (EXP-06, worker w7): data split, cached successor index.

Token stream (experiments/06a_tinystories_data.py):  train = story SEP story SEP ...,  eval = SEP story SEP ... SEP.
Split of the train stream, WITHOUT overlap (M17: the index must not contain gradient-training positions):
    index    = train[:n_index]
    gradient = train[n_index : n_index + n_grad]
"""
import json, os, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOK = os.path.join(ROOT, "data", "tok")


def info():
    return json.load(open(os.path.join(ROOT, "results", "exp06_tinystories_data.json")))


def load_train(n_index, n_grad=0):
    tr = np.load(os.path.join(TOK, "ts_bpe8k_train.npy"), mmap_mode="r")
    assert n_index + n_grad <= len(tr), f"train stream has only {len(tr)} tokens"
    idx = np.ascontiguousarray(tr[:n_index]) if n_index else None
    grad = np.ascontiguousarray(tr[n_index:n_index + n_grad]) if n_grad else None
    return idx, grad


def load_eval():
    return np.load(os.path.join(TOK, "ts_bpe8k_eval.npy"))


def cached_index(n_index, V):
    """escape_lm.build_index over train[:n_index], cached in data/idx/ (git-ignored)."""
    from escape_lm import build_index
    p = os.path.join(ROOT, "data", "idx", f"ts_bpe8k_succ4_{n_index}.npz")
    if os.path.exists(p):
        z = np.load(p)
        return [z[f"a{i}"] for i in range(len(z.files))]
    t0 = time.time()
    idx, _ = load_train(n_index)
    IDX = build_index(idx, V)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    np.savez(p, **{f"a{i}": a for i, a in enumerate(IDX)})
    print("index built", n_index, "tokens", round(time.time() - t0), "s", round(sum(a.nbytes for a in IDX) / 1e9, 3), "GB", flush=True)
    return IDX


def split_bits(lp_nat, targets, sep_id, nbytes, prev=None):
    """lp_nat: natural-log probability of every eval token after the leading SEP; targets: those tokens; prev: the
    token before each target (to find the first token of each story). Returns bits/byte under three conventions
    (all divided by the UTF-8 bytes of ALL story text):
      content            every story token charged, end-of-story separators not
      incl_end_of_story  everything charged
      excl_first_token   story tokens 2.. only (the convention used for the published dense models in 06b)."""
    bits = -np.asarray(lp_nat, dtype=np.float64) / np.log(2)
    is_sep = np.asarray(targets) == sep_id
    R = {"tokens_scored": int(len(bits)), "content_tokens": int((~is_sep).sum()), "end_of_story_tokens": int(is_sep.sum()),
         "bits_per_token_all": float(bits.mean()), "bits_per_token_content": float(bits[~is_sep].mean()),
         "mean_bits_end_of_story_token": float(bits[is_sep].mean()),
         "bits_per_byte_content": float(bits[~is_sep].sum() / nbytes),
         "bits_per_byte_incl_end_of_story": float(bits.sum() / nbytes), "utf8_bytes": int(nbytes)}
    if prev is not None:
        first = (np.asarray(prev) == sep_id) & ~is_sep
        rest = ~is_sep & ~first
        R.update(first_tokens=int(first.sum()), mean_bits_first_token_of_story=float(bits[first].mean()),
                 bits_per_token_excl_first_token=float(bits[rest].mean()),
                 bits_per_byte_excl_first_token=float(bits[rest].sum() / nbytes))
    return R


# ---- worker p3 additions (backward compatible: nothing above is changed) ----

def load_slice(start, n):
    """train[start : start+n] as an in-memory array (e.g. a fixed gradient slice at the end of the stream)."""
    tr = np.load(os.path.join(TOK, "ts_bpe8k_train.npy"), mmap_mode="r")
    assert 0 <= start and start + n <= len(tr), f"train stream has only {len(tr)} tokens"
    return np.ascontiguousarray(tr[start:start + n])


def train_len():
    return len(np.load(os.path.join(TOK, "ts_bpe8k_train.npy"), mmap_mode="r"))


def lean_index_path(n_index, order=4):
    return os.path.join(ROOT, "data", "idx", f"ts_bpe8k_succ{order}lean_{n_index}.npz")


def cached_index_lean(n_index, V, order=4, threads=4, chunk=1 << 23):
    """lean_index.build_index_lean over train[:n_index] (order 4: same arrays as cached_index; order 5: 14 arrays),
    cached in data/idx/ (git-ignored)."""
    from lean_index import build_index_lean
    p = lean_index_path(n_index, order)
    if os.path.exists(p):
        z = np.load(p)
        return [z[f"a{i}"] for i in range(len(z.files))]
    t0 = time.time()
    IDX = build_index_lean(load_slice(0, n_index), V, order, chunk, threads)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    np.savez(p, **{f"a{i}": a for i, a in enumerate(IDX)})
    print("lean index built", n_index, "tokens order", order, round(time.time() - t0), "s", round(sum(a.nbytes for a in IDX) / 1e9, 3), "GB", flush=True)
    return IDX


def per_story(targets, prev, sep_id, cols):
    """Per-story sums over story tokens 2.. (the convention of the tables: first token and end marker not charged).
    targets/prev as in split_bits; cols: dict name -> per-token array. Returns dict name -> list (one value per story),
    plus 'n' = number of charged tokens per story. Story i = the i-th story of the evaluation stream."""
    targets, prev = np.asarray(targets), np.asarray(prev)
    is_sep = targets == sep_id
    story = np.cumsum(np.r_[0, is_sep[:-1]])                 # story index of every target (its end marker included)
    rest = ~is_sep & ~(prev == sep_id)
    ns = int(story[-1]) + 1
    out = {"n": np.bincount(story[rest], minlength=ns).tolist()}
    for k, v in cols.items():
        out[k] = np.bincount(story[rest], weights=np.asarray(v, dtype=np.float64)[rest], minlength=ns).tolist()
    return out
