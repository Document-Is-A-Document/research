"""Data access for the context-mixing experiments (worker n7): WikiText-103 (8k BPE, M17 split) and TinyStories
(clean 8k BPE streams of experiments/setup_tinystories.sh).

  load(data, ...) -> dict(V, index (tokens the index is built from), grad (gradient tokens, disjoint, later in the
                     stream), evals {name: int64 stream}, bytes_per_token / eval bytes, tag)
Evaluation windows are those of experiments/04g_escape_softmax.py and 06d_tinystories_escape.py: windows of T tokens,
stride T/2, the second half scored (the whole first window), so every model is scored on the same tokens with the
same amount of context.
"""
import json, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOK = os.path.join(ROOT, "data", "tok")


def load(data, index_frac=0.8, grad_from=-1.0, n_index=200_000_000, n_grad=60_000_000, need_index=True):
    if data == "wt103":
        info = json.load(open(os.path.join(ROOT, "results", "exp04a_tokenize_bpe8k.json")))
        train = np.load(os.path.join(TOK, "wt103_bpe8k_train.npy"), mmap_mode="r")
        ni = int(len(train) * index_frac)
        ng = int(len(train) * (grad_from if grad_from >= 0 else index_frac))
        assert ng >= ni, "gradient data must not overlap the index"
        return {"V": info["vocab"], "index": np.ascontiguousarray(train[:ni]) if need_index else None,
                "grad": np.ascontiguousarray(train[ng:]).astype(np.int64), "n_index": ni, "grad_start": ng,
                "evals": {s: np.load(os.path.join(TOK, f"wt103_bpe8k_{s}.npy")).astype(np.int64) for s in ("validation", "test")},
                "bytes_per_token": {s: info["splits"][s]["bytes_per_token"] for s in ("validation", "test")},
                "train_len": int(len(train)), "tag": f"wt103_f{index_frac:g}"}
    assert data == "ts", data
    info = json.load(open(os.path.join(ROOT, "results", "exp06_tinystories_data.json")))
    train = np.load(os.path.join(TOK, "ts_bpe8k_train.npy"), mmap_mode="r")
    assert n_index + n_grad <= len(train), f"train stream has only {len(train)} tokens"
    return {"V": info["vocab"], "index": np.ascontiguousarray(train[:n_index]) if need_index else None,
            "grad": np.ascontiguousarray(train[n_index:n_index + n_grad]).astype(np.int64), "n_index": n_index, "grad_start": n_index,
            "evals": {"eval": np.load(os.path.join(TOK, "ts_bpe8k_eval.npy")).astype(np.int64)}, "info": info,
            "train_len": int(len(train)), "tag": f"ts_n{n_index}"}


def eval_windows(n, T):
    """(starts, score_from) groups reproducing 04g's evaluate(): window s covers arr[s : s + T + 1]; scored positions are
    all of the first window and the second half of the others. Returns [(starts array, score_from), ...] and the number
    of scored targets; target k (in order) is arr[k + 1]."""
    half = T // 2
    starts = np.arange(0, n - T - 1, half, dtype=np.int64)
    return [(starts[:1], 0), (starts[1:], half)], int(T + (len(starts) - 1) * half)


def index_dir(tag, N):
    return os.path.join(ROOT, "data", "idx_n7", f"{tag}_o{N}")
