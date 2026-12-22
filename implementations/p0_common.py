"""Helpers of worker p0 (clean TinyStories re-baseline): per-story grouping of per-token scores.

A token stream is  SEP story SEP story ... SEP ; targets are stream[1:] ; the separator that ends a story belongs to
that story. Every group result divides by the UTF-8 bytes of ALL text of the stories of the group (as
tinystories_common.split_bits does for the whole set), so group numbers are directly comparable with the dense
models' per-story numbers (experiments/p0_dense_eval.py).
"""
import json, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P0 = os.path.join(ROOT, "data", "p0")
TOK = os.path.join(ROOT, "data", "tok")


def evalsets():
    return json.load(open(os.path.join(P0, "evalsets.json")))


def streams():
    """{"clean": stream, "old": stream} as int64 arrays (clean 8k BPE)."""
    return {"clean": np.load(os.path.join(TOK, "ts_bpe8k_eval.npy")).astype(np.int64),
            "old": np.load(os.path.join(TOK, "ts_bpe8k_evalold.npy")).astype(np.int64)}


def story_of_target(arr, sep):
    """story number of every target arr[1:] (the closing separator counts to the story it ends)."""
    return np.cumsum(arr[:-1] == sep) - 1


def group_masks(E):
    """name -> boolean mask over the stories of each evaluation set."""
    c, o = E["clean"], E["old"]
    M = {"clean": {"all": np.ones(len(c), bool), "strict_flag0": np.array([not e["neardup_flag"] for e in c]),
                   "neardup_flag1": np.array([bool(e["neardup_flag"]) for e in c])},
         "old": {"all": np.ones(len(o), bool), "in_train": np.array([e["group"] != "not_in_train" for e in o]),
                 "not_in_train": np.array([e["group"] == "not_in_train" for e in o])}}
    for g in ("index", "gradient", "straddle", "unused"):
        M["old"]["in_train_copy_in_" + g] = np.array([e["group"] == g for e in o])
    return M


def group_bits(arr, sep, lp_nat, story_bytes, mask, extra=None):
    """arr: stream; lp_nat: natural-log probability of every target arr[1:]; story_bytes: UTF-8 bytes per story;
    mask: boolean over stories. extra: dict name -> per-target array, averaged over the targets named in AVG."""
    tg, prev = arr[1:], arr[:-1]
    st = story_of_target(arr, sep)
    assert st.max() + 1 == len(story_bytes) == len(mask), (st.max() + 1, len(story_bytes), len(mask))
    sel = np.asarray(mask)[st]
    if not sel.any():
        return {"stories": 0}
    bits = -np.asarray(lp_nat, dtype=np.float64) / np.log(2)
    is_sep = tg == sep
    first = (prev == sep) & ~is_sep
    rest = ~is_sep & ~first
    nb = float(np.asarray(story_bytes)[np.asarray(mask)].sum())
    R = {"stories": int(np.asarray(mask).sum()), "utf8_bytes": int(nb), "tokens_scored": int(sel.sum()),
         "content_tokens": int((sel & ~is_sep).sum()), "bytes_per_content_token": nb / float((sel & ~is_sep).sum()),
         "bits_per_byte_excl_first_token": float(bits[sel & rest].sum() / nb),
         "bits_per_byte_content": float(bits[sel & ~is_sep].sum() / nb),
         "bits_per_byte_incl_end_of_story": float(bits[sel].sum() / nb),
         "bits_per_token_excl_first_token": float(bits[sel & rest].mean()),
         "bits_per_token_content": float(bits[sel & ~is_sep].mean()),
         "mean_bits_first_token_of_story": float(bits[sel & first].mean()),
         "mean_bits_end_of_story_token": float(bits[sel & is_sep].mean())}
    for k, v in (extra or {}).items():
        v = np.asarray(v, dtype=np.float64)
        R[k + "_tokens_2on"] = float(v[sel & rest].mean())      # the tokens the dense models are scored on
        R[k + "_content"] = float(v[sel & ~is_sep].mean())
        R[k + "_all"] = float(v[sel].mean())
    return R


def all_groups(E, arrs, sep, lp, extra=None):
    """lp, extra: {"clean": ..., "old": ...} per-target arrays -> nested group results."""
    M = group_masks(E)
    out = {}
    for s in ("clean", "old"):
        sb = np.array([e["bytes"] for e in E[s]])
        out[s] = {g: group_bits(arrs[s], sep, lp[s], sb, m, None if extra is None else {k: v[s] for k, v in extra.items()})
                  for g, m in M[s].items()}
    return out
