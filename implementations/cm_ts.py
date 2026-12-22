"""TinyStories evaluation groups for the context-mixing experiments (worker n7), with the conventions of the clean
reference table (worker p0, implementations/p0_common.py on its branch): the stream is SEP story SEP story ... SEP,
targets are stream[1:], the separator that ends a story belongs to that story, and a group's bits/byte divides by the
UTF-8 bytes of ALL text of the stories of the group.
  strict subset = the evaluation stories whose flag in data/tinystories/valid_clean_neardup_flags.json is 0
  (flag 1: the story shares its first 120 normalised characters with a train story; the evaluation stories are the
  first entries of that file, in order).
"""
import json, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def story_bytes():
    ev = json.load(open(os.path.join(ROOT, "data", "tinystories", "eval_stories.json")))
    return np.array([len(s.encode("utf-8")) for s in ev], dtype=np.int64)


def group(c, arr, n, sep, mask, sb, BITS):
    """c: dict of per-target arrays (lp nat, in_head, exact_ok, head_ok, need_tail, ...), n targets arr[1 : 1 + n];
    mask: bool per story; sb: bytes per story."""
    tg, prev = arr[1:1 + n], arr[:n]
    st = np.cumsum(prev == sep) - 1
    assert st.max() + 1 == len(sb) == len(mask), (int(st.max()) + 1, len(sb), len(mask))
    sel = np.asarray(mask)[st]
    bits = -np.asarray(c["lp"], dtype=np.float64) * BITS
    is_sep = tg == sep
    first = (prev == sep) & ~is_sep
    rest = ~is_sep & ~first
    nb = float(sb[np.asarray(mask)].sum())
    r = sel & rest
    R = {"stories": int(np.asarray(mask).sum()), "utf8_bytes": int(nb), "tokens_scored": int(sel.sum()),
         "content_tokens": int((sel & ~is_sep).sum()), "bytes_per_content_token": nb / float((sel & ~is_sep).sum()),
         "bits_per_byte_excl_first_token": float(bits[r].sum() / nb),
         "bits_per_byte_content": float(bits[sel & ~is_sep].sum() / nb),
         "bits_per_byte_incl_end_of_story": float(bits[sel].sum() / nb),
         "bits_per_token_excl_first_token": float(bits[r].mean()),
         "bits_per_token_all": float(bits[sel].mean()),
         "top1_acc_exact_greedy_tokens_2on": float(c["exact_ok"][r].mean()),
         "top1_acc_head_only_tokens_2on": float(c["head_ok"][r].mean()),
         "true_token_in_head_tokens_2on": float(c["in_head"][r].mean()),
         "frac_positions_tail_compared_tokens_2on": float(c["need_tail"][r].mean())}
    return R


def groups(c, arr, n, sep, BITS):
    """{"all": ..., "strict": ...} (strict only if the flag file exists)."""
    sb = story_bytes()
    out = {"all": group(c, arr, n, sep, np.ones(len(sb), dtype=bool), sb, BITS)}
    fp = os.path.join(ROOT, "data", "tinystories", "valid_clean_neardup_flags.json")
    if os.path.exists(fp):
        flags = np.array(json.load(open(fp))[:len(sb)])
        out["strict"] = group(c, arr, n, sep, flags == 0, sb, BITS)
        out["near_duplicates_flag1"] = group(c, arr, n, sep, flags != 0, sb, BITS)
    return out
