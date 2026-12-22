"""p6: duplicate-free index and gradient slices of the RAW gpt2c stream (data contamination notice of 2026-12-22).

The raw TinyStories train file repeats stories (15% of them repeat an earlier story) and contains 602 of the 1,891
evaluation stories. Consequences for a model that keeps counts of train[:n_index] and takes gradient steps on the
stories after it: (a) evaluation stories that are in the train file are memorised by the index: handled by scoring
only the stories with dup = 0 (results/tinystories_eval_v1_flags.json); (b) gradient stories that also occur in the
index slice give the count features their own targets during training (the leak of M17, for part of the data):
handled HERE by dropping them.
Same story identity as experiments/06a0_tinystories_dedup.py: strip, collapse whitespace runs, lower-case, exact match.

  python experiments/p6_dedup.py [n_index=2e8 n_grad=2e7]
The j-th story of the raw train file is the j-th story of the gpt2c stream (06h keeps file order). With (a, b) =
tinystories_gpt2c.grad_slice(n_index, n_grad):
  index stories    = the stories of stream[:a] that are the FIRST occurrence of their text
  gradient stories = the stories of stream[a:b] whose text occurs nowhere earlier in the file
                     (not in the index slice, not earlier in the gradient slice)
Out: data/tok/ts_gpt2c_dedup_index_<a>.npy      uint16 stream of the index stories (story SEP story SEP ...)
     data/tok/ts_gpt2c_dedup_gradpos_<a>_<b>.npy int32: positions (relative to a) of the tokens of the kept gradient
                                                 stories, in order (each story with its SEP); teacher rows are
                                                 addressed with the same positions
     results/p6_dedup.json                       counts, and a re-computation of the evaluation flags
Needs the raw (not de-duplicated) train and validation files, which is what this container has.
"""
import hashlib, json, os, re, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tinystories_gpt2c as tg  # noqa: E402

D = os.path.join(ROOT, "data", "tinystories")
SEP = "<|endoftext|>"
WS = re.compile(r"\s+")


def stories(path, chunk=1 << 26):
    rem = ""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        while True:
            buf = f.read(chunk)
            if not buf:
                break
            parts = (rem + buf).split(SEP)
            rem = parts.pop()
            for p in parts:
                p = p.strip()
                if p:
                    yield p
    rem = rem.strip()
    if rem:
        yield rem


def key(s, n=None):
    """64-bit key of the normalised story (or of its first n normalised characters)."""
    t = WS.sub(" ", s).lower()
    return int.from_bytes(hashlib.blake2b((t[:n] if n else t).encode("utf-8"), digest_size=8).digest(), "little")


def first_occurrence_flags(keys):
    """keys in file order -> bool array: True where the key has not occurred before."""
    seen, out = set(), np.zeros(len(keys), dtype=bool)
    for j, k in enumerate(keys):
        if k not in seen:
            seen.add(k); out[j] = True
    return out


def token_mask(lens, keep):
    """bool per token of 'story SEP story SEP ...': True for the tokens of the kept stories and their separators."""
    return np.repeat(np.asarray(keep, dtype=bool), np.asarray(lens) + 1)


if __name__ == "__main__":
    A = dict(n_index=2e8, n_grad=2e7)
    for kv in sys.argv[1:]:
        k, v = kv.split("=", 1)
        A[k] = float(v)
    t0 = time.time()
    tr = tg.train_stream()
    a, b = tg.grad_slice(A["n_index"], A["n_grad"], tr)
    head = tr[:b]                                             # memory-mapped
    seps = np.concatenate([i + np.flatnonzero(head[i:i + 20_000_000] == 0) for i in range(0, b, 20_000_000)])   # separator after story j
    n_st = len(seps); n_idx_st = int(np.searchsorted(seps, a))   # stories 0..n_idx_st-1 end before a
    assert seps[n_idx_st - 1] == a - 1 and seps[-1] == b - 1
    keys, full, pref = [], set(), set()
    for j, s in enumerate(stories(os.path.join(D, "TinyStories-train.txt"))):
        k = key(s)
        if j < n_st:
            keys.append(k)
        full.add(k); pref.add(key(s, 120))
    n_train = j + 1
    assert tg.info()["train"]["stories"] == n_train, "this script needs the RAW train file the stream was made from"
    first = first_occurrence_flags(keys)
    starts = np.r_[0, seps[:-1] + 1]; lens = seps - starts
    in_index = set(keys[:n_idx_st])
    g_first = first[n_idx_st:]
    g_in_index = np.array([k in in_index for k in keys[n_idx_st:]])
    # ---- duplicate-free index stream ---------------------------------------------------------------------------
    idx_tok = np.asarray(head[:a])[token_mask(lens[:n_idx_st], first[:n_idx_st])]
    np.save(os.path.join(tg.TOK, f"ts_gpt2c_dedup_index_{a}.npy"), idx_tok)
    # ---- duplicate-free gradient positions (relative to a) -----------------------------------------------------
    gpos = np.flatnonzero(token_mask(lens[n_idx_st:], g_first))
    assert len(gpos) == 0 or (gpos[-1] < b - a and np.asarray(head[a:b])[gpos[-1]] == 0)
    np.save(os.path.join(tg.TOK, f"ts_gpt2c_dedup_gradpos_{a}_{b}.npy"), gpos.astype(np.int32))
    gl = lens[n_idx_st:] + 1
    R = {"story_identity": "strip, collapse whitespace runs to one space, lower-case; exact match (as 06a0)",
         "stream": "raw gpt2c stream of 06h", "slice": [int(a), int(b)], "train_stories_in_file": n_train,
         "index_slice": {"tokens": int(a), "stories": n_idx_st, "stories_kept_first_occurrence": int(first[:n_idx_st].sum()),
                         "repeated_stories_removed": int((~first[:n_idx_st]).sum()), "tokens_kept": int(len(idx_tok))},
         "gradient_slice": {"tokens": int(b - a), "stories": int(n_st - n_idx_st),
                            "stories_also_in_index_slice": int(g_in_index.sum()), "tokens_of_those": int(gl[g_in_index].sum()),
                            "stories_repeating_an_earlier_gradient_story_only": int((~g_first & ~g_in_index).sum()),
                            "stories_kept": int(g_first.sum()), "tokens_kept": int(len(gpos)),
                            "fraction_of_stories_also_in_index_slice": float(g_in_index.mean())}}
    # ---- the evaluation flags, recomputed (must equal results/tinystories_eval_v1_flags.json) ------------------
    ev = json.load(open(os.path.join(D, "eval_stories.json")))
    dup = [int(key(s) in full) for s in ev]; near = [int(key(s, 120) in pref) for s in ev]
    ref = json.load(open(os.path.join(ROOT, "results", "tinystories_eval_v1_flags.json")))
    idx_keys = set(k for k, f in zip(keys[:n_idx_st], first[:n_idx_st]))
    grad_keys = set(k for k, f in zip(keys[n_idx_st:], g_first) if f)
    R["evaluation_set"] = {"stories": len(ev), "dup": int(sum(dup)), "near_among_non_dup": int(sum(n_ for d_, n_ in zip(dup, near) if not d_)),
                           "flags_equal_to_results_tinystories_eval_v1_flags": bool(dup == ref["dup"] and near == ref["near"]),
                           "dup_stories_in_index_slice": int(sum(key(s) in idx_keys for s in ev)),
                           "dup_stories_in_kept_gradient_stories": int(sum(key(s) in grad_keys for s in ev)),
                           "clean_stories_in_index_or_gradient": int(sum((key(s) in idx_keys or key(s) in grad_keys) and not d_ for s, d_ in zip(ev, dup)))}
    R["seconds"] = time.time() - t0
    json.dump(R, open(os.path.join(ROOT, "results", "p6_dedup.json"), "w"), indent=1)
    print(json.dumps(R, indent=1))
