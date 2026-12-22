"""Q1f (worker q1): duplicate stories in the RAW TinyStories token stream that the Q1 runs use (data contamination notice
of experiments/tasks/COMMON.md), measured at the token level in this container.

  python experiments/q1f_dups.py [n_index=2e8 n_grad=6e7 n_held=1.5e6]
A story = the tokens between two separators of data/tok/ts_bpe8k_train.npy. Two stories are the same if their token
sequences are identical (the tokenizer is deterministic, so identical text gives identical tokens; the parent's flags
also collapse whitespace and case, a slightly wider definition).
Out: results/q1_dups.json
       evaluation stories with an identical story in the train stream / in the index slice (to check the parent's flags,
       results/tinystories_eval_v1_flags.json), gradient-slice and held-out stories that also occur in the index slice
     data/q1/held_flags_<n_index>_<n_grad>_<n_held>.npy   int8 per TARGET of the held-out slice used by q1a_train.py:
       0 = story not in the index slice ("novel"), 1 = story occurs in the index slice, 2 = story cut by a chunk edge
"""
import hashlib, json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tinystories_common as tc  # noqa: E402

A = dict(n_index=2e8, n_grad=6e7, n_held=1.5e6)
for kv_ in sys.argv[1:]:
    k, v = kv_.split("=", 1)
    A[k] = float(v)
n_index, n_grad, n_held = int(A["n_index"]), int(A["n_grad"]), int(A["n_held"])
inf = tc.info()
SEP = inf["sep_id"]
t0 = time.time()
tr = np.load(os.path.join(tc.TOK, "ts_bpe8k_train.npy"), mmap_mode="r")
N = len(tr)
ends = np.flatnonzero(np.asarray(tr) == SEP)                 # the separator that closes each story
starts = np.r_[0, ends[:-1] + 1]
h = lambda a: hashlib.blake2b(np.ascontiguousarray(a).tobytes(), digest_size=12).digest()
trm = np.asarray(tr)
keys = [h(trm[a:b]) for a, b in zip(starts, ends)]
first_end = {}                                               # story -> end position of its first copy
for k, e in zip(keys, ends):
    if k not in first_end:
        first_end[k] = int(e)
in_index = {k for k, e in first_end.items() if e < n_index}  # stories with a complete copy inside the index slice
R = {"args": A, "train_stories": int(len(keys)), "distinct_train_stories": int(len(first_end)),
     "train_stories_repeating_an_earlier_one": float(1 - len(first_end) / len(keys))}

# ---- evaluation stories (the parent's flags are per story, in order) ----------------------------------------------
ev = tc.load_eval().astype(np.uint16)
es = np.flatnonzero(ev == SEP)
ek = [h(ev[a + 1:b]) for a, b in zip(es[:-1], es[1:])]
tok_dup = np.array([k in first_end for k in ek]); tok_idx = np.array([k in in_index for k in ek])
flags = json.load(open(os.path.join(ROOT, "results", "tinystories_eval_v1_flags.json")))
pdup, pnear = np.array(flags["dup"]), np.array(flags["near"])
elen = np.diff(es) - 1
R["eval"] = {"stories": int(len(ek)), "identical_token_story_in_train": int(tok_dup.sum()), "of_which_copy_in_index_slice": int(tok_idx.sum()),
             "parent_flag_dup": int(pdup.sum()), "token_identical_but_not_flagged": int((tok_dup & (pdup == 0)).sum()),
             "flagged_but_not_token_identical": int((~tok_dup & (pdup == 1)).sum()),
             "share_of_eval_tokens_in_stories_with_copy_in_index": float(elen[tok_idx].sum() / elen.sum()),
             "clean_stories": int((pdup == 0).sum()), "strict_stories": int(((pdup == 0) & (pnear == 0)).sum())}


def slice_stats(lo, hi):
    sel = (starts >= lo) & (ends < hi)
    kk = [keys[i] for i in np.flatnonzero(sel)]
    d = np.array([k in in_index for k in kk])
    ln = (ends - starts)[sel]
    return {"stories": int(sel.sum()), "stories_also_in_index_slice": float(d.mean()), "tokens_in_such_stories": float(ln[d].sum() / ln.sum())}


R["gradient_slice"] = slice_stats(n_index, n_index + n_grad)

# ---- held-out chunks of q1a_train.py --------------------------------------------------------------------------------
CH = 100_000
nch = max(1, n_held // CH); h0 = n_index + n_grad; stride = (N - h0 - CH) // max(1, nch - 1) if nch > 1 else 0
flag_tok = np.full(nch * CH, 2, dtype=np.int8)               # per token of the concatenated held-out array
for c in range(nch):
    lo = h0 + c * stride
    seg = trm[lo:lo + CH]
    sp = np.flatnonzero(seg == SEP)
    for a, b in zip(sp[:-1], sp[1:]):                        # complete stories inside the chunk: tokens a+1 .. b (b = its separator)
        flag_tok[c * CH + a + 1:c * CH + b + 1] = 1 if h(seg[a + 1:b]) in in_index else 0
flag_tgt = flag_tok[1:]                                      # target i of the scored stream is token i + 1
os.makedirs(os.path.join(ROOT, "data", "q1"), exist_ok=True)
np.save(os.path.join(ROOT, "data", "q1", f"held_flags_{n_index}_{n_grad}_{n_held}.npy"), flag_tgt)
R["held_out_slice"] = {"targets": int(len(flag_tgt)), "share_novel": float((flag_tgt == 0).mean()), "share_story_in_index_slice": float((flag_tgt == 1).mean()),
                       "share_cut_by_chunk_edge": float((flag_tgt == 2).mean())}
R["seconds"] = time.time() - t0
json.dump(R, open(os.path.join(ROOT, "results", "q1_dups.json"), "w"), indent=1)
print(json.dumps(R, indent=1))
