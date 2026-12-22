"""Task q6: a gradient stream without the M17 leak that the repeated stories of TinyStories-train.txt cause.

The standard split (index = train tokens [0, 2e8), gradient = [2e8, 2.6e8)) puts 11% of the gradient-part stories
verbatim into the index part.  This script writes the gradient-part stories that are NOT a copy of any earlier story of
the train file (so: no copy in the index part, no repeat inside the gradient part), in file order, as one token stream
"story SEP story SEP ...".
  python experiments/q6_clean_split.py
Out: data/q6/ts_grad_clean.npy, results/q6_clean_split.json
"""
import hashlib, json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEP = "<|endoftext|>"
N_INDEX, N_GRAD_END = 200_000_000, 260_000_000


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


tr = np.load(os.path.join(ROOT, "data", "tok", "ts_bpe8k_train.npy"), mmap_mode="r")
sep = json.load(open(os.path.join(ROOT, "results", "exp06_tinystories_data.json")))["sep_id"]
head = np.asarray(tr[:N_GRAD_END])
ends = np.flatnonzero(head == sep)                            # ends[k] = position of the SEP that closes story k
starts = np.r_[0, ends[:-1] + 1]
k0 = int(np.searchsorted(starts, N_INDEX))                    # first story that starts inside the gradient part
k1 = len(ends)                                                # stories k0 .. k1-1 lie wholly inside [2e8, 2.6e8)
seen, keep, n_copy_index, n_copy_grad = set(), [], 0, 0
for k, s in enumerate(stories(os.path.join(ROOT, "data", "tinystories", "TinyStories-train.txt"))):
    if k >= k1:
        break
    h = hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest()
    if k < k0:
        seen.add(h)
        continue
    if h in seen:
        n_copy_grad += 1                                      # copy of an index-part story or of an earlier gradient story
    else:
        keep.append(k)
    seen.add(h)
keep = np.asarray(keep)
out = np.concatenate([head[starts[k]:ends[k] + 1] for k in keep])
os.makedirs(os.path.join(ROOT, "data", "q6"), exist_ok=True)
np.save(os.path.join(ROOT, "data", "q6", "ts_grad_clean.npy"), out)
R = {"gradient_part_stories": int(k1 - k0), "kept": int(len(keep)), "removed_as_copies_of_an_earlier_train_story": int(n_copy_grad),
     "gradient_part_tokens": int(ends[k1 - 1] + 1 - starts[k0]), "kept_tokens": int(len(out)),
     "first_story": k0, "last_story": k1 - 1}
print(R)
json.dump(R, open(os.path.join(ROOT, "results", "q6_clean_split.json"), "w"), indent=1)
