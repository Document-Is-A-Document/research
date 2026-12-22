"""P0 step 1 and step 5 (data side): the evaluation sets of the clean re-baseline and their story groups.

Run AFTER experiments/setup_tinystories.sh (clean data; the raw files are kept as *.orig.txt).

  python experiments/p0_evalsets.py [n_index=2e8] [n_grad=6e7]

Evaluation sets (each is a list of whole stories, stripped):
  clean  data/tinystories/eval_stories.json as built by 06a from the de-duplicated validation file (first whole
         stories until >= 1.5e6 UTF-8 bytes). Strict subset: stories whose flag in
         data/tinystories/valid_clean_neardup_flags.json is 0 (flag 1 = the story shares its first 120 normalised
         characters with a train story).
  old    the evaluation set worker w7 used: first whole stories of the RAW validation file
         (TinyStories-valid.orig.txt) until >= 1.5e6 UTF-8 bytes. Each story is labelled
           in_train     its normalised text (06a0: strip, collapse whitespace runs, lower-case) equals that of a
                        story of the raw train file, and then WHERE its single remaining copy sits in the clean
                        token stream: "index" (copy lies wholly inside train[:n_index]), "gradient" (wholly inside
                        train[n_index:n_index+n_grad]), "straddle" (crosses a boundary), "unused" (beyond);
           not_in_train otherwise (these stories are also in the clean validation file).
Out:
  data/p0/evalsets.json                 per story: utf-8 bytes, group labels, index into the union list
  data/p0/union_stories.json            union of both sets (each distinct story once): what the dense models score
  data/tok/ts_bpe8k_evalold.npy         old set in the CLEAN 8k BPE:  SEP story SEP story ... SEP
  results/exp06clean_evalsets.json      counts
"""
import hashlib, json, os, re, sys, time
import numpy as np
from tokenizers import Tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "data", "tinystories")
SEP = "<|endoftext|>"
WS = re.compile(r"\s+")
EVAL_BYTES = 1_500_000
A = dict(n_index=2e8, n_grad=6e7)
for kv in sys.argv[1:]:
    k, v = kv.split("=", 1)
    A[k] = float(v)
n_index, n_grad = int(A["n_index"]), int(A["n_grad"])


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


def key(s, n=None):                       # the normalisation of 06a0, verbatim
    t = WS.sub(" ", s).lower()
    if n:
        t = t[:n]
    return hashlib.blake2b(t.encode("utf-8"), digest_size=12).digest()


t0 = time.time()
os.makedirs(os.path.join(ROOT, "data", "p0"), exist_ok=True)
assert os.path.exists(os.path.join(D, ".clean_v1")), "run experiments/setup_tinystories.sh first (clean data)"
clean = json.load(open(os.path.join(D, "eval_stories.json")))
flags_all = json.load(open(os.path.join(D, "valid_clean_neardup_flags.json")))
flags = flags_all[:len(clean)]
# the evaluation stories are the first entries of the clean validation file: verify, do not assume
it = stories(os.path.join(D, "TinyStories-valid.txt"))
for i, s in enumerate(clean):
    assert next(it) == s, f"clean evaluation story {i} is not story {i} of the clean validation file"
old, nb = [], 0
for s in stories(os.path.join(D, "TinyStories-valid.orig.txt")):
    old.append(s); nb += len(s.encode("utf-8"))
    if nb >= EVAL_BYTES:
        break
print("clean", len(clean), "old", len(old), nb, flush=True)

# ---- where does each old story sit in the train file? ------------------------------------------------------
old_keys = {}
for i, s in enumerate(old):
    old_keys.setdefault(key(s), []).append(i)
raw_copies = np.zeros(len(old), dtype=np.int64)            # copies in the RAW train file
for s in stories(os.path.join(D, "TinyStories-train.orig.txt")):
    k = key(s)
    if k in old_keys:
        for i in old_keys[k]:
            raw_copies[i] += 1
print("raw train scanned", round(time.time() - t0), "s", flush=True)
clean_idx = np.full(len(old), -1, dtype=np.int64)          # story number of the copy in the CLEAN train file
n_clean_train = 0
for j, s in enumerate(stories(os.path.join(D, "TinyStories-train.txt"))):
    n_clean_train += 1
    k = key(s)
    if k in old_keys:
        for i in old_keys[k]:
            assert clean_idx[i] < 0, "a story occurs twice in the clean train file"
            clean_idx[i] = j
print("clean train scanned", round(time.time() - t0), "s", flush=True)
assert ((raw_copies > 0) == (clean_idx >= 0)).all(), "raw and clean train disagree on membership"
tr = np.load(os.path.join(ROOT, "data", "tok", "ts_bpe8k_train.npy"), mmap_mode="r")
info = json.load(open(os.path.join(ROOT, "results", "exp06_tinystories_data.json")))
sep_id = info["sep_id"]
ends = np.flatnonzero(np.asarray(tr) == sep_id)            # position of the separator that ends story j
assert len(ends) == n_clean_train == info["train"]["stories"], (len(ends), n_clean_train)
region = []
for i in range(len(old)):
    j = clean_idx[i]
    if j < 0:
        region.append("not_in_train"); continue
    lo = 0 if j == 0 else int(ends[j - 1]) + 1             # first token of the copy
    hi = int(ends[j])                                      # its closing separator (inclusive)
    if hi < n_index:
        region.append("index")
    elif lo >= n_index and hi < n_index + n_grad:
        region.append("gradient")
    elif lo >= n_index + n_grad:
        region.append("unused")
    else:
        region.append("straddle")
clean_pos = {key(s): i for i, s in enumerate(clean)}
assert len(clean_pos) == len(clean), "repeated story inside the clean evaluation set"

# ---- union list, per-story table ---------------------------------------------------------------------------
union, upos = [], {}
def uadd(s):
    k = key(s)
    if k not in upos:
        upos[k] = len(union); union.append(s)
    return upos[k]
E = {"n_index": n_index, "n_grad": n_grad, "clean": [], "old": []}
for i, s in enumerate(clean):
    E["clean"].append({"union": uadd(s), "bytes": len(s.encode("utf-8")), "neardup_flag": int(flags[i])})
for i, s in enumerate(old):
    E["old"].append({"union": uadd(s), "bytes": len(s.encode("utf-8")), "group": region[i],
                     "copies_in_raw_train": int(raw_copies[i]), "clean_train_story": int(clean_idx[i]),
                     "also_in_clean_eval": key(s) in clean_pos})
json.dump(E, open(os.path.join(ROOT, "data", "p0", "evalsets.json"), "w"))
json.dump(union, open(os.path.join(ROOT, "data", "p0", "union_stories.json"), "w"))

# ---- old set in the clean tokenizer ------------------------------------------------------------------------
tk = Tokenizer.from_file(os.path.join(ROOT, "data", "tok", "ts_bpe8k_tokenizer.json"))
out = [np.array([sep_id], dtype=np.uint16)]
for e in tk.encode_batch(old, add_special_tokens=False):
    out.append(np.asarray(e.ids + [sep_id], dtype=np.uint16))
arr = np.concatenate(out)
np.save(os.path.join(ROOT, "data", "tok", "ts_bpe8k_evalold.npy"), arr)
ev = np.load(os.path.join(ROOT, "data", "tok", "ts_bpe8k_eval.npy"))
assert int((ev == sep_id).sum()) == len(clean) + 1 and int((arr == sep_id).sum()) == len(old) + 1


def grp(rows):
    return {"stories": len(rows), "utf8_bytes": int(sum(r["bytes"] for r in rows))}


R = {"n_index": n_index, "n_grad": n_grad, "normalisation": "06a0: strip, collapse whitespace runs to one space, lower-case",
     "clean": {"all": grp(E["clean"]), "strict_flag0": grp([r for r in E["clean"] if not r["neardup_flag"]]),
               "neardup_flag1": grp([r for r in E["clean"] if r["neardup_flag"]]),
               "tokens_incl_separators": int(len(ev)), "content_tokens": int(len(ev) - 1 - len(clean))},
     "old": {"all": grp(E["old"]), "in_train": grp([r for r in E["old"] if r["group"] != "not_in_train"]),
             "not_in_train": grp([r for r in E["old"] if r["group"] == "not_in_train"]),
             "in_train_by_place_of_the_copy_in_the_clean_stream": {g: grp([r for r in E["old"] if r["group"] == g])
                                                                  for g in ("index", "gradient", "straddle", "unused")},
             "in_train_with_more_than_one_copy_in_raw_train": int(sum(r["copies_in_raw_train"] > 1 for r in E["old"])),
             "not_in_train_stories_also_in_clean_eval": int(sum(r["also_in_clean_eval"] for r in E["old"] if r["group"] == "not_in_train")),
             "tokens_incl_separators_clean_bpe": int(len(arr)), "content_tokens_clean_bpe": int(len(arr) - 1 - len(old))},
     "union_stories": len(union), "union_utf8_bytes": int(sum(len(s.encode("utf-8")) for s in union)),
     "seconds": time.time() - t0}
# runs of consecutive in-train stories in the old set (the audit reports 4 runs)
m = np.array([g != "not_in_train" for g in region])
R["old"]["runs_of_consecutive_in_train_stories"] = int((np.diff(np.r_[0, m.astype(int)]) == 1).sum())
R["old"]["in_train_rate_by_decile"] = [float(x.mean()) for x in np.array_split(m, 10)]
print(json.dumps(R, indent=1), flush=True)
json.dump(R, open(os.path.join(ROOT, "results", "exp06clean_evalsets.json"), "w"), indent=1)
