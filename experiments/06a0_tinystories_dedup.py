"""EXP-06a0: remove verbatim duplicates from TinyStories BEFORE anything else is built from it.

Why (audit of 2026-12-22, research/AUDIT_SESSION2.md): 602 of the first 1,891 validation stories occur verbatim in
TinyStories-train.txt, and 15% of train stories repeat an earlier train story. An n-gram index over the train file
therefore contains a third of the evaluation text, and "index" and "gradient" slices of the train stream overlap
in content. Every TinyStories number produced before this script existed is on contaminated data.

What it does (idempotent; originals are kept as *.orig.txt):
  train: keep the first occurrence of each story (stories compared after stripping, collapsing whitespace runs
         and lower-casing), drop the rest;
  valid: drop every story that occurs in train (same normalisation) and repeated valid stories.
  The files TinyStories-train.txt / TinyStories-valid.txt are REPLACED by the cleaned versions, so every later
  script (06a tokenisation and evaluation set, 06h, indexes) reads clean data without modification.
Out: results/exp06a0_tinystories_dedup.json (counts; a near-duplicate diagnostic on the cleaned validation set);
     data/tinystories/valid_clean_neardup_flags.json: for each kept validation story (file order, so the first
     entries are the evaluation set of 06a) 1 if its first 120 normalised characters equal those of some train
     story. Report evaluation numbers on all evaluation stories AND on the unflagged ones (strict subset).
  python experiments/06a0_tinystories_dedup.py
"""
import hashlib, json, os, re, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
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
    t = WS.sub(" ", s).lower()
    if n:
        t = t[:n]
    return hashlib.blake2b(t.encode("utf-8"), digest_size=12).digest()


t0 = time.time()
src = {}
for name in ("train", "valid"):
    cur, orig = os.path.join(D, f"TinyStories-{name}.txt"), os.path.join(D, f"TinyStories-{name}.orig.txt")
    if not os.path.exists(orig):
        os.replace(cur, orig)
    src[name] = orig
R = {"normalisation": "strip, collapse whitespace runs to one space, lower-case; exact match after that"}
seen, prefixes = set(), set()
n_in = n_out = b_in = b_out = 0
tmp = os.path.join(D, "TinyStories-train.txt.tmp")
with open(tmp, "w", encoding="utf-8", newline="\n") as out:      # newline: the same bytes on Windows (worker r2)
    for s in stories(src["train"]):
        n_in += 1; b_in += len(s.encode("utf-8"))
        k = key(s)
        if k in seen:
            continue
        seen.add(k); prefixes.add(key(s, 120))
        out.write(s); out.write("\n" + SEP + "\n")
        n_out += 1; b_out += len(s.encode("utf-8"))
os.replace(tmp, os.path.join(D, "TinyStories-train.txt"))
R["train"] = {"stories_in": n_in, "stories_kept": n_out, "duplicate_stories_removed": n_in - n_out,
              "duplicate_fraction": (n_in - n_out) / n_in, "utf8_bytes_in": b_in, "utf8_bytes_kept": b_out}
print("train", R["train"], round(time.time() - t0), "s", flush=True)
v_in = v_out = v_in_train = v_rep = near = 0
vb_out = 0
vseen = set()
flags = []
tmp = os.path.join(D, "TinyStories-valid.txt.tmp")
with open(tmp, "w", encoding="utf-8", newline="\n") as out:      # newline: the same bytes on Windows (worker r2)
    for s in stories(src["valid"]):
        v_in += 1
        k = key(s)
        if k in seen:
            v_in_train += 1
            continue
        if k in vseen:
            v_rep += 1
            continue
        vseen.add(k)
        flag = key(s, 120) in prefixes
        near += flag; flags.append(int(flag))
        out.write(s); out.write("\n" + SEP + "\n")
        v_out += 1; vb_out += len(s.encode("utf-8"))
os.replace(tmp, os.path.join(D, "TinyStories-valid.txt"))
R["valid"] = {"stories_in": v_in, "removed_because_in_train": v_in_train, "removed_repeats_within_valid": v_rep,
              "stories_kept": v_out, "utf8_bytes_kept": vb_out,
              "kept_stories_sharing_their_first_120_normalised_chars_with_a_train_story": near,
              "note": "the last field is a near-duplicate diagnostic only; such stories are kept"}
json.dump(flags, open(os.path.join(D, "valid_clean_neardup_flags.json"), "w"))   # one 0/1 per kept validation story, in file order
R["seconds"] = time.time() - t0
print("valid", R["valid"], flush=True)
json.dump(R, open(os.path.join(ROOT, "results", "exp06a0_tinystories_dedup.json"), "w"), indent=1)
