"""EXP-06a1: duplicate flags for the ORIGINAL (contaminated) TinyStories evaluation set, so that models trained and
indexed on the raw files can still be scored honestly on the stories that are NOT in the train file.

The original evaluation set (worker w7, experiments/06a before the fix) = the first whole stories of the raw
TinyStories-valid.txt until >= 1.5e6 UTF-8 bytes (1,891 stories). For each of them, in order:
  dup  = 1 if the story occurs in the raw train file (stripped, whitespace collapsed, lower-cased; exact match)
  near = 1 if its first 120 normalised characters equal those of some train story
Out: results/tinystories_eval_v1_flags.json  {"dup": [...], "near": [...], counts}
A story with dup = 0 is "clean"; with dup = 0 and near = 0 it is "strict". Report evaluation numbers on the
clean stories (and on the strict ones) only: the dup = 1 stories are memorised by any n-gram index of the raw file.
Reads data/tinystories/TinyStories-{train,valid}.orig.txt if present (after 06a0), else the raw .txt files.
"""
import hashlib, json, os, re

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
    return hashlib.blake2b((t[:n] if n else t).encode("utf-8"), digest_size=12).digest()


def src(name):
    o = os.path.join(D, f"TinyStories-{name}.orig.txt")
    return o if os.path.exists(o) else os.path.join(D, f"TinyStories-{name}.txt")


full, pref = set(), set()
for s in stories(src("train")):
    full.add(key(s)); pref.add(key(s, 120))
ev, nb = [], 0
for s in stories(src("valid")):
    ev.append(s); nb += len(s.encode("utf-8"))
    if nb >= 1_500_000:
        break
dup = [int(key(s) in full) for s in ev]
near = [int(key(s, 120) in pref) for s in ev]
R = {"stories": len(ev), "utf8_bytes": nb, "dup": dup, "near": near, "n_dup": sum(dup),
     "n_clean": len(ev) - sum(dup), "n_strict": sum(1 for a, b in zip(dup, near) if not a and not b),
     "bytes_clean": sum(len(s.encode("utf-8")) for s, a in zip(ev, dup) if not a),
     "bytes_strict": sum(len(s.encode("utf-8")) for s, a, b in zip(ev, dup, near) if not a and not b)}
json.dump(R, open(os.path.join(ROOT, "results", "tinystories_eval_v1_flags.json"), "w"))
print({k: v for k, v in R.items() if k not in ("dup", "near")})
