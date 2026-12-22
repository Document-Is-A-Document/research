"""p7i: contamination flags for the prompts of task p7 (parent's notice of 22 Dec: 30% of the validation stories are verbatim
in the raw train file).

For every validation story from w7's evaluation set onwards (index >= 1,891; enough of them to draw more prompts from):
  dup   = 1 if the story occurs in the raw train file (normalisation of experiments/06a1_eval_v1_flags.py on branch
          main-io9rgj: strip, collapse whitespace runs to one space, lower-case; exact match)
  near  = 1 if its first 120 normalised characters equal those of some train story
and for every prompt of the test / dev sets (data/p7/prompt_sets.json) additionally
  seen16k / seen65k = 1 if its 16 prompt tokens are exactly the 16 prompt tokens of one of the first 16,384 / 65,536
          train-file prompts the targets' own outputs were generated from (experiments/p7c_selfgen.py): for such a
          prompt the own-output store holds the target's answer to the very same prompt.
A prompt is "clean" if dup = 0 (the parent's definition; the headline subset), "memorised" if dup = 1, and "strict" if
dup = 0, near = 0 and seen = 0.
Out: results/p7_prompt_flags.json
"""
import hashlib, json, os, re, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
import p7_common as pc  # noqa: E402

D = os.path.join(ROOT, "data", "tinystories")
SEP = "<|endoftext|>"
WS = re.compile(r"\s+")
N_MORE = 4000                                   # validation stories after w7's set that get a flag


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


src = lambda name: (os.path.join(D, f"TinyStories-{name}.orig.txt") if os.path.exists(os.path.join(D, f"TinyStories-{name}.orig.txt"))
                    else os.path.join(D, f"TinyStories-{name}.txt"))
out_path = os.path.join(ROOT, "results", "p7_prompt_flags.json")
val = pc.valid_stories()
lo, hi = pc.W7_EVAL_STORIES, min(len(val), pc.W7_EVAL_STORIES + N_MORE)
if os.path.exists(out_path) and "--rehash" not in sys.argv:      # the story flags do not change: reuse them (the hashing takes 3 min)
    old = json.load(open(out_path))["all_valid"]
    dup = dict(zip(old["index"], old["dup"])); near = dict(zip(old["index"], old["near"]))
else:
    full, pref = set(), set()
    for s in stories(src("train")):
        full.add(key(s)); pref.add(key(s, 120))
    dup = {i: int(key(val[i]) in full) for i in range(lo, hi)}
    near = {i: int(key(val[i], 120) in pref) for i in range(lo, hi)}
# prompts of the self-generation runs (the same for every target): compact ids -> GPT-2 ids
cmap, inv = pc.compact_maps()
seen = {}
for tag, n in (("seen16k", 16384), ("seen65k", 65536)):
    best = None
    for t in pc.TARGETS:
        p = os.path.join(ROOT, "data", "p7", f"selfgen_{t}.npz")
        if os.path.exists(p):
            z = np.load(p)
            if best is None or len(z["lens"]) > len(best):
                best = z["docs"][:, :pc.PROMPT]
    seen[tag] = set(map(bytes, np.ascontiguousarray(cmap[best[:n].astype(np.int64)].astype(np.int32)))) if best is not None else set()
    seen[tag + "_available"] = 0 if best is None else int(min(n, len(best)))
sets = pc.prompt_sets()
R = {"normalisation": "strip, collapse whitespace runs to one space, lower-case; exact match (as 06a1_eval_v1_flags.py)",
     "validation_stories_flagged": [lo, hi], "dup_fraction_of_those": float(np.mean(list(dup.values()))),
     "selfgen_prompts_available": {k: v for k, v in seen.items() if k.endswith("_available")},
     "all_valid": {"index": list(range(lo, hi)), "dup": [dup[i] for i in range(lo, hi)], "near": [near[i] for i in range(lo, hi)]},
     "sets": {}}
for name, items in sets.items():
    f = {"story": [it["story"] for it in items], "dup": [dup[it["story"]] for it in items], "near": [near[it["story"]] for it in items]}
    for tag in ("seen16k", "seen65k"):
        f[tag] = [int(np.asarray(it["prompt"], dtype=np.int32).tobytes() in seen[tag]) for it in items]
    d, n_, s16, s65 = (np.asarray(f[k]) for k in ("dup", "near", "seen16k", "seen65k"))
    f["counts"] = {"prompts": len(items), "memorised_dup": int(d.sum()), "clean": int((d == 0).sum()),
                   "clean_and_near": int(((d == 0) & (n_ == 1)).sum()),
                   "clean_and_prompt_seen_16k": int(((d == 0) & (s16 == 1)).sum()), "clean_and_prompt_seen_65k": int(((d == 0) & (s65 == 1)).sum()),
                   "strict_16k (clean, not near, prompt not seen)": int(((d == 0) & (n_ == 0) & (s16 == 0)).sum()),
                   "strict_65k": int(((d == 0) & (n_ == 0) & (s65 == 0)).sum()),
                   "memorised_and_prompt_seen_16k": int(((d == 1) & (s16 == 1)).sum())}
    R["sets"][name] = f
    print(name, f["counts"], flush=True)
json.dump(R, open(out_path, "w"))
