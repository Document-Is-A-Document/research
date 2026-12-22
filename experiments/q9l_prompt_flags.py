"""Q9: which prompts come from validation stories that are verbatim in the raw TinyStories train file?

Background: the data-contamination notice of 2026-12-22 (experiments/tasks/COMMON.md on branch main-io9rgj): about
30% of the validation stories occur verbatim in the train file, so an n-gram index over the raw train file contains
them, and a prompt taken from such a story lets an index-based model (and possibly the published networks, which
were trained on the same file) reproduce a memorised story.  This script classifies every validation story and, in
more detail, the 200 prompts of the audit.  Normalisation and hashing are those of experiments/06a1_eval_v1_flags.py
on main-io9rgj (strip, collapse whitespace runs to one blank, lower-case; exact match of the whole story):

  dup   = number of raw train stories equal to the validation story            (dup > 0: "memorised" group)
  near  = number of raw train stories with the same first 120 normalised characters
  clean = dup == 0;  strict = dup == 0 and near == 0

For the 200 prompts additionally: the ordinals of the train copies and how many of them lie in the index slice
(train tokens [0, n_index), the part the two-level model's n-gram index is built from), in the gradient slice
[n_index, n_index + n_grad) and in the unused rest; and how many train stories START with the prompt text (the
prompt is one sentence, so it can open many different train stories even when the story itself is not in train).

Out: results/q9_prompt_flags.json  (also holds the dup / near flags and byte counts of the 1,891 evaluation stories,
     which must equal results/tinystories_eval_v1_flags.json of main-io9rgj)
  python experiments/q9l_prompt_flags.py [n_index=200000000] [n_grad=60000000]
"""
import hashlib, json, os, re, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "data", "tinystories")
SEP = "<|endoftext|>"
WS = re.compile(r"\s+")
kv = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
N_INDEX = int(kv.get("n_index", 200_000_000))
N_GRAD = int(kv.get("n_grad", 60_000_000))


def stories(path, chunk=1 << 26):
    """stripped, non-empty stories of a TinyStories text file, in file order (as experiments/06a)."""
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


def norm(s):
    return WS.sub(" ", s.strip()).lower()


def h(t):
    return hashlib.blake2b(t.encode("utf-8"), digest_size=12).digest()


def src(name):                       # the raw file: *.orig.txt if the de-duplication of 06a0 has been run here
    o = os.path.join(D, f"TinyStories-{name}.orig.txt")
    return o if os.path.exists(o) else os.path.join(D, f"TinyStories-{name}.txt")


if __name__ == "__main__":
    t0 = time.time()
    P = json.load(open(os.path.join(ROOT, "results", "q9_prompts.json")))
    prompts = P["prompts"]
    val = [norm(s) for s in stories(src("valid"))]
    vbytes = [len(s.encode("utf-8")) for s in stories(src("valid"))]
    assert len(val) == P["validation_stories"], (len(val), P["validation_stories"])
    vfull = {}
    for i, t in enumerate(val):
        vfull.setdefault(h(t), []).append(i)
    vpref = {}
    for i, t in enumerate(val):
        vpref.setdefault(h(t[:120]), []).append(i)
    # prompt texts, to count the train stories that start with them
    pn = sorted({norm(p["prompt"]) for p in prompts})
    lens = sorted({len(t) for t in pn})
    by_len = {L: {t for t in pn if len(t) == L} for L in lens}
    lmin = lens[0]
    minset = {t[:lmin] for t in pn}
    starts = dict.fromkeys(pn, 0)

    # story ordinals of the slices of the token stream (train = story SEP story SEP ...; SEP id 0)
    tr = np.load(os.path.join(ROOT, "data", "tok", "ts_bpe8k_train.npy"), mmap_mode="r")
    n_tok = int(tr.shape[0])
    full_index = int(np.count_nonzero(np.asarray(tr[:N_INDEX]) == 0))             # whole stories in [0, n_index)
    full_grad_end = int(np.count_nonzero(np.asarray(tr[N_INDEX:N_INDEX + N_GRAD]) == 0)) + full_index
    n_sep = full_grad_end + int(np.count_nonzero(np.asarray(tr[N_INDEX + N_GRAD:]) == 0))

    copies = {}                       # validation story index -> ordinals of equal train stories
    n_near = np.zeros(len(val), np.int64)
    n_train = 0
    first = {}                        # normalised train story -> ordinal of its first occurrence
    n_train_repeats = n_grad_stories = n_grad_in_index = 0
    for o, s in enumerate(stories(src("train"))):
        t = norm(s)
        k = h(t)
        if full_index < o <= full_grad_end:          # a story of the gradient slice: is it also in the index slice?
            n_grad_stories += 1
            n_grad_in_index += int(first.get(k, o) < full_index)
        if k in first:
            n_train_repeats += 1
        else:
            first[k] = o
        if k in vfull:
            for i in vfull[k]:
                copies.setdefault(i, []).append(o)
        kp = h(t[:120])
        if kp in vpref:
            for i in vpref[kp]:
                n_near[i] += 1
        if t[:lmin] in minset:
            for L in lens:
                if t[:L] in by_len[L]:
                    starts[t[:L]] += 1
        n_train = o + 1
    del first
    assert n_sep == n_train, (n_sep, n_train)          # the stream has one separator per train story, same order
    print(f"train stories {n_train}, repeats of an earlier train story {n_train_repeats}; {time.time() - t0:.0f} s",
          flush=True)

    dup = np.array([len(copies.get(i, ())) for i in range(len(val))])
    near = n_near

    def counts(idx):
        idx = list(idx)
        d = dup[idx] > 0
        st = (dup[idx] == 0) & (near[idx] == 0)
        b = np.array([vbytes[i] for i in idx])
        return {"stories": len(idx), "dup": int(d.sum()), "clean": int((~d).sum()), "strict": int(st.sum()),
                "dup_fraction": round(float(d.mean()), 4), "bytes": int(b.sum()), "bytes_clean": int(b[~d].sum()),
                "bytes_strict": int(b[st].sum())}

    n_eval = P["evaluation_stories"]
    rows = []
    for p in prompts:
        i = p["story_index"]
        c = copies.get(i, [])
        rows.append({
            "prompt_id": p["prompt_id"], "story_index": i, "graded": bool(p["graded"]),
            "dup": int(len(c) > 0), "near": int(near[i] > 0), "group": "memorised" if c else "clean",
            "strict": bool(not c and near[i] == 0),
            "n_train_copies": len(c),
            "n_copies_whole_in_index": int(sum(o < full_index for o in c)),
            "n_copies_on_index_boundary": int(sum(o == full_index for o in c)),
            "n_copies_in_gradient_slice": int(sum(full_index < o <= full_grad_end for o in c)),
            "n_copies_in_unused_rest": int(sum(o > full_grad_end for o in c)),
            "first_copy_ordinal": (c[0] if c else None),
            "n_train_same_first120": int(near[i]),
            "n_train_stories_starting_with_prompt": int(starts[norm(p["prompt"])]),
        })

    def pc(rs):
        return {"prompts": len(rs), "clean": sum(r["dup"] == 0 for r in rs), "memorised": sum(r["dup"] for r in rs),
                "strict": sum(r["strict"] for r in rs),
                "memorised_with_a_copy_whole_in_index": sum(r["n_copies_whole_in_index"] > 0 for r in rs),
                "memorised_only_outside_index": sum(r["dup"] == 1 and r["n_copies_whole_in_index"] == 0 for r in rs)}

    R = {"normalisation": "strip, collapse whitespace runs to one blank, lower-case; exact match of the whole story "
                          "(as experiments/06a1_eval_v1_flags.py on main-io9rgj); near = same first 120 normalised "
                          "characters as some train story",
         "train_file": os.path.basename(src("train")), "valid_file": os.path.basename(src("valid")),
         "train_stories": n_train, "train_stories_repeating_an_earlier_one": n_train_repeats,
         "train_tokens": n_tok, "n_index": N_INDEX, "n_grad": N_GRAD,
         "train_stories_whole_in_index_slice": full_index, "train_stories_ending_before_gradient_slice_end": full_grad_end,
         "gradient_slice_stories": n_grad_stories, "gradient_slice_stories_also_whole_in_index_slice": n_grad_in_index,
         "validation_all": counts(range(len(val))),
         "evaluation_set_first_1891": counts(range(n_eval)),
         "prompt_candidates_after_evaluation_set": counts(range(n_eval, len(val))),
         "evaluation_set_flags": {"dup": [int(x > 0) for x in dup[:n_eval]], "near": [int(x > 0) for x in near[:n_eval]],
                                  "bytes": vbytes[:n_eval],
                                  "copy_whole_in_index": [int(any(o < full_index for o in copies.get(i, ()))) for i in range(n_eval)],
                                  "copy_in_gradient_slice": [int(any(full_index < o <= full_grad_end for o in copies.get(i, ())))
                                                             for i in range(n_eval)],
                                  "n_train_copies": [len(copies.get(i, ())) for i in range(n_eval)]},
         "prompts_200": pc(rows), "prompts_graded_60": pc([r for r in rows if r["graded"]]),
         "seconds": round(time.time() - t0, 1),
         "machine": "cloud CPU child container (4 vCPU, 15 GB, no GPU), not target hardware",
         "prompts": rows}
    json.dump(R, open(os.path.join(ROOT, "results", "q9_prompt_flags.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in R.items() if k not in ("prompts", "evaluation_set_flags")}, indent=1))
