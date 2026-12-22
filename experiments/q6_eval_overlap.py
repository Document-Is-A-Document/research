"""Task q6, a check of the ORIGINAL TinyStories evaluation set (found while checking the new domains for leaks):
how many of the 1,891 evaluation stories are exact copies of a story in TinyStories-train.txt, where in the train file
the copies are (base index = train tokens [0, 2e8), base gradient data = [2e8, 2.6e8)), and, with mode=score, what the
base models give on the copied and on the clean stories separately.

  python experiments/q6_eval_overlap.py            -> data/q6/ts_eval_story_flag.npy, ts_eval_story_bytes.npy,
                                                      d3_eval_story_bytes.npy, results/q6_eval_overlap.json
  python experiments/q6_eval_overlap.py score      adds the per-subset bits/byte of the two base models
  python experiments/q6_eval_overlap.py score NAME ...   the same for other two-level checkpoints data/ckpt/ts_NAME.pt
flag per evaluation story: 0 not in the train file, 1 copy inside the index part, 2 inside the gradient part,
3 only in the part of the train file the base model never read.
"""
import hashlib, json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TS = os.path.join(ROOT, "data", "tinystories")
Q6 = os.path.join(ROOT, "data", "q6")
SEP = "<|endoftext|>"
out = os.path.join(ROOT, "results", "q6_eval_overlap.json")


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


def per_story(arr, sep):
    """story number of every target token arr[1:] in a stream SEP story SEP ... SEP (the closing SEP belongs to its story)."""
    is_sep = np.asarray(arr) == sep
    return (np.cumsum(is_sep) - 1)[:-1]                       # story of target t = number of SEPs before it, minus 1


if len(sys.argv) < 2:
    h = lambda s: hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest()
    ev = json.load(open(os.path.join(TS, "eval_stories.json")))
    evh = {}
    for i, s in enumerate(ev):
        evh.setdefault(h(s), []).append(i)
    tr = np.load(os.path.join(ROOT, "data", "tok", "ts_bpe8k_train.npy"), mmap_mode="r")
    sep = json.load(open(os.path.join(ROOT, "results", "exp06_tinystories_data.json")))["sep_id"]
    s_index = int((np.asarray(tr[:200_000_000]) == sep).sum())          # stories 0 .. s_index-1 end inside the index part
    s_grad = int((np.asarray(tr[:260_000_000]) == sep).sum())
    flag = np.zeros(len(ev), dtype=np.uint8)
    where = {}
    for n, s in enumerate(stories(os.path.join(TS, "TinyStories-train.txt"))):
        k = h(s)
        if k in evh:
            f = 1 if n <= s_index else 2 if n <= s_grad else 3       # the story cut by a boundary counts for the earlier part
            for i in evh[k]:
                flag[i] = f if flag[i] == 0 else min(flag[i], f)
                where.setdefault(i, []).append(n)
    nb = np.array([len(s.encode("utf-8")) for s in ev])
    np.save(os.path.join(Q6, "ts_eval_story_flag.npy"), flag); np.save(os.path.join(Q6, "ts_eval_story_bytes.npy"), nb)
    mp = json.load(open(os.path.join(ROOT, "results", "q6_domains.json")))["d3"]["mapping"]
    import re
    rn = re.compile(r"\b[A-Z][a-z]+\b")
    nb3 = np.array([len(rn.sub(lambda m: mp.get(m.group(0), m.group(0)), s).encode("utf-8")) for s in ev])
    np.save(os.path.join(Q6, "d3_eval_story_bytes.npy"), nb3)
    pos = np.array(sorted(p for v in where.values() for p in v))
    R = {"evaluation_stories": len(ev), "evaluation_bytes": int(nb.sum()),
         "stories_that_are_exact_copies_of_a_train_file_story": int((flag > 0).sum()), "their_bytes": int(nb[flag > 0].sum()),
         "share_of_evaluation_bytes": float(nb[flag > 0].sum() / nb.sum()),
         "copy_in_index_part_train_tokens_0_to_2e8": {"stories": int((flag == 1).sum()), "bytes": int(nb[flag == 1].sum())},
         "copy_in_gradient_part_2e8_to_2.6e8": {"stories": int((flag == 2).sum()), "bytes": int(nb[flag == 2].sum())},
         "copy_only_in_unread_part": {"stories": int((flag == 3).sum()), "bytes": int(nb[flag == 3].sum())},
         "train_stories_ending_inside_index_part": s_index, "train_stories_ending_before_token_2.6e8": s_grad,
         "train_story_numbers_of_the_copies_quantiles_0_10_25_50_75_90_100": np.quantile(pos, [0, .1, .25, .5, .75, .9, 1]).astype(int).tolist(),
         "note": "exact string identity after stripping surrounding whitespace; near-duplicates are not counted"}
    json.dump(R, open(out, "w"), indent=1)
    print(R)
else:
    import torch
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import q6_common as qc
    torch.set_num_threads(int(os.environ.get("Q6_THREADS", 4)))
    R = json.load(open(out))
    flag, nb = np.load(os.path.join(Q6, "ts_eval_story_flag.npy")), np.load(os.path.join(Q6, "ts_eval_story_bytes.npy"))
    D = qc.load_domain("ts")
    arr = D["eval"]
    story = per_story(arr, qc.SEP)
    tg, prev = arr[1:], arr[:-1]
    charged = (tg != qc.SEP) & (prev != qc.SEP)               # story tokens 2.. (the convention of w7's table)
    IDX, _ = qc.main_index()
    R.setdefault("scores", {})
    todo = (("two_level_q6_base", lambda: qc.base_two_level(IDX)), ("full_softmax_q6_full", qc.base_full))
    if len(sys.argv) > 2:                                     # extra two-level checkpoints: score NAME [NAME ...]
        todo = tuple((f"two_level_{n}", (lambda n=n: qc.base_two_level(IDX, n))) for n in sys.argv[2:])
    for name, make in todo:
        model = make()
        E = qc.evaluate(model, arr)
        bits = -E["lp"] / qc.LN2
        r = {"all": float(bits[charged].sum() / nb.sum())}
        for key, sel in (("copied_into_index_part", flag == 1), ("copied_into_gradient_part", flag == 2),
                         ("copied_only_into_unread_part", flag == 3), ("not_in_train_file", flag == 0)):
            m = charged & sel[story]
            r[key] = {"stories": int(sel.sum()), "bits_per_byte": float(bits[m].sum() / nb[sel].sum()),
                      "bits_per_token": float(bits[m].mean()), "top1": float(E["top1"][m].mean())}
            if "two" in name:
                r[key]["true_token_in_shortlist"] = float(E["in_sl"][m].mean())
        R["scores"][name] = r
        print(name, r, flush=True)
    json.dump(R, open(out, "w"), indent=1)
