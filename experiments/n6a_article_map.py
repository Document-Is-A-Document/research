"""N6 step a (worker n6): map token positions of the bpe8k WikiText-103 streams to articles.

The token streams data/tok/wt103_bpe8k_<split>.npy were produced by 04d_bpe8k.py by encoding every non-empty line of
the raw text and concatenating. This script re-encodes the lines with the saved tokenizer, records the token offset of
every line, checks that the concatenation is identical to the saved stream, and writes the token offset at which each
article starts. An article starts at a level-1 heading: a line ' = Title = ' (not ' = = Section = = ') that has an
empty line before and after it (the second condition removes equation lines such as ' = 1 henry and capacitance C = ').

Out: data/n6/articles_<split>.npy  (int64, n_articles + 1 offsets; the last one is the stream length)
     results/n6a_article_map.json
"""
import glob, json, os, sys, time
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tk = Tokenizer.from_file(os.path.join(ROOT, "data", "tok", "bpe8k_tokenizer.json"))
os.makedirs(os.path.join(ROOT, "data", "n6"), exist_ok=True)


def lines(split):
    out = []
    for f in sorted(glob.glob(os.path.join(ROOT, "data", "wikitext", "wikitext-103-raw-v1", f"{split}-*.parquet"))):
        out += pq.read_table(f).column("text").to_pylist()
    return out


def is_title(ls, i):
    l = ls[i]
    if not (l.startswith(" = ") and not l.startswith(" = = ") and l.rstrip("\n").endswith(" = ")):
        return False
    return (i == 0 or ls[i - 1] == "") and (i + 1 < len(ls) and ls[i + 1] == "")


R = {"note": "article = level-1 heading line with empty lines around it; offsets are token positions in data/tok/wt103_bpe8k_<split>.npy",
     "splits": {}}
for split in ("test", "validation", "train"):
    t0 = time.time()
    ls = lines(split)
    title = [is_title(ls, i) for i in range(len(ls))]
    keep = [i for i, l in enumerate(ls) if l]
    lens = np.zeros(len(keep), dtype=np.int64)
    chunks = []
    for a in range(0, len(keep), 20000):
        enc = tk.encode_batch([ls[i] for i in keep[a:a + 20000]], add_special_tokens=False)
        for j, e in enumerate(enc):
            lens[a + j] = len(e.ids)
            chunks.append(np.asarray(e.ids, dtype=np.uint16))
    arr = np.concatenate(chunks)
    ref = np.load(os.path.join(ROOT, "data", "tok", f"wt103_bpe8k_{split}.npy"))
    same = bool(len(arr) == len(ref) and np.array_equal(arr, ref))
    off = np.concatenate([[0], np.cumsum(lens)])
    starts = np.array([off[j] for j, i in enumerate(keep) if title[i]], dtype=np.int64)
    bounds = np.concatenate([starts, [len(arr)]])
    np.save(os.path.join(ROOT, "data", "n6", f"articles_{split}.npy"), bounds)
    sizes = np.diff(bounds)
    R["splits"][split] = {"tokens": int(len(arr)), "identical_to_saved_stream": same, "articles": int(len(starts)),
                          "tokens_before_first_article": int(starts[0]),
                          "article_tokens_min_median_mean_max": [int(sizes.min()), float(np.median(sizes)), float(sizes.mean()), int(sizes.max())],
                          "seconds": round(time.time() - t0, 1)}
    print(split, R["splits"][split], flush=True)
    assert same, "re-tokenised stream differs from the saved one"
json.dump(R, open(os.path.join(ROOT, "results", "n6a_article_map.json"), "w"), indent=1)
