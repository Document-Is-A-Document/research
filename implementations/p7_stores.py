"""Suffix stores of task p7, built once and cached in data/p7/ (git-ignored).

human_store(n)       sa_store.SAStore over the first n tokens of the compact train stream (human TinyStories text, file
                     layout: story SEP story ...); n = 0 means the whole train file.
self_stream / self_store   the target's own greedy outputs on train-file prompts (experiments/p7c_selfgen.py), in the
                     target's layout: 16 prompt tokens + output; an output that ended carries its "NL EOT" (EOT = 0 =
                     sep), one that hit the length limit is followed by a cut mark.
"""
import os, time
import numpy as np
from sa_store import SAStore

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P7 = os.path.join(ROOT, "data", "p7")
CUT = 65535


def human_store(n=0, threads=3, verbose=True):
    tr = np.load(os.path.join(ROOT, "data", "tok", "ts_gpt2c_train.npy"), mmap_mode="r")
    n = int(n) or len(tr)
    p = os.path.join(P7, f"sa_human_{n}.npz")
    if os.path.exists(p):
        return SAStore.load(p)
    t0 = time.time()
    s = SAStore(np.asarray(tr[:n]), sep=0, cut=CUT, max_n=16, threads=threads, vocab=30000)
    os.makedirs(P7, exist_ok=True)
    s.save(p)
    if verbose:
        print("human store", n, "tokens built in", round(time.time() - t0), "s;", round(s.nbytes() / 1e9, 3), "GB", flush=True)
    return s


def self_stream(model, n_docs=0, first_doc=0):
    """(token stream uint16, number of docs, number of generated tokens) from data/p7/selfgen_<model>.npz."""
    z = np.load(os.path.join(P7, f"selfgen_{model}.npz"))
    docs, lens, ended = z["docs"], z["lens"].astype(np.int64), z["ended"].astype(np.int64)
    hi = len(lens) if not n_docs else min(len(lens), first_doc + n_docs)
    docs, lens, ended = docs[first_doc:hi], lens[first_doc:hi], ended[first_doc:hi]
    docs = np.concatenate([docs, np.full((len(docs), 1), CUT, dtype=np.uint16)], 1)
    mask = np.arange(docs.shape[1])[None, :] < (lens + 1 - ended)[:, None]
    return docs[mask], len(lens), int(lens.sum() - 16 * len(lens))


def self_store(model, n_docs=0, first_doc=0, threads=2):
    stream, nd, ngen = self_stream(model, n_docs, first_doc)
    return SAStore(stream, sep=0, cut=CUT, max_n=16, threads=threads, vocab=30000), nd, ngen
