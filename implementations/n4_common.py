"""Shared helpers for task n4 (teacher-compiled soft index) in the GPT-2 compact token stream of experiments/06h.

Token stream (06h):  train = story SEP story SEP ...,  eval = SEP story SEP ... SEP   (compact ids, SEP = 0, UNK = 1)
Split of the train stream used by every n4 run (no overlap, M17):
    index region     train[0 : n_index]                 n_index <= GRAD_START   (hard counts or teacher soft counts)
    gradient region  train[GRAD_START : GRAD_START + n_grad]
Evaluation: the fixed evaluation stories of 06a (first stories of the CLEAN validation file), reported on all of them
and on the strict subset without near-duplicates (data/tinystories/valid_clean_neardup_flags.json, flag 0).
"""
import json, os, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOK = os.path.join(ROOT, "data", "tok")
D4 = os.path.join(ROOT, "data", "n4")
GRAD_START = 340_000_158          # the first story start at or after 340M (train[GRAD_START - 1] is a separator)
EOT, NL = 50256, 198


def info():
    return json.load(open(os.path.join(ROOT, "results", "n4_gpt2tok_clean.json")))


def train_stream():
    return np.load(os.path.join(TOK, "ts_gpt2c_train.npy"), mmap_mode="r")


def load_eval():
    return np.load(os.path.join(TOK, "ts_gpt2c_eval.npy"))


def cmap():
    return np.load(os.path.join(TOK, "ts_gpt2c_map.npy"))


def load_slice(start, n):
    tr = train_stream()
    assert 0 <= start and start + n <= len(tr), f"train stream has only {len(tr)} tokens"
    return np.ascontiguousarray(tr[start:start + n])


def eval_story_info():
    """For the evaluation stream: story index of every position (SEP positions belong to the story they end; the
    leading SEP gets -1), UTF-8 bytes per story, and the near-duplicate flag per story (1 = shares its first 120
    normalised characters with a train story)."""
    ev = load_eval()
    st = json.load(open(os.path.join(ROOT, "data", "tinystories", "eval_stories.json")))
    nbytes = np.array([len(s.encode("utf-8")) for s in st], dtype=np.int64)
    flags = np.array(json.load(open(os.path.join(ROOT, "data", "tinystories", "valid_clean_neardup_flags.json")))[:len(st)], dtype=np.int64)
    sid = np.cumsum(ev == 0) - 1                      # leading SEP -> 0, tokens of story k -> k, its closing SEP -> k+1
    sid = np.where(ev == 0, sid - 1, sid)             # closing SEP of story k -> k; leading SEP -> -1
    assert sid.max() == len(st) - 1 and len(flags) == len(st)
    return sid, nbytes, flags


def bits_report(lp_nat, ev, sid, nbytes, flags):
    """lp_nat[i] = natural-log probability of ev[i+1] (every evaluation token after the leading SEP).
    Returns bits/byte and bits/token under the three conventions of tinystories_common.split_bits, on all
    evaluation stories and on the strict subset (near-duplicate flag 0)."""
    from tinystories_common import split_bits
    tg, prev, s = ev[1:], ev[:-1], sid[1:]
    out = {}
    for name, keep_story in (("all", np.ones(len(nbytes), dtype=bool)), ("strict", flags == 0)):
        k = keep_story[s]
        R = split_bits(np.asarray(lp_nat)[k], tg[k], 0, int(nbytes[keep_story].sum()), prev[k])
        R["stories"] = int(keep_story.sum())
        out[name] = R
    return out


def index_path(name):
    return os.path.join(ROOT, "data", "idx", f"n4_{name}.npz")


def save_index(name, IDX):
    os.makedirs(os.path.join(ROOT, "data", "idx"), exist_ok=True)
    np.savez(index_path(name), **{f"a{i}": a for i, a in enumerate(IDX)})


def load_index(name):
    z = np.load(index_path(name))
    return [z[f"a{i}"] for i in range(len(z.files))]


def hard_index(n_index, V, threads=1):
    """The project's standard successor index (escape_lm.build_index: raw counts at the 3-token-context level,
    continuation counts below) over train[:n_index] of the compact stream, built with worker p3's memory-lean
    builder (implementations/lean_index.py, identical arrays), cached as data/idx/n4_hard_<n>.npz."""
    name = f"hard_{n_index}"
    if os.path.exists(index_path(name)):
        return load_index(name)
    from lean_index import build_index_lean
    t0 = time.time()
    IDX = build_index_lean(load_slice(0, n_index), V, 4, 1 << 23, threads)
    save_index(name, IDX)
    print("hard index built", n_index, "tokens", round(time.time() - t0), "s", round(sum(a.nbytes for a in IDX) / 1e9, 3), "GB", flush=True)
    return IDX


def teacher_paths(model, start, n):
    b = os.path.join(D4, f"teach_{model}_{start}_{n}")
    return b + "_ids.u16", b + "_p.f16", b + "_ptrue.f32", b + "_meta.json"


def open_teacher(model, start, n, K=32, mode="r"):
    """memmaps (ids [n,K] uint16, p [n,K] float16, p_true [n] float32): row i = the teacher's distribution of the
    token that follows stream position start+i, in student tokens (implementations/n4_teacher.py)."""
    pi, pp, pt, _ = teacher_paths(model, start, n)
    if mode == "w+":
        os.makedirs(D4, exist_ok=True)
    return (np.memmap(pi, dtype=np.uint16, mode=mode, shape=(n, K)), np.memmap(pp, dtype=np.float16, mode=mode, shape=(n, K)),
            np.memmap(pt, dtype=np.float32, mode=mode, shape=(n,)))
