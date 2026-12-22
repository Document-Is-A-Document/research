"""Shared helpers of the worker-n3 scripts (experiments/n3_*.py): data, the M17 split, evaluation layout, sources.

Split (M17): the literal index and every keyed list are counted on train[:n_index] (the first index_frac of the corpus);
gradient training, the key model, its normaliser, the code books and the word classes use train[n_grad:] only
(n_grad = 0.8 of the corpus in every run, whatever the index size).
"""
import json, os
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DN3 = os.path.join(ROOT, "data", "n3")
V = 8192
T = 128
GRAD_FROM = 0.8


def load_tokens():
    ld = lambda s: np.load(os.path.join(ROOT, "data", "tok", f"wt103_bpe8k_{s}.npy"))
    return ld("train"), ld("validation"), ld("test")


def tok_info():
    return json.load(open(os.path.join(ROOT, "results", "exp04a_tokenize_bpe8k.json")))


def load_literal_index(frac):
    f = os.path.join(ROOT, "data", f"idx_cache_bpe8k_{float(frac)}.npz")
    with np.load(f) as zf:
        return [zf[f"a{i}"] for i in range(11)]


def eval_starts(n, T_=T):
    return list(range(0, n - T_ - 1, T_ // 2))


def n_scored(n, T_=T):
    st = eval_starts(n, T_)
    return st[-1] + T_ if st else 0          # targets arr[1 .. n_scored] are scored once each, in order


def eval_batches(arr, bs=128, T_=T, limit=0):
    """yields (x [b,T], y [b,T], list of slices): the standard evaluation layout (windows of T, stride T/2, the second
    half of every window is scored, the first window in full). Concatenating the scored parts in order gives the
    targets arr[1], arr[2], ..."""
    arr = torch.from_numpy(np.asarray(arr).astype(np.int64))
    if limit:
        arr = arr[:limit]
    half = T_ // 2
    starts = eval_starts(len(arr), T_)
    for b in range(0, len(starts), bs):
        st = starts[b:b + bs]
        x = torch.stack([arr[s:s + T_] for s in st]); y = torch.stack([arr[s + 1:s + T_ + 1] for s in st])
        yield x, y, [slice(0 if s == 0 else half, T_) for s in st]


def load_ckpt(name):
    return torch.load(os.path.join(ROOT, "data", "ckpt", name), map_location="cpu")


def load_key_model(key):
    """key model `key` = data/n3/key_<key>.npz (checkpoint file name, mu, sigma) written by n3_keys_pass.py part=norm."""
    from neural_key import KeyModel
    z = np.load(os.path.join(DN3, f"key_{key}.npz"), allow_pickle=False)
    km = KeyModel(load_ckpt(str(z["ckpt"])), V, T)
    km.set_norm(z["mu"], z["sig"])
    return km


def load_pq(key, pqname):
    from neural_key import PQ
    with np.load(os.path.join(DN3, f"pq_{key}_{pqname}.npz"), allow_pickle=False) as z:
        return PQ.from_state({k: z[k] for k in z.files})


def xl_path(source_id, frac):
    return os.path.join(DN3, f"xl_{source_id}_{float(frac)}.npz")


def save_xl(path, XL, meta):
    np.savez(path, xk=XL[0], xn=XL[1], xl=XL[2], xc=XL[3], xoff=XL[4], meta=json.dumps(meta))


def load_xl(path):
    with np.load(path, allow_pickle=False) as z:
        return (z["xk"], z["xn"], z["xl"], z["xc"], z["xoff"]), json.loads(str(z["meta"]))


def overlap_masks(n=32):
    """bool masks over the SCORED targets of test and validation: True = the target token lies inside a span of >= n
    tokens that occurs verbatim in the train split (data/n3/overlap_n<n>.npz, written by n3_overlap_report.py)."""
    with np.load(os.path.join(DN3, f"overlap_n{n}.npz")) as z:
        return {"test": z["test_scored"], "valid": z["valid_scored"]}


def load_classes(name):
    """word classes `name` = data/n3/cls_<name>.npy (int32 [V]) written by n3_classes.py ('' -> all zeros, unused)."""
    if not name:
        return np.zeros(V, dtype=np.int32)
    return np.load(os.path.join(DN3, f"cls_{name}.npy")).astype(np.int32)


def make_keyfn(meta):
    """key function of one source from the meta data stored with its lists."""
    from escape_keyed_lm import NeuralKeyFn, PatternKeyFn
    from keyed_index import parse_patterns
    from neural_key import parse_levels
    if meta["kind"] == "pat":
        return PatternKeyFn(load_classes(meta.get("cls", "")), parse_patterns(meta["pat"]))
    if meta["kind"] == "nk":
        return NeuralKeyFn(load_key_model(meta["key"]), load_pq(meta["key"], meta["pq"]), parse_levels(meta["levels"]), int(meta.get("lag", 0)))
    raise ValueError(meta["kind"])


def load_source(src, frac):
    """src = 'ID' or 'ID1+ID2' (levels side by side, ID1 first) -> (keyfn, XL, [meta, ...]); '' -> (None, None, [])."""
    from escape_keyed_lm import CatKeyFn
    from keyed_index import concat_levels
    if not src:
        return None, None, []
    fns, levels, metas = [], [], []
    for sid in src.split("+"):
        XL, meta = load_xl(xl_path(sid, frac))
        fns.append(make_keyfn(meta)); metas.append(meta)
        xk, xn, xl, xc, xoff = XL
        levels += [(xk[xoff[l]:xoff[l + 1]], xn[xoff[l]:xoff[l + 1]], xl[xoff[l]:xoff[l + 1]], xc[xoff[l]:xoff[l + 1]]) for l in range(len(xoff) - 1)]
    keyfn = fns[0] if len(fns) == 1 else CatKeyFn(fns)
    return keyfn, concat_levels(levels), metas


def load_head_state(model, name):
    """load a KeyedHead checkpoint; checkpoints written before the scalars `g` (aux network, 0) and `tau` (scale of the
    network's candidate logits, 1) existed lack those keys and keep the defaults."""
    sd = load_ckpt(name)
    missing = set(model.state_dict()) - set(sd)
    assert missing <= {"g", "tau"}, missing             # (an untied model's checkpoint always has "out")
    model.load_state_dict(sd, strict=False)
