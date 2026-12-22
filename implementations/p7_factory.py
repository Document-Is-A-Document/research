"""Builds the drafters of task p7 by name (shared by the replay and the real loop).

  context            prompt-lookup over prompt + generated tokens (as 03b)
  human_<n>          suffix store over the first n tokens of the train file (human_all = the whole file)
  self[_<docs>]      suffix store over the TARGET's own greedy outputs on train-file prompts (first <docs> documents)
  tiny[:NAME]        the tiny two-level model data/ckpt/p7_<NAME>.pt (default NAME = tiny40M), exact greedy drafts
  tinyho[:NAME]      the same, head-only drafts (never evaluates the tail)
  tinyA              the tiny model trained for agreement with this target: data/ckpt/p7_tinyA_<target>.pt
  a+b+c              longest suffix match among the listed suffix drafters (ties: first listed)
  a+b>=N|f           the longest suffix match if its order is >= N, else drafter f
  a+b>=N@C|f         ... and only if f's confidence in its first token is below C (else f)
  par:a;b^;...       several drafts verified in one pass (rows of a batch); '^' adds the drafter's second-choice draft
"""
import json, os
import numpy as np
import p7_common as pc
import p7_replay as pr
import p7_stores as ps

ROOT = pc.ROOT
_cache = {}


def _tiny(name, tail_mode):
    import torch
    import p7_tiny as pt
    key = ("tiny", name, tail_mode)
    if key not in _cache:
        meta = json.load(open(os.path.join(ROOT, "results", f"p7_tiny_{name}.json")))
        a = meta["args"]
        idxkey = ("idx", int(a["n_index"]), int(a["VT"]))
        if idxkey not in _cache:
            _cache[idxkey] = pt.cached_index(int(a["n_index"]), int(a["VT"]))
        state = torch.load(os.path.join(ROOT, "data", "ckpt", f"p7_{name}.pt"), map_location="cpu")
        _cache[key] = pt.TinyDrafter(state, _cache[idxkey], int(a["m"]), tail_mode=tail_mode, engine=os.environ.get("P7_TINY_ENGINE", "fast"))
    return _cache[key]


def make(name, target):
    cmap, inv = _cache.setdefault("maps", pc.compact_maps())
    if name.startswith("par:"):                      # par:<drafter>;<drafter>^;...   ("^": also its second-choice draft)
        parts = [(make(x.rstrip("^"), target), x.endswith("^")) for x in name[4:].split(";")]
        return pr.ParallelDrafter(parts, name)
    if "|" in name or "+" in name or ">=" in name:
        left, fb = (name.split("|") + [None])[:2]
        n0, c0 = 1, 1.0
        if ">=" in left:
            left, n0 = left.split(">=")
            if "@" in n0:
                n0, c0 = n0.split("@")
        return pr.RuleDrafter([make(s, target) for s in left.split("+")], make(fb, target) if fb else None, int(n0), name, float(c0))
    if name == "context":
        return pr.CtxDrafter()
    if name.startswith("human_"):
        n = 0 if name.endswith("all") else int(float(name[6:]))
        key = ("human", n)
        if key not in _cache:
            _cache[key] = ps.human_store(n)
        return pr.StoreDrafter(_cache[key], cmap, inv, name, layout="D")
    if name.startswith("self"):
        nd = int(name[5:]) if "_" in name else 0
        key = ("self", target, nd)
        if key not in _cache:
            _cache[key] = ps.self_store(target, nd)
        return pr.StoreDrafter(_cache[key][0], cmap, inv, name, layout="T")
    if name.startswith("tinyA"):
        return pr.TinyNetDrafter(_tiny(f"tinyA_{target}" + name[5:], 0), cmap, inv, name)
    if name.startswith("tinyho"):
        return pr.TinyNetDrafter(_tiny(name.split(":")[1] if ":" in name else "tiny40M", 2), cmap, inv, name)
    if name.startswith("tiny"):
        return pr.TinyNetDrafter(_tiny(name.split(":")[1] if ":" in name else "tiny40M", 0), cmap, inv, name)
    raise ValueError(name)


def store_info(name, target):
    """(tokens in the store, bytes) for a store drafter that has been built."""
    if name.startswith("human_"):
        s = _cache[("human", 0 if name.endswith("all") else int(float(name[6:])))]
        return s.n_tokens(), s.nbytes()
    if name.startswith("self"):
        s, nd, ngen = _cache[("self", target, int(name[5:]) if "_" in name else 0)]
        return s.n_tokens(), s.nbytes(), nd, ngen
    return None
