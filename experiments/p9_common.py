"""Shared helpers for the p9 experiments (tree speculation with free index drafts)."""
import gzip, json, os, re, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tree_draft as td                               # noqa: E402
from suffix_store import SuffixStore                  # noqa: E402

TAIL, MAX_N = 16, 16                                  # as in experiments/03b_replay.py
N_FIT_FROM = 150                                      # test prompts [150:300] = fit half A, [0:150] = evaluation half B
ALPHAS = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2)


# Store version. "dedup" (default, the headline): store entries whose prompt token sequence equals a test prompt's are
# removed (Dolly-15k contains some questions twice; for those test prompts the store would hold the model's whole
# answer). "orig": the store exactly as in M15/M19 (experiments/03b_replay.py), duplicates included.
STORE_VERSION = os.environ.get("P9_STORE", "dedup")
assert STORE_VERSION in ("dedup", "orig")
SUFFIX = "" if STORE_VERSION == "dedup" else "_origstore"


def load(name, store_version=None):
    G = json.load(gzip.open(os.path.join(ROOT, "results", f"exp03_gen_{name}.json.gz"), "rt"))
    G["sep"] = G["vocab"] + 7
    v = store_version or STORE_VERSION
    tp = {tuple(t["prompt"]) for t in G["test"]}
    dup = {tuple(d["prompt"]) for d in G["store"] if tuple(d["prompt"]) in tp}
    n_dup = sum(tuple(d["prompt"]) in tp for d in G["store"])
    G["store_info"] = {"store_version": v, "store_prompts_in_generation_file": len(G["store"]),
                       "store_entries_whose_prompt_equals_a_test_prompt": n_dup,
                       "store_entries_removed": n_dup if v == "dedup" else 0,
                       "test_prompts_with_an_identical_store_prompt": [i for i, t in enumerate(G["test"]) if tuple(t["prompt"]) in dup]}
    if v == "dedup":
        G["store"] = [d for d in G["store"] if tuple(d["prompt"]) not in tp]
    G["store_info"]["store_prompts_used"] = len(G["store"])
    return G


def store_tokens(G, field="gen"):
    seq = []
    for d in G["store"]:
        seq += d["prompt"][-TAIL:] + d[field] + [G["sep"]]
    return np.asarray(seq, dtype=np.int64)


def ranked_store(G):
    return td.RankedStore(store_tokens(G), G["sep"], max_n=MAX_N)


def legacy_store(G):
    return SuffixStore(store_tokens(G), G["sep"], max_n=MAX_N)


def fitted_prio(res_ctx, res_store, min_count=20):
    """Level priorities = measured precision of a source's first candidate when its longest match is n
    (levels with fewer than min_count positions inherit the next shorter level's value)."""
    prio = td.default_prio(MAX_N, 1)
    for src, res, col in ((0, res_ctx, 2), (1, res_store, 3)):
        prev = 0.0
        for n in range(1, MAX_N + 1):
            m = res[:, col] == n
            prev = float((res[m, 0] == 0).mean()) if m.sum() >= min_count else prev
            prio[src, n] = prev
    return prio


def boot_ci(Ts, Ps, n_boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    Ts, Ps = np.asarray(Ts, dtype=np.float64), np.asarray(Ps, dtype=np.float64)
    idx = rng.integers(0, len(Ts), (n_boot, len(Ts)))
    bs = Ts[idx].sum(1) / Ps[idx].sum(1)
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def summarise(rep, N=None, items=None, keep_per_prompt=True):
    """rep: output of tree_draft.replay. N: nominal node budget (None for variable-size trees)."""
    Ts = np.array([r[0] for r in rep]); Ps = np.array([r[1] for r in rep]); Ns = np.array([r[2] for r in rep])
    Ls = np.concatenate([np.asarray(r[3]) for r in rep])
    T, P, Nd = int(Ts.sum()), int(Ps.sum()), int(Ns.sum())
    s = {"tokens": T, "passes": P, "tokens_per_pass": T / P, "tokens_per_pass_ci95": boot_ci(Ts, Ps),
         "mean_accepted_L": float(Ls.mean()), "frac_passes_L0": float((Ls == 0).mean()),
         "decision_fraction": P / T, "nodes_per_pass": Nd / P,
         # M7 with the nodes actually drafted: every pass costs c0 * (1 + alpha * nodes in it)
         "predicted_ratio_alpha": {str(a): T / (P + a * Nd) for a in ALPHAS}}
    if N is not None:
        s["N"] = int(N)
        s["predicted_ratio_alpha_nominalN"] = {str(a): (T / P) / (1 + a * N) for a in ALPHAS}
    if items is not None:
        cats = {}
        for it, r in zip(items, rep):
            c = cats.setdefault(it["category"], [0, 0]); c[0] += r[0]; c[1] += r[1]
        s["by_category"] = {c: {"tokens": v[0], "tokens_per_pass": v[0] / v[1]} for c, v in sorted(cats.items())}
    if keep_per_prompt:
        s["passes_per_prompt"] = [int(x) for x in Ps]
        s["nodes_per_prompt"] = [int(x) for x in Ns]
    return s


def paired_ratio_ci(Ts, Pa, Pb, n_boot=1000, seed=0):
    """bootstrap interval over prompts of (tokens/pass of a) / (tokens/pass of b) = sum(Pb) / sum(Pa)."""
    rng = np.random.default_rng(seed)
    Pa, Pb = np.asarray(Pa, dtype=np.float64), np.asarray(Pb, dtype=np.float64)
    idx = rng.integers(0, len(Pa), (n_boot, len(Pa)))
    bs = Pb[idx].sum(1) / Pa[idx].sum(1)
    return [float(Pb.sum() / Pa.sum()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def dump(obj, path):
    """indented JSON, with lists of plain numbers kept on one line."""
    text = json.dumps(obj, indent=1)
    text = re.sub(r"\[\s+(-?[0-9][0-9eE+.\-]*(?:,\s+-?[0-9][0-9eE+.\-]*)*)\s+\]",
                  lambda m: "[" + re.sub(r"\s+", " ", m.group(1)) + "]", text)
    with open(path + ".tmp", "w") as f:
        f.write(text)
    os.replace(path + ".tmp", path)


def unlimited_depth_passes(res_list, w):
    """Passes of a full tree of width w and unlimited depth (the limit of large node budgets for lists cut at w
    candidates): a pass runs on until the true token is not among the first w candidates. res_list: tf_stats arrays."""
    T = P = 0
    for res in res_list:
        ok = (res[:, 0] >= 0) & (res[:, 0] < w)
        t, n = 0, len(ok)
        while t < n:
            j = t
            while j < n and ok[j]:
                j += 1
            t = min(j + 1, n)
            P += 1
        T += n
    return T, P
