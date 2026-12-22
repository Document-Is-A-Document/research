"""EXP-10d (worker p10): offline replay of draft policies from the material written by 10c.

Everything is counted along the target's exact greedy output y, as in 03b: a pass that starts with t tokens
emitted verifies a draft and emits min(L + 1, T - t) tokens, L = accepted draft length (chain) or depth of the
deepest accepted path (tree).  Token and pass counts are hardware-independent.

Drafters
  index      : 03b logic (context store, suffix store of own answers, longest match wins, context first)
  head       : chain of the draft head, started from the true state of the target (no draft at the first pass:
               the prompt has not been run yet, so the first pass emits one token unless an index draft exists)
  switch(n)  : index draft if its match order >= n, else the head's chain            (n chosen on held-out)
  fused      : the head's chain with a logit prior on the index candidates of each position, bias = table over
               match order (tables chosen on held-out by coordinate ascent); the index is re-queried at each
               drafted position, which along the still-correct path equals the per-position candidates of 10c
  trees      : static trees of N nodes over the head's (or the fused) top-b ranks, shape = the N most frequent
               rank prefixes on the held-out prompts (optimal static tree for that distribution); optionally plus
               the 03b index chain as one more branch
Selection uses split val only (300 held-out store prompts); split test is evaluated once with the chosen settings.

De-duplication (see 10c): the default protocol uses the suffix store WITHOUT the entries whose prompt equals an
evaluated prompt, and reports on the evaluated prompts that had no such entry (test: 293 of 300 for the 135M
target; the heads trained before the correction arrived had those entries in their training set).  The same
numbers on all 300 test prompts, and the index drafts with the original full store (M15's protocol, reproduced
to the pass), are written under "all_test_prompts" and "m15_check".

  python experiments/10d_policies.py <head tag> [model] [light]
light: only the head-alone chains and the per-depth agreement (for head variants replayed at a smaller depth)
Out: results/exp10d_policies_<model>_<tag>.json
"""
import json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
tag = sys.argv[1]
name = sys.argv[2] if len(sys.argv) > 2 else "SmolLM2-135M-Instruct"
LIGHT = len(sys.argv) > 3 and sys.argv[3] == "light"
D = os.path.join(ROOT, "data", "p10", name)
MAX_NEW, KI = 128, 16
TREE_B = 24          # widest branching considered for static trees (10c stores the head's top-32 per node)
KS = (2, 4, 8, 16)
NODES = (8, 16, 32, 64)


class Rep:
    def __init__(self, split, keep="notwin", full_store=False):
        """keep: "notwin" = only the prompts without a token-identical prompt in the store (default), "all" = every prompt.
        full_store: suffix-store drafts of the original store that still contains those entries (index policies only)."""
        z = dict(np.load(os.path.join(D, f"replay_{tag}_{split}.npz")))
        nd0 = len(z["off"]) - 1
        twin = z["has_twin"] if "has_twin" in z else np.zeros(nd0, bool)
        if full_store:
            z["st_n"], z["st_draft"] = z["stF_n"], z["stF_draft"]
        keepdoc = ~twin if keep == "notwin" else np.ones(nd0, bool)
        Ts0 = np.diff(z["off"])
        pm = np.repeat(keepdoc, Ts0)
        NT0 = int(z["off"][-1])
        for k_, v in list(z.items()):
            if k_ == "off":
                continue
            if v.shape[:1] == (NT0,):
                z[k_] = v[pm]
            elif v.shape[:1] == (nd0,):
                z[k_] = v[keepdoc]
        z["off"] = np.concatenate([[0], np.cumsum(Ts0[keepdoc])])
        self.doc_index = np.nonzero(keepdoc)[0]                  # index of each kept prompt in the split
        self.n_twin = int(twin.sum()); self.full_store = full_store
        self.__dict__.update(z)
        self.split = split
        self.NT = len(self.y); self.nd = len(self.off) - 1
        self.Ts = np.diff(self.off)
        self.t = np.concatenate([np.arange(T) for T in self.Ts])
        self.rem = np.concatenate([np.arange(T, 0, -1) for T in self.Ts])           # tokens still to emit at tau
        self.budget = np.maximum(MAX_NEW - self.t - 1, 0)                           # 03c: draft tokens allowed
        Y = np.full((self.NT, KI), -2, np.int64)
        for j in range(KI):
            ok = self.rem > j
            Y[ok, j] = self.y[np.nonzero(ok)[0] + j]
        self.Y = Y
        self.has_head = hasattr(self, "rank")
        if self.has_head:
            self.K = self.rank.shape[1]
            # per (start, depth): index of the target position, orders / candidates of the index there
            tau = np.minimum(np.arange(self.NT)[:, None] + np.arange(self.K)[None], self.NT - 1)
            self.valid = (self.rem[:, None] > np.arange(self.K)[None]) & (self.t[:, None] >= 1)
            self.tau = tau
            self.c_ctx = np.where(self.ctx_n > 0, self.ctx_draft[:, 0], -1)
            self.c_st = np.where(self.st_n > 0, self.st_draft[:, 0], -1)

    def dynamics(self, Lacc, drafted, hsteps=None):
        """pass loop per document.  Returns dict of totals and per-document (tokens, passes)."""
        P = np.zeros(self.nd, np.int64); Dr = 0; Hs = 0; Ls = []
        for i in range(self.nd):
            a, T = int(self.off[i]), int(self.Ts[i]); t = 0
            while t < T:
                L = int(Lacc[a + t]); Ls.append(L)
                Dr += int(drafted[a + t]); Hs += int(hsteps[a + t]) if hsteps is not None else 0
                t += min(L + 1, T - t); P[i] += 1
        Ls = np.asarray(Ls)
        Tt = int(self.Ts.sum()); Pt = int(P.sum())
        rng = np.random.default_rng(0)
        bs = [self.Ts[ix].sum() / P[ix].sum() for ix in (rng.integers(0, self.nd, self.nd) for _ in range(500))]
        return {"tokens": Tt, "passes": Pt, "tokens_per_pass": Tt / Pt, "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                "mean_accepted_L": float(Ls.mean()), "frac_passes_L0": float((Ls == 0).mean()),
                "drafted_positions": Dr, "drafted_per_pass": Dr / Pt, "head_steps": Hs, "head_steps_per_pass": Hs / Pt}


def lead(m):
    return np.cumprod(m, axis=1).sum(1)


def index_draft(R, k, use_ctx=True, use_st=True, ctx_min=2, st_min=1):
    """03b: longest match order wins, context store first (strict >).  Returns (draft [NT,k], order [NT])."""
    best = np.full((R.NT, k), -1, np.int64); bn = np.zeros(R.NT, np.int64)
    if use_ctx:
        m = (R.ctx_n >= ctx_min) & (R.ctx_draft[:, 0] >= 0)
        best[m] = R.ctx_draft[m, :k]; bn[m] = R.ctx_n[m]
    if use_st:
        m = (R.st_n >= st_min) & (R.st_n > bn) & (R.st_draft[:, 0] >= 0)
        best[m] = R.st_draft[m, :k]; bn[m] = R.st_n[m]
    return best, bn


def index_policy(R, k, **kw):
    best, bn = index_draft(R, k, **kw)
    L = lead(best == R.Y[:, :k])
    dr = np.minimum((best >= 0).sum(1), R.budget)
    return L, dr, np.zeros(R.NT, np.int64), bn


def head_policy(R, k):
    L = lead((R.rank[:, :k] == 0) & R.valid[:, :k])
    dr = np.where(R.t >= 1, np.minimum(k, R.budget), 0)
    return L, dr, dr.copy()


def head_conf_policy(R, k, theta):
    """real (free-running) chain, cut where the running product of the head's top-1 probabilities drops below theta"""
    cp = np.cumprod(R.chain_p[:, :k], axis=1)
    n = (np.cumprod(cp >= theta, axis=1)).sum(1)                 # tokens actually drafted
    n = np.where(R.t >= 1, np.minimum(n, R.budget), 0)
    m = (R.chain_tok[:, :k] == R.Y[:, :k]) & (np.arange(k)[None] < n[:, None])
    return lead(m), n, n.copy()


def switch_policy(R, k, n_thr, **kw):
    Li, di, _, bn = index_policy(R, k, **kw)
    Lh, dh, hh = head_policy(R, k)
    use = bn >= n_thr
    return np.where(use, Li, Lh), np.where(use, di, dh), np.where(use, 0, hh)


BUCKETS = [(1, 1), (2, 2), (3, 3), (4, 4), (5, 6), (7, 9), (10, 15), (16, 16)]


def table(vals):
    """bucket values -> array over order 0..16 (order 0 = no candidate)"""
    out = np.zeros(17)
    for (lo, hi), v in zip(BUCKETS, vals):
        out[lo:hi + 1] = v
    return out


def fused_scores(R, Bc, Bs):
    """per (start, depth): scores of the true token, the head's top-1 and the two index candidates under
    logit(v) + Bc[order_ctx] * [v == ctx candidate] + Bs[order_st] * [v == store candidate]."""
    tau = R.tau
    yv = R.y[tau]
    cc, cs = R.c_ctx[tau], R.c_st[tau]
    bc = Bc[R.ctx_n[tau]] * (cc >= 0); bs = Bs[R.st_n[tau]] * (cs >= 0)
    same = (cc == cs) & (cc >= 0)
    s_y = R.l_true + bc * (yv == cc) + bs * (yv == cs)
    t0 = R.top_id[:, :, 0]
    s_top = R.top_l[:, :, 0] + bc * (t0 == cc) + bs * (t0 == cs)
    s_cc = np.where(cc >= 0, R.l_ctx + bc + bs * same, -1e30)
    s_cs = np.where(cs >= 0, R.l_st + bs + bc * same, -1e30)
    return yv, cc, cs, t0, s_y, s_top, s_cc, s_cs


def fused_correct(R, Bc, Bs):
    yv, cc, cs, t0, s_y, s_top, s_cc, s_cs = fused_scores(R, Bc, Bs)
    ok = ((t0 == yv) | (s_y > s_top)) & ((cc == yv) | (s_y > s_cc)) & ((cs == yv) | (s_y > s_cs))
    # the true token must be one of the three contenders, otherwise the head's own top-1 beats it
    ok &= (t0 == yv) | (cc == yv) | (cs == yv)
    return ok & R.valid


def fused_policy(R, k, Bc, Bs, C=None):
    """fused chain; at the first pass (no state yet) the 03b index chain."""
    C = fused_correct(R, Bc, Bs) if C is None else C
    L = lead(C[:, :k])
    dr = np.where(R.t >= 1, np.minimum(k, R.budget), 0)
    hs = dr.copy()
    Li, di, _, _ = index_policy(R, k)
    first = R.t == 0
    return np.where(first, Li, L), np.where(first, di, dr), hs


def fused_rank(R, Bc, Bs):
    """rank of the true token under the fused scores; exact while fewer than CAP - 2 stored non-candidate tokens score
    higher (CAP = number of top tokens stored per node by 10c), else 99 (= not in any tree)."""
    CAP = R.top_id.shape[-1]
    yv, cc, cs, t0, s_y, s_top, s_cc, s_cs = fused_scores(R, Bc, Bs)
    ids, ls = R.top_id, R.top_l
    noncand = (ids != cc[..., None]) & (ids != cs[..., None]) & (ids != yv[..., None])
    above = (noncand & (ls > s_y[..., None])).sum(-1)
    r = above + ((cc != yv) & (cc >= 0) & (s_cc > s_y)) + ((cs != yv) & (cs >= 0) & (cs != cc) & (s_cs > s_y))
    boosted = s_y > R.l_true
    unknown = (~boosted & (R.rank >= CAP)) | (above >= CAP - 2)
    return np.where(unknown | ~R.valid, 99, r)


def best_tree(rk, R, N, max_b=TREE_B):
    """the N most frequent rank prefixes over all starts of R (a prefix-closed set = a static tree)."""
    cnt = {}
    for a in np.nonzero(R.t >= 1)[0]:
        pre = ()
        for j in range(rk.shape[1]):
            r = int(rk[a, j])
            if r >= max_b:
                break
            pre = pre + (r,)
            cnt[pre] = cnt.get(pre, 0) + 1
    top = sorted(cnt.items(), key=lambda kv: (-kv[1], len(kv[0]), kv[0]))[:N]
    tree = set(p for p, _ in top)
    assert all(len(p) == 1 or p[:-1] in tree for p in tree)
    return tree


def tree_L(rk, tree):
    L = np.zeros(rk.shape[0], np.int64)
    for a in range(rk.shape[0]):
        pre = ()
        for j in range(rk.shape[1]):
            pre = pre + (int(rk[a, j]),)
            if pre not in tree:
                break
            L[a] = j + 1
    return L


def tree_shape(tree):
    depth = max(len(p) for p in tree)
    return {"nodes": len(tree), "depth": depth, "nodes_per_depth": [sum(len(p) == dd for p in tree) for dd in range(1, depth + 1)],
            "max_rank_used": max(max(p) for p in tree) + 1}


def tree_policy(R, rk, tree, idx_k=0):
    L = np.where(R.t >= 1, tree_L(rk, tree), 0)
    n = np.where(R.t >= 1, len(tree), 0)
    # head evaluations per tree: one per node that has children, plus the root expansion (not one per node)
    evals = 1 + len(set(p[:-1] for p in tree if len(p) > 1))
    hs = np.where(R.t >= 1, evals, 0)
    if idx_k:
        Li, di, _, _ = index_policy(R, idx_k)
        L = np.maximum(L, Li); n = n + di
    return L, n, hs


def tune_boosts(R, k=16, sweeps=2):
    """coordinate ascent on the held-out prompts; objective = tokens per pass of the fused chain at draft length k."""
    grid = [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 1000.0]
    vc = [0.0] * len(BUCKETS); vs = [0.0] * len(BUCKETS)

    def score():
        return R.dynamics(*fused_policy(R, k, table(vc), table(vs)))["tokens_per_pass"]
    best = score(); hist = [best]
    for _ in range(sweeps):
        for which in (vs, vc):
            for b in range(len(BUCKETS)):
                if which is vc and BUCKETS[b][1] < 2:
                    continue                                   # the context store has no order-1 matches
                keep = which[b]; cand_best = (best, keep)
                for g in grid:
                    if g == keep:
                        continue
                    which[b] = g
                    s = score()
                    if s > cand_best[0] + 1e-9:
                        cand_best = (s, g)
                which[b] = cand_best[1]; best = cand_best[0]
        hist.append(best)
    return vc, vs, hist


if __name__ == "__main__":
    t0 = time.time()
    val, test = Rep("val"), Rep("test")
    OUT = {"tag": tag, "model": name,
           "note": "token / pass counts only, hardware-independent; selection on the held-out store prompts, test used once; "
                   "default protocol: de-duplicated suffix store, prompts without an identical store prompt",
           "test_prompts": int(test.nd), "test_prompts_dropped_identical_store_prompt": test.n_twin, "test_tokens": int(test.NT),
           "val_prompts": int(val.nd), "val_prompts_dropped_identical_store_prompt": val.n_twin, "val_tokens": int(val.NT)}

    # 1. index drafts alone
    OUT["index"] = {}
    for nm, kw in (("context", dict(use_st=False)), ("self", dict(use_ctx=False)), ("self+context", {})):
        OUT["index"][nm] = {str(k): test.dynamics(*index_policy(test, k, **kw)[:3]) for k in KS}
    # M15 reproduction: all 300 prompts, original full store; then the effect of the de-duplication
    ref = json.load(open(os.path.join(ROOT, "results", f"exp03b_replay_{name}.json")))
    tF, tA = Rep("test", keep="all", full_store=True), Rep("test", keep="all")
    dF = {k: tF.dynamics(*index_policy(tF, k)[:3]) for k in (4, 16)}
    OUT["m15_check"] = {"all_prompts_full_store_k16": dF[16]["tokens_per_pass"], "exp03b_k16": ref["sources"]["self+context"]["16"]["speed_ratio_alpha0"],
                        "all_prompts_full_store_passes_k16": dF[16]["passes"], "exp03b_passes_k16": ref["sources"]["self+context"]["16"]["passes"],
                        "all_prompts_full_store_k4": dF[4]["tokens_per_pass"], "exp03b_k4": ref["sources"]["self+context"]["4"]["speed_ratio_alpha0"],
                        "all_prompts_dedup_store_k16": tA.dynamics(*index_policy(tA, 16)[:3])["tokens_per_pass"],
                        "prompts_without_twin_dedup_store_k16": OUT["index"]["self+context"]["16"]["tokens_per_pass"],
                        "all_prompts_dedup_store_self_only_k16": tA.dynamics(*index_policy(tA, 16, use_ctx=False)[:3])["tokens_per_pass"],
                        "all_prompts_full_store_self_only_k16": tF.dynamics(*index_policy(tF, 16, use_ctx=False)[:3])["tokens_per_pass"],
                        "exp03b_self_k16": ref["sources"]["self"]["16"]["speed_ratio_alpha0"]}
    print("M15 check", OUT["m15_check"], flush=True)

    if test.has_head:
        K = test.K
        # 2. head alone
        KS = tuple(k for k in KS if k <= K)
        OUT["head"] = {str(k): test.dynamics(*head_policy(test, k)) for k in KS}
        OUT["head_val"] = {str(k): val.dynamics(*head_policy(val, k)) for k in KS}
        ok = (test.rank == 0) & test.valid
        ld = np.cumprod(ok, axis=1).astype(bool)
        prev = np.concatenate([test.valid[:, :1], ld[:, :-1] & test.valid[:, 1:]], 1)
        OUT["agreement_test"] = {
            "note": "depth j = j-th token the head drafts (the task's 'step j+1'; its step 1 is the target's own token, 0 mismatches in 10a)",
            "by_depth_true_tokens_fed": [float(ok[:, j].sum() / max(test.valid[:, j].sum(), 1)) for j in range(K)],
            "by_depth_given_all_earlier_right": [float(ld[:, j].sum() / max(prev[:, j].sum(), 1)) for j in range(K)],
            "n_given_all_earlier_right": [int(prev[:, j].sum()) for j in range(K)],
            "top2_recall_by_depth": [float(((test.rank < 2) & test.valid)[:, j].sum() / max(test.valid[:, j].sum(), 1)) for j in range(K)],
            "top4_recall_by_depth": [float(((test.rank < 4) & test.valid)[:, j].sum() / max(test.valid[:, j].sum(), 1)) for j in range(K)],
            "top8_recall_by_depth": [float(((test.rank < 8) & test.valid)[:, j].sum() / max(test.valid[:, j].sum(), 1)) for j in range(K)]}
        print("head", {k: round(v["tokens_per_pass"], 3) for k, v in OUT["head"].items()}, flush=True)
        if LIGHT or not hasattr(test, "chain_tok"):
            OUT["seconds"] = time.time() - t0
            json.dump(OUT, open(os.path.join(ROOT, "results", f"exp10d_policies_{name}_{tag}.json"), "w"), indent=1)
            sys.exit(0)
        # consistency: free-running chain == teacher-forced rank-0 prefix
        Lfree = lead(test.chain_tok == test.Y[:, :K]); Ltf = lead(ok)
        OUT["free_vs_teacher_forced_lead_mismatches"] = int((Lfree != Ltf).sum())
        print("free-vs-tf mismatches", OUT["free_vs_teacher_forced_lead_mismatches"], flush=True)
        # 2b. confidence-cut chains (fewer drafted positions per pass); theta chosen per alpha on held-out later, all reported
        OUT["head_conf"] = {}
        for th in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7):
            OUT["head_conf"][str(th)] = {"test": test.dynamics(*head_conf_policy(test, 16, th)), "val": val.dynamics(*head_conf_policy(val, 16, th))}

        # 3. switch
        OUT["switch"] = {}
        for k in KS:
            sc = {n: val.dynamics(*switch_policy(val, k, n))["tokens_per_pass"] for n in range(1, 18)}
            nb = max(sc, key=sc.get)
            OUT["switch"][str(k)] = {"n_chosen_on_val": nb, "val_by_n": sc, "test": test.dynamics(*switch_policy(test, k, nb)),
                                     "test_by_n": {n: test.dynamics(*switch_policy(test, k, n))["tokens_per_pass"] for n in (1, 2, 3, 4, 6, 8, 12, 16, 17)}}
        print("switch", {k: (v["n_chosen_on_val"], round(v["test"]["tokens_per_pass"], 3)) for k, v in OUT["switch"].items()}, flush=True)

        # 4. fused chain
        vc, vs, hist = tune_boosts(val)
        Bc, Bs = table(vc), table(vs)
        OUT["fused"] = {"buckets": BUCKETS, "bias_context": vc, "bias_store": vs, "val_objective_history": hist,
                        "test": {str(k): test.dynamics(*fused_policy(test, k, Bc, Bs)) for k in KS},
                        "val": {str(k): val.dynamics(*fused_policy(val, k, Bc, Bs)) for k in KS}}
        Cf = fused_correct(test, Bc, Bs)
        ldf = np.cumprod(Cf, axis=1).astype(bool)
        prevf = np.concatenate([test.valid[:, :1], ldf[:, :-1] & test.valid[:, 1:]], 1)
        OUT["fused"]["agreement_test_by_depth_true_tokens_fed"] = [float(Cf[:, j].sum() / max(test.valid[:, j].sum(), 1)) for j in range(K)]
        OUT["fused"]["agreement_test_given_all_earlier_right"] = [float(ldf[:, j].sum() / max(prevf[:, j].sum(), 1)) for j in range(K)]
        print("fused", vc, vs, {k: round(v["tokens_per_pass"], 3) for k, v in OUT["fused"]["test"].items()}, flush=True)

        # 5. trees
        OUT["trees"] = {}
        rk_v = np.where(val.valid, np.minimum(val.rank, 99), 99); rk_t = np.where(test.valid, np.minimum(test.rank, 99), 99)
        fr_v, fr_t = fused_rank(val, Bc, Bs), fused_rank(test, Bc, Bs)
        for N in NODES:
            tr = best_tree(rk_v, val, N)
            tf = best_tree(fr_v, val, N)
            e = {"head_tree_shape": tree_shape(tr), "fused_tree_shape": tree_shape(tf),
                 "head_tree_nodes": sorted([list(p) for p in tr], key=lambda p: (len(p), p)),
                 "fused_tree_nodes": sorted([list(p) for p in tf], key=lambda p: (len(p), p)),
                 "head": test.dynamics(*tree_policy(test, rk_t, tr)),
                 "head_val": val.dynamics(*tree_policy(val, rk_v, tr)),
                 "head+index_chain": {str(k): test.dynamics(*tree_policy(test, rk_t, tr, idx_k=k)) for k in (4, 16)},
                 "fused": test.dynamics(*tree_policy(test, fr_t, tf)),
                 "fused_val": val.dynamics(*tree_policy(val, fr_v, tf)),
                 "fused+index_chain_at_first_pass_only": None}
            # fused tree, and the plain index chain at the first pass of each prompt (no state yet)
            L, n, hs = tree_policy(test, fr_t, tf)
            Li, di, _, _ = index_policy(test, 16)
            first = test.t == 0
            e["fused+index_chain_at_first_pass_only"] = test.dynamics(np.where(first, Li, L), np.where(first, di, n), hs)
            OUT["trees"][str(N)] = e
            print("tree", N, e["head_tree_shape"], round(e["head"]["tokens_per_pass"], 3), "fused", round(e["fused"]["tokens_per_pass"], 3),
                  "head+idx16", round(e["head+index_chain"]["16"]["tokens_per_pass"], 3), flush=True)
        # by category for the main configurations
        import gzip
        G = json.load(gzip.open(os.path.join(ROOT, "results", f"exp03_gen_{name}.json.gz"), "rt"))
        cats = [G["test"][i]["category"] for i in test.doc_index]

        def by_cat(pol):
            L, dr, hs = pol
            res = {}
            for c in sorted(set(cats)):
                T = P = 0
                for i in range(test.nd):
                    if cats[i] != c:
                        continue
                    a, Td = int(test.off[i]), int(test.Ts[i]); t = 0
                    while t < Td:
                        t += min(int(L[a + t]) + 1, Td - t); P += 1
                    T += Td
                res[c] = {"tokens": T, "tokens_per_pass": T / P}
            return res
        OUT["by_category_k16"] = {"index": by_cat(index_policy(test, 16)[:3]), "head": by_cat(head_policy(test, 16)),
                                  "fused": by_cat(fused_policy(test, 16, Bc, Bs))}
        # the same settings on ALL test prompts (including those with an identical prompt in the store / in the
        # training set of heads trained before the correction), de-duplicated store
        frA = fused_rank(tA, Bc, Bs); rkA = np.where(tA.valid, np.minimum(tA.rank, 99), 99)
        AP = {"prompts": int(tA.nd), "tokens": int(tA.NT), "index": {str(k): tA.dynamics(*index_policy(tA, k)[:3]) for k in KS},
              "head": {str(k): tA.dynamics(*head_policy(tA, k)) for k in KS},
              "fused": {str(k): tA.dynamics(*fused_policy(tA, k, Bc, Bs)) for k in KS}, "trees": {}}
        for N in NODES:
            e = OUT["trees"][str(N)]
            tr = set(tuple(p) for p in e["head_tree_nodes"]); tf = set(tuple(p) for p in e["fused_tree_nodes"])
            L, n, hs = tree_policy(tA, frA, tf)
            Li, di, _, _ = index_policy(tA, 16)
            first = tA.t == 0
            AP["trees"][str(N)] = {"head": tA.dynamics(*tree_policy(tA, rkA, tr)), "head+index_chain16": tA.dynamics(*tree_policy(tA, rkA, tr, idx_k=16)),
                                   "fused": tA.dynamics(np.where(first, Li, L), np.where(first, di, n), hs)}
        OUT["all_test_prompts"] = AP
        # uniform table of every policy on both splits (for the cost model of 10h: choose on val, report test)
        POL = {}

        def add(nm, fv, ft):
            POL[nm] = {"val": val.dynamics(*fv), "test": test.dynamics(*ft)}
        for k in KS:
            add(f"index k={k}", index_policy(val, k)[:3], index_policy(test, k)[:3])
            add(f"context k={k}", index_policy(val, k, use_st=False)[:3], index_policy(test, k, use_st=False)[:3])
            add(f"head k={k}", head_policy(val, k), head_policy(test, k))
            add(f"fused k={k}", fused_policy(val, k, Bc, Bs), fused_policy(test, k, Bc, Bs))
            nb = OUT["switch"][str(k)]["n_chosen_on_val"]
            add(f"switch k={k} n={nb}", switch_policy(val, k, nb), switch_policy(test, k, nb))
        for mn in (2, 3, 4):
            for k in (2, 4):
                add(f"index k={k} min_order={mn}", index_policy(val, k, ctx_min=max(2, mn), st_min=mn)[:3],
                    index_policy(test, k, ctx_min=max(2, mn), st_min=mn)[:3])
        for th in (0.05, 0.1, 0.2, 0.3, 0.5, 0.7):
            add(f"head conf>={th} k<=16", head_conf_policy(val, 16, th), head_conf_policy(test, 16, th))
        for N in NODES:
            e = OUT["trees"][str(N)]
            tr = set(tuple(p) for p in e["head_tree_nodes"]); tf = set(tuple(p) for p in e["fused_tree_nodes"])
            add(f"head tree N={N}", tree_policy(val, rk_v, tr), tree_policy(test, rk_t, tr))
            add(f"head tree N={N} + index chain 16", tree_policy(val, rk_v, tr, idx_k=16), tree_policy(test, rk_t, tr, idx_k=16))
            res = []
            for R_, fr in ((val, fr_v), (test, fr_t)):
                L, n, hs = tree_policy(R_, fr, tf)
                Li, di, _, _ = index_policy(R_, 16)
                first = R_.t == 0
                res.append((np.where(first, Li, L), np.where(first, di, n), hs))
            add(f"fused tree N={N}", res[0], res[1])
        # smaller trees for costly verification
        for N in (2, 3, 4, 6):
            tr = best_tree(rk_v, val, N); tf = best_tree(fr_v, val, N)
            add(f"head tree N={N}", tree_policy(val, rk_v, tr), tree_policy(test, rk_t, tr))
            res = []
            for R_, fr in ((val, fr_v), (test, fr_t)):
                L, n, hs = tree_policy(R_, fr, tf)
                Li, di, _, _ = index_policy(R_, 16)
                first = R_.t == 0
                res.append((np.where(first, Li, L), np.where(first, di, n), hs))
            add(f"fused tree N={N}", res[0], res[1])
        OUT["policies"] = POL
    OUT["seconds"] = time.time() - t0
    json.dump(OUT, open(os.path.join(ROOT, "results", f"exp10d_policies_{name}_{tag}.json"), "w"), indent=1)
    print("done", round(OUT["seconds"]), "s")
