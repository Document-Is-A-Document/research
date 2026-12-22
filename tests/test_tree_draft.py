import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "implementations"))
import tree_draft as td                                        # noqa: E402
from suffix_store import SuffixStore, ContextStore             # noqa: E402

SEP = 99


def corpus(rng, n_docs=40, vocab=6, lo=5, hi=40):
    seq = []
    for _ in range(n_docs):
        seq += list(rng.integers(0, vocab, rng.integers(lo, hi))) + [SEP]
    return np.asarray(seq, dtype=np.int64)


def ref_candidates(seq, L, corp, max_n=16, use_ctx=True, use_store=True, ctx_min_n=1, prio=None):
    """Brute-force statement of the drafter's definition."""
    prio = td.default_prio(max_n, ctx_min_n) if prio is None else prio
    ctx = [int(x) for x in seq[:L]]
    cm = []
    if use_ctx:
        for e in range(L - 2, -1, -1):                         # most recent first
            m = 0
            while m < max_n and e - m >= 0 and ctx[e - m] == ctx[L - 1 - m]:
                m += 1
            while m > 0 and prio[0, m] < 0:
                m -= 1
            if m > 0:
                cm.append((e, m))
    mc = max([m for _, m in cm], default=0)
    sm = {}
    if use_store:
        c = [int(x) for x in corp]
        for n in range(1, min(max_n, L) + 1):
            occ = [i for i in range(n - 1, len(c) - 1) if c[i - n + 1:i + 1] == ctx[L - n:L] and c[i + 1] != SEP]
            if not occ:
                break
            sm[n] = occ
    ms = max(sm, default=0)
    levels = []
    for n in range(max(mc, ms), 0, -1):
        if n <= mc and any(m == n for _, m in cm) and prio[0, n] >= 0:
            levels.append((prio[0, n], 0, n))
        if n <= ms and prio[1, n] >= 0:
            levels.append((prio[1, n], 1, n))
    levels.sort(key=lambda x: -x[0])                           # stable
    out = []
    for _, src, n in levels:
        if src == 0:
            succ = [ctx[e + 1] for e, m in cm if m >= n]       # recency order
            cnt = {}
            for s in succ:
                cnt[s] = cnt.get(s, 0) + 1
            order = sorted(cnt, key=lambda s: (-cnt[s], succ.index(s)))
        else:
            cnt, last = {}, {}
            for i in sm[n]:
                s = c[i + 1]
                cnt[s] = cnt.get(s, 0) + 1
                last[s] = i
            order = sorted(cnt, key=lambda s: (-cnt[s], -last[s]))[:td.MAXC]
        for s in order:
            if s not in [x[0] for x in out] and len(out) < td.MAXC:
                out.append((s, n, src))
    return out, mc, ms


def test_candidates_match_bruteforce():
    rng = np.random.default_rng(0)
    corp = corpus(rng)
    store = td.RankedStore(corp, SEP, max_n=6)
    for variant in range(4):
        kw = [dict(), dict(use_store=False), dict(use_ctx=False), dict(ctx_min_n=2)][variant]
        d = td.TreeDrafter(store if kw.get("use_store", True) else None, max_n=6, **{k: v for k, v in kw.items() if k != "use_store"})
        for _ in range(60):
            L = int(rng.integers(1, 60))
            seq = rng.integers(0, 6, L)
            d.seq[:L] = seq
            toks, ns, srcs, mc, ms = d.cands(L)
            ref, rmc, rms = ref_candidates(seq, L, corp, max_n=6, use_ctx=kw.get("use_ctx", True),
                                           use_store=kw.get("use_store", True), ctx_min_n=kw.get("ctx_min_n", 1))
            assert [(int(a), int(b), int(c)) for a, b, c in zip(toks, ns, srcs)] == ref
            assert (mc, ms) == (rmc, rms)
            assert len(set(toks.tolist())) == len(toks) <= td.MAXC


def test_custom_priority_and_causality():
    rng = np.random.default_rng(1)
    corp = corpus(rng)
    store = td.RankedStore(corp, SEP, max_n=5)
    prio = rng.random((2, 6))
    prio[:, 0] = -1
    prio[0, 3] = -1                                           # one level switched off
    d = td.TreeDrafter(store, max_n=5, prio=prio)
    for _ in range(60):
        L = int(rng.integers(1, 50))
        seq = rng.integers(0, 6, 80)
        d.seq[:80] = seq
        a = d.cands(L)
        ref, _, _ = ref_candidates(seq, L, corp, max_n=5, prio=prio)
        assert [(int(x), int(y), int(z)) for x, y, z in zip(a[0], a[1], a[2])] == ref
        d.seq[L:80] = rng.integers(0, 6, 80 - L)              # tokens at and after L must not matter
        b = d.cands(L)
        assert all(np.array_equal(x, y) for x, y in zip(a[:3], b[:3])) and a[3:] == b[3:]


def all_nodes(seq, L, corp, table, key_mode, max_depth, eos, max_n):
    """every candidate node up to max_depth with its path score (brute force)."""
    out = []

    def rec(prefix, score, depth):
        s = np.concatenate([seq[:L], np.asarray(prefix, dtype=np.int64)])
        ref, mc, ms = ref_candidates(s, len(s), corp, max_n=max_n)
        if not ref:
            return
        key = max(mc, ms) if key_mode == 1 else 0
        for r, (tok, n, src) in enumerate(ref):
            sc = score * table[key, r]
            out.append((sc, tuple(prefix) + (tok,)))
            if depth + 1 < max_depth and tok != eos:
                rec(list(prefix) + [tok], sc, depth + 1)
    rec([], 1.0, 0)
    return out


def tree_paths(d, n):
    paths = []
    for i in range(n):
        p, j = [], i
        while j >= 0:
            p.append(int(d.ntok[j])); j = int(d.npar[j])
        assert len(p) == d.ndep[i]
        paths.append(tuple(reversed(p)))
    return paths


def test_bestfirst_is_top_n_and_prefix_closed():
    rng = np.random.default_rng(2)
    corp = corpus(rng, vocab=4)
    store = td.RankedStore(corp, SEP, max_n=4)
    for key_mode in (0, 1):
        table = rng.random((td.KEY_SIZES[key_mode], td.MAXC)) * 0.9 + 0.05
        for N in (1, 5, 12):
            d = td.TreeDrafter(store, {"kind": "bestfirst", "table": table, "key_mode": key_mode, "N": N}, eos=3, max_n=4)
            for _ in range(8):
                L = int(rng.integers(3, 30))
                seq = rng.integers(0, 4, L)
                d.start(seq)
                n = d.build(3)
                paths = tree_paths(d, n)
                ref = sorted(all_nodes(seq, L, corp, table, key_mode, 3, 3, 4), key=lambda x: -x[0])
                assert n == min(N, len(ref))
                score_of = {p: s for s, p in ref}
                assert np.allclose([score_of[p] for p in paths], d.nscore[:n])        # every node is a real candidate path
                assert np.allclose(sorted(d.nscore[:n], reverse=True), [s for s, _ in ref[:n]])   # and they are the top n (ties aside)
                assert all(len(p) == 1 or p[:-1] in paths for p in paths)             # prefix closed
                for i in range(n):                            # parents first; siblings distinct; depth limit; no child of EOS
                    assert d.npar[i] < i and d.ndep[i] <= 3
                    assert d.npar[i] < 0 or d.ntok[d.npar[i]] != 3
                assert len(set(paths)) == n
                assert np.array_equal(d.seq[:L], seq)         # the real context is untouched


def test_bestfirst_threshold():
    rng = np.random.default_rng(3)
    corp = corpus(rng, vocab=4)
    store = td.RankedStore(corp, SEP, max_n=4)
    table = rng.random((1, td.MAXC)) * 0.9 + 0.05
    d = td.TreeDrafter(store, {"kind": "bestfirst", "table": table, "key_mode": 0, "N": 500, "min_score": 0.2}, max_n=4)
    seq = rng.integers(0, 4, 20)
    d.start(seq)
    n = d.build(4)
    ref = [p for s, p in all_nodes(seq, 20, corp, table, 0, 4, -1, 4) if s >= 0.2]
    assert sorted(tree_paths(d, n)) == sorted(ref) and (d.nscore[:n] >= 0.2).all()


def test_static_shapes():
    rng = np.random.default_rng(4)
    corp = corpus(rng, vocab=5)
    store = td.RankedStore(corp, SEP, max_n=4)
    assert td.make_trie(td.full_paths(2, 3))[1] == 14 and td.make_trie(td.comb_paths(4, 3))[1] == 12
    assert td.make_trie(td.chain_paths(7))[1] == 7
    for paths in (td.full_paths(2, 3), td.comb_paths(3, 4), td.chain_paths(5), [(2, 1, 3), (1,)]):
        trie, nn = td.make_trie(paths)
        closed = {tuple(p[:i]) for p in paths for i in range(1, len(p) + 1)}
        d = td.TreeDrafter(store, {"kind": "static", "trie": trie, "N": nn}, max_n=4)
        for _ in range(10):
            L = int(rng.integers(3, 30))
            seq = rng.integers(0, 5, L)
            d.start(seq)
            n = d.build(10)
            want = []
            for rp in closed:                                  # follow each rank path with the brute-force drafter
                s, toks, ok = list(seq), [], True
                for r in rp:
                    ref, _, _ = ref_candidates(np.asarray(s), len(s), corp, max_n=4)
                    if r > len(ref):
                        ok = False
                        break
                    toks.append(ref[r - 1][0]); s.append(ref[r - 1][0])
                if ok:
                    want.append(tuple(toks))
            assert sorted(tree_paths(d, n)) == sorted(want)


def test_top_paths_independence():
    q = np.array([0.5, 0.2, 0.1] + [0.0] * 13)
    paths = td.top_paths(q, 6)
    probs = {p: float(np.prod([q[r - 1] for r in p])) for p in paths}
    assert paths[0] == (1,) and len(set(paths)) == 6 and abs(sum(probs.values()) - 1.275) < 1e-9   # 0.5 .25 .2 .125 .1 .1
    for p in paths:
        assert len(p) == 1 or p[:-1] in paths                  # prefix closed


def test_accept_and_replay_invariants():
    rng = np.random.default_rng(5)
    corp = corpus(rng, vocab=5)
    store = td.RankedStore(corp, SEP, max_n=6)
    items = [{"prompt": list(rng.integers(0, 5, 12)), "gen": list(rng.integers(0, 5, int(rng.integers(1, 40))))} for _ in range(20)]
    d = td.TreeDrafter(store, {"kind": "none"}, max_n=6)
    rep = td.replay(d, items, 64)
    assert all(T == p and n == 0 for T, p, n, _ in rep)        # no drafts: one token per pass
    table = np.full((1, td.MAXC), 0.3)
    prev = None
    for N in (1, 4, 16, 64):
        d.set_policy({"kind": "bestfirst", "table": table, "key_mode": 0, "N": N})
        rep = td.replay(d, items, 64)
        for (T, p, n, Ls), it in zip(rep, items):
            assert sum(min(L + 1, 10 ** 9) for L in Ls) >= T and len(Ls) == p and n <= N * p
            t = 0
            for L in Ls:                                       # advances partition the output
                t += min(L + 1, T - t)
            assert t == T
        if prev is not None:                                   # a full 16-ary tree of depth 1 contains every smaller one
            pass
        prev = rep
    # width-16 depth-1 tree accepts exactly when the true token is among the candidates
    trie, nn = td.make_trie(td.full_paths(16, 1))
    d.set_policy({"kind": "static", "trie": trie, "N": nn})
    rep = td.replay(d, items, 64)
    d2 = td.TreeDrafter(store, max_n=6)
    for (T, p, n, Ls), it in zip(rep, items):
        res = td.teacher_forced(d2, [it])[0]
        t = 0
        for L in Ls:
            assert L == int(res[t, 0] >= 0) or t == T - 1
            t += min(L + 1, T - t)


def test_legacy_chain_equals_exp03b_replay():
    """the tree harness with policy 'legacy' counts exactly the passes of experiments/03b_replay.py (copied below)."""
    rng = np.random.default_rng(6)
    MAX_N = 8
    docs = [{"prompt": list(rng.integers(0, 6, 10)), "gen": list(rng.integers(0, 6, int(rng.integers(5, 60))))} for _ in range(60)]
    seq = []
    for dd in docs[:40]:
        seq += dd["prompt"][-4:] + dd["gen"] + [SEP]
    S = SuffixStore(np.asarray(seq, dtype=np.int64), SEP, max_n=MAX_N)
    for use_ctx, use_store, k in ((True, True, 16), (True, False, 4), (False, True, 8)):
        want = []
        for it in docs[40:]:
            y, p = it["gen"], it["prompt"]
            T = len(y); full = list(p) + list(y)
            cs = None
            if use_ctx:
                cs = ContextStore(max_n=MAX_N, min_n=2); cs.extend(p)
            t, passes = 0, 0
            while t < T:
                best, bn = [], 0
                if cs is not None:
                    dr, n = cs.draft(k)
                    if n > bn and len(dr):
                        best, bn = dr, n
                if use_store:
                    dr, n, _, _ = S.draft(full[max(0, len(p) + t - MAX_N):len(p) + t], k)
                    if n > bn and len(dr):
                        best, bn = dr, n
                L = 0
                while L < len(best) and t + L < T and int(best[L]) == y[t + L]:
                    L += 1
                adv = min(L + 1, T - t)
                if cs is not None:
                    cs.extend(y[t:t + adv])
                t += adv; passes += 1
            want.append(passes)
        d = td.TreeDrafter(None, {"kind": "legacy", "N": k}, max_n=MAX_N,
                           legacy={"store": S if use_store else None, "ctx": use_ctx})
        rep = td.replay(d, docs[40:], 1 << 20)
        assert [r[1] for r in rep] == want


def test_fit_tables_are_distributions():
    rng = np.random.default_rng(7)
    corp = corpus(rng, vocab=5)
    store = td.RankedStore(corp, SEP, max_n=6)
    items = [{"prompt": list(rng.integers(0, 5, 12)), "gen": list(rng.integers(0, 5, 50))} for _ in range(30)]
    d = td.TreeDrafter(store, max_n=6)
    res = td.teacher_forced(d, items)
    tabs = td.fit_tables(res)
    for mode, t in tabs.items():
        assert t.shape == (td.KEY_SIZES[mode], td.MAXC) and (t >= 0).all() and (t.sum(1) <= 1 + 1e-9).all()
    allr = np.concatenate(res)
    assert abs(tabs[0][0].sum() - (allr[:, 0] >= 0).mean()) < 1e-3
    # keys computed in numba during tree building equal keys_of on the same statistics
    for mode in (1, 2, 3, 4, 5):
        k = td.keys_of(allr, mode)
        for i in rng.integers(0, len(allr), 50):
            r = allr[i]
            assert td.feat_key(mode, r[2], r[3], r[1], r[4], r[5], r[11] if mode == 5 else r[10]) == k[i]


def test_previous_token_feature_matches_teacher_forcing():
    """mode 4: the class of the previous token used while a tree is built (from the parent's rank, or by a lookup at
    the root) is the class recorded by the teacher-forced statistics along the same tokens."""
    rng = np.random.default_rng(8)
    corp = corpus(rng, vocab=5)
    store = td.RankedStore(corp, SEP, max_n=6)
    d = td.TreeDrafter(store, max_n=6)
    for _ in range(20):
        prompt, gen = list(rng.integers(0, 5, 12)), list(rng.integers(0, 5, 30))
        res = td.teacher_forced(d, [{"prompt": prompt, "gen": gen}])[0]
        full = np.asarray(prompt + gen, dtype=np.int64)
        for t in range(len(gen)):
            d.seq[:len(full)] = full
            pc = td.prev_class(d.seq, len(prompt) + t, d.st, d.max_n, d.use_ctx, d.use_store, d.ctx_cap, d.prio, d.out, d.wk)
            assert pc == res[t, 10]
            if t > 0:
                assert pc == (2 if res[t - 1, 0] < 0 else (0 if res[t - 1, 0] == 0 else 1))
            rl = td.run_length(d.seq, len(prompt) + t, d.st, d.max_n, d.use_ctx, d.use_store, d.ctx_cap, d.prio, d.out, d.wk)
            assert rl == res[t, 11]                            # mode 5: the run of first-candidate hits, by lookups = by teacher forcing
        # mode 5 inside a tree: a node's run is its parent's run + 1 if it is a first candidate, else 0, and the root
        # starts from the run of the real context
        table5 = rng.random((td.KEY_SIZES[5], td.MAXC)) * 0.9 + 0.05
        d.set_policy({"kind": "bestfirst", "table": table5, "key_mode": 5, "N": 25})
        d.start(np.asarray(prompt + gen[:10], dtype=np.int64))
        n = d.build(5)
        root_run = res[10, 11]
        for i in range(n):
            par_run = root_run if d.npar[i] < 0 else d.nstat[d.npar[i]]
            assert d.nstat[i] == (min(par_run + 1, td.RUN_CAP) if d.nrank[i] == 0 else 0)
        d.set_policy({"kind": "none"})
    # with a table that only favours "previous token was the first candidate", every lower-ranked node of the
    # tree below the root level hangs under a rank-1 node
    table = np.full((td.KEY_SIZES[4], td.MAXC), 1e-6)
    table[0::3, :] = 0.5
    table[:, 0] = np.maximum(table[:, 0], 0.4)
    d.set_policy({"kind": "bestfirst", "table": table, "key_mode": 4, "N": 30})
    d.start(np.asarray(rng.integers(0, 5, 25), dtype=np.int64))
    n = d.build(6)
    assert n > 5
    for i in range(n):
        if d.npar[i] >= 0 and d.nrank[i] > 0:
            assert d.nrank[d.npar[i]] == 0
