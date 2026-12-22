"""Tree speculation replay (implementations/p7_tree.py): the chain tree must reproduce the single-chain replay of
p7_replay exactly, rank 1 must be the drafter's own greedy token, and trees must behave as sets of rank paths."""
import os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "implementations"))
from escape_lm import Head, build_index  # noqa: E402
from p7_tiny import TinyDrafter  # noqa: E402
import p7_replay as pr  # noqa: E402
import p7_tree as pt  # noqa: E402

NL, EOT = 198, 50256
V, D, L, T, M = 30, 64, 2, 96, 8


def setup(seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cmap = np.concatenate([[EOT, -1, NL], 1000 + np.arange(V - 3)]).astype(np.int64)      # compact id -> "GPT-2" id
    inv = np.full(50257, 1, dtype=np.int64); inv[cmap[2:]] = np.arange(2, V); inv[EOT] = 0
    train = rng.integers(0, V, size=8000).astype(np.uint16)
    IDX = build_index(train, V)
    model = Head(V, D, L, T, M, IDX, 0, True).eval()
    for _, p in model.named_parameters():
        torch.nn.init.normal_(p, std=0.4)
    with torch.no_grad():
        model.esc.bias.fill_(0.0)
    tiny = TinyDrafter(model.state_dict(), IDX, M, engine="fast")
    return cmap, inv, tiny, rng


def make_items(cmap, inv, tiny, rng, n_items=14, n_new=40):
    """'target outputs' that often follow the drafter (so drafts get accepted) and contain NL NL, lone NL and NL EOT."""
    dr = pr.TinyNetDrafter(tiny, cmap, inv)
    items = []
    for it in range(n_items):
        prompt = [int(cmap[c]) for c in rng.integers(3, V, size=6)]
        if it == 3:
            prompt[-1] = NL                                   # a prompt that ends inside a possible pair
        dr.start(prompt)
        gen = []
        while len(gen) < n_new and (not gen or gen[-1] != EOT):
            u = rng.random()
            if u < 0.62:
                d = dr.draft(2)[0][:int(rng.integers(1, 3))]  # follow the drafter (one or two target tokens)
                new = d if d else [int(cmap[rng.integers(3, V)])]
            elif u < 0.74:
                new = [NL, NL]
            elif u < 0.80:
                new = [NL]
            elif u < 0.84 and len(gen) > 10:
                new = [NL, EOT]
            else:
                new = [int(cmap[rng.integers(3, V)])]
            new = new[:n_new - len(gen)]
            if EOT in new:
                new = new[:new.index(EOT) + 1]
            gen += new; dr.push(new)
        items.append({"prompt": prompt, "gen": gen})
    return items


def tables(items, cmap, inv, tiny):
    lay = pr.Layout(cmap, inv)
    docs = []
    for it in items:
        st = pt.structure(it["prompt"], it["gen"], lay)
        R = tiny.rank_table(st["prompt_D"] + st["ctx_D"], len(st["prompt_D"]), st["true_D"], lay.nl_c, top=M)
        docs.append((st["typ"], st["di"], R))
    return docs


def test_chain_tree_reproduces_single_chain_replay_exactly():
    cmap, inv, tiny, rng = setup(0)
    items = make_items(cmap, inv, tiny, rng)
    kinds = set(g for it in items for g in it["gen"])
    assert NL in kinds and EOT in kinds
    docs = tables(items, cmap, inv, tiny)
    tab = pr.build_table(items, pr.TinyNetDrafter(tiny, cmap, inv), K=16)
    accepted_any = False
    for k in (1, 2, 3, 5, 8, 16):
        Ts, Ps, Ds, Ls = pr.scan(tab["M"], tab["D"], tab["off"], k, max_new=40)
        Tt, Pt, Lt = pt.replay(pt.chain(k), docs, col=0, t_cap=k, max_new=40)
        assert Tt.tolist() == Ts.tolist() and Pt.tolist() == Ps.tolist() and Lt.tolist() == Ls.tolist(), k
        accepted_any |= Ls.max() > 1
    assert accepted_any


def test_rank_one_is_the_drafters_greedy_token():
    cmap, inv, tiny, rng = setup(1)
    lay = pr.Layout(cmap, inv)
    for trial in range(5):
        ctx = rng.integers(2, V, size=30).tolist()
        tiny.reset(ctx[:8]); greedy = []
        for i in range(8, 30):                               # teacher-forced greedy tokens of the drafter
            greedy.append(int(tiny.draft(1)[0][0])); tiny.accept([ctx[i]])
        Rg = tiny.rank_table(ctx, 8, greedy, lay.nl_c, top=M)
        assert (Rg[:, 0] == 1).all() or all(g == 1 for g, r in zip(greedy, Rg[:, 0]) if r != 1)     # UNK has no rank
        R = tiny.rank_table(ctx, 8, ctx[8:], lay.nl_c, top=M)
        for i in range(len(R)):
            assert (R[i, 0] == 1) == (greedy[i] == ctx[8 + i] and ctx[8 + i] != 1)
            assert 0 <= R[i, 3] <= M and 0 <= R[i, 0] <= M
            if ctx[8 + i] == lay.nl_c:
                assert R[i, 0] == R[i, 1] and R[i, 3] == R[i, 4]


def test_trees_are_prefix_closed_sets_and_more_nodes_never_hurt():
    cmap, inv, tiny, rng = setup(2)
    items = make_items(cmap, inv, tiny, rng, n_items=20)
    docs = tables(items, cmap, inv, tiny)
    for mk, n in ((pt.chain, 8), (pt.comb2, 8), (pt.binary, 12), (lambda n: pt.k_chains(n, 2), 8)):
        t = mk(n)
        assert t.n == n
        ps = set(t.paths())
        assert all(p[:-1] in ps or len(p) == 1 for p in ps)
    fit, freq, n_pos = pt.fit_tree([R[:, 0] for _, _, R in docs], 16, top=M)
    ps = fit.paths()
    assert fit.n == 16 and all(p[:-1] in set(ps) or len(p) == 1 for p in ps)
    assert all(freq[p] <= freq[p[:-1]] for p in ps if len(p) > 1)          # a path is never more frequent than its prefix
    # adding nodes to a tree can only lengthen what a pass accepts (same start position)
    small, big = pt.chain(4), pt.comb2(8)
    assert set(small.paths()) <= set(big.paths())
    for typ, di, R in docs:
        for t in range(len(typ)):
            assert pt.accepted(big, typ, di, R, t, len(typ), 99) >= pt.accepted(small, typ, di, R, t, len(typ), 99)
    # the n-gram order gives a valid (usually worse) drafter too
    Tn, Pn, _ = pt.replay(pt.chain(8), docs, col=3)
    Tm, Pm, _ = pt.replay(pt.chain(8), docs, col=0)
    assert Tn.sum() == Tm.sum() and Pn.sum() >= 1
