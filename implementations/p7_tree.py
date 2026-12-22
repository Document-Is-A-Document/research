"""Multi-draft ("tree") speculation with the tiny model as drafter: offline replay from rank sequences (task p7, addition).

Prior art, treated as known: SpecTr (2310.15141), Sequoia (2402.12374), The N-Grammys (2411.03786). Nothing here is new
as an idea; this is the measurement for our free drafters.

A TREE is a prefix-closed set of rank paths (r1, r2, ...): node (r1) is the drafter's r1-th candidate for the next token,
node (r1, r2) its r2-th candidate after that token, and so on. All nodes are verified in ONE target pass (tree attention);
the pass accepts the longest prefix of the target's TRUE rank sequence that is in the tree and emits that many tokens plus
one of the target's own. Because ranks along an accepted path are computed with the target's tokens as context, the true
rank sequence teacher-forced along the target's output is all the replay needs.

Ranks come from p7_tiny.TinyDrafter.rank_table: "net" = the two-level model's order (rank 1 = its exact greedy token,
then the head candidates by head score), "ngram" = the order in which the count index lists its candidates (no network).

Layout. The drafter works in the file layout (one NL per paragraph break, SEP after the story), the target writes NL NL
and NL EOT (p7_replay.Layout). The replay is done on the TARGET's tokens with the same rules as the single-chain replay:
a drafted NL stands for NL NL, a drafted SEP for NL EOT; if the tree holds the wrong one of the two, the first NL is still
accepted; a pass that starts between the two NL of a pair gets the second one for free. With the chain tree (1, 1, ...)
and the same cap on the draft length in target tokens this reproduces p7_replay's chain numbers exactly (tested).
Tree size N is counted in drafter tokens (nodes); an NL or SEP node occupies two verified target positions.
"""
import heapq
import numpy as np
import p7_common as pc

ORD, NL1, NL2, NLEND, EOTT, NLLONE, EOTLONE = 0, 1, 2, 3, 4, 5, 6


def structure(prompt_g, gen_g, lay):
    """per target position: type and index of its drafter token; plus the drafter's context tokens and the true drafter
    tokens (compact ids). lay: a p7_replay.Layout (for the maps and the pending rule)."""
    lay.reset()
    pD = lay.to_D(prompt_g)
    pending0 = lay.pending
    typ, di, ctx, true = [], [], [], []
    i, n, first = 0, len(gen_g), True
    while i < n:
        g = gen_g[i]
        nxt = gen_g[i + 1] if i + 1 < n else None
        if first and pending0 and g == pc.NL:                  # the prompt ended inside a pair
            typ.append(NL2); di.append(-1); i += 1
        elif g == pc.NL:
            d = len(ctx)
            ctx.append(lay.nl_c)
            if nxt == pc.NL:
                typ += [NL1, NL2]; di += [d, d]; true.append(lay.nl_c); i += 2
            elif nxt == pc.EOT:
                typ += [NLEND, EOTT]; di += [d, d]; true.append(0); i += 2
            else:
                typ.append(NLLONE); di.append(d); true.append(lay.nl_c); i += 1
        elif g == pc.EOT:
            typ.append(EOTLONE); di.append(len(ctx)); ctx.append(0); true.append(0); i += 1
        else:
            c = int(lay.inv[g])
            typ.append(ORD); di.append(len(ctx)); ctx.append(c); true.append(c); i += 1
        first = False
    return {"typ": np.asarray(typ, dtype=np.int8), "di": np.asarray(di, dtype=np.int64), "prompt_D": pD, "ctx_D": ctx,
            "true_D": true, "pending0": bool(pending0)}


class Tree:
    """prefix-closed set of rank paths as a trie: child[node] = {rank: node}. Node 0 is the root."""

    def __init__(self, paths=()):
        self.child = [dict()]
        self.n = 0
        for p in paths:
            self.add(p)

    def add(self, path):
        node = 0
        for r in path:
            nx = self.child[node].get(r)
            if nx is None:
                nx = len(self.child); self.child.append(dict()); self.child[node][r] = nx; self.n += 1
            node = nx

    def paths(self):
        out, stack = [], [((), 0)]
        while stack:
            p, node = stack.pop()
            for r, nx in self.child[node].items():
                out.append(p + (r,)); stack.append((p + (r,), nx))
        return sorted(out, key=lambda q: (len(q), q))


def chain(n):
    return Tree([(1,) * n])


def k_chains(n, k):
    """the k best first tokens, each continued greedily: k chains of n // k nodes."""
    return Tree([(r,) + (1,) * (n // k - 1) for r in range(1, k + 1)])


def comb2(n):
    """a greedy spine with the second-best token as a leaf at every depth (n nodes)."""
    t = Tree()
    spine = (n + 1) // 2
    t.add((1,) * spine)
    for dpt in range(n - spine):
        t.add((1,) * dpt + (2,))
    return t


def binary(n):
    """ranks 1 and 2 at every node, breadth first, cut at n nodes."""
    t, level = Tree(), [()]
    while t.n < n:
        nxt = []
        for p in level:
            for r in (1, 2):
                if t.n < n:
                    t.add(p + (r,)); nxt.append(p + (r,))
        level = nxt
    return t


def fit_tree(rank_seqs, n, top=16):
    """the n most frequent rank paths: frequency = number of start positions at which the path is a prefix of the true
    rank sequence (all positions of all sequences; rank 0 = absent never matches). Best-first, so prefix-closed."""
    seqs = [np.asarray(s, dtype=np.int64) for s in rank_seqs]
    start = [(si, p) for si, s in enumerate(seqs) for p in range(len(s))]
    heap, cnt = [], 0

    def push(path, pos):
        nonlocal cnt
        by = {}
        d = len(path)
        for si, p in pos:
            if p + d < len(seqs[si]):
                r = int(seqs[si][p + d])
                if r:
                    by.setdefault(r, []).append((si, p))
        for r, lst in by.items():
            cnt += 1
            heapq.heappush(heap, (-len(lst), len(path) + 1, cnt, path + (r,), lst))

    push((), start)
    t = Tree()
    freq = {}
    while heap and t.n < n:
        negc, _, _, path, pos = heapq.heappop(heap)
        t.add(path); freq[path] = -negc
        push(path, pos)
    return t, freq, len(start)


def accepted(tree, typ, di, R, t, T, t_cap, col=0):
    """target tokens accepted by a pass that starts at target position t. R: [drafter positions, 6] rank table; col 0
    for the model's order, 3 for the n-gram order. t_cap: maximum number of accepted target tokens (draft length cap)."""
    L, node, tp = 0, 0, t
    ch = tree.child
    if t > 0 and typ[t - 1] in (NL1, NLEND, NLLONE):          # the pass starts right after an unpaired NL
        if typ[t] != NL2:
            return 0
        L, tp = 1, t + 1
    elif typ[t] == NL2:                                       # (prompt ended inside a pair)
        L, tp = 1, t + 1
    while tp < T and L < t_cap:
        ty = typ[tp]
        d = di[tp]
        if ty == ORD:
            nx = ch[node].get(int(R[d, col]))
            if nx is None:
                break
            node = nx; L += 1; tp += 1
        elif ty == NL1:
            nx = ch[node].get(int(R[d, col]))               # NL node: NL NL
            if nx is not None:
                node = nx; L += 2; tp += 2
            else:
                if ch[node].get(int(R[d, col + 2])) is not None:      # SEP node: its NL is right, its EOT is not
                    L += 1
                break
        elif ty == NLEND:
            if ch[node].get(int(R[d, col])) is not None:    # SEP node: NL EOT, the story is over
                L += 2
            elif ch[node].get(int(R[d, col + 1])) is not None:        # NL node: first NL right, second wrong
                L += 1
            break
        elif ty == NLLONE:
            if ch[node].get(int(R[d, col + 1])) is not None or ch[node].get(int(R[d, col + 2])) is not None:
                L += 1
            break
        else:                                               # EOT not after NL: a SEP node would draft NL first
            break
    return min(L, t_cap)


def replay(tree, docs, col=0, t_cap=10 ** 9, max_new=pc.MAX_NEW):
    """docs: list of (typ, di, R). Returns per-document (tokens, passes) and the list of accepted lengths."""
    Ts, Ps, Ls = [], [], []
    for typ, di, R in docs:
        T = len(typ)
        t = passes = 0
        while t < T:
            L = accepted(tree, typ, di, R, t, T, min(t_cap, max(0, max_new - t - 1)), col)
            L = min(L, T - t)
            Ls.append(L)
            t += min(L + 1, T - t); passes += 1
        Ts.append(T); Ps.append(passes)
    return np.asarray(Ts), np.asarray(Ps), np.asarray(Ls)
