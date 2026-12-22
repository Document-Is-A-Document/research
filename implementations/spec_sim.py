"""Measurement and model of speculative pipelined decoding (worker q5), without threads.

trace_sequence   for a token sequence (prompt + greedy continuation): the engine's exact choice at every position,
                 whether it needed the tail, and where the chosen token sits in the index's short list
trace_ranks      rank of the chosen token among the guesses of a cheap predictor (spec_decode.guesses)
expected_tokens  E[positions committed per cycle] of a scheme under independent guesses (closed form)
simulate         replay of the cycle protocol of spec_decode.spec_generate on the traces: number of cycles
                 (a function of the tokens alone) and, with per-stage times, the predicted wall time

The scheme of n threads is a tree (spec_decode.scheme_arrays): slot 0 computes position t; slot s computes
position t + depth(s) assuming the guesses on its path. With pi_s = P(all guesses on the path to s are right),
    E[positions per cycle] = 1 + sum_{s > 0} pi_s .
If guesses were independent with P(rank r is right) = q_r:  pi_s = product of q_rank over the path, e.g.
    chain of n:   1 + q_0 + q_0^2 + ... + q_0^(n-1) = (1 - q_0^n) / (1 - q_0)
    wide, n:      1 + q_0 + q_1 + ... + q_(n-2)
    mixed4:       1 + q_0 + q_0^2 + q_1
A cycle lasts about one single-thread token time S plus the stagger of the deepest accepted slot (each slot starts
after its parent's lookup + predictor + hand-off, delta), so with k = deepest accepted depth
    speed-up  ~  E[1 + accepted] / (1 + E[k] * delta / S) .
Right guesses come in runs, so the measured E[positions per cycle] of a chain is above the independent formula.
"""
import numpy as np
from numba import njit
import spec_decode as sd
from tiny_infer_fast import step_fast, _cands_fast, _dot, _tail_screened, _full_logits, _argmax, _tail_wins


@njit(cache=True)
def trace_sequence(toks, P, m, tail_mode, emb, embT, pos, n1w, n1b, qkvT, owT, n2w, n2b, f1T, f1b, f2T, f2b, nfw, nfb,
                   mem_in, mem_out, heads, esc_w, esc_b, a_, off,
                   ck2, nt2, ls2, dr2, sh2, ck3, nt3, ls3, dr3, sh3, ck4, nt4, ls4, dr4, sh4, uni, uls, Qt, sw, cw):
    """Teacher-forced pass over toks with the kernels and expressions of generate_escape_fast.
    For every position t in P-1 .. len(toks)-2 returns
      choice[t-(P-1)]   the engine's exact greedy token after position t (tail_mode 0) given toks[:t+1]
      tail[..]          1 if that choice needed the tail evaluation (escape logit above the best candidate)
      inlist[..]        index of the choice in the short list of position t (index order), -1 if it is a tail token
      head[..]          the best short-list candidate (the head-only choice)
    If toks is a greedy continuation, choice equals toks[P:]; on real text it is what the model would have said."""
    L, d, T = qkvT.shape[0], emb.shape[1], pos.shape[0]
    V = emb.shape[0]
    dh = d // heads
    N = len(toks)
    Kt = np.zeros((L, heads, dh, T), dtype=np.float32); Vc = np.zeros((L, heads, T, dh), dtype=np.float32)
    h = np.zeros(d, dtype=np.float32); x = np.zeros(d, dtype=np.float32); a = np.zeros(d, dtype=np.float32)
    y = np.zeros(3 * d, dtype=np.float32); u = np.zeros(4 * d, dtype=np.float32); sc = np.zeros(T, dtype=np.float32)
    hf = np.zeros(d, dtype=np.float32)
    stamp = np.full(V, -1, dtype=np.int64)
    cand = np.zeros(m, dtype=np.int64); feat = np.zeros(m, dtype=np.float32); lev = np.zeros(m, dtype=np.int64)
    z = np.zeros(V, dtype=np.float32); w64 = np.zeros(V, dtype=np.float64); ep = np.zeros(V, dtype=np.float32)
    stats = np.zeros(3, dtype=np.int64)
    screen = Qt.shape[1] == V
    cwmax = np.float32(0.0)
    for i in range(cw.shape[0]):
        if cw[i] > cwmax:
            cwmax = cw[i]
    n = N - P
    choice = np.zeros(n, dtype=np.int64); tail = np.zeros(n, dtype=np.int64)
    inlist = np.zeros(n, dtype=np.int64); head = np.zeros(n, dtype=np.int64)
    for t in range(N - 1):
        step_fast(toks, t, emb, embT, pos, n1w, n1b, qkvT, owT, n2w, n2b, f1T, f1b, f2T, f2b, nfw, nfb, mem_in, mem_out,
                  Kt, Vc, heads, h, x, y, a, u, sc, hf)
        if t < P - 1:
            continue
        _cands_fast(toks, t, m, ck2, nt2, ls2, dr2, sh2, ck3, nt3, ls3, dr3, sh3, ck4, nt4, ls4, dr4, sh4, uni, uls,
                    stamp, t, cand, feat, lev)
        best, bv = cand[0], np.float32(-1e30)
        for i in range(m):
            v = _dot(emb[cand[i]], hf) + a_ * feat[i] + off[lev[i]]
            if v > bv:
                bv, best = v, cand[i]
        e = _dot(esc_w, hf) + esc_b
        k = t - (P - 1)
        head[k] = best
        if (e > bv and tail_mode == 0) or tail_mode == 1:
            tail[k] = 1
            if screen:
                win, tb = _tail_screened(emb, embT, Qt, sw, cw, cwmax, hf, z, ep, cand, m, e, bv, w64, stats, False)
                if win:
                    best = tb
            else:
                _full_logits(embT, hf, z)
                for i in range(m):
                    z[cand[i]] = np.float32(-1e30)
                tb = _argmax(z)
                if _tail_wins(z, e, bv, z[tb], w64, stats, False):
                    best = tb
        choice[k] = best
        inlist[k] = -1
        for i in range(m):
            if cand[i] == best:
                inlist[k] = i
                break
    return choice, tail, inlist, head


@njit(cache=True)
def trace_ranks(toks, target, P, m, E, pred, PR, R, pm=0):
    """rank[k] (0-based) of target[k] among the R guesses of the cheap predictor at position t = P-1+k (guesses
    for the token after t, from toks[:t+1] only), or -1. target = toks[P:] for a greedy continuation.
    pm > 0: the predictor ranks only the first pm candidates of the short list (SpecDecoder's pred_m)."""
    V = PR[0].shape[0]
    dp = PR[0].shape[1]
    n = len(target)
    stamp = np.full(V, -1, dtype=np.int64)
    cand = np.zeros(m, dtype=np.int64); feat = np.zeros(m, dtype=np.float32); lev = np.zeros(m, dtype=np.int64)
    h0 = np.zeros(dp, dtype=np.float32); x0 = np.zeros(dp, dtype=np.float32)
    g = np.zeros(sd.MAXS, dtype=np.int64); gs = np.zeros(sd.MAXS, dtype=np.float32)
    rank = np.full(n, -1, dtype=np.int64)
    for k in range(n):
        t = P - 1 + k
        _cands_fast(toks, t, m, *E, stamp, t, cand, feat, lev)
        sd.guesses(pred, R, toks, t, pm if pm > 0 else m, cand, feat, lev, PR, h0, x0, gs, g)
        for r in range(R):
            if g[r] == target[k]:
                rank[k] = r
                break
    return rank


@njit(cache=True)
def trace_top_share(toks, P, n, m, E):
    """count share of the index's first candidate within its context, for the positions t = P-1 .. P-2+n (the
    confidence that is available before the network runs)."""
    ck2, nt2, ls2, dr2, sh2, ck3, nt3, ls3, dr3, sh3, ck4, nt4, ls4, dr4, sh4, uni, uls = E
    V = 1 + max(int(uni.max()), int(nt2.max()))
    stamp = np.full(V, -1, dtype=np.int64)
    cand = np.zeros(m, dtype=np.int64); feat = np.zeros(m, dtype=np.float32); lev = np.zeros(m, dtype=np.int64)
    out = np.zeros(n)
    for k in range(n):
        t = P - 1 + k
        _cands_fast(toks, t, m, ck2, nt2, ls2, dr2, sh2, ck3, nt3, ls3, dr3, sh3, ck4, nt4, ls4, dr4, sh4, uni, uls,
                    stamp, t, cand, feat, lev)
        out[k] = np.exp(feat[0])
    return out


def cycles_chain_or_mixed(rank, share, theta):
    """number of cycles for the generated tokens of one sequence with 4 threads when the main thread chooses the
    scheme per cycle from the confidence of its first guess: chain4 if share >= theta, else mixed4 (rank 0 then
    rank 0, plus rank 1 at depth 1). Counts only; such a decoder was not built."""
    n, t, cyc = len(rank), 0, 0
    while t < n:
        cyc += 1
        k = 0
        if share[t] >= theta:
            while k < 3 and t + k < n and rank[t + k] == 0:
                k += 1
        elif rank[t] == 0:
            k = 2 if (t + 1 < n and rank[t + 1] == 0) else 1
        elif rank[t] == 1:
            k = 1
        t += 1 + k
    return cyc


@njit(cache=True)
def trace_ranks_learned(gtab, gbits, nord, learn, toks, target, P, m, E, R):
    """rank of target[k] among the guesses the decoder's guess table gives at position t = P-1+k (spec_decode:
    _gt_probe, completed from the index order when the table has fewer than R, exactly as the decoder does), with
    the table UPDATED position by position as the decoder does when it commits (learn = 1: the "last choice"
    predictor). gtab is modified: call it for the sequences of a session in order. R <= 3.
    The decoder asks for the guesses of a whole cycle before it commits that cycle's positions, so its table lags
    this replay by up to (threads - 1) positions: the real hit rate is slightly lower when a context repeats
    within that distance."""
    ck2, nt2, ls2, dr2, sh2, ck3, nt3, ls3, dr3, sh3, ck4, nt4, ls4, dr4, sh4, uni, uls = E
    V = 1 + max(int(uni.max()), int(nt2.max()))
    gsh = np.uint64(64 - gbits)
    n = len(target)
    stamp = np.full(V, -1, dtype=np.int64)
    cand = np.zeros(m, dtype=np.int64); feat = np.zeros(m, dtype=np.float32); lev = np.zeros(m, dtype=np.int64)
    g = np.zeros(sd.MAXS, dtype=np.int64)
    rank = np.full(n, -1, dtype=np.int64)
    known = 0
    for k in range(n):
        t = P - 1 + k
        nf = sd._gt_probe(gtab, gsh, nord, toks, t, t + 1, R, V, g)
        if nf >= R:
            known += 1
        else:
            _cands_fast(toks, t, m, ck2, nt2, ls2, dr2, sh2, ck3, nt3, ls3, dr3, sh3, ck4, nt4, ls4, dr4, sh4, uni, uls,
                        stamp, t, cand, feat, lev)
            nf = sd._gt_merge_store(gtab, gsh, toks, t, nf, g, cand, R, V)
        for r in range(min(nf, R)):
            if g[r] == target[k]:
                rank[k] = r
                break
        if learn != 0:
            sd._gt_learn(gtab, gsh, nord, toks, t, target[k], V)
    return rank, known


def eval_story_sets(ev, sep, flags, prompt_tokens=16, min_tokens=40):
    """Prompts of the timing protocol, by contamination class (DATA CONTAMINATION NOTICE in experiments/tasks/COMMON.md):
    602 of the 1,891 evaluation stories are verbatim in the train file, hence in the n-gram index.
    ev: evaluation token stream (SEP story SEP ...); flags: results/tinystories_eval_v1_flags.json (dup, near per story).
    Returns {set: [start positions]} for
        clean      dup = 0                      (the headline set)
        strict     dup = 0 and near = 0         (does not share its first 120 normalised characters with a train story)
        memorised  dup = 1                      (verbatim in the index: reported beside the others, never as a result)
        all_v1     every story                  (the mixed set used before the notice; superseded)
    Only stories of >= min_tokens tokens (as 06e); a prompt (SEP + the first prompt_tokens-1 tokens) that repeats an
    earlier prompt of the same set is dropped, so that nothing can be learned from an identical prompt. Also returns
    the set of all evaluation prompts (as bytes) and counts."""
    st = np.flatnonzero(ev[:-1] == sep)
    assert len(st) == len(flags["dup"]), "the evaluation stream must be the original 1,891 stories"
    ends = list(st[1:]) + [len(ev)]
    sets = {"clean": [], "strict": [], "memorised": [], "all_v1": []}
    seen = {k: set() for k in sets}
    dropped = {k: 0 for k in sets}
    all_prompts = set()
    for i, (a, b) in enumerate(zip(st, ends)):
        if b - a < min_tokens:
            continue
        key = np.ascontiguousarray(ev[a:a + prompt_tokens]).astype(np.int64).tobytes()
        all_prompts.add(key)
        dup, near = int(flags["dup"][i]), int(flags["near"][i])
        for name, ok in (("clean", dup == 0), ("strict", dup == 0 and near == 0), ("memorised", dup == 1), ("all_v1", True)):
            if not ok:
                continue
            if key in seen[name]:
                dropped[name] += 1
            else:
                seen[name].add(key)
                sets[name].append(int(a))
    info = {"eligible_stories": {k: len(v) + dropped[k] for k, v in sets.items()}, "distinct_prompts": {k: len(v) for k, v in sets.items()},
            "repeated_prompts_dropped": dropped}
    return sets, all_prompts, info


def training_prompts(train, n_index, sep, n, exclude, prompt_tokens=16, min_tokens=40, span=400):
    """n prompts from TRAINING stories (the gradient split, train[n_index:]), same shape as the timed prompts:
    distinct, and none equal to an evaluation prompt (`exclude`: bytes of every evaluation prompt), so that a table
    filled from their continuations has never seen a timed prompt. Returns (list of prompt arrays, count excluded)."""
    seg = np.asarray(train[n_index:n_index + span * n]).astype(np.int64)
    st = np.flatnonzero(seg[:-1] == sep)
    ends = list(st[1:]) + [len(seg)]
    out, seen, excl = [], set(), 0
    for a, b in zip(st, ends):
        if b - a < min_tokens:
            continue
        key = seg[a:a + prompt_tokens].tobytes()
        if key in exclude:
            excl += 1
            continue
        if key in seen:
            continue
        seen.add(key)
        out.append(np.ascontiguousarray(seg[a:a + prompt_tokens]))
        if len(out) >= n:
            break
    return out, excl


def path_ranks(scheme):
    """for every slot s > 0 of the scheme: the ranks of the guesses on the path root -> s."""
    (depth, nchild, child, rank, anc, R, _), n, parent = sd.scheme_arrays(scheme)
    out = []
    for s in range(1, n):
        path, q = [], s
        while q != 0:
            path.append(int(rank[q])); q = int(parent[q])
        out.append(path[::-1])
    return out


def expected_tokens(q, scheme):
    """E[positions committed per cycle] = 1 + sum over slots of the product of q[rank] along the slot's path,
    for independent guesses with P(the guess of rank r is the chosen token) = q[r]."""
    return 1.0 + sum(float(np.prod([q[r] if r < len(q) else 0.0 for r in path])) for path in path_ranks(scheme))


def simulate(rank, tail, P, scheme, times=None, pipeline_prompt=True):
    """Replay of the cycle protocol of spec_decode.spec_thread for one sequence of N = P + len(rank) tokens.
    rank[k], tail[k]: from trace_ranks / trace_sequence for positions t = P-1+k (k = 0 .. N-P-1).
    times: None (count cycles only) or a dict of stage times in microseconds:
        look      short-list lookup of one position            pred   the cheap predictor (0 for index order)
        pub       publishing one child's assignment            hoff   a published word reaching a spinning thread
        step      one transformer step (all layers)            fq     fraction of a layer before its rows are published
        L         number of layers                             head   scoring the short list + escape
        row       fetching one committed row (one layer) from another core into the private cache
        arow      fetching one ancestor's row (one layer) inside the step
        tail      one tail evaluation (main thread)            clog   writing one row (one layer) to the commit log
        open      opening a cycle on the main thread           abort  how long an abandoned thread runs on (mean)
        kappa     factor on `step` when several threads compute at once (1 = none)
        gthit     probability that the guess table knows a context (0 = no table), probe = the cost of asking it
    Model: slot 0 opens the cycle, looks up, publishes, runs its step (fetching the rows accepted in the
    previous cycle before the first attention), scores, evaluates its tail if needed, writes the commit log, then
    waits for each accepted child in turn. A worker picks its assignment up `hoff` after its parent published
    it (or when it is free), looks up, publishes, runs its step (fetching the committed rows it lacks, then at
    every layer the rows of its ancestors, which it may have to wait for), scores.
    Returns dict(cycles, positions, accepted_by_slot, hist, time_us)."""
    (depth, nchild, child, srank, anc, R, _), n, parent = sd.scheme_arrays(scheme)
    N = P + len(rank)
    nend = N - 2
    tm = times
    cycles, acc = 0, [0] * n
    hist = [0] * n
    time_us = 0.0
    busy = [0.0] * n                       # how long each worker still runs after the cycle opens
    have = [0] * n                         # leading positions whose rows the thread holds
    t = 0
    k_prev = 0
    order = sorted(range(n), key=lambda s: int(depth[s]))
    while t <= nend:
        cycles += 1
        has, right = [False] * n, [False] * n
        has[0] = right[0] = True
        for s in order[1:]:
            par = int(parent[s])
            p_par = t + int(depth[par])
            pc = p_par + 1
            if not has[par] or pc > nend:
                continue
            if pc < P:                                   # prompt: the token is known; only rank 0 is assigned
                if pipeline_prompt and srank[s] == 0:
                    has[s] = True; right[s] = right[par]
            else:
                has[s] = True
                right[s] = right[par] and rank[p_par - (P - 1)] == srank[s]
        path, cur = [], 0
        while True:
            nxt = [int(child[cur, ci]) for ci in range(int(nchild[cur])) if has[int(child[cur, ci])] and right[int(child[cur, ci])]]
            if not nxt:
                break
            cur = nxt[0]; path.append(cur)
        k = len(path)
        for s in path:
            acc[s] += 1
        hist[k] += 1
        if tm is not None:
            L = max(1, int(tm.get("L", 1)))
            fq = tm.get("fq", 0.25)
            lay = tm["step"] * tm.get("kappa", 1.0) / L
            A = [0.0] * n; F = [0.0] * n; PRW = [[0.0] * L for _ in range(n)]
            for s in order:
                if not has[s]:
                    continue
                p = t + int(depth[s])
                if s == 0:
                    start = tm["open"]
                else:
                    start = max(busy[s] + tm["hoff"], A[s] + tm["hoff"])
                dec = p >= P - 1
                kids = [int(child[s, ci]) for ci in range(int(nchild[s]))]
                # guesses for the children: one probe of the guess table when it knows the context (probability
                # gthit), else the lookup and the predictor; the thread's own lookup follows in the first case
                gh = tm.get("gthit", 0.0)
                pub = start
                b = start + (tm["look"] if dec else 0.0)
                if kids and p + 1 <= nend and (p + 1 >= P or pipeline_prompt):
                    if p + 1 >= P:
                        pub += gh * tm.get("probe", 0.1) + (1 - gh) * (tm["look"] + tm["pred"])
                        b += gh * tm.get("probe", 0.1) + (1 - gh) * tm["pred"]
                    pub += tm["pub"] * len(kids)
                    b += tm["pub"] * len(kids)
                for ch in kids:
                    A[ch] = pub
                for l in range(L):
                    b += fq * lay
                    PRW[s][l] = b
                    if l == 0:
                        b += max(0, t - have[s]) * L * tm["row"]
                    q = s
                    while q != 0:
                        q = int(parent[q])
                        b = max(b, PRW[q][l] + tm["hoff"]) + tm["arow"]
                    b += (1 - fq) * lay
                F[s] = b + (tm["head"] if dec else 0.0)
            now = F[0] + (tm["tail"] if (t >= P - 1 and tail[t - (P - 1)]) else 0.0)
            now += (1 + k_prev) * L * tm["clog"] if t > 0 else 0.0
            for j, s in enumerate(path):
                pn = t + 1 + j
                now = max(now, F[s] + tm["hoff"])
                if pn >= P - 1 and tail[pn - (P - 1)]:
                    now += tm["tail"]
            for s in range(1, n):
                busy[s] = 0.0 if (not has[s] or F[s] <= now) else min(tm["abort"], F[s] - now)
            time_us += now
        for s in range(n):
            if s == 0 or s in path:
                have[s] = t + int(depth[s]) + 1          # holds its own row and everything before it
            elif has[s]:
                have[s] = t                              # fetched the committed rows, its own work was abandoned
        k_prev = k
        t += 1 + k
    return {"cycles": cycles, "positions": N - 1, "accepted_by_slot": acc[1:], "hist": hist, "time_us": time_us if tm is not None else None}
