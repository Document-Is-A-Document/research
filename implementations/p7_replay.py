"""Drafters with one interface, per-position draft tables and the offline replay for task p7.

Every drafter is a pure function of the context (prompt + the target's tokens so far), so its usefulness at every
position of a reference output can be tabulated once:
    M[t] = number of leading draft tokens equal to the target's tokens y[t:], D[t] = draft length (<= K), n[t] = match order
and the replay for any draft length k and any rule that chooses between drafters is a scan over those tables.
The real loop (implementations/p7_loop.py) uses the same drafter objects, so its pass count must equal the replay's.

Interface:  start(prompt_gpt2); draft(k) -> (GPT-2 ids, match order, per-token log-confidence or None); push(new_gpt2).

LAYOUT (found in this task, see results/worker_p7_notes.md). The published models write a paragraph break as two "\\n"
tokens and end a story with "\\n<|endoftext|>". The TinyStories text files the drafters learn from have ONE "\\n" between
paragraphs, and the compact stream of 06h has story SEP story. A drafter trained on the files therefore works in the
"file layout" and class Layout translates, token stream to token stream, with no knowledge of the future:
    target -> drafter context : NL NL -> NL (the first NL of a possible pair is passed on at once and the drafter's
                                context then ends with NL; a second NL right after it is swallowed)
    drafter draft -> target   : NL -> NL NL,  SEP -> NL EOT (and stop);  if the target has just written the first NL of
                                a pair, the draft starts with the second one.
Drafters built from the target's OWN outputs (self store) and the prompt-lookup drafter work in the target's layout
directly and need no translation.
"""
import numpy as np
from numba import njit
import p7_common as pc
from suffix_store import ContextStore

K_MAX = 32
CUT = 65535


class Layout:
    def __init__(self, cmap, inv):
        self.cmap, self.inv = cmap, inv
        self.nl_c = int(inv[pc.NL])
        self.pending = False

    def reset(self):
        self.pending = False

    def to_D(self, new_g):
        """target tokens (GPT-2 ids, in order) -> tokens to append to the drafter's context (compact ids)."""
        out = []
        for g in new_g:
            g = int(g)
            if g == pc.NL:
                if self.pending:
                    self.pending = False              # second NL of a pair: already in the drafter's context
                else:
                    out.append(self.nl_c); self.pending = True
            elif g == pc.EOT:
                self.pending = False                  # the story is over; nothing follows
            else:
                out.append(int(self.inv[g])); self.pending = False
        return out

    def to_T(self, d_c, k, conf=None):
        """a drafter's continuation (compact ids, file layout) -> (the draft in the target's layout, <= k GPT-2 ids,
        log-confidence of each draft token: the drafter's value on the first target token a drafter token produces, 0 on
        layout tokens that follow from it)."""
        out, cf = ([pc.NL], [0.0]) if self.pending else ([], [])
        for i, c in enumerate(d_c):
            c = int(c)
            v = float(conf[i]) if conf is not None else 0.0
            if c == 0:
                out += [pc.NL, pc.EOT]; cf += [v, 0.0]
                break
            if c == 1 or c == CUT:
                break
            if c == self.nl_c:
                out += [pc.NL, pc.NL]; cf += [v, 0.0]
            else:
                out.append(int(self.cmap[c])); cf.append(v)
            if len(out) >= k:
                break
        return out[:k], np.asarray(cf[:k], dtype=np.float32)


class CtxDrafter:
    """prompt-lookup over prompt + generated tokens (suffix_store.ContextStore, as in 03b), in GPT-2 ids, target layout."""
    name = "context"

    def __init__(self, max_n=16, min_n=2):
        self.max_n, self.min_n = max_n, min_n

    def start(self, pg):
        self.cs = ContextStore(max_n=self.max_n, min_n=self.min_n); self.cs.extend(pg)

    def draft(self, k):
        d, n = self.cs.draft(k)
        return [int(x) for x in d], int(n), None

    def push(self, ng):
        self.cs.extend(ng)


class StoreDrafter:
    """static suffix store (sa_store.SAStore) in compact ids. layout 'D': the store holds file-layout text (human
    stories) and goes through Layout; layout 'T': the store holds the target's own outputs in the target's layout."""

    def __init__(self, store, cmap, inv, name, layout="D", min_n=1, cap=64):
        self.s, self.cmap, self.inv, self.name, self.layout, self.min_n, self.cap = store, cmap, inv, name, layout, min_n, cap
        self.lay = Layout(cmap, inv)

    def start(self, pg):
        self.lay.reset()
        self.ctx = self.lay.to_D(pg) if self.layout == "D" else [int(x) for x in self.inv[np.asarray(pg)]]

    def draft(self, k):
        d, n, cnt, share = self.s.draft(self.ctx[-self.s.max_n:], k + 1, cap=self.cap, min_n=self.min_n)
        if self.layout == "D":
            return self.lay.to_T(d, k)[0], n, None
        out = []
        for c in d:
            c = int(c)
            if c == 0:
                out.append(pc.EOT)
                break
            if c == 1 or c == CUT:
                break
            out.append(int(self.cmap[c]))
        return out[:k], n, None

    def push(self, ng):
        self.ctx += self.lay.to_D(ng) if self.layout == "D" else [int(x) for x in self.inv[np.asarray(ng)]]


class TinyNetDrafter:
    """the tiny two-level model's greedy continuation (p7_tiny.TinyDrafter), file layout, through Layout."""

    def __init__(self, tiny, cmap, inv, name="tiny"):
        self.t, self.name = tiny, name
        self.lay = Layout(cmap, inv)

    def start(self, pg):
        self.lay.reset()
        self.t.reset(self.lay.to_D(pg))

    def draft(self, k):
        d, conf, _ = self.t.draft(k)
        out, cf = self.lay.to_T(d, k, conf)
        return out, 0, cf

    def draft_alt(self, k):
        """a second draft: the model's second-best first token and the greedy continuation after it (call after draft())."""
        return self.lay.to_T(self.t.draft_alt(k), k)[0]

    def push(self, ng):
        new = self.lay.to_D(ng)
        if new:
            self.t.accept(new)


class RuleDrafter:
    """the suffix drafter with the longest match (ties: first listed, as in 03b) if its match order is >= n0, else the
    fallback drafter (e.g. the tiny model). fallback None and n0 = 1: plain 'longest match wins'.
    c0 < 1: the suffix draft is used only if, in addition, the fallback's confidence in its own first token is below c0
    (the tiny model drafts whenever it is sure)."""

    def __init__(self, suffix, fallback=None, n0=1, name="rule", c0=1.0):
        self.suffix, self.fallback, self.n0, self.name, self.c0 = suffix, fallback, n0, name, float(c0)
        self.all = list(suffix) + ([fallback] if fallback is not None else [])

    def start(self, pg):
        for d in self.all:
            d.start(pg)

    def draft(self, k):
        best, bn = [], 0
        for s in self.suffix:
            d, n, _ = s.draft(k)
            if n > bn and len(d):
                best, bn = d, n
        if self.fallback is None:
            return best, bn, None
        if bn >= self.n0 and self.c0 >= 1.0:
            return best, bn, None
        d, _, cf = self.fallback.draft(k)
        if bn >= self.n0 and (cf is None or len(cf) == 0 or float(cf[0]) < np.log(self.c0)):
            return best, bn, None
        return d, 0, cf

    def push(self, ng):
        for d in self.all:
            d.push(ng)


class ParallelDrafter:
    """several drafts for one verification pass (a batch of rows behind the same cache). parts: list of
    (drafter, with_alt): with_alt adds the drafter's second draft (draft_alt) as one more row."""

    def __init__(self, parts, name="parallel"):
        self.parts, self.name = parts, name
        self.rows = sum(2 if alt else 1 for _, alt in parts)

    def start(self, pg):
        for d, _ in self.parts:
            d.start(pg)

    def drafts(self, k):
        out = []
        for d, alt in self.parts:
            out.append(d.draft(k)[0])
            if alt:
                out.append(d.draft_alt(k))
        return out

    def push(self, ng):
        for d, _ in self.parts:
            d.push(ng)


def build_table_multi(items, pdrafter, K=K_MAX):
    """per-row tables [(M, D), ...] of a ParallelDrafter along the reference outputs, and off."""
    R = pdrafter.rows
    M = [[] for _ in range(R)]; D = [[] for _ in range(R)]
    off = [0]
    for it in items:
        y = it["gen"]
        pdrafter.start(it["prompt"])
        for t in range(len(y)):
            for r, d in enumerate(pdrafter.drafts(K)):
                m = 0
                while m < len(d) and t + m < len(y) and d[m] == y[t + m]:
                    m += 1
                M[r].append(m); D[r].append(len(d))
            pdrafter.push([y[t]])
        off.append(len(M[0]))
    return [(np.asarray(m, dtype=np.int16), np.asarray(d, dtype=np.int16)) for m, d in zip(M, D)], np.asarray(off, dtype=np.int64)


class ConfCut:
    """wraps a drafter that reports confidences: the draft is cut before the first token at which the cumulative
    log-confidence falls below log(tau) (fewer wasted verification positions when a verified position is not free)."""

    def __init__(self, inner, log_tau, name="confcut"):
        self.inner, self.log_tau, self.name = inner, float(log_tau), name

    def start(self, pg):
        self.inner.start(pg)

    def draft(self, k):
        d, n, cf = self.inner.draft(k)
        if cf is None or not len(d):
            return d, n, cf
        keep = conf_keep(cf, self.log_tau)
        return d[:keep], n, cf[:keep]

    def push(self, ng):
        self.inner.push(ng)


def conf_keep(cf, log_tau):
    """number of leading draft tokens whose cumulative log-confidence is >= log_tau."""
    c = np.cumsum(np.asarray(cf, dtype=np.float64))
    bad = np.flatnonzero(c < log_tau)
    return int(bad[0]) if len(bad) else len(c)


def build_table(items, drafter, K=K_MAX, want_conf=False, want_alt=False):
    """tabulate a drafter along the reference outputs. items: dicts with 'prompt' and 'gen' (GPT-2 ids).
    returns flat arrays over all generated positions of all items (off[i]:off[i+1] = item i).
    want_alt: also tabulate the drafter's second draft (draft_alt) as M2, D2."""
    M, D, N, C, M2, D2 = [], [], [], [], [], []
    off = [0]
    for it in items:
        pg, y = it["prompt"], it["gen"]
        drafter.start(pg)
        for t in range(len(y)):
            d, n, cf = drafter.draft(K)
            m = 0
            while m < len(d) and t + m < len(y) and d[m] == y[t + m]:
                m += 1
            M.append(m); D.append(len(d)); N.append(n)
            if want_alt:
                d2 = drafter.draft_alt(K)
                m = 0
                while m < len(d2) and t + m < len(y) and d2[m] == y[t + m]:
                    m += 1
                M2.append(m); D2.append(len(d2))
            if want_conf:
                row = np.full(K, np.nan, dtype=np.float32)
                if cf is not None:
                    row[:len(cf)] = cf[:K]
                C.append(row)
            drafter.push([y[t]])
        off.append(len(M))
    T = {"M": np.asarray(M, dtype=np.int16), "D": np.asarray(D, dtype=np.int16), "n": np.asarray(N, dtype=np.int16),
         "off": np.asarray(off, dtype=np.int64)}
    if want_conf:
        T["conf"] = np.stack(C) if C else np.zeros((0, K), dtype=np.float32)
    if want_alt:
        T["M2"] = np.asarray(M2, dtype=np.int16); T["D2"] = np.asarray(D2, dtype=np.int16)
    return T


@njit(cache=True)
def _scan_core(Mk, Dk, off, prompts, max_new):
    """Mk, Dk: [rows, positions] accepted / drafted lengths of each row (already cut to k). Per pass the longest accepted
    prefix among the rows is taken and every row counts as drafted positions."""
    n = len(prompts)
    Ts = np.zeros(n, dtype=np.int64); Ps = np.zeros(n, dtype=np.int64); Ds = np.zeros(n, dtype=np.int64)
    total = 0
    for i in range(n):
        total += off[prompts[i] + 1] - off[prompts[i]]
    Ls = np.zeros(total, dtype=np.int64)
    nl = 0
    for i in range(n):
        a = off[prompts[i]]; T = off[prompts[i] + 1] - a
        t = 0
        while t < T:
            cap = max(0, max_new - t - 1)
            L = 0
            for r in range(Mk.shape[0]):
                d = min(Dk[r, a + t], cap)
                L = max(L, min(Mk[r, a + t], d)); Ds[i] += d
            Ls[nl] = L; nl += 1
            t += min(L + 1, T - t); Ps[i] += 1
        Ts[i] = T
    return Ts, Ps, Ds, Ls[:nl]


def scan_multi(rows, off, k, max_new=pc.MAX_NEW, prompts=None):
    """several drafts verified in the same pass (a batch of rows behind the same cache): the pass accepts the longest
    accepted prefix; every draft counts as drafted positions. rows: list of (M, D) tables. prompts: indices of the
    prompts to replay (default all). Returns per-prompt (tokens, passes, drafted positions) and the accepted lengths."""
    Mk = np.stack([np.minimum(M, k).astype(np.int64) for M, _ in rows])
    Dk = np.stack([np.minimum(D, k).astype(np.int64) for _, D in rows])
    pr_ = np.arange(len(off) - 1, dtype=np.int64) if prompts is None else np.asarray(prompts, dtype=np.int64)
    return _scan_core(Mk, Dk, np.asarray(off, dtype=np.int64), pr_, max_new)


def scan(M, D, off, k, max_new=pc.MAX_NEW, prompts=None):
    """replay with drafts truncated to k. M, D: per-position accepted / drafted lengths of the drafter chosen at each
    position. Returns per-prompt (tokens, passes, drafted positions) and the accepted lengths of all passes."""
    return scan_multi([(M, D)], off, k, max_new, prompts)


def summarise(Ts, Ps, Ds, Ls, alphas=(0.02, 0.05, 0.1, 0.2), ci=True):
    T, P, Dr = int(Ts.sum()), int(Ps.sum()), int(Ds.sum())
    return {"tokens": T, "passes": P, "tokens_per_pass": T / P, "tokens_per_pass_ci95": pc.bootstrap_ratio(Ts, Ps) if ci else None,
            "mean_accepted_L": float(Ls.mean()), "frac_passes_L0": float((Ls == 0).mean()),
            "drafted_positions_per_pass": Dr / P,
            "speed_ratio_alpha": {str(a): T / (P + a * Dr) for a in alphas}}


def choose(tabs, order, n0=1, fallback=None, c0=1.0):
    """position-wise choice as RuleDrafter makes it: the suffix drafter with the longest match (first listed on ties) if
    its order >= n0 (and, with c0 < 1, the fallback's first-token confidence is below c0), else the fallback table.
    Returns (M, D, chosen match order; 0 where the fallback is used)."""
    bn = np.zeros(len(tabs[order[0]]["M"]), dtype=np.int16)
    M = np.zeros_like(bn); D = np.zeros_like(bn)
    for s in order:
        t = tabs[s]
        better = (t["n"] > bn) & (t["D"] > 0)
        M = np.where(better, t["M"], M); D = np.where(better, t["D"], D); bn = np.where(better, t["n"], bn)
    if fallback is not None:
        use_fb = bn < n0
        if c0 < 1.0:
            c = tabs[fallback]["conf"][:, 0]
            use_fb = use_fb | ~(np.isnan(c) | (c < np.log(c0)))
        M = np.where(use_fb, tabs[fallback]["M"], M); D = np.where(use_fb, tabs[fallback]["D"], D)
        bn = np.where(use_fb, 0, bn)
    return M, D, bn


def conf_cut_table(tab, log_tau):
    """(M, D) of a tabulated drafter after ConfCut(log_tau)."""
    c = np.nancumsum(tab["conf"].astype(np.float64), axis=1)
    valid = ~np.isnan(tab["conf"])
    ok = (c >= log_tau) & valid
    keep = np.where(ok.all(1), valid.sum(1), np.argmin(ok, axis=1))       # first position that fails
    keep = np.minimum(keep, tab["D"])
    return np.minimum(tab["M"], keep).astype(np.int16), keep.astype(np.int16)
