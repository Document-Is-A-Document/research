"""Word classes from bigram counts by the exchange algorithm (Brown et al. 1992 objective; Kneser & Ney 1993 /
Martin et al. 1998 exchange moves). Non-neural: only token bigram counts are used.

A class bigram model P(w | v) = P(class(w) | class(v)) * P(w | class(w)) has log-likelihood (up to a term that does
not depend on the classes)
    F = sum_{a,b} f(N[a,b]) - sum_a f(L[a]) - sum_b f(R[b]),   f(x) = x log x,
with N[a,b] the count of class a followed by class b, L, R its row and column sums. One sweep visits every token
(most frequent first) and moves it to the class that maximises F; F never decreases.

bigram_csr(tok, V)                  -> successor and predecessor lists of every token with counts
exchange_classes(tok, V, C, sweeps) -> int32 [V] class of every token, and the objective after every sweep
"""
import numpy as np
from numba import njit


def bigram_csr(tok, V):
    tok = np.asarray(tok).astype(np.int64)
    pair = tok[:-1] * V + tok[1:]
    u, c = np.unique(pair, return_counts=True)
    a, b = u // V, u % V
    sp = np.searchsorted(a, np.arange(V + 1)).astype(np.int64)            # rows by first token
    o = np.argsort(b, kind="stable")
    pp = np.searchsorted(b[o], np.arange(V + 1)).astype(np.int64)         # rows by second token
    return (sp, b.astype(np.int64), c.astype(np.float64), pp, a[o].astype(np.int64), c[o].astype(np.float64))


@njit(cache=True)
def _f(x):
    return x * np.log(x) if x > 0 else 0.0


@njit(cache=True)
def _objective(N, C):
    F = 0.0
    for a in range(C):
        la = 0.0
        for b in range(C):
            F += _f(N[a, b]); la += N[a, b]
        F -= _f(la)
    for b in range(C):
        rb = 0.0
        for a in range(C):
            rb += N[a, b]
        F -= _f(rb)
    return F


@njit(cache=True)
def _class_counts(cls, C, sp, sn, sc):
    N = np.zeros((C, C))
    V = cls.shape[0]
    for w in range(V):
        for i in range(sp[w], sp[w + 1]):
            N[cls[w], cls[sn[i]]] += sc[i]
    return N


@njit(cache=True)
def _sweep(order, cls, C, N, L, R, sp, sn, sc, pp, pn, pc):
    """one exchange sweep; returns the number of tokens moved."""
    moved = 0
    s = np.zeros(C); p = np.zeros(C)
    sidx = np.zeros(C, dtype=np.int64); pidx = np.zeros(C, dtype=np.int64)
    for w in order:
        a = cls[w]
        ns = 0; npp = 0; nww = 0.0; lw = 0.0; rw = 0.0
        for i in range(sp[w], sp[w + 1]):
            v = sn[i]; lw += sc[i]
            if v == w:
                nww += sc[i]
                continue
            cv = cls[v]
            if s[cv] == 0.0:
                sidx[ns] = cv; ns += 1
            s[cv] += sc[i]
        for i in range(pp[w], pp[w + 1]):
            v = pn[i]; rw += pc[i]
            if v == w:
                continue
            cv = cls[v]
            if p[cv] == 0.0:
                pidx[npp] = cv; npp += 1
            p[cv] += pc[i]
        if lw + rw == 0.0:
            continue
        # take w out of class a
        for k in range(ns):
            c_ = sidx[k]
            if c_ != a:
                N[a, c_] -= s[c_]
        for k in range(npp):
            c_ = pidx[k]
            if c_ != a:
                N[c_, a] -= p[c_]
        N[a, a] -= s[a] + p[a] + nww
        L[a] -= lw; R[a] -= rw
        best = a; bestd = -1e300
        for b in range(C):
            d = 0.0
            for k in range(ns):
                c_ = sidx[k]
                if c_ != b:
                    d += _f(N[b, c_] + s[c_]) - _f(N[b, c_])
            for k in range(npp):
                c_ = pidx[k]
                if c_ != b:
                    d += _f(N[c_, b] + p[c_]) - _f(N[c_, b])
            d += _f(N[b, b] + s[b] + p[b] + nww) - _f(N[b, b])
            d -= _f(L[b] + lw) - _f(L[b])
            d -= _f(R[b] + rw) - _f(R[b])
            if d > bestd + 1e-9 or (b == a and d >= bestd - 1e-9):      # keep the current class on ties
                bestd = d; best = b
        b = best
        for k in range(ns):
            c_ = sidx[k]
            if c_ != b:
                N[b, c_] += s[c_]
        for k in range(npp):
            c_ = pidx[k]
            if c_ != b:
                N[c_, b] += p[c_]
        N[b, b] += s[b] + p[b] + nww
        L[b] += lw; R[b] += rw
        if b != a:
            cls[w] = b; moved += 1
        for k in range(ns):
            s[sidx[k]] = 0.0
        for k in range(npp):
            p[pidx[k]] = 0.0
    return moved


def exchange_classes(tok, V, C, sweeps=10, verbose=False):
    """Returns (cls int32 [V], [objective after initialisation, after sweep 1, ...]). Deterministic.
    Initialisation: the C most frequent tokens start one per class, the others are dealt round-robin by frequency rank."""
    sp, sn, sc, pp, pn, pc = bigram_csr(tok, V)
    freq = np.bincount(np.asarray(tok).astype(np.int64), minlength=V)
    order = np.argsort(-freq, kind="stable").astype(np.int64)
    cls = np.zeros(V, dtype=np.int64)
    cls[order] = np.arange(V) % C
    N = _class_counts(cls, C, sp, sn, sc)
    L = N.sum(1).copy(); R = N.sum(0).copy()
    hist = [float(_objective(N, C))]
    for it in range(sweeps):
        mv = _sweep(order, cls, C, N, L, R, sp, sn, sc, pp, pn, pc)
        hist.append(float(_objective(N, C)))
        if verbose:
            print("exchange sweep", it + 1, "moved", mv, "objective", hist[-1], flush=True)
        if mv == 0:
            break
    return cls.astype(np.int32), hist
