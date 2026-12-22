"""Shortlist head with a CLASS-FACTORED NEURAL tail (worker q2; an extension beyond the task brief).

Why: on TinyStories the count tail is the expensive part of the count-tail model (a token outside the shortlist costs
about 13 bits with the Kneser-Ney bigram tail and 11.8-12.6 with an order-4 count tail, against about 9.8 with the
neural tail of escape_lm.Head), and the neural tail costs a V x d product. A class-factored softmax (Goodman 2001;
Morin & Bengio 2005; the frequency-binned classes of Mikolov et al. 2011) costs C x d + S x d with C classes of S
tokens each (C x S >= V, so about 2 sqrt(V) x d), which is small next to the core even for V = 524,288.

Model (a proper distribution over the vocabulary: a mixture of the head and of the class-factored softmax):
    head : softmax over the m shortlist candidates S(c) and ESCAPE, exactly as bigvocab.TailHeadN
    cf   : P_cf(w | h) = softmax_C(W_cls h + b)[class(w)] * softmax over the members w' of class(w) of [E_w' . h]
    P(w) = [w in S(c)] * P_head(w) + P_head(ESC) * P_cf(w)
Tokens are put into classes by frequency rank in the index text (class = rank // S), so nothing but the embedding
table and two integer maps is sized by the vocabulary.

Exact greedy decoding without a vocabulary-sized product (generate_class_tail):
    every token w satisfies P(w) <= P_head(w) + P(ESC) * P(class(w))            (P_head(w) = 0 outside the list)
    1. if P(ESC) < best head probability - second-best head probability, the best head candidate is the argmax
       (nothing else is computed);
    2. otherwise the C class probabilities are computed (C x d), and classes are opened in decreasing order of the
       bound  U_c = max head probability inside class c (the current leader excepted) + P(ESC) * P(c)  while U_c
       exceeds the leader's probability (a lower bound of it until its own class has been opened); opening a class
       costs S x d and gives the exact probability of all its members.

make_classes(counts, C)                        -> class_of [V], pos_of [V], members [C', S] (-1 = empty slot)
ClassTailHead(V, d, L, T, m, IDX, classes)     -> .logp(x, y) exact log P(y); .greedy(x) exact argmax by brute force
generate_class_tail(...)                       -> numba engine (reference core tiny_infer.step)
"""
import numpy as np
import torch
import torch.nn as nn
from numba import njit
from tiny_lm import LM
from tiny_infer import step
from bigvocab import batch_shortlists_n, cands_n, CandDot, _put


def make_classes(counts, C):
    """frequency-rank classes: token of rank r (most frequent first, ties by id) is slot r % S of class r // S."""
    counts = np.asarray(counts)
    V = len(counts)
    S = -(-V // int(C))
    order = np.lexsort((np.arange(V), -counts.astype(np.int64)))
    rank = np.empty(V, dtype=np.int64); rank[order] = np.arange(V)
    class_of, pos_of = rank // S, rank % S
    n_classes = int(class_of.max()) + 1
    members = np.full((n_classes, S), -1, dtype=np.int64)
    members[class_of, pos_of] = np.arange(V)
    return class_of, pos_of, members


class ClassTailHead(nn.Module):
    def __init__(self, V, d, L, T, m, IDX, classes, prior=True):
        super().__init__()
        self.V, self.m, self.IDX = V, m, IDX
        self.lm = LM(V, d, L, T, 0, 0)
        nn.init.normal_(self.lm.emb.weight, std=0.02); nn.init.normal_(self.lm.pos.weight, std=0.02)
        self.esc = nn.Linear(d, 1)
        self.a = nn.Parameter(torch.ones(1) if prior else torch.zeros(1), requires_grad=bool(prior))
        self.off = nn.Parameter(torch.zeros(len(IDX[3])), requires_grad=bool(prior))
        class_of, pos_of, members = classes
        self.class_of, self.pos_of, self.members = (torch.from_numpy(np.ascontiguousarray(v)) for v in (class_of, pos_of, members))
        self.cls = nn.Linear(d, members.shape[0])

    def _head(self, x):
        B, T_ = x.shape
        cand, feat, lev = batch_shortlists_n(x.numpy(), self.m, *self.IDX)
        cand, feat, lev = torch.from_numpy(cand), torch.from_numpy(feat), torch.from_numpy(lev)
        h = self.lm.hidden(x)
        zc = CandDot.apply(self.lm.emb.weight, h.reshape(B * T_, -1), cand.view(B * T_, self.m)).view(B, T_, self.m)
        zc = zc + self.a * feat + self.off[lev]
        return h, torch.log_softmax(torch.cat([zc, self.esc(h)], -1), -1), cand

    def logp(self, x, y):
        """exact log P(y) of the mixture; one C x d product and S candidate products per position, no [.., V] tensor."""
        B, T_ = x.shape
        m = self.m
        h, head, cand = self._head(x)
        lc, lesc = head[..., :m], head[..., m]
        hit = cand == y[..., None]
        in_sl = hit.any(-1)
        lp_head = torch.where(in_sl, (lc * hit).sum(-1), torch.full_like(lesc, float("-inf")))
        lcls = torch.log_softmax(self.cls(h), -1)                                   # [B, T, C]
        cy = self.class_of[y]
        mem = self.members[cy.reshape(-1)]                                          # [N, S]
        zw = CandDot.apply(self.lm.emb.weight, h.reshape(B * T_, -1), mem.clamp_min(0))
        lw = torch.log_softmax(zw.masked_fill(mem < 0, float("-inf")), -1)
        lp_cf = lcls.gather(-1, cy[..., None])[..., 0] + lw.gather(-1, self.pos_of[y].reshape(-1, 1)).view(B, T_)
        lp = torch.logaddexp(lp_head, lesc + lp_cf)
        return {"lp": lp, "in_sl": in_sl, "pesc": lesc.exp(), "lc": lc, "lesc": lesc, "cand": cand, "lp_cf": lp_cf}

    @torch.no_grad()
    def full_distribution(self, x, chunk=1024):
        """log P(w | context) for every w: [B, T, V] float64. Brute force (a V x d product per position): for tests and
        for the teacher-forced greedy token in evaluation, never for decoding."""
        B, T_ = x.shape
        h, head, cand = self._head(x)
        N = B * T_
        h2, head2, cand2 = h.reshape(N, -1), head.reshape(N, -1).double(), cand.reshape(N, -1)
        lcls = torch.log_softmax(self.cls(h2), -1).double()
        out = torch.empty(N, self.V, dtype=torch.float64)
        mem = self.members
        valid = mem >= 0
        for a in range(0, N, chunk):
            z = (h2[a:a + chunk] @ self.lm.emb.weight.t()).double()                 # [n, V]
            zc = z[:, mem.clamp_min(0)].masked_fill(~valid, float("-inf"))          # [n, C, S]
            lcf = lcls[a:a + chunk, :, None] + torch.log_softmax(zc, -1)
            full = torch.full((z.shape[0], self.V), float("-inf"), dtype=torch.float64)
            full[:, mem[valid]] = lcf[:, valid]
            mix = head2[a:a + chunk, self.m:self.m + 1] + full                      # log [P(ESC) P_cf(w)]
            hd = torch.full_like(full, float("-inf")).scatter(1, cand2[a:a + chunk], head2[a:a + chunk, :self.m])
            out[a:a + chunk] = torch.logaddexp(mix, hd)
        return out.view(B, T_, self.V)

    @torch.no_grad()
    def greedy(self, x, chunk=0):
        """teacher-forced decoding diagnostics by brute force: exact greedy token, head-only greedy token, whether the
        exact token is outside the list, and whether the engine's first test fails (class probabilities needed).
        Works through the positions in chunks of about 2^24 / V, keeping only the argmax of each."""
        B, T_ = x.shape
        chunk = chunk or max(8, (1 << 24) // self.V)
        h, head, cand = self._head(x)
        N = B * T_
        h2, head2, cand2 = h.reshape(N, -1), head.reshape(N, -1).double(), cand.reshape(N, -1)
        lcls = torch.log_softmax(self.cls(h2), -1).double()
        mem = self.members
        valid = mem >= 0
        flat = mem[valid]
        exact_tok = torch.empty(N, dtype=torch.int64)
        for a in range(0, N, chunk):
            z = (h2[a:a + chunk] @ self.lm.emb.weight.t()).double()
            zc = z[:, mem.clamp_min(0)].masked_fill(~valid, float("-inf"))
            lcf = (lcls[a:a + chunk, :, None] + torch.log_softmax(zc, -1))[:, valid]       # [n, V] in class order
            full = torch.empty_like(z)
            full[:, flat] = lcf
            full += head2[a:a + chunk, self.m:self.m + 1]
            hd = full.gather(1, cand2[a:a + chunk])
            full.scatter_(1, cand2[a:a + chunk], torch.logaddexp(hd, head2[a:a + chunk, :self.m]))
            exact_tok[a:a + chunk] = full.argmax(-1)
        exact_tok = exact_tok.view(B, T_)
        top2 = head[..., :self.m].exp().topk(2, -1)
        head_tok = cand.gather(2, top2.indices[..., :1])[..., 0]
        need = head[..., self.m].exp() >= top2.values[..., 0] - top2.values[..., 1]
        return {"exact_tok": exact_tok, "head_tok": head_tok, "tail_wins": ~(cand == exact_tok[..., None]).any(-1), "need": need}


def load_class_tail(state):
    """state_dict of ClassTailHead -> (core arrays, heads, esc_w, esc_b, a, off, cls_w [C, d], cls_b [C])."""
    from tiny_infer import load_escape
    W, heads, ew, eb, a, off = load_escape({k: v for k, v in state.items() if not k.startswith("cls.")})
    g = lambda k: np.ascontiguousarray(state[k].detach().cpu().numpy().astype(np.float32))
    return W, heads, ew, eb, a, off, g("cls.weight"), g("cls.bias")


@njit(cache=True)
def _slot(hk, hs, sid, w):
    H = hk.shape[0] - 1
    j = ((np.int64(w) * 2654435761) >> 12) & H
    while hs[j] == sid:
        if hk[j] == w:
            return j
        j = (j + 1) & H
    return -1


@njit(cache=True)
def generate_class_tail(prompt, n_new, m, mode, emb, pos, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb,
                        mem_in, mem_out, heads, esc_w, esc_b, a, off, ck, nt, ls, bounds, uni, uls,
                        cls_w, cls_b, class_of, members):
    """Exact greedy decoding of ClassTailHead (mode 0) or head-only greedy (mode 2).
    Returns (tokens, [positions where the class probabilities were computed, classes opened, tokens emitted from
    outside the shortlist])."""
    L, d, T = qkv.shape[0], emb.shape[1], pos.shape[0]
    C, S = members.shape
    toks = np.zeros(len(prompt) + n_new, dtype=np.int64)
    toks[:len(prompt)] = prompt
    Kc = np.zeros((L, heads, T, d // heads), dtype=np.float32)
    Vc = np.zeros((L, heads, T, d // heads), dtype=np.float32)
    HS = 4
    while HS < 4 * m:
        HS *= 2
    hk = np.zeros(HS, dtype=np.int64); hs = np.full(HS, -1, dtype=np.int64); hp = np.zeros(HS, dtype=np.float64)
    cand = np.zeros(m, dtype=np.int64); feat = np.zeros(m, dtype=np.float32); lev = np.zeros(m, dtype=np.int64)
    z = np.zeros(m, dtype=np.float32); ph = np.zeros(m, dtype=np.float64)
    pc = np.zeros(C, dtype=np.float64); hc = np.zeros(C, dtype=np.float64); opened = np.zeros(C, dtype=np.int64)
    zw = np.zeros(S, dtype=np.float64)
    stats = np.zeros(3, dtype=np.int64)
    h = np.zeros(d, dtype=np.float32)
    for t in range(len(prompt)):
        h = step(toks, t, emb, pos, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, mem_in, mem_out, Kc, Vc, heads)
    for t in range(len(prompt) - 1, len(prompt) + n_new - 1):
        if t >= len(prompt):
            h = step(toks, t, emb, pos, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, mem_in, mem_out, Kc, Vc, heads)
        cands_n(toks, t, m, ck, nt, ls, bounds, uni, uls, hk, hs, t, cand, feat, lev)
        bi, bv = 0, np.float32(-1e30)
        for i in range(m):
            v = np.dot(emb[cand[i]], h) + a * feat[i] + off[lev[i]]
            z[i] = v
            if v > bv:
                bv, bi = v, i
        best = cand[bi]
        if mode == 0:
            e = np.dot(esc_w, h) + esc_b
            mx = max(bv, e)
            tot = np.exp(np.float64(e) - mx)
            for i in range(m):
                ph[i] = np.exp(np.float64(z[i]) - mx)
                tot += ph[i]
            pe = np.exp(np.float64(e) - mx) / tot
            p2 = 0.0
            for i in range(m):
                ph[i] /= tot
                if i != bi and ph[i] > p2:
                    p2 = ph[i]
            pb = ph[bi]
            if pe >= pb - p2:                               # some other token could win: class probabilities needed
                stats[0] += 1
                cm = -1e300
                for c in range(C):
                    v = np.float64(np.dot(cls_w[c], h) + cls_b[c])
                    pc[c] = v
                    if v > cm:
                        cm = v
                tc = 0.0
                for c in range(C):
                    pc[c] = np.exp(pc[c] - cm); tc += pc[c]
                for c in range(C):
                    pc[c] /= tc; hc[c] = 0.0; opened[c] = 0
                cb_ = class_of[cand[bi]]                    # class of the first leader (the best head candidate)
                hb = 0.0                                    # best head probability in that class, the leader excepted
                for i in range(m):
                    hp[_slot(hk, hs, t, cand[i])] = ph[i]
                    c = class_of[cand[i]]
                    if ph[i] > hc[c]:
                        hc[c] = ph[i]
                    if c == cb_ and i != bi and ph[i] > hb:
                        hb = ph[i]
                lb = pb
                while True:
                    cs, ub = -1, lb
                    for c in range(C):
                        if opened[c] == 0:
                            # while the first leader still leads (its probability is only bounded below by pb), the
                            # other members of its class are what could beat it; once it has lost the lead its class
                            # is bounded like any other, so that its exact probability gets computed if it can win
                            u = (hb if (c == cb_ and best == cand[bi]) else hc[c]) + pe * pc[c]
                            if u > ub:
                                ub, cs = u, c
                    if cs < 0:
                        break
                    opened[cs] = 1
                    stats[1] += 1
                    wm = -1e300
                    for j in range(S):
                        w = members[cs, j]
                        if w >= 0:
                            zw[j] = np.float64(np.dot(emb[w], h))
                            if zw[j] > wm:
                                wm = zw[j]
                    tw = 0.0
                    for j in range(S):
                        if members[cs, j] >= 0:
                            zw[j] = np.exp(zw[j] - wm); tw += zw[j]
                    for j in range(S):
                        w = members[cs, j]
                        if w >= 0:
                            p = pe * pc[cs] * zw[j] / tw
                            sl = _slot(hk, hs, t, w)
                            if sl >= 0:
                                p += hp[sl]
                            if p > lb:
                                lb, best = p, w
                if _slot(hk, hs, t, best) < 0:
                    stats[2] += 1
        toks[t + 1] = best
    return toks, stats
