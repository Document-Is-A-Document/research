"""Single-stream CPU decoding of the trunk + local two-level model (implementations/trunk_lm.py; worker p5).

Exact greedy decoding. The existing step functions are reused UNCHANGED for both networks:
  local decoder  tiny_infer.step / tiny_infer_fast.step_fast, called with a working copy of the position table in
                 which row t holds  pos[t] + P_r G_{j-1}  (the trunk's vector for that position), so the step's own
                 "embedding + position" sum produces the trunk-conditioned input;
  trunk          the same step functions over BLOCK positions with a one-row zero "embedding" table and a working
                 position table whose row b holds  pos_trunk[b] + W_in [E x_{bK}; ...; E x_{bK+K-1}].
The trunk has its own KV cache over blocks and runs once, when the last token of a block is known (t+1 = 0 mod K),
BEFORE the local step of that token (the local input at the first place of the next block uses the new state).
The head (shortlist candidates, count prior, escape test, tail on demand) is the code of generate_escape /
generate_escape_fast; with K = 0 the functions here return the same tokens as those (tested).

  generate_trunk       reference engine (tiny_infer.step: allocating numpy code, BLAS products), as used by 06e
  generate_trunk_fast  tiny_infer_fast kernels (no allocation per token, column-form products, int8-screened tail)
Loading:  LW, heads, ew, eb, a, off, TW, theads, win, proj = load_trunk(state_dict of trunk_lm.TrunkHead)
          FA = prepare_fast(...)   for generate_trunk_fast
"""
import numpy as np
from numba import njit
import tiny_infer as ti
import tiny_infer_fast as tf
from tiny_infer import step, _cands
from tiny_infer_fast import (step_fast, _cands_fast, _dot, _mv_acc, _full_logits, _argmax, _tail_wins, _tail_screened)


@njit(cache=True)
def _advance(toks, t, K, emb, pos, posx, tposx, ztok, cat, pg,
             temb, tpos, tn1w, tn1b, tqkv, tow, tn2w, tn2b, tf1w, tf1b, tf2w, tf2b, tnfw, tnfb, tmem_in, tmem_out, theads,
             win, proj, tKc, tVc):
    """Before the local step at input position t: if block b = tokens t-K+1..t has just been completed, run ONE trunk
    step on it (pg <- P G_b); then write posx[t] = pos[t] + (the vector of pg for the place of token t+1 in its
    block). Reads toks[<= t] only. Returns the number of trunk steps run (0 or 1)."""
    d = emb.shape[1]
    ran = 0
    if (t + 1) % K == 0:
        b = (t + 1) // K - 1
        for k in range(K):
            cat[k * d:(k + 1) * d] = emb[toks[b * K + k]]
        tposx[b] = tpos[b] + np.dot(win, cat)
        g = step(ztok, b, temb, tposx, tn1w, tn1b, tqkv, tow, tn2w, tn2b, tf1w, tf1b, tf2w, tf2b, tnfw, tnfb,
                 tmem_in, tmem_out, tKc, tVc, theads)
        pg[:] = np.dot(proj, g)
        ran = 1
    if t >= K - 1:
        r = (t + 1) % K
        posx[t] = pos[t] + pg[r * d:(r + 1) * d]
    return ran


@njit(cache=True)
def generate_trunk(prompt, n_new, m, tail_mode, K, trunk_on,
                   emb, pos, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, mem_in, mem_out, heads,
                   esc_w, esc_b, a, off,
                   temb, tpos, tn1w, tn1b, tqkv, tow, tn2w, tn2b, tf1w, tf1b, tf2w, tf2b, tnfw, tnfb, tmem_in, tmem_out, theads,
                   win, proj, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls):
    """Exact greedy decoding (tail_mode 0: tail on demand; 1: tail at every token, same tokens; 2: head only,
    approximate). trunk_on = 0 is a TIMING PROBE: the trunk is not run and nothing is injected (the tokens are then
    those of the local decoder alone, not of the model). Needs len(prompt) + n_new <= T.
    Returns (tokens, tail evaluations, trunk calls)."""
    L, d, T = qkv.shape[0], emb.shape[1], pos.shape[0]
    V = emb.shape[0]
    P = len(prompt)
    toks = np.zeros(P + n_new, dtype=np.int64)
    toks[:P] = prompt
    Kc = np.zeros((L, heads, T, d // heads), dtype=np.float32)
    Vc = np.zeros((L, heads, T, d // heads), dtype=np.float32)
    D, NB, Lt = tpos.shape[1], tpos.shape[0], tqkv.shape[0]
    tKc = np.zeros((Lt, theads, NB, D // theads), dtype=np.float32)
    tVc = np.zeros((Lt, theads, NB, D // theads), dtype=np.float32)
    posx = pos.copy()                                   # row t becomes pos[t] + (trunk vector for position t)
    tposx = tpos.copy()                                 # row b becomes pos_trunk[b] + W_in [block b]
    ztok = np.zeros(NB, dtype=np.int64)
    cat = np.zeros(max(K, 1) * d, dtype=np.float32)
    pg = np.zeros(max(K, 1) * d, dtype=np.float32)
    stamp = np.full(V, -1, dtype=np.int64)
    cand = np.zeros(m, dtype=np.int64); feat = np.zeros(m, dtype=np.float32); lev = np.zeros(m, dtype=np.int64)
    h = np.zeros(d, dtype=np.float32)
    tails = 0
    calls = 0
    use = K > 0 and trunk_on != 0
    for t in range(P + n_new - 1):
        if use:
            calls += _advance(toks, t, K, emb, pos, posx, tposx, ztok, cat, pg,
                              temb, tpos, tn1w, tn1b, tqkv, tow, tn2w, tn2b, tf1w, tf1b, tf2w, tf2b, tnfw, tnfb,
                              tmem_in, tmem_out, theads, win, proj, tKc, tVc)
        h = step(toks, t, emb, posx, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, mem_in, mem_out, Kc, Vc, heads)
        if t < P - 1:
            continue
        _cands(toks, t, m, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls, stamp, t, cand, feat, lev)
        best, bv = cand[0], np.float32(-1e30)
        for i in range(m):
            v = np.dot(emb[cand[i]], h) + a * feat[i] + off[lev[i]]
            if v > bv:
                bv, best = v, cand[i]
        e = np.dot(esc_w, h) + esc_b
        if (e > bv and tail_mode == 0) or tail_mode == 1:
            tails += 1
            z = np.dot(emb, h)
            for i in range(m):
                z[cand[i]] = np.float32(-1e30)
            tb = np.argmax(z)
            zmax = z[tb]
            lse = zmax + np.log(np.exp(z - zmax).sum())
            if e > bv and e + zmax - lse > bv:
                best = tb
        toks[t + 1] = best
    return toks, tails, calls


@njit(cache=True)
def hidden_states_trunk(toks, K, trunk_on,
                        emb, pos, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, mem_in, mem_out, heads,
                        temb, tpos, tn1w, tn1b, tqkv, tow, tn2w, tn2b, tf1w, tf1b, tf2w, tf2b, tnfw, tnfb, tmem_in, tmem_out, theads,
                        win, proj):
    """teacher-forced pass: the local decoder's final hidden state at every position of toks, [len(toks), d]
    (= trunk_lm.TrunkHead.hidden; for tests)."""
    L, d, T = qkv.shape[0], emb.shape[1], pos.shape[0]
    Kc = np.zeros((L, heads, T, d // heads), dtype=np.float32)
    Vc = np.zeros((L, heads, T, d // heads), dtype=np.float32)
    D, NB, Lt = tpos.shape[1], tpos.shape[0], tqkv.shape[0]
    tKc = np.zeros((Lt, theads, NB, D // theads), dtype=np.float32)
    tVc = np.zeros((Lt, theads, NB, D // theads), dtype=np.float32)
    posx = pos.copy(); tposx = tpos.copy()
    ztok = np.zeros(NB, dtype=np.int64)
    cat = np.zeros(max(K, 1) * d, dtype=np.float32); pg = np.zeros(max(K, 1) * d, dtype=np.float32)
    H = np.zeros((len(toks), d), dtype=np.float32)
    for t in range(len(toks)):
        if K > 0 and trunk_on != 0:
            _advance(toks, t, K, emb, pos, posx, tposx, ztok, cat, pg,
                     temb, tpos, tn1w, tn1b, tqkv, tow, tn2w, tn2b, tf1w, tf1b, tf2w, tf2b, tnfw, tnfb,
                     tmem_in, tmem_out, theads, win, proj, tKc, tVc)
        H[t] = step(toks, t, emb, posx, n1w, n1b, qkv, ow, n2w, n2b, f1w, f1b, f2w, f2b, nfw, nfb, mem_in, mem_out, Kc, Vc, heads)
    return H


@njit(cache=True)
def _advance_fast(toks, t, K, emb, pos, posx, tposx, ztok, cat, pg, g,
                  temb, tembT, tpos, tn1w, tn1b, tqkvT, towT, tn2w, tn2b, tf1T, tf1b, tf2T, tf2b, tnfw, tnfb, tmem_in, tmem_out,
                  theads, winT, projT, tKt, tVc, th, tx, ty, ta, tu, tsc):
    """_advance with the kernels of tiny_infer_fast (no allocation)."""
    d = emb.shape[1]
    ran = 0
    if (t + 1) % K == 0:
        b = (t + 1) // K - 1
        for k in range(K):
            tok = toks[b * K + k]
            for i in range(d):
                cat[k * d + i] = emb[tok, i]
        row = tposx[b]
        for i in range(row.shape[0]):
            row[i] = tpos[b, i]
        _mv_acc(winT, cat, row)
        step_fast(ztok, b, temb, tembT, tposx, tn1w, tn1b, tqkvT, towT, tn2w, tn2b, tf1T, tf1b, tf2T, tf2b, tnfw, tnfb,
                  tmem_in, tmem_out, tKt, tVc, theads, th, tx, ty, ta, tu, tsc, g)
        for i in range(K * d):
            pg[i] = np.float32(0.0)
        _mv_acc(projT, g, pg)
        ran = 1
    if t >= K - 1:
        r = (t + 1) % K
        for i in range(d):
            posx[t, i] = pos[t, i] + pg[r * d + i]
    return ran


@njit(cache=True)
def generate_trunk_fast(prompt, n_new, m, tail_mode, K, trunk_on,
                        emb, embT, pos, n1w, n1b, qkvT, owT, n2w, n2b, f1T, f1b, f2T, f2b, nfw, nfb, mem_in, mem_out, heads,
                        esc_w, esc_b, a_, off,
                        temb, tembT, tpos, tn1w, tn1b, tqkvT, towT, tn2w, tn2b, tf1T, tf1b, tf2T, tf2b, tnfw, tnfb,
                        tmem_in, tmem_out, theads, winT, projT,
                        ck2, nt2, ls2, dr2, sh2, ck3, nt3, ls3, dr3, sh3, ck4, nt4, ls4, dr4, sh4, uni, uls, Qt, sw, cw):
    """generate_trunk with the kernels of tiny_infer_fast (same tokens up to float32 rounding at numerical ties;
    winT = W_in.T [K*d, D], projT = P.T [D, K*d]; Qt, sw, cw = prepare_screen(emb) or *NO_SCREEN).
    Returns (tokens, tail evaluations, trunk calls, stats of the tail as generate_escape_fast)."""
    L, d, T = qkvT.shape[0], emb.shape[1], pos.shape[0]
    V = emb.shape[0]
    dh = d // heads
    P = len(prompt)
    toks = np.zeros(P + n_new, dtype=np.int64)
    toks[:P] = prompt
    Kt = np.zeros((L, heads, dh, T), dtype=np.float32); Vc = np.zeros((L, heads, T, dh), dtype=np.float32)
    h = np.zeros(d, dtype=np.float32); x = np.zeros(d, dtype=np.float32); a = np.zeros(d, dtype=np.float32)
    y = np.zeros(3 * d, dtype=np.float32); u = np.zeros(4 * d, dtype=np.float32); sc = np.zeros(T, dtype=np.float32)
    hf = np.zeros(d, dtype=np.float32)
    D, NB, Lt = tpos.shape[1], tpos.shape[0], tqkvT.shape[0]
    tdh = D // theads
    tKt = np.zeros((Lt, theads, tdh, NB), dtype=np.float32); tVc = np.zeros((Lt, theads, NB, tdh), dtype=np.float32)
    th = np.zeros(D, dtype=np.float32); tx = np.zeros(D, dtype=np.float32); ta = np.zeros(D, dtype=np.float32)
    ty = np.zeros(3 * D, dtype=np.float32); tu = np.zeros(4 * D, dtype=np.float32); tsc = np.zeros(NB, dtype=np.float32)
    g = np.zeros(D, dtype=np.float32)
    posx = pos.copy()
    tposx = tpos.copy()
    ztok = np.zeros(NB, dtype=np.int64)
    cat = np.zeros(max(K, 1) * d, dtype=np.float32)
    pg = np.zeros(max(K, 1) * d, dtype=np.float32)
    stamp = np.full(V, -1, dtype=np.int64)
    cand = np.zeros(m, dtype=np.int64); feat = np.zeros(m, dtype=np.float32); lev = np.zeros(m, dtype=np.int64)
    z = np.zeros(V, dtype=np.float32); w64 = np.zeros(V, dtype=np.float64)
    ep = np.zeros(V, dtype=np.float32)
    stats = np.zeros(3, dtype=np.int64)
    screen = Qt.shape[1] == V
    cwmax = np.float32(0.0)
    for i in range(cw.shape[0]):
        if cw[i] > cwmax:
            cwmax = cw[i]
    tails = 0
    calls = 0
    use = K > 0 and trunk_on != 0
    for t in range(P + n_new - 1):
        if use:
            calls += _advance_fast(toks, t, K, emb, pos, posx, tposx, ztok, cat, pg, g,
                                   temb, tembT, tpos, tn1w, tn1b, tqkvT, towT, tn2w, tn2b, tf1T, tf1b, tf2T, tf2b, tnfw, tnfb,
                                   tmem_in, tmem_out, theads, winT, projT, tKt, tVc, th, tx, ty, ta, tu, tsc)
        step_fast(toks, t, emb, embT, posx, n1w, n1b, qkvT, owT, n2w, n2b, f1T, f1b, f2T, f2b, nfw, nfb, mem_in, mem_out,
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
        if (e > bv and tail_mode == 0) or tail_mode == 1:
            tails += 1
            if screen:
                win_, tb = _tail_screened(emb, embT, Qt, sw, cw, cwmax, hf, z, ep, cand, m, e, bv, w64, stats, False)
                if win_:
                    best = tb
            else:
                _full_logits(embT, hf, z)
                for i in range(m):
                    z[cand[i]] = np.float32(-1e30)
                tb = _argmax(z)
                if _tail_wins(z, e, bv, z[tb], w64, stats, False):
                    best = tb
        toks[t + 1] = best
    return toks, tails, calls, stats


@njit(cache=True)
def hidden_states_trunk_fast(toks, K, trunk_on,
                             emb, embT, pos, n1w, n1b, qkvT, owT, n2w, n2b, f1T, f1b, f2T, f2b, nfw, nfb, mem_in, mem_out, heads,
                             temb, tembT, tpos, tn1w, tn1b, tqkvT, towT, tn2w, tn2b, tf1T, tf1b, tf2T, tf2b, tnfw, tnfb,
                             tmem_in, tmem_out, theads, winT, projT):
    """hidden_states_trunk with the fast kernels (for tests, and for timing the core without the head)."""
    L, d, T = qkvT.shape[0], emb.shape[1], pos.shape[0]
    dh = d // heads
    Kt = np.zeros((L, heads, dh, T), dtype=np.float32); Vc = np.zeros((L, heads, T, dh), dtype=np.float32)
    h = np.zeros(d, dtype=np.float32); x = np.zeros(d, dtype=np.float32); a = np.zeros(d, dtype=np.float32)
    y = np.zeros(3 * d, dtype=np.float32); u = np.zeros(4 * d, dtype=np.float32); sc = np.zeros(T, dtype=np.float32)
    D, NB, Lt = tpos.shape[1], tpos.shape[0], tqkvT.shape[0]
    tdh = D // theads
    tKt = np.zeros((Lt, theads, tdh, NB), dtype=np.float32); tVc = np.zeros((Lt, theads, NB, tdh), dtype=np.float32)
    th = np.zeros(D, dtype=np.float32); tx = np.zeros(D, dtype=np.float32); ta = np.zeros(D, dtype=np.float32)
    ty = np.zeros(3 * D, dtype=np.float32); tu = np.zeros(4 * D, dtype=np.float32); tsc = np.zeros(NB, dtype=np.float32)
    g = np.zeros(D, dtype=np.float32)
    posx = pos.copy(); tposx = tpos.copy()
    ztok = np.zeros(NB, dtype=np.int64)
    cat = np.zeros(max(K, 1) * d, dtype=np.float32); pg = np.zeros(max(K, 1) * d, dtype=np.float32)
    H = np.zeros((len(toks), d), dtype=np.float32)
    for t in range(len(toks)):
        if K > 0 and trunk_on != 0:
            _advance_fast(toks, t, K, emb, pos, posx, tposx, ztok, cat, pg, g,
                          temb, tembT, tpos, tn1w, tn1b, tqkvT, towT, tn2w, tn2b, tf1T, tf1b, tf2T, tf2b, tnfw, tnfb,
                          tmem_in, tmem_out, theads, winT, projT, tKt, tVc, th, tx, ty, ta, tu, tsc)
        step_fast(toks, t, emb, embT, posx, n1w, n1b, qkvT, owT, n2w, n2b, f1T, f1b, f2T, f2b, nfw, nfb, mem_in, mem_out,
                  Kt, Vc, heads, h, x, y, a, u, sc, H[t])
    return H


@njit(cache=True)
def trunk_states_fast(toks, K, emb, temb, tembT, tpos, tn1w, tn1b, tqkvT, towT, tn2w, tn2b, tf1T, tf1b, tf2T, tf2b, tnfw, tnfb,
                      tmem_in, tmem_out, theads, winT):
    """trunk state after every complete block of toks: [len(toks)//K, D] (for tests and for timing the trunk alone)."""
    d = emb.shape[1]
    D, NB, Lt = tpos.shape[1], tpos.shape[0], tqkvT.shape[0]
    tdh = D // theads
    tKt = np.zeros((Lt, theads, tdh, NB), dtype=np.float32); tVc = np.zeros((Lt, theads, NB, tdh), dtype=np.float32)
    th = np.zeros(D, dtype=np.float32); tx = np.zeros(D, dtype=np.float32); ta = np.zeros(D, dtype=np.float32)
    ty = np.zeros(3 * D, dtype=np.float32); tu = np.zeros(4 * D, dtype=np.float32); tsc = np.zeros(NB, dtype=np.float32)
    tposx = tpos.copy()
    ztok = np.zeros(NB, dtype=np.int64)
    cat = np.zeros(K * d, dtype=np.float32)
    nb = len(toks) // K
    G = np.zeros((nb, D), dtype=np.float32)
    for b in range(nb):
        for k in range(K):
            tok = toks[b * K + k]
            for i in range(d):
                cat[k * d + i] = emb[tok, i]
        row = tposx[b]
        for i in range(D):
            row[i] = tpos[b, i]
        _mv_acc(winT, cat, row)
        step_fast(ztok, b, temb, tembT, tposx, tn1w, tn1b, tqkvT, towT, tn2w, tn2b, tf1T, tf1b, tf2T, tf2b, tnfw, tnfb,
                  tmem_in, tmem_out, tKt, tVc, theads, th, tx, ty, ta, tu, tsc, G[b])
    return G


def load_trunk(state):
    """state_dict of trunk_lm.TrunkHead -> (LW, heads, esc_w, esc_b, a, off, TW, theads, win, proj, K).
    LW / TW: weight tuples of the local decoder / the trunk in tiny_infer.load order. For a model without trunk
    (K = 0) TW is a one-layer dummy of width 32 that is never run."""
    local = {k[5:]: v for k, v in state.items() if k.startswith("head.")}
    LW, heads, ew, eb, a, off = ti.load_escape(local)
    d = LW[0].shape[1]
    trunk = {k[6:]: v for k, v in state.items() if k.startswith("trunk.")}
    if trunk:
        TW, theads = ti.load(trunk)
        assert not TW[0].any(), "the trunk's token table must be the zero row"
        win = np.ascontiguousarray(state["win.weight"].detach().cpu().numpy().astype(np.float32))
        scale = float(state["inj_scale"]) if "inj_scale" in state else 1.0
        if "gate" in state:
            scale *= float(state["gate"])
        proj = np.ascontiguousarray((state["proj.weight"].detach().cpu().numpy() * np.float32(scale)).astype(np.float32))
        K = win.shape[1] // d
    else:
        D = 32
        z = lambda *s: np.zeros(s, dtype=np.float32)
        TW = (z(1, D), z(1, D), z(1, D), z(1, D), z(1, 3 * D, D), z(1, D, D), z(1, D), z(1, D), z(1, 4 * D, D), z(1, 4 * D),
              z(1, D, 4 * D), z(1, D), z(D), z(D), z(1, 1, D), z(1, 1, D))
        theads, win, proj, K = 1, z(D, d), z(d, D), 0
    return LW, heads, ew, eb, a, off, TW, theads, win, proj, K


def prepare_fast(LW, TW, win, proj):
    """-> (FL, FT, winT, projT): arguments of generate_trunk_fast (tiny_infer_fast.prepare for both networks; the
    two projections packed with the trunk's weights)."""
    FL = tf.prepare(LW)
    FT = tf.prepare(TW)
    winT, projT = tf.pack((np.ascontiguousarray(win.T), np.ascontiguousarray(proj.T)))
    return FL, FT, winT, projT
