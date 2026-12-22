"""The speculative multi-thread decoder (implementations/spec_decode.py, worker q5) must emit exactly the tokens of
the single-thread engine (tiny_infer_fast.generate_escape_fast), which reproduces the reference engine and PyTorch.

The machine may be busy while the tests run: the decoders are created with yield_after > 0 so that a spinning
thread gives its core away; that changes timing only, never the tokens.
"""
import os, sys
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "implementations"))
import tiny_infer as ti  # noqa: E402
import tiny_infer_fast as tf  # noqa: E402
import spec_decode as sd  # noqa: E402
from tiny_lm import LM  # noqa: E402
from escape_lm import Head, build_index  # noqa: E402

V_SMALL = 300
YIELD = 50
_IDX = {}


def _index(V):
    if V not in _IDX:
        rng = np.random.default_rng(7)
        train = np.minimum((rng.pareto(1.1, size=60000)).astype(np.int64), V - 1).astype(np.uint16)
        _IDX[V] = (train, build_index(train, V))
    return _IDX[V]


def _head(V, d, L, T, m, IDX, seed, esc_bias, std=0.3, mem_in=0):
    torch.manual_seed(seed)
    model = Head(V, d, L, T, m, IDX, mem_in=mem_in, prior=True).eval()
    for _, p in model.named_parameters():
        torch.nn.init.normal_(p, std=std)
    with torch.no_grad():
        model.esc.bias.fill_(esc_bias)
    return model


def _torch_greedy(model, prompt, n_new):
    ref = list(prompt)
    with torch.no_grad():
        for _ in range(n_new):
            xx = torch.tensor([ref]); yy = torch.zeros_like(xx)
            ref.append(int(model.logp(xx, yy)[4][0, -1]))
    return ref


@pytest.mark.parametrize("d,L,mem_in,mem_out", [(64, 1, 0, 0), (64, 2, 0, 0), (128, 2, 0, 0), (128, 0, 0, 0), (256, 4, 0, 0),
                                                 (64, 2, 8, 0), (128, 1, 8, 8)])
def test_step_is_bit_identical_to_step_fast(d, L, mem_in, mem_out):
    """the step of spec_thread runs the kernels of step_fast in the same order on the same data: equal bits."""
    V, T = V_SMALL, 40
    torch.manual_seed(d + L + mem_in)
    m = LM(V, d, L, T, mem_in, mem_out).eval()
    for p in m.parameters():
        torch.nn.init.normal_(p, std=0.2)
    W, heads = ti.load(m.state_dict())
    FW = tf.prepare(W)
    _, IDX = _index(V)
    dec = sd.SpecDecoder(W, heads, np.zeros(d, dtype=np.float32), 0.0, 1.0, np.zeros(4, dtype=np.float32), IDX, m=12, scheme="single")
    toks = np.random.default_rng(d + L).integers(0, V, size=T).astype(np.int64)
    Hf = tf.hidden_states_fast(toks, *FW, heads)
    Hs = dec.hidden_states(toks)
    assert np.array_equal(Hf, Hs)
    # causality of the step: changing tokens after position t changes no hidden state at positions <= t
    for cut in (1, 7, 20, T - 1):
        toks2 = toks.copy()
        toks2[cut:] = (toks2[cut:] + 1 + np.arange(T - cut)) % V
        H2 = dec.hidden_states(toks2)
        assert np.array_equal(H2[:cut], Hs[:cut])
        assert not np.array_equal(H2[cut:], Hs[cut:])


def test_scheme_arrays():
    (depth, nchild, child, rank, anc, R, par2), n, parent = sd.scheme_arrays("mixed4")
    assert n == 4 and list(depth[:4]) == [0, 1, 2, 1] and list(parent[:4]) == [-1, 0, 1, 0]
    assert list(nchild[:4]) == [2, 1, 0, 0] and list(child[0, :2]) == [1, 3] and child[1, 0] == 2
    assert list(R[:4]) == [2, 1, 0, 0] and list(anc[2, :2]) == [0, 1] and anc[3, 0] == 0
    (depth, nchild, child, rank, anc, R, par2), n, parent = sd.scheme_arrays([(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (5, 0), (6, 0)])
    assert n == 8 and list(depth) == list(range(8)) and list(anc[7, :7]) == list(range(7))
    with pytest.raises(AssertionError):
        sd.scheme_arrays([(0, 0), (0, 0)])                       # the same guess twice
    with pytest.raises(AssertionError):
        sd.scheme_arrays([(1, 0)])                               # parent must be an earlier slot
    for name in sd.SCHEMES:
        sd.scheme_arrays(name)


def test_guesses_match_numpy_and_the_zero_layer_model():
    """pred 0 = index order; pred 1 with the arrays of a model WITHOUT transformer layers = that model's own
    head-only ranking (PyTorch); pred 3 = ranking by the count prior alone. Ties keep the earlier candidate."""
    V, d, T, m = V_SMALL, 64, 40, 12
    train, IDX = _index(V)
    E = tf.prepare_index_escape(*IDX)
    model = _head(V, d, 0, T, m, IDX, seed=5, esc_bias=0.0)
    W, heads, ew, eb, a, off = ti.load_escape(model.state_dict())
    PR = (W[0], W[1], W[12], W[13], a, off)
    stamp = np.full(V, -1, dtype=np.int64)
    cand = np.zeros(m, dtype=np.int64); feat = np.zeros(m, dtype=np.float32); lev = np.zeros(m, dtype=np.int64)
    h0 = np.zeros(d, dtype=np.float32); x0 = np.zeros(d, dtype=np.float32)
    g = np.zeros(sd.MAXS, dtype=np.int64); gs = np.zeros(sd.MAXS, dtype=np.float32)
    toks = train[3000:3000 + T].astype(np.int64)
    with torch.no_grad():
        xx = torch.from_numpy(toks)[None]
        head_tok = model.logp(xx, torch.zeros_like(xx))[3][0].numpy()        # head-only greedy token of every position
    for p in range(T):
        tf._cands_fast(toks, p, m, *E, stamp, p, cand, feat, lev)
        sd.guesses(0, 4, toks, p, m, cand, feat, lev, PR, h0, x0, gs, g)
        assert list(g[:4]) == list(cand[:4])
        sd.guesses(1, 4, toks, p, m, cand, feat, lev, PR, h0, x0, gs, g)
        assert g[0] == head_tok[p]
        h = W[0][toks[p]] + W[1][p]
        h = (h - h.mean()) / np.sqrt(h.var() + 1e-5) * W[12] + W[13]
        s = W[0][cand] @ h + a * feat + off[lev]
        order = np.argsort(-s, kind="stable")
        if np.min(np.abs(np.diff(s[order][:5]))) > 1e-4:                    # skip numerically tied rankings
            assert list(g[:4]) == list(cand[order[:4]])
        assert len(set(g[:4])) == 4
        sd.guesses(3, 3, toks, p, m, cand, feat, lev, PR, h0, x0, gs, g)
        s = (a * feat + off[lev]).astype(np.float32)
        assert list(g[:3]) == list(cand[np.argsort(-s, kind="stable")[:3]])


@pytest.mark.parametrize("d,L", [(64, 1), (64, 2), (128, 2)])
def test_speculative_equals_single_thread_reference_and_pytorch(d, L):
    """every scheme, every predictor, tail modes 0/1/2, escape firing on none / all / some positions."""
    V, T, m, P = V_SMALL, 40, 12, 5
    train, IDX = _index(V)
    E = tf.prepare_index_escape(*IDX)
    pm = _head(V, 64, 0, T, m, IDX, seed=99, esc_bias=0.0)               # a zero-layer model used as the predictor
    Wp, _, _, _, ap, offp = ti.load_escape(pm.state_dict())
    n_tail = n_acc = n_cyc = 0
    for trial, bias in enumerate((-9.0, 9.0, 2.0)):
        model = _head(V, d, L, T, m, IDX, seed=d + L + trial, esc_bias=bias)
        W, heads, ew, eb, a, off = ti.load_escape(model.state_dict())
        FW = tf.prepare(W); SC = tf.prepare_screen(FW[0])
        prompts = [train[s * 700:s * 700 + P].astype(np.int64) for s in range(4)]
        refs = {}
        for mode in (0, 1, 2):
            refs[mode] = [tf.generate_escape_fast(p, T - P, m, mode, *FW, heads, ew, eb, a, off, *E, *SC) for p in prompts]
            for p, r in zip(prompts, refs[mode]):                        # the fast engine is the reference engine
                o, tl = ti.generate_escape(p, T - P, m, mode, *W, heads, ew, eb, a, off, *IDX)
                assert list(o) == list(r[0]) and tl == r[1]
        for p, r in zip(prompts[:2], refs[0]):
            assert list(r[0]) == _torch_greedy(model, p, T - P)          # ... and PyTorch's exact greedy
        combos = [(s, "index", True) for s in sd.SCHEMES] + [("chain4", "self0", True), ("mixed4", "prior", True),
                                                             ("wide4", ("model", (Wp, ap, offp)), True),
                                                             ("chain3", ("model", (Wp, ap, offp)), False), ("fork4", "self0", False)]
        for scheme, pred, screen in combos:
            for mode in (0, 1, 2):
                with sd.SpecDecoder(W, heads, ew, eb, a, off, IDX, m=m, scheme=scheme, predictor=pred, tail_mode=mode,
                                    screen=screen, yield_after=YIELD) as dec:
                    for p, r in zip(prompts, refs[mode]):
                        out, tails = dec.generate(p, T - P)
                        assert list(out) == list(r[0]), (scheme, pred, mode, trial)
                        assert tails == r[1]
                    st = dec.stats()
                assert st["positions_committed"] == len(prompts) * (T - 1)
                assert st["tails"] == sum(r[1] for r in refs[mode])
                n_acc += st["accepted_speculative_steps"]; n_cyc += st["cycles"]
                if mode == 0:
                    n_tail += st["tails"]
    assert n_tail > 0 and n_acc > 0 and n_cyc > 0                        # tails and accepted speculation both exercised


def test_sequences_are_independent_and_prefixes_agree():
    """A session decodes many sequences on the same threads and caches: a sequence must not depend on what was
    decoded before it, and a shorter generation is a prefix of a longer one (decoding causality). Prompt lengths
    1..T-1, one new token, prompt + new tokens = T, pipelined and serial prompt."""
    V, d, L, T, m = V_SMALL, 64, 2, 48, 12
    train, IDX = _index(V)
    E = tf.prepare_index_escape(*IDX)
    model = _head(V, d, L, T, m, IDX, seed=21, esc_bias=1.0)
    W, heads, ew, eb, a, off = ti.load_escape(model.state_dict())
    FW = tf.prepare(W); SC = tf.prepare_screen(FW[0])
    rng = np.random.default_rng(4)
    jobs = []
    for i in range(40):
        P = int(rng.choice([1, 2, 3, 5, 16, 30, T - 1]))
        n_new = int(rng.integers(1, T - P + 1))
        if i % 5 == 0:
            n_new = T - P
        s = int(rng.integers(0, 50000))
        jobs.append((train[s:s + P].astype(np.int64), n_new))
    refs = [tf.generate_escape_fast(p, n, m, 0, *FW, heads, ew, eb, a, off, *E, *SC)[0] for p, n in jobs]
    for scheme, pipe in (("chain4", True), ("mixed4", False), ("chain2", True)):
        with sd.SpecDecoder(W, heads, ew, eb, a, off, IDX, m=m, scheme=scheme, pipeline_prompt=pipe, yield_after=YIELD) as dec:
            for order in (range(len(jobs)), reversed(range(len(jobs))), rng.permutation(len(jobs))):
                for i in order:
                    out, _ = dec.generate(*jobs[i])
                    assert list(out) == list(refs[i]), (scheme, pipe, i)
            p = jobs[0][0]
            full, _ = dec.generate(p, T - len(p))
            for n in (1, 2, 7, T - len(p) - 1):
                assert list(dec.generate(p, n)[0]) == list(full[:len(p) + n])
    # the session can be stopped and started again
    dec = sd.SpecDecoder(W, heads, ew, eb, a, off, IDX, m=m, scheme="chain3", yield_after=YIELD)
    for _ in range(2):
        dec.start()
        assert list(dec.generate(*jobs[3])[0]) == list(refs[3])
        dec.stop()
    with pytest.raises(AssertionError):
        dec.generate(*jobs[3])                                           # threads not running
    with pytest.raises(AssertionError):
        with dec:
            dec.generate(train[:T].astype(np.int64), 1)                  # does not fit the context


def test_giving_up_and_spin_variants_do_not_change_tokens():
    """wait limit so short that the main thread abandons most speculative work; spinning without PAUSE; a
    directory of 3 bits; each must still give the single-thread tokens."""
    V, d, L, T, m, P = V_SMALL, 64, 2, 40, 12, 5
    train, IDX = _index(V)
    E = tf.prepare_index_escape(*IDX)
    model = _head(V, d, L, T, m, IDX, seed=8, esc_bias=2.0)
    W, heads, ew, eb, a, off = ti.load_escape(model.state_dict())
    FW = tf.prepare(W); SC = tf.prepare_screen(FW[0])
    prompts = [train[s * 900:s * 900 + P].astype(np.int64) for s in range(6)]
    refs = [tf.generate_escape_fast(p, T - P, m, 0, *FW, heads, ew, eb, a, off, *E, *SC) for p in prompts]
    gave_up = 0
    for kw in (dict(wait_limit_us=0.001), dict(pause=False), dict(dir_bits=3), dict(wait_limit_us=5.0, pause=False)):
        with sd.SpecDecoder(W, heads, ew, eb, a, off, IDX, m=m, scheme="chain4", yield_after=YIELD, **kw) as dec:
            for p, r in zip(prompts, refs):
                out, tails = dec.generate(p, T - P)
                assert list(out) == list(r[0]) and tails == r[1]
            st = dec.stats()
            gave_up += st["giveups_timeout"] + st["giveups_child_not_started"]
            assert st["positions_committed"] == len(prompts) * (T - 1)
            assert all(s["steps_finished"] <= s["assignments_started"] for s in st["slots"])
    assert gave_up > 0


def test_real_sized_model_token_for_token():
    """d=128, L=2, T=128, vocabulary 8,192, m=64 (the shapes of the timed models): 4 x 122 tokens."""
    V, d, L, T, m, P = 8192, 128, 2, 128, 64, 6
    rng = np.random.default_rng(11)
    train = np.minimum((rng.pareto(0.9, size=300000)).astype(np.int64), V - 1).astype(np.uint16)
    IDX = build_index(train, V)
    E = tf.prepare_index_escape(*IDX)
    torch.manual_seed(3)
    model = Head(V, d, L, T, m, IDX, mem_in=0, prior=True).eval()
    with torch.no_grad():
        for b in model.lm.blocks:
            for p in b.parameters():
                p.mul_(3.0)
        model.esc.bias.fill_(1.5)
    W, heads, ew, eb, a, off = ti.load_escape(model.state_dict())
    FW = tf.prepare(W); SC = tf.prepare_screen(FW[0])
    prompts = [train[s * 1000:s * 1000 + P].astype(np.int64) for s in range(4)]
    n_tail = 0
    for mode in (0, 2):
        refs = [tf.generate_escape_fast(p, T - P, m, mode, *FW, heads, ew, eb, a, off, *E, *SC) for p in prompts]
        n_tail += sum(r[1] for r in refs)
        for scheme, pred, screen in (("chain4", "index", True), ("mixed4", "self0", True), ("chain2", "index", False)):
            with sd.SpecDecoder(W, heads, ew, eb, a, off, IDX, m=m, scheme=scheme, predictor=pred, tail_mode=mode, screen=screen,
                                yield_after=YIELD) as dec:
                for p, r in zip(prompts, refs):
                    out, tails = dec.generate(p, T - P)
                    assert list(out) == list(r[0]) and tails == r[1]
    assert n_tail > 0


def test_chunked_products_are_bit_identical():
    """a logit computed in a chunk has the bits the whole-array product of the fast engine gives it."""
    rng = np.random.default_rng(2)
    for d, V in ((128, 8192), (64, 3000), (256, 1001), (20, 77)):
        emb = (rng.standard_normal((V, d)) * 0.3).astype(np.float32)
        embT = np.ascontiguousarray(emb.T)
        for bits in (8, 16):
            Qt, sw, cw = tf.prepare_screen(emb, bits)
            for trial in range(3):
                h = (rng.standard_normal(d) * [1.0, 20.0, 1e-3][trial]).astype(np.float32)
                ref = np.zeros(V, dtype=np.float32); tf._screen_raw(Qt, h, ref)
                full = np.zeros(V, dtype=np.float32); tf._full_logits(embT, h, full)
                got = np.full(V, 7.0, dtype=np.float32); got2 = np.full(V, 7.0, dtype=np.float32)
                cuts = sorted(set([0, V] + list(rng.integers(0, V, 9)) + [(k * V) // sd.NCH for k in range(sd.NCH)]))
                for lo, hi in zip(cuts[:-1], cuts[1:]):
                    sd._screen_raw_range(Qt, h, got, lo, hi)
                    sd._full_logits_range(embT, h, got2, lo, hi)
                assert np.array_equal(got, ref) and np.array_equal(got2, full)


def test_tail_equals_the_fast_engine_tail():
    """spec_decode._tail against tiny_infer_fast._tail_screened and the unscreened lines, including decisions inside
    the rounding band: the one-thread path (with and without the early exit) and the several-thread path (blocks of
    the vocabulary; here this thread takes every block), int8 and int16 screens."""
    rng = np.random.default_rng(6)
    V, d, m = 2000, 64, 16
    emb = (rng.standard_normal((V, d)) * 0.2).astype(np.float32)
    embT = np.ascontiguousarray(emb.T)
    ctl = np.zeros(sd.CTL_WORDS, dtype=np.int64); cfg = np.zeros(sd.CFG_WORDS, dtype=np.int64)
    hfpub = np.zeros((sd.MAXS, d), dtype=np.float32); candpub = np.zeros((sd.MAXS, m), dtype=np.int64)
    zsh = np.zeros(V, dtype=np.float32); ep = np.zeros(V, dtype=np.float32); w64 = np.zeros(V); w64s = np.zeros(V)
    jf = np.zeros((sd.MAXS, 8)); jsv = np.zeros((sd.MAXS, 16), dtype=np.int64); jpar = np.zeros(8)
    zs = np.zeros(V, dtype=np.float32); hi = np.zeros(V, dtype=np.float32); w64b = np.zeros(V)
    n_win = n_band = n_early = n_f32_blocks = n_over = 0
    SCREENS = (tf.prepare_screen(emb), tf.prepare_screen(emb, 16), tf.NO_SCREEN)
    for trial in range(300):
        h = (rng.standard_normal(d) * [0.5, 3.0, 10.0][trial % 3]).astype(np.float32)
        if trial % 50 == 49:
            h[:] = 0                                              # every row ties: more rows than a block can list
        cand = rng.choice(V, m, replace=False).astype(np.int64)
        z = emb @ h; z[cand] = -np.inf
        logS = float(np.log(np.exp(z.astype(np.float64) - z.max()).sum()))
        bv = np.float32(rng.uniform(-5, 5))
        kind = trial % 4
        e = np.float32(bv + logS + (rng.uniform(-3, 3) if kind == 0 else rng.uniform(-2e-3, 2e-3) if kind == 1 else
                                    rng.uniform(-0.05, 0.05) if kind == 2 else -abs(rng.standard_normal())))
        s = trial % sd.MAXS
        hfpub[s] = h; candpub[s] = cand
        for (Qt, sw, cw) in SCREENS:
            st2 = np.zeros(3, dtype=np.int64)
            cwmax = np.float32(cw.max())
            if Qt.shape[1] == V:
                ref = tf._tail_screened(emb, embT, Qt, sw, cw, cwmax, h, zs, hi, cand, m, e, bv, w64b, st2, False)
            else:
                tf._full_logits(embT, h, zs)
                zs[cand] = np.float32(-1e30)
                tb = tf._argmax(zs)
                ref = (tf._tail_wins(zs, e, bv, zs[tb], w64b, st2, False), tb)
            for nb, early in ((0, 0), (0, 1), (3, 0), (4, 1), (7, 0)):
                cfg[sd.G_PARTAIL] = nb                            # 0: one thread; else blocks, all taken by this thread
                cfg[sd.G_EARLY] = early
                st1 = np.zeros(3, dtype=np.int64); ms = np.zeros(sd.M_WORDS, dtype=np.int64)
                got = sd._tail(ctl, cfg, s, m, e, bv, emb, embT, Qt, sw, cw, cwmax, hfpub, candpub, zsh, ep, w64s, jf, jsv, jpar, w64, st1, ms)
                assert bool(got[0]) == bool(ref[0]) and got[1] == ref[1], (trial, nb, early)
                if nb == 0 and ms[sd.M_EARLY] == 0:
                    assert list(st1) == list(st2)                 # same path through the reference's tests
                if ms[sd.M_EARLY]:
                    assert not got[0]
                    n_early += 1
                if nb > 0 and Qt.shape[1] == V:
                    n_f32_blocks += int(st1[1])
                    n_over += int(max(jsv[b, 0] for b in range(nb)) > 14)
                if Qt.shape[1] == V and Qt.dtype == np.int8 and nb == 0 and early == 0:
                    n_win += int(got[0]); n_band += int(st1[1])
    assert 30 < n_win < 270 and n_band > 10                       # both outcomes and the float32 fallback exercised
    assert n_early > 20 and n_f32_blocks > 10 and n_over > 0      # ... the early exits, the fallback and the overflow of the block path


def test_handoff_benchmark_runs():
    assert sd.handoff_ns(n=2000, pause=True) > 0
    assert sd.tsc_hz(0.02) > 1e8


def test_simulation_counts_the_cycles_of_the_real_decoder():
    """spec_sim.simulate replays the protocol from the predictor ranks alone; with strict=True (the main thread
    always waits for the thread that holds the right guess) the real decoder must take exactly as many cycles and
    accept exactly as many results from every slot."""
    import spec_sim as ss
    V, d, L, T, m, P = V_SMALL, 64, 2, 48, 12, 6
    train, IDX = _index(V)
    E = tf.prepare_index_escape(*IDX)
    model = _head(V, d, L, T, m, IDX, seed=31, esc_bias=1.0)
    W, heads, ew, eb, a, off = ti.load_escape(model.state_dict())
    FW = tf.prepare(W); SC = tf.prepare_screen(FW[0])
    HD = (ew, np.float32(eb), np.float32(a), off)
    own = (FW[0], FW[2], FW[13], FW[14], HD[2], HD[3])
    prompts = [train[s * 800:s * 800 + P].astype(np.int64) for s in range(8)]
    for scheme in ("chain2", "chain4", "wide4", "mixed4", "fork4"):
        for pred, pcode in (("index", 0), ("self0", 1), ("prior", 3)):
            for pipe in (True, False):
                cyc = 0
                acc = None
                with sd.SpecDecoder(W, heads, ew, eb, a, off, IDX, m=m, scheme=scheme, predictor=pred, strict=True,
                                    pipeline_prompt=pipe, yield_after=YIELD) as dec:
                    for p in prompts:
                        out, _ = dec.generate(p, T - P)
                        choice, tail, inlist, head = ss.trace_sequence(out, P, m, 0, *FW, heads, *HD, *E, *SC)
                        assert (choice == out[P:]).all()
                        rank = ss.trace_ranks(out, out[P:], P, m, E, pcode, own, 4)
                        res = ss.simulate(rank, tail, P, scheme, pipeline_prompt=pipe)
                        cyc += res["cycles"]
                        acc = res["accepted_by_slot"] if acc is None else [x + y for x, y in zip(acc, res["accepted_by_slot"])]
                    st = dec.stats()
                assert st["cycles"] == cyc and st["accepted_by_slot"] == acc, (scheme, pred, pipe)
                assert st["giveups_child_not_started"] == 0 and st["giveups_timeout"] == 0
    q = [0.6, 0.2, 0.1]
    assert abs(ss.expected_tokens(q, "chain4") - (1 + 0.6 + 0.36 + 0.216)) < 1e-12
    assert abs(ss.expected_tokens(q, "wide4") - 1.9) < 1e-12 and abs(ss.expected_tokens(q, "mixed4") - (1 + 0.6 + 0.36 + 0.2)) < 1e-12
    assert abs(ss.expected_tokens(q, "fork4") - (1 + 0.6 + 0.36 + 0.12)) < 1e-12
    # the timed replay runs and a chain is never slower than its own cycle count times one step
    tm = dict(look=1.0, pred=0.0, pub=0.1, hoff=0.2, step=12.0, fq=0.25, L=2, head=1.0, row=0.3, arow=0.3, tail=60.0, clog=0.1,
              open=0.05, abort=1.0)
    r1 = ss.simulate(rank, tail, P, "single", tm); r4 = ss.simulate(rank, tail, P, "chain4", tm)
    assert r4["time_us"] < r1["time_us"] and r4["time_us"] >= r4["cycles"] * 12.0


def test_guess_table_changes_guesses_only():
    """the guess table (remembered guesses per hashed context) is a source of guesses: cold, warmed from other
    text, tiny (every probe collides) or shared across sequences, the tokens stay those of the single-thread engine."""
    V, d, L, T, m, P = V_SMALL, 64, 2, 48, 12, 6
    train, IDX = _index(V)
    E = tf.prepare_index_escape(*IDX)
    model = _head(V, d, L, T, m, IDX, seed=17, esc_bias=1.0)
    W, heads, ew, eb, a, off = ti.load_escape(model.state_dict())
    FW = tf.prepare(W); SC = tf.prepare_screen(FW[0])
    pm = _head(V, 64, 0, T, m, IDX, seed=98, esc_bias=0.0)
    Wp, _, _, _, ap, offp = ti.load_escape(pm.state_dict())
    prompts = [train[s * 600:s * 600 + P].astype(np.int64) for s in range(10)]
    refs = [tf.generate_escape_fast(p, T - P, m, 0, *FW, heads, ew, eb, a, off, *E, *SC) for p in prompts]
    hits = 0
    for scheme, pred, bits, warm, sbits in (("chain4", "index", 12, True, 8), ("chain4", "index", 2, False, 16), ("mixed4", "index", 10, True, 8),
                                            ("wide4", ("model", (Wp, ap, offp)), 10, True, 16), ("chain3", "self0", 8, False, 8),
                                            ("fork4", "prior", 9, True, 8)):
        with sd.SpecDecoder(W, heads, ew, eb, a, off, IDX, m=m, scheme=scheme, predictor=pred, guess_bits=bits, screen_bits=sbits,
                            yield_after=YIELD) as dec:
            if warm:
                dec.warm_guess_table(train[20000:26000])
            for rep in range(2):
                for p, r in zip(prompts, refs):
                    out, tails = dec.generate(p, T - P)
                    assert list(out) == list(r[0]) and tails == r[1], (scheme, bits, rep)
                if rep == 0:
                    dec.reset_guess_table()
            st = dec.stats()
            hits += sum(x["guess_table_hits"] for x in st["slots"])
            assert sum(x["guess_table_misses"] for x in st["slots"]) > 0
    assert hits > 0
    # with the index predictor a warmed table returns the index order itself: same number of cycles as without it
    cyc = []
    for bits in (0, 14):
        with sd.SpecDecoder(W, heads, ew, eb, a, off, IDX, m=m, scheme="chain4", strict=True, guess_bits=bits, yield_after=YIELD) as dec:
            if bits:
                dec.warm_guess_table(train[:30000])
            for p in prompts:
                dec.generate(p, T - P)
            cyc.append(dec.stats()["cycles"])
    assert cyc[0] == cyc[1]


def test_learned_guess_table_is_exact_and_guesses_better():
    """learn=True: the main thread writes every token the model chooses into the guess table (last-choice
    predictor, contexts of 3 / 5 / 8 tokens). Tokens must stay those of the single-thread engine for every scheme,
    cold or pre-filled, with tiny tables (collisions) and with the table shared across many sequences; and on
    repeated decoding of the same prompts the guesses must get better than the index order's."""
    import spec_sim as ss
    V, d, L, T, m, P = V_SMALL, 64, 2, 48, 12, 6
    train, IDX = _index(V)
    E = tf.prepare_index_escape(*IDX)
    model = _head(V, d, L, T, m, IDX, seed=23, esc_bias=1.0)
    W, heads, ew, eb, a, off = ti.load_escape(model.state_dict())
    FW = tf.prepare(W); SC = tf.prepare_screen(FW[0])
    prompts = [train[s * 450:s * 450 + P].astype(np.int64) for s in range(16)]
    refs = [tf.generate_escape_fast(p, T - P, m, 0, *FW, heads, ew, eb, a, off, *E, *SC) for p in prompts]
    warm = [tf.generate_escape_fast(train[30000 + s * 300:30000 + s * 300 + P].astype(np.int64), T - P, m, 0, *FW, heads, ew, eb, a, off, *E, *SC)[0]
            for s in range(20)]
    for scheme, bits, orders, pre in (("chain4", 12, 3, True), ("chain4", 3, 3, False), ("mixed4", 10, 2, True), ("wide4", 10, 1, False),
                                     ("fork4", 9, 3, True), ("chain2", 12, 3, False), ("chain3", 1, 2, True)):
        with sd.SpecDecoder(W, heads, ew, eb, a, off, IDX, m=m, scheme=scheme, guess_bits=bits, guess_orders=orders, learn=True,
                            yield_after=YIELD) as dec:
            if pre:
                dec.warm_guess_table(train[20000:23000])
                dec.learn_from_sequences(warm, P)
            ppc = []
            for rep in range(3):
                dec.reset_stats()
                for p, r in zip(prompts, refs):
                    out, tails = dec.generate(p, T - P)
                    assert list(out) == list(r[0]) and tails == r[1], (scheme, bits, orders, rep)
                ppc.append(dec.stats()["positions_per_cycle"])
            if bits >= 9 and scheme.startswith("chain"):
                assert ppc[2] > ppc[0]              # the second and third pass know what the model said in the first
            dec.reset_guess_table()
            out, _ = dec.generate(prompts[0], T - P)
            assert list(out) == list(refs[0][0])
    # the replay of the table (spec_sim.trace_ranks_learned) uses the decoder's own table code: with learning, a
    # second pass over the same sequences finds (nearly) every choice as its first guess
    gtab = np.zeros((len(sd.GORD), 1 << 14), dtype=np.uint64)
    first = second = n = 0
    for rep in range(2):
        for r in refs:
            rk, known = ss.trace_ranks_learned(gtab, 14, 3, 1, r[0], r[0][P:], P, m, E, 3)
            if rep == 0:
                first += int((rk == 0).sum())
            else:
                second += int((rk == 0).sum())
            n += len(rk) if rep == 0 else 0
    assert second > first and second >= 0.95 * n
    idx_first = sum(int((ss.trace_ranks(r[0], r[0][P:], P, m, E, 0, (FW[0], FW[2], FW[13], FW[14], np.float32(a), off), 1) == 0).sum()) for r in refs)
    gtab[:] = 0
    cold = sum(int((ss.trace_ranks_learned(gtab, 14, 1, 0, r[0], r[0][P:], P, m, E, 1)[0] == 0).sum()) for r in refs)
    assert cold == idx_first                        # without learning the table returns the index order


def test_a_thread_that_computed_with_other_tokens_than_assigned_is_never_accepted():
    """Regression test for the one exactness bug found in the timing runs (about 1 sequence in 150,000 differed):
    the assignment words of a slot have two writers (its parent thread, and the main thread when it hands out whole
    paths), and a parent that is late by a cycle could overwrite them between the child's look at the tag and its
    read of the tokens; the main thread then accepted a result computed on another path. Now every thread reports
    the tokens it computed with and the main thread checks them. Fault injection (debug_corrupt_every=n): every
    n-th assignment a thread picks up is computed with one wrong assumed token while the assignment words stay
    right. The tokens must still be those of the single-thread engine, and results must have been rejected."""
    V, d, L, T, m, P = V_SMALL, 64, 2, 44, 12, 5
    train, IDX = _index(V)
    E = tf.prepare_index_escape(*IDX)
    model = _head(V, d, L, T, m, IDX, seed=31, esc_bias=1.0)
    W, heads, ew, eb, a, off = ti.load_escape(model.state_dict())
    FW = tf.prepare(W); SC = tf.prepare_screen(FW[0])
    prompts = [train[s * 700:s * 700 + P].astype(np.int64) for s in range(10)]
    refs = [tf.generate_escape_fast(p, T - P, m, 0, *FW, heads, ew, eb, a, off, *E, *SC) for p in prompts]
    rejected = accepted = 0
    for scheme, every, kw in (("chain4", 2, {}), ("chain4", 3, dict(strict=True)), ("chain4", 1, {}), ("chain3", 2, dict(guess_bits=10, learn=True)),
                              ("mixed4", 3, {}), ("fork4", 2, dict(guess_bits=8)), ("wide4", 2, {}), ("chain2", 2, dict(pipeline_prompt=False)),
                              ("chain4", 5, dict(guess_bits=12, guess_orders=3, learn=True, strict=True))):
        with sd.SpecDecoder(W, heads, ew, eb, a, off, IDX, m=m, scheme=scheme, yield_after=YIELD, debug_corrupt_every=every, **kw) as dec:
            for rep in range(2):
                for p, r in zip(prompts, refs):
                    out, tails = dec.generate(p, T - P)
                    assert list(out) == list(r[0]) and tails == r[1], (scheme, every, kw)
            st = dec.stats()
            assert st["positions_committed"] == 2 * len(prompts) * (T - 1)
            rejected += st["results_rejected_assumed_tokens_not_the_committed_ones"]
            accepted += st["accepted_speculative_steps"]
            if every == 1:                          # every speculative step is computed on a wrong path: none may be used
                assert st["accepted_speculative_steps"] == 0 and st["results_rejected_assumed_tokens_not_the_committed_ones"] > 0
    assert rejected > 0 and accepted > 0
    # without injection nothing is rejected on a quiet path (the check costs a few loads per accepted step)
    with sd.SpecDecoder(W, heads, ew, eb, a, off, IDX, m=m, scheme="chain4", yield_after=YIELD, strict=True) as dec:
        for p, r in zip(prompts, refs):
            assert list(dec.generate(p, T - P)[0]) == list(r[0])
        assert dec.stats()["accepted_speculative_steps"] > 0
