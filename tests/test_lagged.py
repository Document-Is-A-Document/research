"""Task n1 (lagged heavy lane): lag schedule, model equivalences, proper distribution, causality of the whole
two-lane pipeline, heavy-lane forward vs transformers, scoring helpers."""
import os, sys
import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import n1_common as nc  # noqa: E402
import tinystories_common as tc  # noqa: E402
from escape_lm import Head, build_index  # noqa: E402
from lagged_lm import LaggedHead, StateFeeder  # noqa: E402
from heavy_lane import NeoTrunk, stream_states, batches_by_length  # noqa: E402

V, SEP = 60, 0


def _stream(rng, n_stories=12, lo=1, hi=40):
    """story SEP story SEP ... with Zipf-distributed content tokens 2..V-1 (0 = SEP, 1 = UNK never occur inside)."""
    p = 1.0 / np.arange(1, V - 1) ** 1.1
    out = []
    for _ in range(n_stories):
        out += list(rng.choice(np.arange(2, V), size=int(rng.integers(lo, hi)), p=p / p.sum())) + [SEP]
    return np.array(out, dtype=np.int64)


def _tiny_teacher(seed=0, d=32, layers=4, window=8, max_pos=64):
    from transformers import GPTNeoConfig, GPTNeoForCausalLM
    torch.manual_seed(seed)
    cfg = GPTNeoConfig(vocab_size=V, max_position_embeddings=max_pos, hidden_size=d, num_layers=layers, num_heads=4,
                       attention_types=[[["global", "local"], layers // 2]], window_size=window,
                       resid_dropout=0.0, embed_dropout=0.0, attention_dropout=0.0)
    m = GPTNeoForCausalLM(cfg).eval()
    for p in m.parameters():
        if p.dim() > 1:
            torch.nn.init.normal_(p, std=0.2)
    return m


def _fast(IDX, dg, seed=0, d=32, L=2, T=48, m=8, adapter="linear"):
    torch.manual_seed(seed)
    f = LaggedHead(V, d, L, T, m, IDX, dg, True, 64, adapter=adapter).eval()
    with torch.no_grad():
        for n, p in f.named_parameters():
            if p.dim() > 1 and not n.startswith("lm.emb"):
                torch.nn.init.normal_(p, std=0.2)
        torch.nn.init.normal_(f.lm.emb.weight, std=0.5)
    return f


# ---- lag schedule ---------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("K", [1, 2, 3, 4, 8, 16])
@pytest.mark.parametrize("fam", ["S", "P"])
def test_lag_schedule_against_brute_force(K, fam):
    rng = np.random.default_rng(K)
    for lead_sep in (False, True):
        s = _stream(rng, 30, 1, 70)
        if lead_sep:
            s = np.r_[SEP, s][:-int(rng.integers(1, 9))]       # the evaluation stream starts with a lone separator;
                                                               # here it also stops inside a story (generation)
        src, stale = nc.lag_sources(s, K, fam)
        n = len(s)
        back = 1 if fam == "S" else 2
        for t in range(n):
            p = t + 1                                          # predicted position
            b = p
            while b > 0 and s[b - 1] != SEP:                   # first token of the story of p (p = n: a new story)
                b -= 1
            j = (p - b) // K
            if j < back:
                assert src[t] == -1 and stale[t] == 0
                continue
            want = b + (j - back + 1) * K - 1
            assert src[t] == want and stale[t] == p - want
            assert b <= src[t] <= t and s[src[t]] != SEP        # same story, causal, never a separator
            assert (1 <= stale[t] <= K) if fam == "S" else (K + 1 <= stale[t] <= 2 * K)
        ok = src >= 0                                          # one heavy state per block: K consecutive predictions share it
        for v in np.unique(src[ok]):
            assert (src == v).sum() <= K


def test_story_ids_and_score_match_split_bits():
    rng = np.random.default_rng(0)
    ev = np.r_[SEP, _stream(rng, 25, 2, 30)]
    nst = int((ev[1:] == SEP).sum())
    sid = nc.story_ids(ev)
    assert sid[0] == -1 and sid[1] == 0 and sid[-1] == nst - 1 and (np.diff(sid) >= 0).all()
    nb = rng.integers(50, 200, size=nst)
    lp = -rng.random(len(ev) - 1) * 5
    ref = tc.split_bits(lp, ev[1:], SEP, int(nb.sum()), ev[:-1])
    got = nc.score(-lp / np.log(2), ev, nb)
    for a, b in (("bits_per_byte_excl_first_token",) * 2, ("bits_per_byte_content",) * 2, ("bits_per_byte_incl_end_of_story",) * 2,
                 ("mean_bits_first_token_of_story",) * 2, ("mean_bits_end_of_story_token",) * 2):
        assert abs(ref[a] - got[b]) < 1e-12
    keep = rng.random(nst) < 0.5                               # strict subset: only its tokens and its bytes
    got = nc.score(-lp / np.log(2), ev, nb, keep)
    bits = -lp / np.log(2); tot = 0.0
    for i in range(len(ev) - 1):
        if keep[sid[i + 1]] and ev[i + 1] != SEP and ev[i] != SEP:
            tot += bits[i]
    assert abs(got["bits_per_byte_excl_first_token"] - tot / nb[keep].sum()) < 1e-12 and got["stories"] == keep.sum()


def test_slices_are_whole_stories_after_the_index():
    rng = np.random.default_rng(1)
    tr = _stream(rng, 400, 1, 60)
    for n_index in (0, 137, 1000, 2501):
        g0, g1, v1 = nc.slices(n_index, 3000, 700, tr)
        assert g0 >= n_index and (g0 == 0 or tr[g0 - 1] == SEP) and tr[g1 - 1] == SEP and tr[v1 - 1] == SEP
        assert g0 < g1 <= g0 + 3000 and g1 < v1 <= g1 + 700
        nxt = g1 + np.flatnonzero(tr[g1:] == SEP)[0] + 1       # the next story would not have fitted
        assert nxt - g0 > 3000


# ---- model ---------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def idx():
    rng = np.random.default_rng(0)
    return build_index(_stream(rng, 600, 1, 40).astype(np.uint16), V)


def test_without_heavy_state_it_is_the_existing_two_level_model(idx):
    torch.manual_seed(3); a = Head(V, 32, 2, 48, 8, idx, 0, True)
    torch.manual_seed(3); b = LaggedHead(V, 32, 2, 48, 8, idx, 0, True)
    sa, sb = a.state_dict(), b.state_dict()
    assert list(sa) == list(sb) and all(torch.equal(sa[k], sb[k]) for k in sa)      # same parameters, same initialisation
    torch.manual_seed(3); c = LaggedHead(V, 32, 2, 48, 8, idx, 16, True)             # the shared parameters do not move when the adapter is added
    sc = c.state_dict()
    assert all(torch.equal(sa[k], sc[k]) for k in sa)
    rng = np.random.default_rng(0)
    x = torch.from_numpy(np.stack([_stream(rng, 8)[:48] for _ in range(4)])); y = torch.roll(x, -1, 1)
    with torch.no_grad():
        for u, w in zip(a.logp(x, y), b.logp(x, y)):
            assert torch.equal(u, w)


@pytest.mark.parametrize("adapter", ["linear", "mlp"])
def test_sparse_loss_equals_full_loss_values_diagnostics_and_gradients(idx, adapter):
    rng = np.random.default_rng(1)
    f = _fast(idx, 24, adapter=adapter)
    x = torch.from_numpy(np.stack([_stream(rng, 8)[:48] for _ in range(6)])); y = torch.roll(x, -1, 1)
    y[0, :5] = torch.tensor([55, 56, 57, 58, 59])              # rare targets: certainly outside some short lists
    g = torch.randn(6, 48, 24); st = torch.from_numpy(rng.integers(0, 17, size=(6, 48)))
    full = f.logp(x, y, f.inject(g, st))
    sp = f.logp_sparse(x, y, f.inject(g, st), diagnostics=True)
    assert 0.02 < float((~full[1]).float().mean()) < 0.98 and bool(full[5].any())   # both branches are exercised
    assert torch.allclose(full[0], sp[0], atol=2e-5) and torch.equal(full[1], sp[1]) and torch.allclose(full[2], sp[2], atol=1e-6)
    assert torch.equal(full[3], sp[3]) and torch.equal(full[4], sp[4]) and torch.equal(full[5], sp[5])
    lp2, in2 = f.logp_sparse(x, y, f.inject(g, st))
    assert torch.allclose(full[0], lp2, atol=2e-5) and torch.equal(full[1], in2)
    ps = [p for p in f.parameters() if p.requires_grad]
    ga = torch.autograd.grad(-full[0].mean(), ps, allow_unused=True)
    gb = torch.autograd.grad(-lp2.mean(), ps, allow_unused=True)
    for u, w in zip(ga, gb):
        assert (u is None) == (w is None)
        if u is not None:
            assert torch.allclose(u, w, atol=2e-6, rtol=1e-4)


def test_probabilities_sum_to_one_and_match_logp(idx):
    rng = np.random.default_rng(2)
    f = _fast(idx, 24)
    x = torch.from_numpy(np.stack([_stream(rng, 8)[:48] for _ in range(3)])); y = torch.roll(x, -1, 1)
    g = torch.randn(3, 48, 24); st = torch.from_numpy(rng.integers(0, 9, size=(3, 48)))
    with torch.no_grad():
        inj = f.inject(g, st)
        D = f.full_distribution(x, inj)                        # [B,T,V] log-probabilities
        assert float(torch.logsumexp(D, -1).abs().max()) < 1e-5
        assert torch.allclose(D.gather(2, y[..., None])[..., 0], f.logp(x, y, inj)[0], atol=2e-5)
        assert torch.equal(D.argmax(-1), f.logp(x, y, inj)[4])  # exact greedy = argmax of the distribution


def test_no_state_positions_ignore_the_heavy_vector(idx):
    f = _fast(idx, 24)
    g1, g2 = torch.randn(2, 10, 24), torch.randn(2, 10, 24)
    st = torch.zeros(2, 10, dtype=torch.long); st[:, 5:] = 3
    with torch.no_grad():
        a, b = f.inject(g1, st), f.inject(g2, st)
    assert torch.equal(a[:, :5], b[:, :5]) and not torch.allclose(a[:, 5:], b[:, 5:])


def test_state_feeder_returns_the_scheduled_rows():
    rng = np.random.default_rng(3)
    s = _stream(rng, 20, 1, 50)
    G = rng.standard_normal((len(s), 5)).astype(np.float16)
    for fam, K in (("S", 1), ("S", 4), ("P", 4), ("P", 8)):
        src, stale = nc.lag_sources(s, K, fam)
        fd = StateFeeder(G, src, stale)
        starts = [0, 7, len(s) - 40]
        g, st = fd.windows(starts, 40)
        for r, a in enumerate(starts):
            for i in range(40):
                t = a + i
                assert st[r, i] == stale[t]
                want = G[src[t]].astype(np.float32) if src[t] >= 0 else np.zeros(5, dtype=np.float32)
                assert np.array_equal(g[r, i].numpy(), want)


# ---- heavy lane ----------------------------------------------------------------------------------------------------
def test_own_gptneo_forward_matches_transformers_incl_local_attention_and_incremental_blocks():
    m = _tiny_teacher(window=8, max_pos=64)
    trunk = NeoTrunk(m)
    assert [l["local"] for l in trunk.layers] == [False, True, False, True]
    x = torch.randint(0, V, (3, 50))                           # longer than the local window
    with torch.no_grad():
        ref = m.transformer(input_ids=x).last_hidden_state
    mine = trunk.hidden(x)
    assert float((ref - mine).abs().max()) < 2e-4 * max(1.0, float(ref.abs().max()))
    short = trunk.hidden(x[:, :6])                             # shorter than the window: plain causal path
    assert torch.allclose(short, mine[:, :6], atol=1e-4)
    for K in (1, 3, 8, 50):                                    # one pass per block of K tokens with a key/value cache
        c = trunk.new_cache()
        inc = torch.cat([trunk.extend(x[0, a:a + K], c) for a in range(0, 50, K)])
        assert float((inc - mine[0]).abs().max()) < 2e-4 * max(1.0, float(ref.abs().max())), K
    assert trunk.madds_per_token() == 4 * (4 * 32 * 32 + 2 * 32 * 128)


def test_stream_states_are_per_story_and_causal():
    rng = np.random.default_rng(4)
    trunk = NeoTrunk(_tiny_teacher())
    cmap = np.arange(V)
    s = _stream(rng, 9, 1, 30)
    G = stream_states(trunk, s, cmap)
    assert (G[s == SEP] == 0).all() and (np.abs(G[s != SEP]).sum(1) > 0).all()
    seps = np.flatnonzero(s == SEP)
    a = seps[3] + 1; b = seps[4]                               # the fifth story alone gives the same rows
    alone = stream_states(trunk, s[a:b], cmap)
    assert np.allclose(alone, G[a:b], atol=1e-5)
    s2 = s.copy(); t0 = a + (b - a) // 2
    s2[t0 + 1:b] = 2 + (s2[t0 + 1:b] - 1) % (V - 2)            # change the story's later tokens
    G2 = stream_states(trunk, s2, cmap)
    assert np.allclose(G2[:t0 + 1], G[:t0 + 1], atol=1e-5) and not np.allclose(G2[t0 + 1:b], G[t0 + 1:b], atol=1e-3)


# ---- the two-lane pipeline -----------------------------------------------------------------------------------------
def _pipeline(f, trunk, s, K, fam, heavy_stream=None):
    """log-probabilities [T, V] of the fast lane for every position of the stream s (len(s) <= T of the model), with
    the heavy lane fed `heavy_stream` (default: the same stream)."""
    G = stream_states(trunk, s if heavy_stream is None else heavy_stream, np.arange(V))
    src, stale = nc.lag_sources(s, K, fam)
    g = np.where((src >= 0)[:, None], G[np.maximum(src, 0)], 0.0).astype(np.float32)
    with torch.no_grad():
        inj = f.inject(torch.from_numpy(g)[None], torch.from_numpy(stale)[None])
        return f.full_distribution(torch.from_numpy(s)[None], inj)[0].numpy()


@pytest.mark.parametrize("fam,K", [("S", 1), ("S", 4), ("P", 1), ("P", 4), ("P", 8)])
def test_pipeline_is_causal_and_the_heavy_state_is_as_stale_as_scheduled(idx, fam, K):
    rng = np.random.default_rng(5)
    trunk = NeoTrunk(_tiny_teacher())
    f = _fast(idx, 32)
    s = _stream(rng, 6, 1, 30)[:48]
    base = _pipeline(f, trunk, s, K, fam)
    assert np.abs(base - _pipeline(f, trunk, s, K, fam, heavy_stream=np.where(s == SEP, SEP, 2))).max() > 1e-3   # the heavy lane matters
    for t0 in (5, 17, 30, 46):
        s2 = s.copy()                                          # (a) later tokens changed, story structure kept
        s2[t0 + 1:] = np.where(s[t0 + 1:] == SEP, SEP, 2 + (s[t0 + 1:] + 7) % (V - 2))
        assert np.abs(_pipeline(f, trunk, s2, K, fam)[:t0 + 1] - base[:t0 + 1]).max() < 1e-4
        s3 = s.copy()                                          # (b) later tokens changed, story boundaries changed too
        s3[t0 + 1:] = rng.integers(0, V, size=len(s) - t0 - 1)
        assert np.abs(_pipeline(f, trunk, s3, K, fam)[:t0 + 1] - base[:t0 + 1]).max() < 1e-4
    # staleness: change what the HEAVY lane reads after position c (the fast lane still reads s). Every prediction
    # whose scheduled source is <= c is unchanged: nothing newer than the scheduled state reaches the fast lane.
    src, stale = nc.lag_sources(s, K, fam)
    for c in (4, 12, 25):
        hs = s.copy(); hs[c + 1:] = np.where(s[c + 1:] == SEP, SEP, 2 + (s[c + 1:] + 11) % (V - 2))
        out = _pipeline(f, trunk, s, K, fam, heavy_stream=hs)
        same = np.abs(out - base).max(1) < 1e-4
        earliest_changed = np.flatnonzero(src > c).min() if (src > c).any() else len(s)
        assert same[:earliest_changed].all()
        lag = (1 if fam == "S" else K + 1)
        assert earliest_changed >= c + lag                     # the first prediction that can see token c+1 through the heavy lane


# ---- compiled decoding path ----------------------------------------------------------------------------------------
from lagged_infer import FastLane, reference_greedy  # noqa: E402
import tiny_infer as ti  # noqa: E402


def _fast_lively(IDX, dg, seed):
    """random fast lane whose greedy text is not a short loop: large output embeddings, weak count prior, a boosted
    separator (stories end) and a positive escape bias (the tail is evaluated and sometimes wins)."""
    f = _fast(IDX, dg, seed=seed)
    g = torch.Generator().manual_seed(seed + 100)
    with torch.no_grad():
        f.lm.emb.weight.copy_(torch.randn(f.lm.emb.weight.shape, generator=g))
        c = torch.randn(f.d, generator=g) * 0.5
        f.lm.nf.bias.copy_(c)
        f.lm.emb.weight[SEP] += 6.0 * c / (c.norm() ** 2)
        f.a.fill_(0.3)
        f.esc.bias.fill_(5.0)
    return f


@pytest.mark.parametrize("fam,K", [("none", 1), ("S", 1), ("S", 3), ("S", 8), ("P", 1), ("P", 3), ("P", 8)])
@pytest.mark.parametrize("screen", [False, True])
def test_compiled_two_lane_decoder_reproduces_pytorch_greedy(idx, fam, K, screen):
    rng = np.random.default_rng(7)
    trunk = NeoTrunk(_tiny_teacher())
    cmap = np.arange(V)
    f = _fast_lively(idx, 0 if fam == "none" else 32, 1)
    fl = FastLane(f, idx, screen=screen)
    pos_before = fl.FW[2].copy()
    n_sep = n_tail = passes = differs = tail_wins = 0
    for i in range(6):
        prompt = _stream(rng, 3, 4, 12)[:5 + i]
        n_new = 48 - len(prompt)
        ref = reference_greedy(f, prompt, n_new, K, fam, trunk, cmap)
        out = fl.generate_two_lane(prompt, n_new, K, fam, trunk, cmap)
        assert np.array_equal(out["tokens"], ref), (fam, K, i)
        rep, tails, _ = fl.replay(prompt, n_new, out["injection"])            # one compiled call, recorded heavy states
        assert np.array_equal(rep, ref) and tails == out["tail_evaluations"]
        always = fl.generate_two_lane(prompt, n_new, K, fam, trunk, cmap, tail_mode=1)   # tail at every token: same tokens
        assert np.array_equal(always["tokens"], ref) and always["tail_evaluations"] == n_new
        head_only = fl.generate_two_lane(prompt, n_new, K, fam, trunk, cmap, tail_mode=2)
        tail_wins += int(not np.array_equal(head_only["tokens"], ref))
        n_sep += int((ref[len(prompt):] == SEP).sum()); n_tail += out["tail_evaluations"]; passes += out["heavy_passes"]
        if fam == "none":
            assert out["heavy_passes"] == 0 and not out["injection"].any()
        else:
            assert out["heavy_tokens"] <= len(ref) and out["heavy_passes"] <= len(ref) // K + int((ref == SEP).sum()) + 1
            no_state = fl.generate_two_lane(prompt, n_new, K, "none", trunk, cmap)["tokens"]
            differs += int(not np.array_equal(no_state, ref))
    assert np.array_equal(fl.FW[2], pos_before)                                # the engine's position table is restored
    assert n_sep > 0 and n_tail > 0 and tail_wins > 0                          # story boundaries, the tail test and tail wins occur
    if fam != "none":
        assert passes > 0 and differs > 0                                      # the heavy lane ran and changed the text


def test_fast_lane_alone_is_the_existing_engine(idx):
    rng = np.random.default_rng(8)
    f = _fast_lively(idx, 0, 2)
    fl = FastLane(f, idx, screen=False)
    W, heads, esc_w, esc_b, a_, off = ti.load_escape(f.state_dict())
    for i in range(4):
        prompt = _stream(rng, 3, 4, 12)[:6]
        ref, tails = ti.generate_escape(prompt, 42, f.m, 0, *W, heads, esc_w, esc_b, a_, off, *idx)
        out = fl.generate_two_lane(prompt, 42)
        assert np.array_equal(out["tokens"], ref) and out["tail_evaluations"] == tails
        assert np.array_equal(fl.replay(prompt, 42)[0], ref)


def test_taps_are_the_residual_stream_and_tap_rows_cover_the_lag_sources():
    m = _tiny_teacher()
    trunk = NeoTrunk(m)
    x = torch.randint(0, V, (2, 40))
    with torch.no_grad():
        hs = m.transformer(input_ids=x, output_hidden_states=True).hidden_states     # [embeddings, after block 1, ...]
    out, (t2, t3) = trunk.hidden(x, (2, 3))
    assert torch.allclose(out, trunk.hidden(x), atol=1e-6)
    assert torch.allclose(t2, hs[2], atol=2e-4) and torch.allclose(t3, hs[3], atol=2e-4)
    rng = np.random.default_rng(9)
    s = np.r_[SEP, _stream(rng, 40, 1, 60)]
    rowmap, n_rows = nc.tap_rows(s, 8)
    assert n_rows == (rowmap >= 0).sum() and sorted(rowmap[rowmap >= 0]) == list(range(n_rows))
    b = nc.story_start_index(s)
    for t in np.flatnonzero(rowmap >= 0):
        assert s[t] != SEP and (t - b[t]) % 8 == 7
    for K in (8, 16, 32):                                      # every lag source of these K is a stored row
        for fam in ("S", "P"):
            src, _ = nc.lag_sources(s, K, fam)
            assert (rowmap[src[src >= 0]] >= 0).all()


def test_state_feeder_with_tap_files_and_concatenation():
    rng = np.random.default_rng(10)
    s = _stream(rng, 30, 1, 70)
    G = rng.standard_normal((len(s), 5)).astype(np.float16)
    H = rng.standard_normal((len(s), 3)).astype(np.float16)
    rowmap, n_rows = nc.tap_rows(s, 8)
    Ht = H[rowmap >= 0]                                        # the tap file holds only the lag-source rows
    assert len(Ht) == n_rows
    for fam, K in (("S", 8), ("P", 8), ("S", 16), ("P", 32)):
        src, stale = nc.lag_sources(s, K, fam)
        starts = [0, 11, len(s) - 50]
        g_tap, st = StateFeeder([Ht], src, stale, 64, [rowmap]).windows(starts, 50)
        g_cat, st2 = StateFeeder([G, Ht], src, stale, 64, [None, rowmap]).windows(starts, 50)
        g_ref, _ = StateFeeder(H, src, stale).windows(starts, 50)
        g_fin, _ = StateFeeder(G, src, stale).windows(starts, 50)
        assert torch.equal(g_tap, g_ref) and torch.equal(g_cat[..., :5], g_fin) and torch.equal(g_cat[..., 5:], g_ref)
        assert torch.equal(st, st2)


# ---- extensions: output-side projection, lagged attention memory -----------------------------------------------------
def _fast_ext(IDX, dg, inject, mem, seed=0, d=32, L=2, T=48, m=8):
    torch.manual_seed(seed)
    f = LaggedHead(V, d, L, T, m, IDX, dg, True, 64, inject=inject, mem=mem).eval()
    with torch.no_grad():
        for n, p in f.named_parameters():
            if p.dim() > 1 and not n.startswith("lm.emb"):
                torch.nn.init.normal_(p, std=0.2)
        torch.nn.init.normal_(f.lm.emb.weight, std=0.5)
        f.pscale = 1.0                                         # test weights are O(0.2): let the heavy state matter
    return f


def _pipeline_ext(f, trunk, s, K, fam, heavy_stream=None):
    G = stream_states(trunk, s if heavy_stream is None else heavy_stream, np.arange(V))
    src, stale = nc.lag_sources(s, K, fam)
    fd = StateFeeder(G, src, stale, 64, bp=nc.pred_story_start(s))
    with torch.no_grad():
        if f.mem:
            g, st, g_all, allowed = fd.windows([0], len(s), memory=True)
            inj = f.inputs(g, st, g_all, allowed)
        else:
            g, st = fd.windows([0], len(s))
            inj = f.inputs(g, st)
        return f.full_distribution(torch.from_numpy(s)[None], inj)[0].numpy()


def test_default_model_is_unchanged_by_the_extensions(idx):
    torch.manual_seed(5); a = LaggedHead(V, 32, 2, 48, 8, idx, 16, True)
    torch.manual_seed(5); b = LaggedHead(V, 32, 2, 48, 8, idx, 16, True, inject="both", mem=True)
    sa, sb = a.state_dict(), b.state_dict()
    assert all(torch.equal(sa[k], sb[k]) for k in sa) and set(sb) - set(sa) == {"proj_out.weight", "proj_out.bias", "mproj.weight", "mproj.bias", "mem_type"}
    rng = np.random.default_rng(0)
    x = torch.from_numpy(np.stack([_stream(rng, 8)[:48] for _ in range(2)])); y = torch.roll(x, -1, 1)
    g = torch.randn(2, 48, 16); st = torch.from_numpy(rng.integers(0, 9, size=(2, 48)))
    with torch.no_grad():                                      # dict form with only the input part == tensor form
        u = a.logp(x, y, a.inject(g, st))[0]
        w = a.logp(x, y, a.inputs(g, st))[0]
    assert torch.allclose(u, w, atol=1e-6)


def test_memory_mask_of_the_feeder():
    rng = np.random.default_rng(11)
    s = np.r_[SEP, _stream(rng, 12, 1, 40)][:150]
    G = rng.standard_normal((len(s), 4)).astype(np.float16)
    bp = nc.pred_story_start(s)
    for fam, K in (("S", 1), ("S", 4), ("P", 4), ("P", 8)):
        src, stale = nc.lag_sources(s, K, fam)
        for start in (0, 17, len(s) - 60):
            g, st, g_all, allowed = StateFeeder(G, src, stale, 64, bp=bp).windows([start], 60, memory=True)
            assert np.array_equal(g_all[0].numpy(), G[start:start + 60].astype(np.float32))
            for t in range(60):
                for i in range(60):
                    want = src[start + t] >= 0 and bp[start + t] <= start + i <= src[start + t]
                    assert bool(allowed[0, t, i]) == want
                    if want:
                        assert i <= t and s[start + i] != SEP   # never the future, never a separator row


@pytest.mark.parametrize("inject,mem", [("out", False), ("both", False), ("in", True), ("both", True), ("none", True)])
@pytest.mark.parametrize("fam,K", [("S", 1), ("S", 4), ("P", 4), ("P", 8)])
def test_extensions_are_causal_proper_and_as_stale_as_scheduled(idx, inject, mem, fam, K):
    rng = np.random.default_rng(12)
    trunk = NeoTrunk(_tiny_teacher())
    f = _fast_ext(idx, 32, inject, mem)
    s = _stream(rng, 6, 1, 30)[:48]
    base = _pipeline_ext(f, trunk, s, K, fam)
    assert np.abs(np.log(np.exp(base).sum(-1))).max() < 1e-4                                 # sums to 1
    assert np.abs(base - _pipeline_ext(f, trunk, s, K, fam, heavy_stream=np.where(s == SEP, SEP, 2))).max() > 1e-3   # heavy lane matters
    for t0 in (5, 17, 30, 46):
        s3 = s.copy(); s3[t0 + 1:] = rng.integers(0, V, size=len(s) - t0 - 1)               # later tokens and story boundaries changed
        assert np.abs(_pipeline_ext(f, trunk, s3, K, fam)[:t0 + 1] - base[:t0 + 1]).max() < 1e-4
    src, _ = nc.lag_sources(s, K, fam)
    for c in (4, 12, 25):                                      # the heavy lane reads something else after position c
        hs = s.copy(); hs[c + 1:] = np.where(s[c + 1:] == SEP, SEP, 2 + (s[c + 1:] + 11) % (V - 2))
        out = _pipeline_ext(f, trunk, s, K, fam, heavy_stream=hs)
        first = np.flatnonzero(src > c).min() if (src > c).any() else len(s)
        assert (np.abs(out - base).max(1)[:first] < 1e-4).all() and first >= c + (1 if fam == "S" else K + 1)


def test_extensions_sparse_loss_equals_full_loss(idx):
    rng = np.random.default_rng(13)
    f = _fast_ext(idx, 24, "both", True)
    x = torch.from_numpy(np.stack([_stream(rng, 8)[:48] for _ in range(4)])); y = torch.roll(x, -1, 1)
    g = torch.randn(4, 48, 24); g_all = torch.randn(4, 48, 24)
    st = torch.from_numpy(rng.integers(0, 17, size=(4, 48)))
    allowed = torch.from_numpy(rng.random((4, 48, 48)) < 0.3)
    full = f.logp(x, y, f.inputs(g, st, g_all, allowed))
    sp = f.logp_sparse(x, y, f.inputs(g, st, g_all, allowed), diagnostics=True)
    assert torch.allclose(full[0], sp[0], atol=2e-5) and all(torch.equal(full[i], sp[i]) for i in (1, 3, 4, 5))
    ps = [p for p in f.parameters() if p.requires_grad]
    ga = torch.autograd.grad(-full[0].mean(), ps, allow_unused=True)
    gb = torch.autograd.grad(-f.logp_sparse(x, y, f.inputs(g, st, g_all, allowed))[0].mean(), ps, allow_unused=True)
    assert all(torch.allclose(u, w, atol=2e-6, rtol=1e-4) for u, w in zip(ga, gb) if u is not None)
    assert ga[[n for n, _ in f.named_parameters()].index("mproj.weight")].abs().sum() > 0   # the memory is in the graph


def test_fixed_staleness_family():
    rng = np.random.default_rng(14)
    s = np.r_[SEP, _stream(rng, 30, 1, 50)][:-3]
    n = len(s)
    for K in (1, 2, 3, 8, 16):
        src, stale = nc.lag_sources(s, K, "F")
        for t in range(n):
            p = t + 1
            b = p
            while b > 0 and s[b - 1] != SEP:
                b -= 1
            if p - K >= b:
                assert src[t] == p - K and stale[t] == K and s[src[t]] != SEP
            else:
                assert src[t] == -1 and stale[t] == 0
    a, b = nc.lag_sources(s, 1, "F"), nc.lag_sources(s, 1, "S")
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])          # staleness 1 = synchronous K=1
    a, b = nc.lag_sources(s, 2, "F"), nc.lag_sources(s, 1, "P")
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])          # staleness 2 = pipelined K=1


@pytest.mark.parametrize("K", [2, 5])
def test_fixed_staleness_pipeline_is_causal_and_exactly_that_stale(idx, K):
    rng = np.random.default_rng(15)
    trunk = NeoTrunk(_tiny_teacher())
    f = _fast(idx, 32)
    s = _stream(rng, 6, 1, 30)[:48]
    base = _pipeline(f, trunk, s, K, "F")
    for t0 in (5, 17, 30):
        s3 = s.copy(); s3[t0 + 1:] = rng.integers(0, V, size=len(s) - t0 - 1)
        assert np.abs(_pipeline(f, trunk, s3, K, "F")[:t0 + 1] - base[:t0 + 1]).max() < 1e-4
    for c in (4, 12, 25):
        hs = s.copy(); hs[c + 1:] = np.where(s[c + 1:] == SEP, SEP, 2 + (s[c + 1:] + 11) % (V - 2))
        out = _pipeline(f, trunk, s, K, "F", heavy_stream=hs)
        assert (np.abs(out - base).max(1)[:c + K] < 1e-4).all()               # input positions < c + K cannot see token c+1 through the heavy lane
