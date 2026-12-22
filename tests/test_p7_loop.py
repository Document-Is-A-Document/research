"""The speculative loop of task p7 must return exactly the plain greedy output whatever the drafter proposes, and the
offline replay must predict its pass count (implementations/p7_loop.py, p7_replay.py)."""
import os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "implementations"))
import p7_loop as pl  # noqa: E402
import p7_replay as pr  # noqa: E402

V, EOT, MAX_NEW = 60, 59, 40


def tiny_gptneo(seed=0):
    from transformers import GPTNeoConfig, GPTNeoForCausalLM
    torch.manual_seed(seed)
    cfg = GPTNeoConfig(vocab_size=V, hidden_size=32, num_layers=2, num_heads=2, attention_types=[[["global", "local"], 1]],
                       window_size=256, max_position_embeddings=128, intermediate_size=64)
    m = GPTNeoForCausalLM(cfg).eval().double()          # float64: batched and single passes cannot round differently
    with torch.no_grad():
        for p in m.parameters():
            p.mul_(8.0)                                 # sharper logits
    return m


@torch.no_grad()
def plain_greedy(model, prompt):
    seq = [0, 1] + list(prompt); gen = []
    while len(gen) < MAX_NEW and (not gen or gen[-1] != EOT):
        gen.append(int(model(torch.tensor([seq + gen])).logits[0, -1].argmax()))
    return gen


class NoisyOracle:
    """proposes the true continuation with random corruptions and random lengths (a stand-in for any drafter)."""

    def __init__(self, truth, seed, p_bad=0.25):
        self.truth, self.rng, self.p_bad = truth, np.random.default_rng(seed), p_bad
        self.log = []

    def start(self, pg):
        self.t = 0

    def draft(self, k):
        n = int(self.rng.integers(0, k + 1))
        d = list(self.truth[self.t:self.t + n])
        d = [int(x) if self.rng.random() > self.p_bad else int(self.rng.integers(0, V)) for x in d]
        self.log.append((self.t, list(d)))
        return d, 0, None

    def push(self, ng):
        self.t += len(ng)


def test_speculative_loop_is_lossless_and_replay_predicts_passes():
    model = tiny_gptneo()
    rng = np.random.default_rng(0)
    acc_total = 0
    for trial in range(6):
        prompt = rng.integers(2, V - 1, size=8).tolist()
        ref = plain_greedy(model, prompt)
        g0, p0, d0, _, _, _ = pl.decode(model, prompt, None, 0, max_new=MAX_NEW, prefix=(0, 1), eot=EOT)
        assert g0 == ref and p0 == len(ref) and d0 == 0                # k = 0 is plain greedy
        for k in (1, 4, 9):
            dr = NoisyOracle(ref, seed=100 * trial + k)
            g, passes, drafted, _, _, Ls = pl.decode(model, prompt, dr, k, max_new=MAX_NEW, prefix=(0, 1), eot=EOT)
            assert g == ref                                            # lossless
            # replay the same drafts offline: accepted length = matching prefix, one more token per pass
            t = n = 0
            drafts = dict(dr.log)                                      # no draft is requested when one token is left
            for L in Ls:
                d = drafts.get(t, [])
                m = 0
                while m < len(d) and t + m < len(ref) and d[m] == ref[t + m]:
                    m += 1
                assert m == L or (m > L and ref[t + L] == EOT)
                t += min(m + 1, len(ref) - t); n += 1
            assert t == len(ref) and n == passes and sum(len(d) for _, d in dr.log) == drafted
            acc_total += sum(Ls)
    assert acc_total > 0


def test_scan_counts_passes_like_the_loop():
    # one prompt, 6 tokens; accepted lengths by position: 2 at t=0 (-> 3 tokens), 0 at t=3, 5 at t=4 (capped by the end)
    M = np.array([2, 9, 9, 0, 5, 0]); D = np.array([4, 4, 4, 4, 8, 8]); off = np.array([0, 6])
    Ts, Ps, Ds, Ls = pr.scan(M, D, off, k=4, max_new=6)
    assert Ts.tolist() == [6] and Ps.tolist() == [3] and Ls.tolist() == [2, 0, 1]
    assert Ds.tolist() == [4 + 2 + 1]                                  # drafts are cut to max_new - t - 1
    s = pr.summarise(Ts, Ps, Ds, Ls)
    assert abs(s["tokens_per_pass"] - 2.0) < 1e-12 and abs(s["speed_ratio_alpha"]["0.1"] - 6 / (3 + 0.7)) < 1e-12


def _maps():
    cmap = np.array([50256, -1, 13, 198, 262, 290]); inv = np.full(50257, 1); inv[cmap[2:]] = np.arange(2, 6); inv[50256] = 0
    return cmap, inv


def test_layout_translation_between_file_and_target_layout():
    cmap, inv = _maps()
    NL, EOT = 198, 50256
    lay = pr.Layout(cmap, inv)
    # drafter (file layout): one NL between paragraphs, SEP after the story -> target: NL NL, and NL EOT
    assert lay.to_T([4, 2, 3, 5, 2, 0, 4], 32)[0] == [262, 13, NL, NL, 290, 13, NL, EOT]
    assert lay.to_T([4, 2, 3, 5], 3)[0] == [262, 13, NL]                    # truncated to k target tokens
    assert lay.to_T([4, 1, 2], 8)[0] == [262]                              # stops at UNK
    out, cf = lay.to_T([4, 3, 0], 8, conf=np.array([-0.5, -0.25, -1.0]))
    assert out == [262, NL, NL, NL, EOT] and cf.tolist() == [-0.5, -0.25, 0.0, -1.0, 0.0]
    # target -> drafter context, as a stream
    lay.reset()
    assert lay.to_D([262, 13, NL]) == [4, 2, 3] and lay.pending            # first NL of a pair is passed on at once
    assert lay.to_T([5, 2], 8)[0] == [NL, 290, 13]                         # so the draft starts with the second NL
    assert lay.to_D([NL]) == [] and not lay.pending                        # the second NL is swallowed
    assert lay.to_D([290, NL, 262]) == [5, 3, 4] and not lay.pending       # a lone NL is still one NL for the drafter
    assert lay.to_D([13, NL, EOT]) == [2, 3] and not lay.pending
    # round trip: any file-layout text, written in the target's layout and read back, is the same text
    rng = np.random.default_rng(0)
    for _ in range(50):
        s = rng.choice([2, 3, 4, 5], size=20, p=[0.3, 0.2, 0.25, 0.25]).tolist()
        s = [x for i, x in enumerate(s) if not (x == 3 and i > 0 and s[i - 1] == 3)]     # the files have no double NL
        lay.reset()
        t, _ = lay.to_T(s, 10 ** 6)
        lay.reset()
        back = []
        for g in t:                                                        # token by token, as the loop delivers them
            back += lay.to_D([g])
        assert back == s


def test_conf_cut_table_matches_conf_keep():
    rng = np.random.default_rng(1)
    K = 8
    conf = -rng.random((40, K)).astype(np.float32)
    D = rng.integers(0, K + 1, 40)
    for i, d in enumerate(D):
        conf[i, d:] = np.nan
    M = np.minimum(rng.integers(0, K + 1, 40), D)
    tab = {"M": M.astype(np.int16), "D": D.astype(np.int16), "conf": conf}
    for lt in (-0.3, -1.0, -3.0, -100.0):
        Mc, Dc = pr.conf_cut_table(tab, lt)
        for i in range(40):
            keep = pr.conf_keep(conf[i, :D[i]], lt)
            assert Dc[i] == keep and Mc[i] == min(M[i], keep)


def test_scan_multi_takes_the_longest_accepted_prefix():
    off = np.array([0, 6])
    M1 = np.array([0, 9, 9, 0, 1, 0]); D1 = np.full(6, 4)
    M2 = np.array([2, 0, 0, 0, 0, 0]); D2 = np.full(6, 4)
    Ts, Ps, Ds, Ls = pr.scan_multi([(M1, D1), (M2, D2)], off, k=4, max_new=6)
    assert Ls.tolist() == [2, 0, 1] and Ps.tolist() == [3]
    assert Ds.tolist() == [2 * 4 + 2 * 2 + 2 * 1]            # both drafts, each cut to max_new - t - 1
    a = pr.scan_multi([(M1, D1)], off, 4, 6); b = pr.scan(M1, D1, off, 4, 6)
    assert all(x.tolist() == y.tolist() for x, y in zip(a, b))


def test_training_documents_in_file_layout_round_trip():
    """a file-layout story written in the target's layout (Layout.to_T) and converted back for agreement training
    (p7_common.to_file_layout) is the same story, SEP included."""
    import p7_common as pc
    cmap, inv = _maps()
    lay = pr.Layout(cmap, inv)
    rng = np.random.default_rng(3)
    for trial in range(40):
        s = rng.choice([2, 3, 4, 5], size=18, p=[0.3, 0.2, 0.25, 0.25]).tolist()
        s = [x for i, x in enumerate(s) if not (x == 3 and i > 0 and s[i - 1] == 3)]
        while s and s[-1] == 3:
            s.pop()                                              # stories are stripped: no NL right before SEP
        if not s:
            continue
        ended = trial % 2 == 0
        lay.reset()
        t, _ = lay.to_T(s + ([0] if ended else []), 10 ** 6)
        doc = [int(inv[g]) for g in t]                           # compact ids in the target's layout
        assert pc.to_file_layout(doc, ended, lay.nl_c, 6) == s + ([0] if ended else [])
    assert pc.to_file_layout([4, 5, 3, 3, 4], False, 3, 5) == [4, 1, 3, 4]      # ids >= VT become UNK


class TwoNoisyOracles:
    """a ParallelDrafter stand-in: two independent corrupted copies of the truth per pass."""
    rows = 2

    def __init__(self, truth, seed):
        self.a, self.b = NoisyOracle(truth, seed, 0.3), NoisyOracle(truth, seed + 1, 0.3)

    def start(self, pg):
        self.a.start(pg); self.b.start(pg)

    def drafts(self, k):
        return [self.a.draft(k)[0], self.b.draft(k)[0]]

    def push(self, ng):
        self.a.push(ng); self.b.push(ng)


def test_parallel_drafts_loop_is_lossless_and_takes_the_better_row():
    model = tiny_gptneo(1)
    rng = np.random.default_rng(5)
    multi = single = 0
    for trial in range(5):
        prompt = rng.integers(2, V - 1, size=8).tolist()
        ref = plain_greedy(model, prompt)
        for k in (3, 7):
            dr = TwoNoisyOracles(ref, 10 * trial + k)
            g, passes, drafted, _, _, Ls = pl.decode_multi(model, prompt, dr, k, max_new=MAX_NEW, prefix=(0, 1), eot=EOT)
            assert g == ref
            da, db = dict(dr.a.log), dict(dr.b.log)
            t = 0
            for L in Ls:                                       # accepted length = the better of the two rows
                best = 0
                for d in (da.get(t, []), db.get(t, [])):
                    m = 0
                    while m < len(d) and t + m < len(ref) and d[m] == ref[t + m]:
                        m += 1
                    best = max(best, m)
                assert best == L or (best > L and ref[t + L] == EOT)
                t += min(best + 1, len(ref) - t)
            assert t == len(ref) and len(Ls) == passes
            multi += passes
            one = NoisyOracle(ref, 10 * trial + k, 0.3)        # the first row alone needs at least as many passes
            single += pl.decode(model, prompt, one, k, max_new=MAX_NEW, prefix=(0, 1), eot=EOT)[1]
    assert multi < single
