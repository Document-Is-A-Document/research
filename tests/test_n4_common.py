"""Task n4: helpers of implementations/n4_common.py: the network-free "count head" diagnostic is a proper
distribution and its reported bits are those of that distribution; teacher segments are stitched correctly;
the strict-subset evaluation report."""
import json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import n4_common as nc  # noqa: E402
from escape_lm import build_index, batch_shortlists  # noqa: E402

V = 40


def test_count_head_is_proper_and_bits_match():
    rng = np.random.default_rng(0)
    tok = (rng.zipf(1.4, 9000) % V).astype(np.uint16)
    IDX = build_index(np.ascontiguousarray(tok[:6000]), V)
    held = tok[6000:6000 + 2001].astype(np.int64)
    m = 8
    R = nc.heldout_diagnostics(IDX, held, V, m=m)
    a, b0, b1, b2, b3, e = R["count_head_scalars_a_b0_b1_b2_b3_e"]
    n = 1000
    x = held[:-1].reshape(1, -1)
    cand, feat, lev = (z[0] for z in batch_shortlists(x, m, V, *IDX))
    uni = np.full(V, 1e-12); uni[IDX[9]] = np.exp(IDX[10].astype(np.float64)); uni /= uni.sum()
    off = np.array([b0, b1, b2, b3])
    bits = []
    for i in range(n, 2 * n):
        z = np.r_[a * feat[i] + off[lev[i]], e].astype(np.float64)
        p = np.exp(z - z.max()); p /= p.sum()
        full = p[m] * uni / (1.0 - uni[cand[i]].sum())
        full[cand[i]] = p[:m]
        assert abs(full.sum() - 1.0) < 1e-6 and np.all(full > 0)
        bits.append(-np.log2(full[held[i + 1]]))
    assert abs(np.mean(bits) - R["count_head_bits_per_token"]) < 2e-3
    assert 0 < R["true_token_in_list_m%d" % m] < 1 and R["heldout_tokens_scored"] == n


def test_teacher_store_stitches_segments(tmp_path, monkeypatch):
    monkeypatch.setattr(nc, "D4", str(tmp_path))
    K = 4
    rng = np.random.default_rng(1)
    full_i = rng.integers(0, 60000, (300, K)).astype(np.uint16); full_p = rng.random((300, K)).astype(np.float16)
    full_t = rng.random(300).astype(np.float32)
    for start, n, done in ((0, 100, 100), (100, 120, 120), (220, 80, 50)):          # the last segment is incomplete
        oi, op, ot = nc.open_teacher("X", start, n, K, "w+")
        oi[:] = full_i[start:start + n]; op[:] = full_p[start:start + n]; ot[:] = full_t[start:start + n]
        oi.flush(); op.flush(); ot.flush()
        json.dump({"done": done}, open(nc.teacher_paths("X", start, n)[3], "w"))
    st = nc.TeacherStore("X", K)
    assert st.covered(0, 220) and st.covered(30, 150) and not st.covered(0, 221) and not st.covered(230, 240)
    for s, e in ((0, 100), (90, 130), (5, 219), (100, 220)):
        i, p = st.fetch(s, e)
        assert np.array_equal(np.asarray(i), full_i[s:e]) and np.array_equal(np.asarray(p), full_p[s:e])
        assert np.array_equal(np.asarray(st.p_true(s, e)), full_t[s:e])


def test_bits_report_all_and_strict():
    # stream: SEP a a a SEP b b SEP c c c c SEP ; story 1 is flagged as a near-duplicate
    ev = np.array([0, 5, 6, 7, 0, 8, 9, 0, 5, 5, 5, 5, 0])
    sid = np.cumsum(ev == 0) - 1
    sid = np.where(ev == 0, sid - 1, sid)
    assert sid.tolist() == [-1, 0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2, 2]
    nbytes = np.array([30, 20, 40]); flags = np.array([0, 1, 0])
    lp = -np.log(2.0) * np.arange(1, len(ev))                    # token i+1 costs i+1 bits
    R = nc.bits_report(lp, ev, sid, nbytes, flags)
    # all: story tokens 2.. are stream positions 2,3 | 6 | 9,10,11  -> bits 2+3+6+9+10+11 = 41 over 90 bytes
    assert abs(R["all"]["bits_per_byte_excl_first_token"] - 41 / 90) < 1e-9 and R["all"]["stories"] == 3
    # strict: stories 0 and 2 -> 2+3+9+10+11 = 35 over 70 bytes; everything charged: (1+2+3+4) + (8+9+10+11+12) = 60
    assert abs(R["strict"]["bits_per_byte_excl_first_token"] - 35 / 70) < 1e-9 and R["strict"]["stories"] == 2
    assert abs(R["strict"]["bits_per_byte_incl_end_of_story"] - 60 / 70) < 1e-9
    assert abs(R["strict"]["bits_per_token_excl_first_token"] - 35 / 5) < 1e-9
