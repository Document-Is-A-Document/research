"""Draft policies for edit workloads (implementations/edit_drafts.py, task x1).

  - OccIndex returns exactly the earlier occurrences of the current suffix (brute force comparison);
  - mode="longest" proposes the same drafts as the EXP-03 baseline (ContextStore + SuffixStore, the logic of
    spec_decode.decode / 03b replay), so pass counts are the same;
  - the "sync" policy on synthetic edits (copy, replacement, insertion, deletion, a repeated block): expected pass
    counts, and never more passes than the baseline on these cases;
  - a drafter is causal: tokens after position t cannot change any draft proposed before the pass that reaches t;
  - the real loop with any drafter reproduces plain greedy token for token on a tiny random Llama model, with the
    same number of passes and accepted lengths as the offline replay; mode="longest" reproduces spec_decode.decode.
"""
import os, sys
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from suffix_store import SuffixStore, ContextStore  # noqa: E402
import edit_drafts as ed  # noqa: E402

SEP = 10_000


def baseline_replay(prompt, y, k, store=None, use_ctx=True, max_n=16):
    """the replay loop of experiments/03b_replay.py (context min order 2), plus the loop's truncation at the end"""
    T, full = len(y), list(prompt) + list(y)
    cs = ContextStore(max_n=max_n, min_n=2)
    if use_ctx:
        cs.extend(prompt)
    t, passes, drafted, Ls = 0, 0, 0, []
    while t < T:
        best, bn = [], 0
        if use_ctx:
            d, n = cs.draft(k)
            if n > bn and len(d):
                best, bn = d, n
        if store is not None:
            d, n, _, _ = store.draft(full[max(0, len(prompt) + t - max_n):len(prompt) + t], k)
            if n > bn and len(d):
                best, bn = d, n
        best = [int(x) for x in best][:max(T - t - 1, 0)]
        L = 0
        while L < len(best) and t + L < T and best[L] == y[t + L]:
            L += 1
        adv = min(L + 1, T - t)
        if use_ctx:
            cs.extend(y[t:t + adv])
        t += adv; passes += 1; drafted += len(best); Ls.append(L)
    return passes, drafted, Ls


def rand_case(rng, vocab=30, n_src=120, edits=4):
    """prompt = header + source + trailer; y = source with a few random edits + end token"""
    src = [int(x) for x in rng.integers(3, vocab, size=n_src)]
    y, i = [], 0
    cuts = sorted(int(x) for x in rng.integers(5, n_src - 5, size=edits))
    for c in cuts:
        if c <= i:
            continue
        y += src[i:c]; i = c
        kind = int(rng.integers(0, 3))
        if kind == 0:
            y += [int(x) for x in rng.integers(vocab, vocab + 10, size=int(rng.integers(1, 6)))]      # insertion
        elif kind == 1:
            i += int(rng.integers(1, 6))                                                             # deletion
        else:
            m = int(rng.integers(1, 4)); y += [int(x) for x in rng.integers(vocab, vocab + 10, size=m)]; i += m   # replacement
    y += src[i:] + [2]
    return [1, 50, 51] + src + [60, 61, 62], y


def test_occindex_matches_brute_force():
    rng = np.random.default_rng(0)
    toks = [int(x) for x in rng.integers(0, 4, size=300)]
    ix = ed.OccIndex(max_n=6)
    ix.extend(toks)
    L = len(toks)
    for n in range(1, 7):
        brute = [e for e in range(n - 1, L - 1) if toks[e - n + 1:e + 1] == toks[L - n:]]
        assert list(ix.occurrences(n)) == brute


def test_longest_mode_equals_baseline_replay():
    rng = np.random.default_rng(1)
    cases = [rand_case(rng, vocab=12, n_src=90) for _ in range(12)]
    seq = []
    for p, y in cases[6:]:
        seq += p[-16:] + y + [SEP]
    store = SuffixStore(np.asarray(seq, dtype=np.int64), SEP, max_n=16)
    for p, y in cases[:6]:
        for k in (2, 8, 32):
            for st, uc in ((None, True), (store, True), (store, False)):
                a = baseline_replay(p, y, k, st, uc)
                b = ed.replay(p, y, ed.EditDrafter(p, k=k, store=st, use_ctx=uc, mode="longest"))
                assert a == b


def test_sync_on_synthetic_edits():
    src = list(range(100, 300))                                   # 200 distinct tokens: every match is unique
    hdr, trl = [1, 7, 8, 9], [7, 8, 9, 5]
    p = hdr + src + trl
    k = 16

    def passes(y, **kw):
        return ed.replay(p, y, ed.EditDrafter(p, k=k, mode="sync", **kw))[0]

    def base(y):
        return ed.replay(p, y, ed.EditDrafter(p, k=k, mode="longest"))[0]

    copy = [7, 8, 9] + src + [7, 8, 9, 2]
    n_copy = passes(copy)
    assert n_copy <= 3 + -(-len(copy) // (k + 1))                # a few passes to find the copy, then k+1 tokens per pass
    assert n_copy <= base(copy)
    rep = [7, 8, 9] + src[:80] + [999] + src[81:] + [7, 8, 9, 2]            # one token replaced
    ins = [7, 8, 9] + src[:80] + [990, 991, 992] + src[80:] + [7, 8, 9, 2]  # three tokens inserted
    dele = [7, 8, 9] + src[:80] + src[90:] + [7, 8, 9, 2]                   # ten tokens deleted
    for y, extra in ((rep, 3), (ins, 4), (dele, 3)):
        assert passes(y) <= n_copy + extra
        assert passes(y) <= base(y)
    assert passes(rep, first="rep") <= passes(rep)               # "one token was replaced" tried first: no extra pass
    # a 24-token block occurs twice in the source: the baseline's most-recent rule jumps to the wrong copy
    block = list(range(400, 424))
    src2 = src[:50] + block + src[50:100] + block + src[100:]
    p2 = hdr + src2 + trl
    y2 = [7, 8, 9] + src2 + [7, 8, 9, 2]
    s = ed.replay(p2, y2, ed.EditDrafter(p2, k=k, mode="sync"))[0]
    b = ed.replay(p2, y2, ed.EditDrafter(p2, k=k, mode="longest"))[0]
    assert s <= 3 + -(-len(y2) // (k + 1)) and s <= b


def test_sync_never_proposes_more_than_k_and_kweak_limits_weak_drafts():
    rng = np.random.default_rng(3)
    for _ in range(20):
        p, y = rand_case(rng)
        d = ed.EditDrafter(p, k=32, kweak=4, mode="sync", first="rep")
        t, T = 0, len(y)
        while t < T:
            dr = d.propose(T - t - 1)
            assert len(dr) <= 32 and (d.kind in ("ptr", "ngram") or len(dr) <= 4)
            L = 0
            while L < len(dr) and t + L < T and dr[L] == y[t + L]:
                L += 1
            adv = min(L + 1, T - t)
            d.accept(L, y[t:t + adv]); t += adv


@pytest.mark.parametrize("kw", [dict(mode="longest"), dict(mode="sync"), dict(mode="sync", first="rep", kweak=4, glob2=False),
                                dict(mode="sync", first="rep", fallback="rep", home=8)])
def test_drafter_is_causal(kw):
    """drafts proposed before the pass that reaches position t do not depend on tokens at positions >= t"""
    rng = np.random.default_rng(4)
    for _ in range(15):
        p, y = rand_case(rng)
        t_change = int(rng.integers(10, len(y) - 5))
        y2 = y[:t_change] + [int(x) for x in rng.integers(70, 80, size=len(y) - t_change)]

        def trace(yy):
            d, out, t, T = ed.EditDrafter(p, k=8, **kw), [], 0, len(yy)
            while t < T:
                dr = list(d.propose(T - t - 1))
                out.append((t, dr))
                L = 0
                while L < len(dr) and t + L < T and dr[L] == yy[t + L]:
                    L += 1
                adv = min(L + 1, T - t)
                d.accept(L, yy[t:t + adv]); t += adv
            return out
        a, b = trace(y), trace(y2)
        n = 0
        for (ta, da), (tb, db) in zip(a, b):
            if ta > t_change or tb > t_change:
                break
            assert ta == tb and da == db                         # same pass start, same proposal
            n += 1
            # a pass that started at ta <= t_change may accept differently only at positions >= t_change
        assert n >= 1


# ------------------------------------------------------------------------------------------ with a model
torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
from transformers import LlamaConfig, LlamaForCausalLM  # noqa: E402
import spec_decode  # noqa: E402

V, EOS, MAX_NEW = 48, 2, 40


@pytest.fixture(scope="module")
def setup():
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=V, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=256, bos_token_id=1, eos_token_id=EOS, pad_token_id=EOS)
    model = LlamaForCausalLM(cfg).to(torch.float64).eval()
    rng = np.random.default_rng(0)
    prompts = [[1] + [int(x) for x in rng.integers(3, V, size=int(rng.integers(4, 12)))] for _ in range(14)]
    refs = [spec_decode.decode(model, p, 0, eos=EOS, max_new=MAX_NEW)[0] for p in prompts]
    seq = []
    for p, g in zip(prompts[6:], refs[6:]):
        seq += p[-16:] + g + [SEP]
    store = SuffixStore(np.asarray(seq, dtype=np.int64), SEP, max_n=16)
    # prompts that contain the model's own answer with small edits: the copy policies have something to accept
    edits = []
    for p, g in zip(prompts[:6], refs[:6]):
        src = list(g[:-1])
        if len(src) > 12:
            src[len(src) // 2] = 3 + (src[len(src) // 2] - 2) % (V - 3)
            del src[5:7]
        edits.append(p + src + p[-3:])
    erefs = [spec_decode.decode(model, p, 0, eos=EOS, max_new=MAX_NEW)[0] for p in edits]
    return model, prompts[:6] + edits, refs[:6] + erefs, store


CONFIGS = [dict(mode="longest"), dict(mode="longest", kweak=2), dict(mode="sync"), dict(mode="sync", first="rep", kweak=3),
           dict(mode="sync", glob2=False, fallback="none"), dict(mode="sync", w1=2, w2=4, n_glob=5, store_min_n=2, expire=3),
           dict(mode="sync", first="rep", fallback="rep", chain=8, home=8), dict(mode="sync", chain=3, home=4, n_glob=2, kweak=2),
           dict(mode="sync", first="rep", fallback="rep", chain=8, ctx_bonus=2, fwd_bonus=4, store_min_n=2)]


@pytest.mark.parametrize("kw", CONFIGS)
@pytest.mark.parametrize("k", [1, 4, 16])
@pytest.mark.parametrize("with_store", [False, True])
def test_real_loop_is_lossless_and_equals_replay(setup, kw, k, with_store):
    model, prompts, refs, store = setup
    acc = 0
    for p, r in zip(prompts, refs):
        mk = lambda: ed.EditDrafter(p, k=k, store=store if with_store else None, **kw)
        g, passes, drafted, _, _, Ls = ed.decode(model, p, mk(), eos=EOS, max_new=MAX_NEW)
        assert g == r                                            # the model's exact greedy tokens
        rp, rd, rL = ed.replay(p, r, mk(), max_new=MAX_NEW)
        assert (passes, drafted) == (rp, rd)
        assert len(Ls) == len(rL) and all(a >= b for a, b in zip(Ls, rL))   # equal except past an accepted EOS
        acc += sum(rL)
    assert acc > 0                                               # drafts were actually accepted


def test_longest_mode_equals_spec_decode(setup):
    model, prompts, refs, store = setup
    for p, r in zip(prompts, refs):
        for k in (2, 16):
            for use_store in (False, True):
                g0, p0, d0, _, _ = spec_decode.decode(model, p, k, store=store, use_store=use_store, eos=EOS, max_new=MAX_NEW)
                g1, p1, d1, _, _, _ = ed.decode(model, p, ed.EditDrafter(p, k=k, store=store if use_store else None, mode="longest"),
                                                eos=EOS, max_new=MAX_NEW)
                assert g0 == g1 == r and (p0, d0) == (p1, d1)


def test_null_drafter_is_plain_greedy(setup):
    model, prompts, refs, store = setup
    for p, r in zip(prompts, refs):
        st = {}
        g, passes, drafted, _, _, Ls = ed.decode(model, p, ed.NullDrafter(), eos=EOS, max_new=MAX_NEW, stats=st)
        assert g == r and passes == len(r) and drafted == 0 and set(Ls) == {0}
        assert len(st["pass_seconds"]) == passes and sum(st["drafted"]) == 0


def test_oracle_copy_bound():
    """the oracle (best context position chosen with knowledge of the future) never needs more passes than a policy
    that copies from the context, and on a pure copy it needs ceil(T / (k + 1)) passes"""
    rng = np.random.default_rng(7)
    for _ in range(25):
        p, y = rand_case(rng, vocab=int(rng.integers(6, 40)))
        for k in (2, 8, 32):
            o = ed.oracle_copy_replay(p, y, k)[0]
            for kw in (dict(mode="longest"), dict(mode="sync"), dict(mode="sync", first="rep")):
                assert o <= ed.replay(p, y, ed.EditDrafter(p, k=k, **kw))[0]
    src = list(range(100, 300))
    p = [1] + src + [5]
    assert ed.oracle_copy_replay(p, src, 16)[0] == -(-len(src) // 17)
    assert ed.oracle_copy_replay(p, [900, 901, 902], 16) == (3, 3, [0, 0, 0])      # nothing to copy: one token per pass


def test_chain_drafts_store_tokens_then_the_context_copy():
    """answers start with tokens the prompt does not end with (a code fence); the store knows them, and the chained
    draft continues with the file: the whole beginning is accepted in one pass"""
    src = list(range(100, 160))
    fence = [7, 8, 9]
    mk_prompt = lambda body: [1, 20, 21] + fence + body + [30, 31, 5, 40, 41, 42]          # ... file ... trailer + "assistant" tail
    other = [mk_prompt(list(range(a, a + 30))) for a in (200, 300, 400)]
    seq = []
    for q in other:
        seq += q[-16:] + fence + q[6:36] + [2, SEP]
    store = SuffixStore(np.asarray(seq, dtype=np.int64), SEP, max_n=16)
    p = mk_prompt(src)
    y = fence + src + [2]
    plain = ed.replay(p, y, ed.EditDrafter(p, k=32, store=store, mode="sync"))
    chained = ed.replay(p, y, ed.EditDrafter(p, k=32, store=store, mode="sync", chain=8))
    assert chained[2][0] == 32 and chained[0] < plain[0]
    assert chained[0] == -(-len(y) // 33)


def test_scripts_03b_and_03c_x1_options(tmp_path):
    """end to end on a tiny model: 03c with arms= (copy-pointer arms through edit_drafts.decode), skip=, alpha_ctx=
    reproduces greedy for every arm; 03b with hist=, cluster=, sections=, ks=, policies=, tag= reports the arms with
    the same pass counts as the real loop, and its default output keys are unchanged."""
    import gzip, json, subprocess
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast
    name = "TinyLlama-x1test"
    mdir = tmp_path / name
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=V, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=256, bos_token_id=1, eos_token_id=EOS, pad_token_id=EOS)
    model = LlamaForCausalLM(cfg).to(torch.float32).eval()
    model.save_pretrained(str(mdir))
    tk = Tokenizer(models.WordLevel({f"t{i}": i for i in range(V)}, unk_token="t0"))
    PreTrainedTokenizerFast(tokenizer_object=tk, bos_token="t1", eos_token=f"t{EOS}", pad_token=f"t{EOS}").save_pretrained(str(mdir))
    rng = np.random.default_rng(1)
    mk = lambda: [1] + [int(x) for x in rng.integers(3, V, size=int(rng.integers(4, 12)))]
    gen = lambda p: spec_decode.decode(model, p, 0, eos=EOS, max_new=40)[0]
    item = lambda j, p: {"row": j, "category": "a" if j % 2 else "b", "cluster": f"c{j // 2}", "prompt": p, "gen": gen(p), "human": [5, EOS]}
    G = {"model": name, "machine": "test", "device": "cpu", "eos": EOS, "vocab": V, "max_new": 40,
         "test": [item(j, mk()) for j in range(5)], "store": [item(100 + j, mk()) for j in range(6)]}
    arms = {"arms": {"base": {"mode": "longest", "k": 16, "use_store": True},
                     "sync2": {"mode": "sync", "k": 16, "first": "rep", "fallback": "rep", "chain": 8, "store_min_n": 2, "fwd_bonus": 16, "use_store": True}}}
    arms_path, out_path = tmp_path / "arms.json", tmp_path / "loop.json"
    arms_path.write_text(json.dumps(arms))
    gen_path = os.path.join(ROOT, "results", f"exp03_gen_{name}.json.gz")
    rep_path = os.path.join(ROOT, "results", f"exp03b_replay_{name}_dedup_t.json")
    env = dict(os.environ, OMP_NUM_THREADS="1")
    run = lambda *a: subprocess.run([sys.executable, *a], cwd=ROOT, env=env, capture_output=True, text=True)
    try:
        with gzip.open(gen_path, "wt", encoding="utf-8") as f:
            json.dump(G, f)
        r = run(os.path.join(ROOT, "experiments", "03c_speculative_loop.py"), str(mdir), "3", "16", "LABEL", f"ref={gen_path}", f"out={out_path}",
                "device=cpu", "threads=1", f"arms={arms_path}", "skip=1", "alpha_reps=2", "alpha_ctx=30")
        assert r.returncode == 0, r.stdout + r.stderr
        R = json.load(open(out_path))
        assert R["n_test"] == 3 and R["alpha_cached_positions"] == 30
        ref_tokens = sum(len(t["gen"]) for t in G["test"][1:4])
        for c in ("self+context", "context", "arm:base", "arm:sync2"):
            assert R["by_k"]["16"][c]["prompts_differing_from_reference"] == 0 and R["by_k"]["16"][c]["tokens"] == ref_tokens
        assert R["by_k"]["16"]["arm:base"]["passes"] == R["by_k"]["16"]["self+context"]["passes"]      # same drafts as 03c's own loop
        r = run(os.path.join(ROOT, "experiments", "03b_replay.py"), name, "dedup_prompts=1", "hist=1", "cluster=1", "sections=sources",
                "ks=4,16", f"policies={arms_path}", "tag=_t")
        assert r.returncode == 0, r.stdout + r.stderr
        B = json.load(open(rep_path))
        assert set(B["sources"]["self+context"]) == {"4", "16"} and B["min_order"] == {} and B["policy_grid"] == []
        s = B["sources"]["self+context"]["16"]
        assert abs(sum(v["share_of_passes"] for v in s["accepted_L_hist"].values()) - 1) < 1e-9
        assert abs(sum(v["share_of_tokens"] for v in s["accepted_L_hist"].values()) - 1) < 1e-9
        assert len(s["per_prompt_tokens_passes"]) == 5 and s["ci_resamples"] == "3 clusters of prompts"
        assert B["edit_policies"]["base"]["by_k"]["16"]["passes"] == s["passes"]                       # longest mode = the 03b baseline
        loop_passes = R["by_k"]["16"]["arm:sync2"]["passes"]
        rep_passes = sum(p for _, p in B["edit_policies"]["sync2"]["by_k"]["16"]["per_prompt_tokens_passes"][1:4])
        assert loop_passes == rep_passes                                                               # real loop = replay
        assert B["oracle_copy_bound"]["by_k"]["16"]["passes"] <= min(B["edit_policies"]["sync2"]["by_k"]["16"]["passes"], B["sources"]["context"]["16"]["passes"])
    finally:
        for f in (gen_path, rep_path):
            if os.path.exists(f):
                os.remove(f)
