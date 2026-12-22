"""Tree-verification pass and loop on a tiny randomly initialised Llama (no downloaded weights needed)."""
import os, sys
import numpy as np
import pytest
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "implementations"))
torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
import tree_draft as td                                    # noqa: E402
import tree_spec as ts                                     # noqa: E402
from suffix_store import SuffixStore                       # noqa: E402

VOCAB, EOS, SEP, MAX_NEW = 24, 1, 99, 40


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256,
                                   bos_token_id=0, eos_token_id=EOS, pad_token_id=0)
    m = transformers.LlamaForCausalLM(cfg).double().eval()
    with torch.no_grad():                                  # make the output depend strongly on the context
        for p in m.parameters():
            p.mul_(3.0)
    return m


@torch.no_grad()
def greedy(model, prompt, max_new=MAX_NEW):
    """plain greedy decoding without any cache: the reference."""
    seq, gen = list(prompt), []
    while len(gen) < max_new and (not gen or gen[-1] != EOS):
        t = int(model(torch.tensor([seq])).logits[0, -1].argmax())
        seq.append(t); gen.append(t)
    return gen


def random_tree(rng, n):
    npar = np.array([-1 if i == 0 or rng.random() < 0.3 else int(rng.integers(0, i)) for i in range(n)])
    ndep = np.zeros(n, dtype=np.int64)
    for i in range(n):
        ndep[i] = 1 if npar[i] < 0 else ndep[npar[i]] + 1
    return npar, rng.integers(2, VOCAB, n), ndep


def path_tokens(i, npar, ntok):
    out = []
    while i >= 0:
        out.append(int(ntok[i])); i = int(npar[i])
    return out[::-1]


@torch.no_grad()
def test_tree_pass_equals_sequential_passes(model):
    rng = np.random.default_rng(0)
    for trial in range(4):
        prefix = [int(x) for x in rng.integers(2, VOCAB, 9)]
        c = 6                                               # 6 tokens in the cache, 3 in the uncached tail
        cache = model(torch.tensor([prefix[:c]]), use_cache=True).cache
        npar, ntok, ndep = random_tree(rng, 12)
        ids, pos, mask = ts.tree_inputs(prefix[c:], c, 12, npar, ntok, ndep)
        out = model(ids, attention_mask=mask, position_ids=pos, cache=cache, use_cache=True, logits_to_keep=13)
        lg = out.logits[0]
        ref = model(torch.tensor([prefix])).logits[0, -1]
        assert torch.allclose(lg[0], ref, atol=1e-9)
        for i in range(12):
            ref = model(torch.tensor([prefix + path_tokens(i, npar, ntok)])).logits[0, -1]
            assert torch.allclose(lg[1 + i], ref, atol=1e-9)
        # causality inside the tree: changing one node changes only that node's and its descendants' outputs
        j = 5
        ntok2 = ntok.copy(); ntok2[j] = (ntok[j] + 1 - 2) % (VOCAB - 2) + 2
        cache = model(torch.tensor([prefix[:c]]), use_cache=True).cache
        ids2, pos2, mask2 = ts.tree_inputs(prefix[c:], c, 12, npar, ntok2, ndep)
        lg2 = model(ids2, attention_mask=mask2, position_ids=pos2, cache=cache, use_cache=True, logits_to_keep=13).logits[0]
        for i in range(12):
            below, k = False, i
            while k >= 0:
                below |= k == j; k = int(npar[k])
            assert below != torch.allclose(lg[1 + i], lg2[1 + i], atol=1e-9)
        assert torch.allclose(lg[0], lg2[0], atol=1e-9)
        # keeping one root path of the cache = the cache of the sequential pass over that path
        leaf = 11
        nodes = []
        k = leaf
        while k >= 0:
            nodes.append(k); k = int(npar[k])
        nodes = nodes[::-1]
        ts.keep_cache(out.cache, torch.cat([torch.arange(9), torch.tensor([9 + i for i in nodes])]))
        seq = prefix + path_tokens(leaf, npar, ntok)
        nxt = model(torch.tensor([[3]]), cache=out.cache, use_cache=True).logits[0, -1]
        assert torch.allclose(nxt, model(torch.tensor([seq + [3]])).logits[0, -1], atol=1e-9)


def test_mask_shape_and_ancestors():
    npar = np.array([-1, 0, 0, -1, 2])
    m = ts.tree_mask(4, 2, 5, npar)
    assert m.shape == (7, 11) and m[:, :4].all()
    assert m[0, 4] and not m[0, 5] and m[1, 4] and m[1, 5]                 # tail is causal
    want = {0: [0], 1: [0, 1], 2: [0, 2], 3: [3], 4: [0, 2, 4]}
    for i, anc in want.items():
        assert m[2 + i, 4:6].all()
        assert [k for k in range(5) if m[2 + i, 6 + k]] == anc


def test_tree_loop_is_greedy_and_matches_replay(model):
    rng = np.random.default_rng(1)
    prompts = [[int(x) for x in rng.integers(2, VOCAB, int(rng.integers(4, 12)))] for _ in range(40)]
    gens = [greedy(model, p) for p in prompts]
    seq = []
    for p, g in zip(prompts[:28], gens[:28]):
        seq += p[-4:] + g + [SEP]
    seq = np.asarray(seq, dtype=np.int64)
    store, legacy = td.RankedStore(seq, SEP, max_n=8), SuffixStore(seq, SEP, max_n=8)
    items = [{"prompt": p, "gen": g} for p, g in zip(prompts[28:], gens[28:])]
    d0 = td.TreeDrafter(store, eos=EOS, max_n=8)
    tabs = td.fit_tables(td.teacher_forced(d0, [{"prompt": p, "gen": g} for p, g in zip(prompts[:28], gens[:28])]))
    trie, nn = td.make_trie(td.comb_paths(3, 4))
    policies = [({"kind": "none"}, {}),
                ({"kind": "bestfirst", "table": tabs[2], "key_mode": 2, "N": 12}, {}),
                ({"kind": "bestfirst", "table": tabs[1], "key_mode": 1, "N": 40, "min_score": 0.02}, {}),
                ({"kind": "static", "trie": trie, "N": nn}, {}),
                ({"kind": "legacy", "N": 6}, {"legacy": {"store": legacy, "ctx": True}}),
                ({"kind": "bestfirst", "table": tabs[2], "key_mode": 2, "N": 12}, {"recompute": True})]
    total_tokens = sum(len(g) for g in gens[28:])
    for pol, extra in policies:
        d = td.TreeDrafter(store, pol, eos=EOS, max_n=8, legacy=extra.get("legacy"))
        rep = td.replay(d, items, MAX_NEW)
        passes = 0
        for it, r in zip(items, rep):
            g, st = ts.tree_decode(model, it["prompt"], d, MAX_NEW, EOS, recompute_path=extra.get("recompute", False))
            assert g == it["gen"]                                           # lossless
            assert st["passes"] == r[1] and st["nodes"] == r[2]             # the replay counts the same passes
            assert st["accepted_per_pass"] == r[3]
            passes += st["passes"]
        if pol["kind"] == "none":
            assert passes == total_tokens
        else:
            assert passes < total_tokens                                    # drafts are accepted sometimes
