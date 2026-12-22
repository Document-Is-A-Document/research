"""The speculative loop with head / index drafters reproduces plain greedy decoding of a (tiny, random) Llama."""
import os, sys
import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "implementations"))
from draft_head import DraftHead, HeadRunner  # noqa: E402
from head_spec_loop import (spec_decode, spec_decode_tree, NullDrafter, IndexDrafter, HeadDrafter, HeadTreeDrafter,
                            JournaledContextStore, merge_chain)  # noqa: E402
from suffix_store import SuffixStore, ContextStore  # noqa: E402

transformers = pytest.importorskip("transformers")
V, D, EOS, MAX_NEW = 61, 32, 2, 24


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(vocab_size=V, hidden_size=D, intermediate_size=48, num_hidden_layers=2, num_attention_heads=4,
                                   num_key_value_heads=2, tie_word_embeddings=True, bos_token_id=1, eos_token_id=EOS, pad_token_id=EOS)
    model = transformers.LlamaForCausalLM(cfg).eval()
    rng = np.random.default_rng(0)
    prompts = [[1] + rng.integers(3, V, int(rng.integers(5, 30))).tolist() for _ in range(6)]
    refs = []
    with torch.no_grad():
        for p in prompts:                      # independent reference: no cache, full recomputation every step
            seq = list(p); g = []
            while len(g) < MAX_NEW and (not g or g[-1] != EOS):
                t = int(model(torch.tensor([seq])).logits[0, -1].argmax()); g.append(t); seq.append(t)
            refs.append(g)
    return model, prompts, refs


class OracleDrafter(NullDrafter):
    """drafts the true continuation with every third token corrupted: exercises acceptance and cache cropping"""

    def __init__(self, ref, k): self.ref, self.k, self.n = ref, k, 0
    def start(self, prompt): self.p = len(prompt); self.n = 0

    def draft(self, full, budget):
        t = len(full) - self.p
        d = list(self.ref[t:t + self.k])[:budget]
        self.n += 1
        return [(x + 1) % V if (i + self.n) % 3 == 2 else x for i, x in enumerate(d)]


def test_loop_exact_all_drafters(tiny):
    model, prompts, refs = tiny
    torch.manual_seed(1)
    emb = model.lm_head.weight.detach()
    head = DraftHead(emb, torch.zeros(1, D), torch.ones(1, D), d_model=32, n_heads=4, mlp_hidden=48).eval()
    seq = []
    for p, r in zip(prompts[:3], refs[:3]):
        seq += p[-4:] + r + [V + 7]
    store = SuffixStore(np.asarray(seq, dtype=np.int64), V + 7, max_n=8)
    Bc = np.full(17, 3.0); Bs = np.full(17, 2.0)
    accepted = 0
    for p, r in zip(prompts, refs):
        base = spec_decode(model, p, NullDrafter(), EOS, MAX_NEW)
        assert base[0] == r and base[1] == len(r)
        for dr in (OracleDrafter(r, 5), IndexDrafter(4, store, True, max_n=8),
                   HeadDrafter(HeadRunner(head), 3, "head"),
                   HeadDrafter(HeadRunner(head), 3, "switch", store, True, n_thr=2, max_n=8),
                   HeadDrafter(HeadRunner(head), 4, "fused", store, True, Bc=Bc, Bs=Bs, max_n=8)):
            g, passes, drafted, _, _ = spec_decode(model, p, dr, EOS, MAX_NEW)
            assert g == r, type(dr).__name__
            accepted += len(r) - passes
    assert accepted > 0                         # some drafts were accepted, so the cropping path was exercised


def test_head_gets_true_states(tiny):
    """the states handed to the drafter are the target's states along its own output (same as a teacher-forced run)"""
    model, prompts, refs = tiny
    p, r = prompts[0], refs[0]
    got = []

    class Rec(OracleDrafter):
        def observe(self, states, next_tokens, new): got.append((states[:, 0].clone(), list(next_tokens)))
    spec_decode(model, p, Rec(r, 4), EOS, MAX_NEW, tail_ctx=3)
    st = torch.cat([g[0] for g in got]); nt = sum((g[1] for g in got), [])
    with torch.no_grad():
        h = model.model(input_ids=torch.tensor([p + r])).last_hidden_state[0]
    lo = len(p) - 1 - 3
    assert nt == (p + r)[lo + 1:]
    assert torch.allclose(st, h[lo:len(p) + len(r) - 1], atol=1e-4)


def test_journaled_context_store():
    rng = np.random.default_rng(0)
    toks = rng.integers(0, 5, 60).tolist()
    a, b = JournaledContextStore(max_n=6), ContextStore(max_n=6, min_n=2)
    a.extend(toks[:40]); b.extend(toks[:40])
    a.push(toks[40:50])
    c = ContextStore(max_n=6, min_n=2); c.extend(toks[:50])
    assert a.draft(4)[1] == c.draft(4)[1] and a.draft(4)[0].tolist() == c.draft(4)[0].tolist()
    a.pop_all()
    assert a.toks == b.toks and a.idx == b.idx


class OracleTree(NullDrafter):
    """a tree whose branches are: the true continuation (corrupted from some depth on), and wrong siblings"""

    def __init__(self, ref, k): self.ref, self.k, self.n = ref, k, 0
    def start(self, prompt): self.p = len(prompt); self.n = 0

    def draft_tree(self, full, budget):
        t = len(full) - self.p
        self.n += 1
        true = list(self.ref[t:t + self.k])[:budget]
        toks, par = [], []
        if not true:
            return toks, par
        # two wrong root children first, so the accepted path is NOT a prefix of the node list (exercises the gather)
        for w in (1, 2):
            toks.append((true[0] + w) % V); par.append(-1)
        cur = -1
        for i, x in enumerate(true):
            bad = (i + self.n) % 4 == 3
            toks.append((x + 1) % V if bad else x); par.append(cur); cur = len(toks) - 1
            toks.append((x + 3) % V); par.append(par[cur])           # a wrong sibling at every depth
        return toks, par


def test_tree_loop_exact(tiny):
    model, prompts, refs = tiny
    torch.manual_seed(2)
    emb = model.lm_head.weight.detach()
    head = DraftHead(emb, torch.zeros(1, D), torch.ones(1, D), d_model=32, n_heads=4, mlp_hidden=48).eval()
    with torch.no_grad():
        torch.nn.init.normal_(head.fc2.weight, std=0.3); torch.nn.init.normal_(head.o.weight, std=0.3)
    seq = []
    for p, r in zip(prompts[:3], refs[:3]):
        seq += p[-4:] + r + [V + 7]
    store = SuffixStore(np.asarray(seq, dtype=np.int64), V + 7, max_n=8)
    shape = [(0,), (1,), (2,), (0, 0), (0, 1), (1, 0), (0, 0, 0)]
    Bc = np.full(17, 3.0); Bs = np.full(17, 2.0)
    accepted = 0
    for p, r in zip(prompts, refs):
        for dr in (OracleTree(r, 4), HeadTreeDrafter(HeadRunner(head), shape, "head"),
                   HeadTreeDrafter(HeadRunner(head), shape, "head", store, True, idx_k=4, max_n=8),
                   HeadTreeDrafter(HeadRunner(head), shape, "fused", store, True, Bc=Bc, Bs=Bs, max_n=8)):
            g, passes, drafted, _, _ = spec_decode_tree(model, p, dr, EOS, MAX_NEW)
            assert g == r, type(dr).__name__
            accepted += len(r) - passes
    assert accepted > 0


def test_tree_of_head_matches_chain_and_ranks():
    """the rank-0 spine of a head tree is the head's chain; siblings are the next-ranked tokens of the same states"""
    torch.manual_seed(3)
    emb = torch.randn(V, D)
    head = DraftHead(emb, torch.zeros(1, D), torch.ones(1, D), d_model=32, n_heads=4, mlp_hidden=48).eval()
    with torch.no_grad():
        torch.nn.init.normal_(head.fc2.weight, std=0.3); torch.nn.init.normal_(head.o.weight, std=0.3)
    run = HeadRunner(head)
    run.add_true(torch.randn(6, 1, D), torch.randint(0, V, (6,)))
    chain = run.draft(3)
    shape = [(0,), (1,), (0, 0), (0, 1), (1, 0), (0, 0, 0)]
    toks, par = run.draft_tree(shape)
    nodes = sorted(shape, key=lambda q: (len(q), q))
    by = dict(zip(nodes, toks))
    assert [by[(0,)], by[(0, 0)], by[(0, 0, 0)]] == chain
    assert par == [-1, -1, 0, 0, 1, 2] and len(set([by[(0,)], by[(1,)]])) == 2
    # a chain forced through the rank-1 root token gives the (1, 0) node
    forced = run.draft(2, prior=lambda j, out: [(by[(1,)], 1e6)] if j == 1 else [])
    assert forced == [by[(1,)], by[(1, 0)]]
    t2, p2 = merge_chain(toks, par, [by[(0,)], by[(0, 1)], 5])
    assert len(t2) == len(toks) + 1 and p2[-1] == nodes.index((0, 1)) and t2[-1] == 5
