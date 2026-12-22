"""laptop/laptop_gptneo_engine.py (the 06f engine as a module) must reproduce PyTorch's GPT-Neo: logits of a teacher-forced
sequence and greedy tokens, on a randomly initialised small model (no download). Worker r2."""
import os, sys
import numpy as np
import pytest
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "laptop"))
pytest.importorskip("transformers")
from transformers import GPTNeoConfig, GPTNeoForCausalLM  # noqa: E402
import laptop_gptneo_engine as gn  # noqa: E402


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    cfg = GPTNeoConfig(vocab_size=300, hidden_size=32, num_layers=3, num_heads=4, max_position_embeddings=128, window_size=64,
                       attention_types=[[["global", "local"], 1], [["global"], 1]], intermediate_size=None, activation_function="gelu_new")
    m = GPTNeoForCausalLM(cfg).eval()
    with torch.no_grad():                       # random biases and LayerNorm gains, so that every term of the engine is exercised
        for n, p in m.named_parameters():
            if "bias" in n or "ln_" in n:
                p.add_(0.1 * torch.randn_like(p))
    return m


def test_logits_match_pytorch(model):
    W, heads = gn.load_weights(model)
    seq = np.random.default_rng(0).integers(0, 300, size=40).astype(np.int64)
    mine = gn.logits_tf(seq, *W, heads)
    with torch.no_grad():
        ref = model(input_ids=torch.from_numpy(seq)[None]).logits[0].numpy()
    assert np.abs(mine - ref).max() < 2e-4
    assert (mine.argmax(-1) == ref.argmax(-1)).all()


def test_greedy_matches_pytorch(model):
    W, heads = gn.load_weights(model)
    rng = np.random.default_rng(1)
    for _ in range(4):
        p = rng.integers(0, 300, size=8).astype(np.int64)
        out = gn.generate(p, 24, *W, heads)
        x = torch.from_numpy(p)[None]
        with torch.no_grad():
            for _ in range(24):
                x = torch.cat([x, model(input_ids=x).logits[0, -1].argmax().view(1, 1)], 1)
        assert np.array_equal(out, x[0].numpy())
