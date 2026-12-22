"""Device discipline of the model code that the laptop kit trains on the GPU (worker r2). There is no GPU in the cloud
containers, so the forward passes are run on PyTorch's "meta" device (tensors with shapes but no data). Arithmetic
between a meta tensor and a CPU tensor raises there, as it would between CUDA and CPU; index arguments are NOT checked
by the meta kernels (an embedding lookup with CPU indices passes silently), so this test also wraps the index-taking
operations the model uses (embedding, gather, scatter, tensor indexing) with an explicit same-device assertion.
The test checks itself: a model with the old bug (position indices created on the CPU) must fail under it.
Values are not checked (a meta tensor has none); the CPU tests elsewhere check the numbers.
"""
import os, sys
import numpy as np
import pytest
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import escape_lm  # noqa: E402
from escape_lm import Head  # noqa: E402
from tiny_lm import LM  # noqa: E402

V, D, L, T, M = 64, 32, 2, 16, 8


class WrongDevice(AssertionError):
    pass


@pytest.fixture
def strict(monkeypatch):
    """index arguments must live on the device of the tensor they index."""
    def same(a, b, what):
        if torch.is_tensor(a) and torch.is_tensor(b) and a.device != b.device:
            raise WrongDevice(f"{what}: index on {a.device}, data on {b.device}")

    emb, gather, scatter, getitem = F.embedding, torch.Tensor.gather, torch.Tensor.scatter, torch.Tensor.__getitem__

    def embedding(input, weight, *a, **k):
        same(input, weight, "embedding"); return emb(input, weight, *a, **k)

    def t_gather(self, dim, index, *a, **k):
        same(index, self, "gather"); return gather(self, dim, index, *a, **k)

    def t_scatter(self, dim, index, *a, **k):
        same(index, self, "scatter"); return scatter(self, dim, index, *a, **k)

    def t_getitem(self, key):
        for kk in (key if isinstance(key, tuple) else (key,)):
            same(kk, self, "indexing")
        return getitem(self, key)

    monkeypatch.setattr(F, "embedding", embedding)
    monkeypatch.setattr(torch.Tensor, "gather", t_gather)
    monkeypatch.setattr(torch.Tensor, "scatter", t_scatter)
    monkeypatch.setattr(torch.Tensor, "__getitem__", t_getitem)


def tokens(shape=(3, T)):
    return torch.zeros(shape, dtype=torch.long, device="meta")


def test_arithmetic_across_devices_raises_on_meta():
    with pytest.raises(RuntimeError):
        torch.arange(4) + torch.zeros(4, device="meta")


def test_the_check_catches_the_old_bug(strict):
    class OldLM(LM):                                    # LM.hidden as it was before the device fix
        def hidden(self, x):
            h = self.emb(x) + self.pos(torch.arange(x.shape[1]))[None]
            for b in self.blocks:
                h = b(h)
            return self.nf(h)
    with pytest.raises(WrongDevice):
        OldLM(V, D, L, T).to("meta")(tokens())


@pytest.mark.parametrize("mem_in,mem_out", [(0, 0), (6, 6)])
def test_lm_forward_keeps_everything_on_the_input_device(strict, mem_in, mem_out):
    z = LM(V, D, L, T, mem_in, mem_out).to("meta")(tokens())
    assert z.device.type == "meta" and tuple(z.shape) == (3, T, V)


@pytest.mark.parametrize("prior", [True, False])
@pytest.mark.parametrize("wrong", [None, "cand", "feat", "lev"])
def test_head_logp_keeps_everything_on_the_input_device(strict, monkeypatch, prior, wrong):
    rng = np.random.default_rng(0)

    def fake_lookup(x, m, v, *idx):                    # the real lookup is numba on the CPU and needs real token ids
        assert isinstance(x, np.ndarray)
        b, t = x.shape
        return (rng.integers(0, V, (b, t, m)).astype(np.int64), rng.random((b, t, m)).astype(np.float32),
                rng.integers(0, 4, (b, t, m)).astype(np.int64))
    monkeypatch.setattr(escape_lm, "batch_shortlists", fake_lookup)
    model = Head(V, D, L, T, M, [np.zeros(1)] * 11, 0, prior).to("meta")
    monkeypatch.setattr(model, "_cpu_tokens", lambda x: np.zeros(tuple(x.shape), dtype=np.int64))   # a meta tensor has no data to copy out
    if wrong:                                          # self-check: leave one of the three lookup results on the CPU
        real_from_numpy, n = torch.from_numpy, {"i": 0}
        order = ["cand", "feat", "lev"]

        class Stay:                                    # .to(dev) is ignored for the chosen array
            def __init__(self, t): self.t = t
            def to(self, dev): return self.t

        def from_numpy(a):
            name = order[n["i"] % 3]; n["i"] += 1
            t = real_from_numpy(a)
            return Stay(t) if name == wrong else t
        monkeypatch.setattr(escape_lm.torch, "from_numpy", from_numpy)
        with pytest.raises((WrongDevice, RuntimeError)):
            model.logp(tokens(), tokens())
        return
    out = model.logp(tokens(), tokens())
    assert len(out) == 6 and all(o.device.type == "meta" and tuple(o.shape) == (3, T) for o in out)


def test_head_cpu_tokens_on_cpu_is_a_view():
    x = torch.arange(6).reshape(2, 3)
    a = Head._cpu_tokens(x)
    assert isinstance(a, np.ndarray) and a.shape == (2, 3) and np.shares_memory(a, x.numpy())
