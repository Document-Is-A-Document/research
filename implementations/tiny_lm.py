"""PyTorch definition of the tiny core + hashed n-gram memory LM (same as in experiments/04e_core_memory.py,
state_dict compatible), importable for tests and for the CPU inference experiment."""
import torch
import torch.nn as nn
import torch.nn.functional as F

ORDERS = (2, 3, 4, 5)
_P, _M = -7046029254386353131, -4658895280553007687


def hash_idx(x, n, rows):
    h = torch.zeros_like(x)
    for j in range(n - 1, -1, -1):
        s = torch.zeros_like(x)
        if j == 0:
            s = x + 1
        else:
            s[:, j:] = x[:, :-j] + 1
        h = h * _P + s
    h = h + n
    h = (h ^ (h >> 31)) * _M
    h = h ^ (h >> 29)
    return (h & 0x7FFFFFFFFFFFFFFF) % rows


class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.o = nn.Linear(d, 3 * d, bias=False), nn.Linear(d, d, bias=False)
        self.f1, self.f2 = nn.Linear(d, 4 * d), nn.Linear(4 * d, d)
        self.h = heads

    def forward(self, x):
        B, T_, D = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T_, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T_, D)
        x = x + self.o(a)
        return x + self.f2(F.gelu(self.f1(self.n2(x))))


class LM(nn.Module):
    def __init__(self, V, d, L, T, mem_in=0, mem_out=0):
        super().__init__()
        self.emb, self.pos = nn.Embedding(V, d), nn.Embedding(T, d)
        self.blocks = nn.ModuleList([Block(d, max(1, d // 32)) for _ in range(L)])
        self.nf = nn.LayerNorm(d)
        self.rows_in = 2 ** mem_in if mem_in else 0
        self.rows_out = 2 ** mem_out if mem_out else 0
        self.min = nn.ModuleList([nn.Embedding(self.rows_in, d, sparse=True) for _ in ORDERS]) if self.rows_in else None
        self.mout = nn.ModuleList([nn.Embedding(self.rows_out, d, sparse=True) for _ in ORDERS]) if self.rows_out else None

    def hidden(self, x):
        h = self.emb(x) + self.pos(torch.arange(x.shape[1], device=x.device))[None]
        if self.min is not None:
            for n, e in zip(ORDERS, self.min):
                h = h + e(hash_idx(x, n, self.rows_in))
        for b in self.blocks:
            h = b(h)
        h = self.nf(h)
        if self.mout is not None:
            for n, e in zip(ORDERS, self.mout):
                h = h + e(hash_idx(x, n, self.rows_out))
        return h

    def forward(self, x):
        return self.hidden(x) @ self.emb.weight.t()
