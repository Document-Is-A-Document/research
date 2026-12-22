"""Task p5: where does the trunk's gain come from? Diagnostics on saved checkpoints (no training, no timing).

  python experiments/p5_trunk_diag.py OUT NAME[@ckpt_suffix] [NAME ...] [set=eval|dev] [limit=0]
In : results/p5_ts_<NAME>.json (arguments), data/ckpt/p5_<NAME><suffix>.pt     Out: results/p5_diag_<OUT>.json
For every model, on the evaluation stream (windows and scored positions exactly as in the training script / 06d):
  bits_per_token                 the model as trained
  injection_zeroed               the same weights with the trunk's vector set to zero (what the local decoder does alone;
                                 NOT the tiny model: this local decoder was trained to rely on the trunk)
  trunk_states_shuffled          every window receives the trunk states of ANOTHER window (same block positions): the
                                 trunk's vector keeps its statistics but carries no information about this text
  by_place_in_block[r]           bits/token of the tokens at place r of their block (r = 0: the trunk state includes the
                                 previous token; r = K-1: it is K-1 tokens stale)
  rms of the token embedding, the position table and the injected vector; the singular-value profile of the
  effective injection matrix P (how many trunk directions the local decoder actually receives), its norm by place in
  the block, and the norm of W_in by token slot.
With limit=1 only the weight statistics are meaningful (use it for along-the-way checkpoints).
"""
import json, math, os, sys
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tinystories_common as tc  # noqa: E402
from trunk_lm import TrunkHead  # noqa: E402

OUT = sys.argv[1]
names = [a for a in sys.argv[2:] if "=" not in a]
opts = dict(set="eval", limit="0", threads="1")
opts.update(dict(a.split("=") for a in sys.argv[2:] if "=" in a))
torch.set_num_threads(int(opts["threads"]))
inf = tc.info()
V, SEP = inf["vocab"], inf["sep_id"]
IDX = tc.cached_index(200_000_000, V)
if opts["set"] == "dev":
    stream = np.load(os.path.join(tc.TOK, "ts_bpe8k_train.npy"), mmap_mode="r")
    arr = np.ascontiguousarray(stream[len(stream) - 400000:]).astype(np.int64)
else:
    arr = tc.load_eval().astype(np.int64)
if int(opts["limit"]):
    arr = arr[:int(opts["limit"])]
arr = torch.from_numpy(arr)
R = {"set": opts["set"], "tokens": int(len(arr) - 1), "models": {}}
for spec in names:
    name, _, suffix = spec.partition("@")
    A = json.load(open(os.path.join(ROOT, "results", f"p5_ts_{name}.json")))["args"]
    ck = torch.load(os.path.join(ROOT, "data", "ckpt", f"p5_{name}{suffix}.pt"), map_location="cpu")
    K, T, d = int(A["K"]), int(A["T"]), int(A["d"])
    model = TrunkHead(V, d, int(A["L"]), T, int(A["m"]), IDX, K, int(A["D"]), int(A["Lt"]), bool(int(A["prior"])),
                      float(A.get("inj_scale", 1.0)), bool(int(A.get("gate", 0))), bool(int(A.get("detach_in", 0)))).eval()
    model.load_compat(ck["model"])
    lm = model.head.lm
    n = len(arr) - 1
    half = T // 2
    starts = list(range(0, n - T + 1, half))
    covered = starts[-1] + T
    lo_of = {s: (0 if s == 0 else half) for s in starts}
    if covered < n:
        starts.append(n - T); lo_of[n - T] = covered - (n - T)
    modes = ["as_trained"] + (["injection_zeroed", "trunk_states_shuffled"] if K else [])
    lp = {m_: np.zeros(n) for m_ in modes}
    place = np.zeros(n, dtype=np.int64)
    sq = {"emb": 0.0, "inj": 0.0, "cnt": 0}
    gen = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for b in range(0, len(starts), 32):
            st = starts[b:b + 32]
            x = torch.stack([arr[s:s + T] for s in st]); y = torch.stack([arr[s + 1:s + T + 1] for s in st])
            e = lm.emb(x)
            base = e + lm.pos(torch.arange(T))[None]
            injs = {"as_trained": torch.zeros_like(e)}
            if K:
                G = model.trunk_states(e)
                to_inj = lambda G_: F.pad(model.project(G_).reshape(len(st), -1, d)[:, :T - (K - 1)], (0, 0, K - 1, 0))
                perm = torch.roll(torch.arange(len(st)), 1 + int(torch.randint(0, max(1, len(st) - 1), (1,), generator=gen)))
                injs = {"as_trained": to_inj(G), "injection_zeroed": torch.zeros_like(e), "trunk_states_shuffled": to_inj(G[perm])}
                sq["emb"] += float(e.pow(2).sum()); sq["inj"] += float(injs["as_trained"][:, K - 1:].pow(2).sum())
                sq["cnt"] += e.numel()
            for m_ in modes:
                h = base + injs[m_]
                for blk in lm.blocks:
                    h = blk(h)
                h = lm.nf(h)
                model.head.lm.hidden = lambda _x, h=h: h          # Head.logp with these hidden states
                res = model.head.logp(x, y)[0].double()
                for i, s in enumerate(st):
                    lo = lo_of[s]
                    lp[m_][s + lo:s + T] = res[i, lo:].numpy()
            for i, s in enumerate(st):
                lo = lo_of[s]
                place[s + lo:s + T] = (np.arange(lo, T) + 1) % max(K, 1)
    model.head.lm.hidden = model.hidden
    bits = lambda v: float(-v.mean() / math.log(2))
    M = {"args": A, "checkpoint_step": ck.get("step"), "K": K, "bits_per_token": bits(lp["as_trained"])}
    for m_ in modes[1:]:
        M[m_] = bits(lp[m_])
    if K:
        M["by_place_in_block"] = [bits(lp["as_trained"][place == r]) for r in range(K)]
        M["by_place_in_block_injection_zeroed"] = [bits(lp["injection_zeroed"][place == r]) for r in range(K)]
        M["by_place_in_block_trunk_states_shuffled"] = [bits(lp["trunk_states_shuffled"][place == r]) for r in range(K)]
        M["tokens_by_place"] = [int((place == r).sum()) for r in range(K)]
        M["rms_token_embedding"] = math.sqrt(sq["emb"] / sq["cnt"]); M["rms_injected_vector"] = math.sqrt(sq["inj"] / sq["cnt"])
        M["rms_position_table"] = float(lm.pos.weight.detach().pow(2).mean().sqrt())
        M["rms_proj_weight_effective"] = float(model.effective_proj().pow(2).mean().sqrt())
        # how wide is the channel from the trunk to the local decoder? singular values of the effective P [K*d, D]
        Pm = model.effective_proj().numpy()
        sv = np.linalg.svd(Pm, compute_uv=False); en = sv ** 2 / (sv ** 2).sum(); cum = np.cumsum(en)
        M["proj_frobenius_norm"] = float(np.linalg.norm(Pm))
        M["proj_effective_rank_exp_entropy"] = float(np.exp(-(en * np.log(en + 1e-30)).sum()))
        M["proj_dims_for_50_90_99pct_energy"] = [int(np.searchsorted(cum, q) + 1) for q in (0.5, 0.9, 0.99)]
        M["proj_frobenius_norm_by_place"] = [float(np.linalg.norm(Pm[r * d:(r + 1) * d])) for r in range(K)]
        Wm = model.win.weight.detach().numpy()
        M["win_frobenius_norm_by_token_slot"] = [float(np.linalg.norm(Wm[:, k * d:(k + 1) * d])) for k in range(K)]
        M["gate"] = float(model.gate.item()) if model.gate is not None else None
    else:
        for Kq in (2, 4, 8):                                  # the same split for a model without trunk, for comparison
            pl = np.zeros(n, dtype=np.int64)
            for s in starts:
                lo = lo_of[s]
                pl[s + lo:s + T] = (np.arange(lo, T) + 1) % Kq
            M[f"by_place_if_blocks_of_{Kq}"] = [bits(lp["as_trained"][pl == r]) for r in range(Kq)]
    R["models"][spec] = M
    print(spec, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in M.items() if k != "args"}), flush=True)
    json.dump(R, open(os.path.join(ROOT, "results", f"p5_diag_{OUT}.json"), "w"), indent=1)
