"""EXP-q2e (worker q2): score a trained count-tail model again with HIGHER-ORDER count tails, without retraining.

The network of the count-tail model does not depend on the tail distribution q (its tail loss is log P(ESC) plus a
parameter-free constant; w9 note 2, tested in tests/test_bigvocab.py), so any count distribution q can be used at
scoring time:   P(w) = P(ESC) * q(w | context) / (1 - sum over the shortlist of q(s | context))   for w outside the list.
Tails scored here on the fixed evaluation stories, same windows and conventions as experiments/q2c_train.py:
  bigram_table  the tail the model was evaluated with in q2c (Kneser-Ney order 2, bigvocab.build_tail_table_sparse)
  kn<N>@<n>     the order-n distribution of the saved order-N Kneser-Ney table of the index text (data/idx/q2_<tok>_kn<N>,
                written by q2b): n = N is the count tier itself, n < N its lower-order (continuation-count) levels
  none          lower bound for ANY tail: tail positions charged -log2 P(ESC) only (q = 1 on the true token)
Also `count_only_kn<N>@<n>`: that count distribution ALONE at every position (no network), split by whether the
true token is in the model's shortlist, to see where the two-level model gains or loses against plain counts.
SCORING ONLY: the decoding engine implements the bigram table; exact greedy decoding with a higher-order tail needs
the best tail token under that q, which is a few more lookups but is not implemented or timed here.

  python experiments/q2e_tail_orders.py RUN [kn=4] [orders=2,3,4] [threads=2]
Out: results/expq2_tail_<RUN>.json
"""
import json, math, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
RUN = sys.argv[1]
A = dict(kn=4, orders="2,3,4", threads=2)
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(float(v)) if isinstance(A[k], (int, float)) else v
os.environ.setdefault("NUMBA_NUM_THREADS", str(int(A["threads"])))
import bigvocab as bv  # noqa: E402
import q2_common as qc  # noqa: E402
import tinystories_common as tc  # noqa: E402

torch.set_num_threads(int(A["threads"]))
meta = json.load(open(os.path.join(ROOT, "results", f"expq2_run_{RUN}.json")))
a = meta["args"]
assert a["tail"] == "count"
tok, d, L, T, m, order = a["tok"], int(a["d"]), int(a["L"]), int(a["T"]), int(a["m"]), int(a["order"])
MT = qc.meta(tok)
V, SEP, NBYTES = MT["vocab"], MT["sep_id"], MT["eval"]["utf8_bytes_story_text"]
IDX = bv.load_index(qc.index_dir(tok, order))
TAB = bv.load_tail(qc.tail_dir(tok, int(a.get("tailK", 129))))
model = bv.TailHeadN(V, d, L, T, m, IDX, TAB).eval()
model.load_state_dict(torch.load(os.path.join(ROOT, "data", "ckpt", f"q2_{RUN}.pt"), map_location="cpu"))
KN_N = int(A["kn"])
kn = bv.load_kn(qc.kn_dir(tok, KN_N))
orders = [int(o) for o in A["orders"].split(",") if o]
ev = qc.stream(tok, "eval").astype(np.int64)
pad = KN_N - 1
evx = np.concatenate([np.full(pad, SEP, dtype=np.int64), ev])          # evx[pad + i] = ev[i]
arr = torch.from_numpy(ev)
n = len(ev) - 1
half = T // 2
starts = list(range(0, n - T + 1, half))
covered = starts[-1] + T
lo_of = {s: (0 if s == 0 else half) for s in starts}
if covered < n:
    starts.append(n - T); lo_of[n - T] = covered - (n - T)
names = ["bigram_table", "none"] + [f"kn{KN_N}@{o}" for o in orders]
count_only = [f"count_only_kn{KN_N}@{o}" for o in orders]              # the count model alone, on the same positions
lp = {k: np.zeros(n) for k in names + count_only}
inl_all = np.zeros(n, dtype=bool); lmass = {k: np.zeros(n) for k in names[2:]}
t0 = time.time()
with torch.no_grad():
    for b in range(0, len(starts), 64):
        st = starts[b:b + 64]
        x = torch.stack([arr[s:s + T] for s in st]); y = torch.stack([arr[s + 1:s + T + 1] for s in st])
        r = model.logp(x, y)
        cand, lesc, in_sl, lc = r["cand"].numpy(), r["lesc"].double().numpy(), r["in_sl"].numpy(), r["lc"]
        lp_in = (lc * (r["cand"] == y[..., None])).sum(-1).double().numpy()
        # global target indices of the scored positions of this batch
        gi, bi, ti = [], [], []
        for i, s in enumerate(st):
            lo = lo_of[s]
            gi.append(np.arange(s + lo, s + T)); bi.append(np.full(T - lo, i)); ti.append(np.arange(lo, T))
        gi, bi, ti = np.concatenate(gi), np.concatenate(bi), np.concatenate(ti)
        P = len(gi)
        lp["bigram_table"][gi] = r["lp"].double().numpy()[bi, ti]
        lp["none"][gi] = np.where(in_sl[bi, ti], lp_in[bi, ti], lesc[bi, ti])
        inl_all[gi] = in_sl[bi, ti]
        # rows [context (KN_N - 1 tokens, separator-padded at the stream start), w] for w = the m candidates and the true token
        ctx = evx[gi[:, None] + 1 + np.arange(pad)[None, :]]            # ev[g - pad + 1 .. g]
        words = np.concatenate([cand[bi, ti], ev[gi + 1][:, None]], 1)  # [P, m + 1]
        rows = np.empty((P, m + 1, KN_N), dtype=np.int64)
        rows[:, :, :pad] = ctx[:, None, :]; rows[:, :, pad] = words
        flat = rows.reshape(-1)
        pos = np.arange(P * (m + 1)) * KN_N + pad
        for o in orders:
            q = np.exp(kn.logprob(flat, pos, order=o)[0]).reshape(P, m + 1)
            mass = q[:, :m].sum(1)
            ltm = np.log(np.maximum(1.0 - mass, 1e-300))
            k = f"kn{KN_N}@{o}"
            lmass[k][gi] = ltm
            lp[k][gi] = np.where(in_sl[bi, ti], lp_in[bi, ti], lesc[bi, ti] + np.log(q[:, m]) - ltm)
            lp[f"count_only_kn{KN_N}@{o}"][gi] = np.log(q[:, m])
        if b % 640 == 0:
            print(b, len(starts), round(time.time() - t0), "s", flush=True)
tg = ev[1:]
cont = tg != SEP
R = {"run": RUN, "tok": tok, "vocab": V, "m": m, "index_order": order, "kn_table_order": KN_N, "true_token_in_list": float(inl_all.mean()),
     "check_bigram_table_bits_per_byte_content_equals_q2c": [float(-lp["bigram_table"][cont].sum() / math.log(2) / NBYTES), meta["eval"]["bits_per_byte_content"]],
     "tails": {}, "seconds": time.time() - t0}
for k in names + count_only:
    assert np.isfinite(lp[k]).all(), k
    e = tc.split_bits(lp[k], tg, SEP, NBYTES, ev[:-1])
    bits = -lp[k] / math.log(2)
    e.update(bits_per_position_when_true_token_in_tail=float(bits[~inl_all].mean()),
             bits_per_byte_contributed_by_tail_positions=float(bits[~inl_all & cont].sum() / NBYTES),
             bits_per_byte_contributed_by_in_list_positions=float(bits[inl_all & cont].sum() / NBYTES))
    if k in lmass:
        e["mean_list_mass_under_this_tail"] = float((1 - np.exp(lmass[k])).mean())
    R["tails"][k] = e
    print(k, "bits/byte", round(e["bits_per_byte_content"], 4), "tail positions:", round(e["bits_per_position_when_true_token_in_tail"], 2), "bits each", flush=True)
json.dump(R, open(os.path.join(ROOT, "results", f"expq2_tail_{RUN}.json"), "w"), indent=1)
