"""Worker n3 (EXP-N3): hidden states of the frozen key model, rounded to int8 (implementations/neural_key.py).

  part=norm   states of gradient-split text only (every `every`-th evaluation-style window of train[n_grad:]):
              per-dimension mean / std -> data/n3/key_<KEY>.npz, and the int8 sample the code books are fitted on
              -> data/n3/gsample_<KEY>.npz (q8 [N,d], pos [N] = position in the train stream)
  part=index  int8 state of every position of the index stream train[:n_index] -> data/n3/hq_<KEY>.i8 (memmap
              [n_train_index_max, d]); position i is the state after reading token i, computed with 64..127 tokens of
              context (windows of 128, stride 64, second half kept: the layout of the evaluation), so it is the key
              under which token i+1 is counted. lo / hi (multiples of 64) select a range, so the pass can be split
              or resumed. Only tokens <= i are read for position i.

  python experiments/n3_keys_pass.py KEY ckpt=n3_esc64_prior.pt part=norm threads=2
  python experiments/n3_keys_pass.py KEY part=index lo=0 hi=13470528 threads=4
"""
import json, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from n3_common import DN3, GRAD_FROM, T, V, load_ckpt, load_key_model, load_tokens  # noqa: E402
from neural_key import KeyModel, to_q8  # noqa: E402

KEY = sys.argv[1]
A = dict(ckpt="", part="norm", lo=0, hi=-1, bs=256, threads=2, every=7, index_frac=0.8)
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(float(v)) if isinstance(A[k], (int, float)) else v
torch.set_num_threads(int(A["threads"]))
os.makedirs(DN3, exist_ok=True)
train, valid, test = load_tokens()
n_grad = int(len(train) * GRAD_FROM)
half = T // 2
t0 = time.time()

if A["part"] == "norm":
    km = KeyModel(load_ckpt(A["ckpt"]), V, T)
    starts = np.arange(n_grad, len(train) - T - 1, half * int(A["every"]))
    tr = torch.from_numpy(train.astype(np.int64))
    H = np.empty((len(starts) * half, km.d), dtype=np.float16)
    pos = np.empty(len(starts) * half, dtype=np.int64)
    for b in range(0, len(starts), int(A["bs"])):
        st = starts[b:b + int(A["bs"])]
        x = torch.stack([tr[s:s + T] for s in st])
        h = km.hidden(x)[:, half:, :]                                   # positions s+64 .. s+127 (>= 64 tokens of context)
        H[b * half:(b + len(st)) * half] = h.reshape(-1, km.d).numpy().astype(np.float16)
        pos[b * half:(b + len(st)) * half] = (st[:, None] + np.arange(half, T)[None, :]).reshape(-1)
    Hf = H.astype(np.float32)
    mu = Hf.mean(0); sig = Hf.std(0)
    q8 = to_q8(torch.from_numpy(Hf), torch.from_numpy(mu), torch.from_numpy(sig)).numpy()
    np.savez(os.path.join(DN3, f"key_{KEY}.npz"), ckpt=A["ckpt"], mu=mu, sig=sig)
    np.savez(os.path.join(DN3, f"gsample_{KEY}.npz"), q8=q8, pos=pos)
    print(KEY, "norm:", len(pos), "gradient-split states,", "min/max sigma", float(sig.min()), float(sig.max()),
          "clipped", float((np.abs(q8) == 127).mean()), round(time.time() - t0), "s", flush=True)
    json.dump({"key": KEY, "ckpt": A["ckpt"], "states": int(len(pos)), "first_pos": int(pos[0]), "last_pos": int(pos[-1]),
               "n_grad": n_grad, "seconds": time.time() - t0, "sigma_min": float(sig.min()), "sigma_max": float(sig.max()),
               "frac_clipped": float((np.abs(q8) == 127).mean())}, open(os.path.join(DN3, f"key_{KEY}.json"), "w"), indent=1)
    sys.exit(0)

# ---- part=index ------------------------------------------------------------------------------------------------------
km = load_key_model(KEY)
n_index = int(len(train) * float(A["index_frac"]))
assert n_index <= n_grad
path = os.path.join(DN3, f"hq_{KEY}.i8")
n_max = int(len(train) * GRAD_FROM)
if not os.path.exists(path):
    np.lib.format.open_memmap  # noqa: B018  (plain raw file: shape is [n_max, d])
    mm = np.memmap(path, dtype=np.int8, mode="w+", shape=(n_max, km.d)); del mm
mm = np.memmap(path, dtype=np.int8, mode="r+", shape=(n_max, km.d))
lo = int(A["lo"]); hi = n_index if int(A["hi"]) < 0 else min(int(A["hi"]), n_index)
assert lo % half == 0
tr = torch.from_numpy(train[:n_index].astype(np.int64))
blocks = list(range(lo // half, (hi + half - 1) // half))               # block k = positions [64k, 64k+64)
done = 0
for b in range(0, len(blocks), int(A["bs"])):
    ks = blocks[b:b + int(A["bs"])]
    st, r0 = [], []
    for k in ks:
        s = max(0, half * (k - 1))                                      # block k >= 1: rows 64..127 of the window at 64(k-1)
        if s + T > n_index:                                             # last, partial block: window anchored at the end
            s = n_index - T
        st.append(s); r0.append(half * k - s)
    x = torch.stack([tr[s:s + T] for s in st])
    q = km.states(x).numpy()                                            # [n, T, d] int8
    for i, k in enumerate(ks):
        p0 = half * k; p1 = min(p0 + half, n_index)
        mm[p0:p1] = q[i, r0[i]:r0[i] + (p1 - p0)]
    done += len(ks)
    if (b // int(A["bs"])) % 50 == 0:
        el = time.time() - t0
        print(f"{KEY} index pass: block {ks[-1]} ({half * (ks[-1] + 1) - lo} positions of {hi - lo}), {el:.0f} s, "
              f"{done * half / max(el, 1e-9):.0f} positions/s", flush=True)
mm.flush()
side = os.path.join(DN3, f"hq_{KEY}.json")
S = json.load(open(side)) if os.path.exists(side) else {"key": KEY, "ranges": []}
S["ranges"].append({"lo": lo, "hi": hi, "seconds": time.time() - t0, "threads": int(A["threads"])})
json.dump(S, open(side, "w"), indent=1)
print(KEY, "index pass done", lo, hi, round(time.time() - t0), "s", flush=True)
