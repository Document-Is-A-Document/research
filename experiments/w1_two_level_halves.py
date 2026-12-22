"""Worker w1: per-position test log-probs of a trained two-level model (EXP-04g checkpoint), reported on the same
positions and halves that 04e_core_memory.py uses for its `interp` numbers (positions 5.., first half / second
half), so the two-level head can be compared with the interpolated mixtures on identical tokens.
Also splits the loss by whether the true token is in the shortlist.

  python experiments/w1_two_level_halves.py NAME
In : data/ckpt/NAME.pt, results/exp04g_NAME.json     Out: results/w1_two_level_halves_NAME.json
"""
import json, math, os, sys
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from escape_lm import Head, build_index  # noqa: E402

NAME = sys.argv[1]
meta = json.load(open(os.path.join(ROOT, "results", f"exp04g_{NAME}.json")))
A = meta["args"]
d, L, T, M_ = int(A["d"]), int(A["L"]), int(A["T"]), int(A["m"])
train = np.load(os.path.join(ROOT, "data", "tok", "wt103_bpe8k_train.npy"))
test = np.load(os.path.join(ROOT, "data", "tok", "wt103_bpe8k_test.npy"))
IDX = build_index(train[:meta["index_tokens"]], meta["vocab"])
model = Head(meta["vocab"], d, L, T, M_, IDX, int(A["mem_in"]), bool(int(A["prior"])))
model.load_state_dict(torch.load(os.path.join(ROOT, "data", "ckpt", f"{NAME}.pt"), map_location="cpu"))
model.eval()
arr = torch.from_numpy(test.astype(np.int64)); half = T // 2
starts = list(range(0, len(arr) - T - 1, half)); lps, ins = [], []
with torch.no_grad():                               # same windowing as evaluate() in 04g / 04e
    for b in range(0, len(starts), 128):
        st = starts[b:b + 128]
        x = torch.stack([arr[s:s + T] for s in st]); y = torch.stack([arr[s + 1:s + T + 1] for s in st])
        lp, in_sl = model.logp(x, y)[:2]
        for i, s in enumerate(st):
            sl = slice(0 if s == 0 else half, T)
            lps.append(lp[i, sl].double()); ins.append(in_sl[i, sl])
lp = torch.cat(lps).numpy(); ins = torch.cat(ins).numpy()     # lp[i] = log P(test[i+1])
b = lambda v: float(-v.mean() / math.log(2))
lm, im = lp[4:], ins[4:]; hlf = len(lm) // 2
R = {"name": NAME, "index_tokens": meta["index_tokens"], "tokens_scored": int(len(lp)),
     "bits_all_scored": b(lp), "matches_exp04g_test_bits": bool(abs(b(lp) - meta["test"]["bits_per_token"]) < 1e-3),
     "positions_5_on": int(len(lm)), "bits_positions_5_on": b(lm),
     "first_half_bits": b(lm[:hlf]), "second_half_bits": b(lm[hlf:]),
     "frac_true_in_shortlist": float(im.mean()),
     "bits_when_true_in_shortlist": b(lm[im]), "bits_when_true_not_in_shortlist": b(lm[~im])}
print(R)
json.dump(R, open(os.path.join(ROOT, "results", f"w1_two_level_halves_{NAME}.json"), "w"), indent=1)
