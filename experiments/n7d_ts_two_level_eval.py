"""n7d (TinyStories): per-token scores of the two-level baselines trained here with 06d (checkpoints data/ckpt/ts_<name>.pt),
grouped as the context-mixing results: all clean evaluation stories and the strict subset without near-duplicates
(implementations/cm_ts.py, the conventions of results/reference_table_clean.md).

  python experiments/n7d_ts_two_level_eval.py n7_esc64_prior_L0 n7_esc64_prior_d64L1 n7_esc64_prior_L1 [n_index=2e8]
Out: results/n7_ts_two_level_eval.json. The evaluation loop is 06d's evaluate() (same windows, same scored tokens).
"""
import json, math, os, sys
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tinystories_common as tc  # noqa: E402
import cm_ts  # noqa: E402
from escape_lm import Head  # noqa: E402

names = [a for a in sys.argv[1:] if "=" not in a]
n_index = int(float([a.split("=")[1] for a in sys.argv[1:] if a.startswith("n_index=")][0])) if any(a.startswith("n_index=") for a in sys.argv[1:]) else 200_000_000
torch.set_num_threads(4)
inf = tc.info()
V, SEP = inf["vocab"], inf["sep_id"]
ev = tc.load_eval().astype(np.int64)
IDX = tc.cached_index(n_index, V)
BITS = 1 / math.log(2)
out_path = os.path.join(ROOT, "results", "n7_ts_two_level_eval.json")
R = json.load(open(out_path)) if os.path.exists(out_path) else {"note": "TinyStories clean evaluation set, 06d evaluation windows", "models": {}}


@torch.no_grad()
def per_token(model, arr, T):
    model.eval()
    arr = torch.from_numpy(arr)
    n = len(arr) - 1
    half = T // 2
    starts = list(range(0, n - T + 1, half))
    covered = starts[-1] + T
    lo_of = {s: (0 if s == 0 else half) for s in starts}
    if covered < n:
        starts.append(n - T); lo_of[n - T] = covered - (n - T)
    outs = [np.zeros(n) for _ in range(5)]
    for b in range(0, len(starts), 128):
        st = starts[b:b + 128]
        x = torch.stack([arr[s:s + T] for s in st]); y = torch.stack([arr[s + 1:s + T + 1] for s in st])
        lp, in_sl, pesc, ht, et, need = model.logp(x, y)
        res = (lp.double(), (et == y).double(), (ht == y).double(), in_sl.double(), need.double())
        for i, s in enumerate(st):
            lo = lo_of[s]
            for o, r in zip(outs, res):
                o[s + lo:s + T] = r[i, lo:].numpy()
    return outs


for n in names:
    meta = json.load(open(os.path.join(ROOT, "results", f"exp06_ts_{n}.json")))
    a = meta["args"]
    model = Head(V, int(a["d"]), int(a["L"]), int(a["T"]), int(a["m"]), IDX, 0, bool(int(a["prior"])))
    model.load_state_dict(torch.load(os.path.join(ROOT, "data", "ckpt", f"ts_{n}.pt"), map_location="cpu"))
    lp, exact_ok, head_ok, in_sl, need = per_token(model, ev, int(a["T"]))
    c = {"lp": lp, "exact_ok": exact_ok, "head_ok": head_ok, "in_head": in_sl, "need_tail": need}
    g = cm_ts.groups(c, ev, len(lp), SEP, BITS)
    g["d"], g["L"], g["m"] = int(a["d"]), int(a["L"]), int(a["m"])
    g["bits_per_byte_excl_first_token_in_06d_json"] = meta["eval"]["bits_per_byte_excl_first_token"]
    R["models"][n] = g
    print(n, {k: g[k]["bits_per_byte_excl_first_token"] for k in ("all", "strict") if k in g}, flush=True)
    json.dump(R, open(out_path, "w"), indent=1)
