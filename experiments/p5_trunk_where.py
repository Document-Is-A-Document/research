"""Task p5: which tokens does a model predict better than another? Per-token comparison of two saved models on the
same stream (no training, no timing).

  python experiments/p5_trunk_where.py OUT NAME_A NAME_B [set=dev|eval] [limit=0] [threads=1]
In : results/p5_ts_<NAME>.json, data/ckpt/p5_<NAME>.pt       Out: results/p5_where_<OUT>.json
Every token after the first is scored once by each model exactly as in the training script's evaluate() (windows of
that model's T, stride T/2, second half scored), so the two per-token arrays line up by stream position.
Reported: bits/token of A and B and A - B (negative = A better), overall and split by
  - distance from the start of the story (tokens since the last separator),
  - whether the true token is among the 64 shortlist candidates (the same lists for both models),
  - how well the count prior alone ranks the true token (rank of the true token among the candidates by count share).
"""
import json, math, os, sys
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tinystories_common as tc  # noqa: E402
from trunk_lm import TrunkHead  # noqa: E402
from escape_lm import batch_shortlists  # noqa: E402

OUT, NA, NB = sys.argv[1], sys.argv[2], sys.argv[3]
opts = dict(set="dev", limit="0", threads="1")
opts.update(dict(a.split("=") for a in sys.argv[4:]))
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
n = len(arr) - 1


def score(name):
    A = json.load(open(os.path.join(ROOT, "results", f"p5_ts_{name}.json")))["args"]
    T = int(A["T"])
    model = TrunkHead(V, int(A["d"]), int(A["L"]), T, int(A["m"]), IDX, int(A["K"]), int(A["D"]), int(A["Lt"]), bool(int(A["prior"])),
                      float(A.get("inj_scale", 1.0)), bool(int(A.get("gate", 0))), bool(int(A.get("detach_in", 0)))).eval()
    model.load_compat(torch.load(os.path.join(ROOT, "data", "ckpt", f"p5_{name}.pt"), map_location="cpu")["model"])
    a = torch.from_numpy(arr)
    half = T // 2
    starts = list(range(0, n - T + 1, half))
    covered = starts[-1] + T
    lo_of = {s: (0 if s == 0 else half) for s in starts}
    if covered < n:
        starts.append(n - T); lo_of[n - T] = covered - (n - T)
    lp = np.zeros(n)
    with torch.no_grad():
        for b in range(0, len(starts), 32):
            st = starts[b:b + 32]
            x = torch.stack([a[s:s + T] for s in st]); y = torch.stack([a[s + 1:s + T + 1] for s in st])
            r = model.logp(x, y)[0].double()
            for i, s in enumerate(st):
                lp[s + lo_of[s]:s + T] = r[i, lo_of[s]:].numpy()
    return -lp / math.log(2), A


bits_a, args_a = score(NA)
bits_b, args_b = score(NB)
tg = arr[1:]
# tokens since the last separator, for the token being predicted (position i+1 of the stream)
last_sep = np.maximum.accumulate(np.where(arr == SEP, np.arange(len(arr)), -1))
dist = (np.arange(len(arr)) - last_sep)[1:]
dist[last_sep[1:] < 0] = 10 ** 6                              # before the first separator of the slice: distance unknown
# shortlist membership and the rank of the true token by count share (one long "window": the lists only need 3 tokens of context)
cand, feat, lev = batch_shortlists(arr[None, :-1], 64, V, *IDX)
cand, feat = cand[0], feat[0]
hit = cand == tg[:, None]
in_sl = hit.any(1)
rank = np.where(in_sl, (feat > np.where(hit, feat, -np.inf).max(1, keepdims=True)).sum(1), 64)


def row(mask):
    k = int(mask.sum())
    return {"tokens": k, "share_of_tokens": k / n, "bits_a": float(bits_a[mask].mean()) if k else None,
            "bits_b": float(bits_b[mask].mean()) if k else None, "a_minus_b": float((bits_a[mask] - bits_b[mask]).mean()) if k else None,
            "share_of_total_difference": float((bits_a[mask] - bits_b[mask]).sum() / (bits_a - bits_b).sum()) if k else None}


R = {"set": opts["set"], "tokens": int(n), "a": NA, "b": NB, "args_a": args_a, "args_b": args_b, "all": row(np.ones(n, dtype=bool)),
     "by_tokens_since_story_start": {}, "by_shortlist": {}, "by_count_rank_of_true_token": {}}
known = dist < 10 ** 6
for lo, hi in ((1, 16), (16, 32), (32, 64), (64, 128), (128, 256), (256, 10 ** 5)):
    R["by_tokens_since_story_start"][f"{lo}-{hi - 1}" if hi < 10 ** 5 else f">={lo}"] = row(known & (dist >= lo) & (dist < hi))
R["by_tokens_since_story_start"]["story separator itself"] = row(tg == SEP)
R["by_shortlist"]["true token among the 64 candidates"] = row(in_sl)
R["by_shortlist"]["true token in the tail"] = row(~in_sl)
for lo, hi, label in ((0, 1, "first by count share"), (1, 4, "2nd-4th"), (4, 16, "5th-16th"), (16, 64, "17th-64th"), (64, 65, "not a candidate")):
    R["by_count_rank_of_true_token"][label] = row((rank >= lo) & (rank < hi))
json.dump(R, open(os.path.join(ROOT, "results", f"p5_where_{OUT}.json"), "w"), indent=1)
for sec in ("all", "by_tokens_since_story_start", "by_shortlist", "by_count_rank_of_true_token"):
    items = {"all": R["all"]}.items() if sec == "all" else R[sec].items()
    print(sec)
    for k, v in items:
        if v["tokens"]:
            print(f"  {k:38s} share {v['share_of_tokens']:.3f}  A {v['bits_a']:.3f}  B {v['bits_b']:.3f}  A-B {v['a_minus_b']:+.3f}  share of difference {v['share_of_total_difference']:+.2f}")
