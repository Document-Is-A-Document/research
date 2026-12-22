"""EXP-08e (worker p8): re-score an existing two-level checkpoint on the CLEAN / STRICT stories of the original
TinyStories evaluation set (DATA CONTAMINATION NOTICE in experiments/tasks/COMMON.md: 602 of the 1,891 evaluation
stories occur verbatim in the raw train file and therefore in the n-gram index).

  python experiments/08e_tinystories_rescore_clean.py CKPT tail=neural|bigram|unigram d=128 L=2 [m=64 n_index=2e8 threads=2 out=CKPT machine=...]
In : data/ckpt/ts_<CKPT>.pt, results/tinystories_eval_v1_flags.json (per story, in order: dup, near)
Out: results/exp08_rescore_<out>.json
The model is run over the whole evaluation stream exactly as in 06d / 08a (same windows, same contexts: a story is
still preceded by the previous story in the stream); only the aggregation differs. For each subset of stories
  all (1,891; CONTAMINATED)   clean (dup = 0)   strict (dup = 0 and near = 0)   dup (dup = 1, the memorised ones)
bits/byte = bits of story tokens 2.. of the subset's stories / UTF-8 bytes of the subset's stories (w7's convention,
"excl_first_token"), and also with every story token charged ("content"). tail=bigram|unigram on a checkpoint
trained with another tail measures that count tail swapped in without retraining.
"""
import json, math, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tinystories_common as tc  # noqa: E402
from escape_lm import Head  # noqa: E402
from escape_tail_lm import TailHead  # noqa: E402

CK = sys.argv[1]
A = dict(d=128, L=2, m=64, T=128, n_index=2e8, tail="neural", threads=2, out="", machine="unlabelled")
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(float(v)) if isinstance(A[k], (int, float)) else v
d, L, T, M_ = int(A["d"]), int(A["L"]), int(A["T"]), int(A["m"])
OUT = A["out"] or CK
torch.set_num_threads(int(A["threads"]))
inf = tc.info()
V, SEP = inf["vocab"], inf["sep_id"]
n_index = int(A["n_index"])
ev = tc.load_eval().astype(np.int64)
flags = json.load(open(os.path.join(ROOT, "results", "tinystories_eval_v1_flags.json")))
stories = json.load(open(os.path.join(ROOT, "data", "tinystories", "eval_stories.json")))
sbytes = np.array([len(s.encode("utf-8")) for s in stories])
dup, near = np.array(flags["dup"]), np.array(flags["near"])
assert len(stories) == len(dup) == 1891 and sbytes.sum() == inf["eval"]["utf8_bytes_story_text"]
IDX = tc.cached_index(n_index, V)
if A["tail"] == "neural":
    model = Head(V, d, L, T, M_, IDX, 0, True)

    def logp(x, y):
        lp, in_sl, pesc, ht, et, need = model.logp(x, y)
        return {"lp": lp, "in_sl": in_sl, "pesc": pesc, "head_tok": ht, "exact_tok": et, "tail_wins": et != ht, "need": need}
else:
    z = np.load(os.path.join(ROOT, "data", "idx", f"ts_bpe8k_tail_{A['tail']}_{n_index}_K{M_ + 1}.npz"))
    TAB = tuple(z[f"a{i}"] for i in range(6))
    model = TailHead(V, d, L, T, M_, IDX, TAB, 0, True, False)

    def logp(x, y):
        r = model.logp(x, y)
        r["need"] = r["lesc"] > r["lc"].max(-1)[0]
        return r
model.load_state_dict(torch.load(os.path.join(ROOT, "data", "ckpt", f"ts_{CK}.pt"), map_location="cpu"))
model.eval()
t0 = time.time()
arr = torch.from_numpy(ev)
n = len(arr) - 1
half = T // 2
starts = list(range(0, n - T + 1, half))
covered = starts[-1] + T
lo_of = {s: (0 if s == 0 else half) for s in starts}
if covered < n:
    starts.append(n - T); lo_of[n - T] = covered - (n - T)
keys = ("lp", "exact_ok", "head_ok", "in_sl", "pesc", "need", "tail_wins")
o = {k: np.zeros(n) for k in keys}
with torch.no_grad():
    for b in range(0, len(starts), 128):
        st = starts[b:b + 128]
        x = torch.stack([arr[s:s + T] for s in st]); y = torch.stack([arr[s + 1:s + T + 1] for s in st])
        r = logp(x, y)
        res = {"lp": r["lp"].double(), "exact_ok": (r["exact_tok"] == y).double(), "head_ok": (r["head_tok"] == y).double(),
               "in_sl": r["in_sl"].double(), "pesc": r["pesc"].double(), "need": r["need"].double(), "tail_wins": r["tail_wins"].double()}
        for i, s in enumerate(st):
            lo = lo_of[s]
            for k in keys:
                o[k][s + lo:s + T] = res[k][i, lo:].numpy()
tg, prev = ev[1:], ev[:-1]
story = np.cumsum(prev == SEP) - 1                 # story index of every target (the closing separator belongs to its story)
assert story.max() == len(stories) - 1 and (tg == SEP).sum() == len(stories)
cont = tg != SEP
first = (prev == SEP) & cont
rest = cont & ~first
bits = -o["lp"] / math.log(2)
SUB = {"all_contaminated": np.ones(len(stories), bool), "clean": dup == 0, "strict": (dup == 0) & (near == 0), "dup_only": dup == 1}
R = {"checkpoint": CK, "name": OUT, "args": A, "machine": A["machine"], "eval_seconds": time.time() - t0, "subsets": {}}
for k, sel in SUB.items():
    ms = sel[story]
    nb = float(sbytes[sel].sum())
    c, rs = ms & cont, ms & rest
    inm = o["in_sl"] > 0.5
    R["subsets"][k] = {"stories": int(sel.sum()), "utf8_bytes": int(nb), "content_tokens": int(c.sum()),
                       "bits_per_byte_excl_first_token": float(bits[rs].sum() / nb), "bits_per_byte_content": float(bits[c].sum() / nb),
                       "bits_per_token_content": float(bits[c].mean()), "bytes_per_content_token": nb / float(c.sum()),
                       "top1_acc_exact_greedy_content": float(o["exact_ok"][c].mean()),
                       "top1_acc_head_only_greedy_content": float(o["head_ok"][c].mean()),
                       "true_token_in_shortlist": float(o["in_sl"][c].mean()), "mean_p_escape": float(o["pesc"][c].mean()),
                       "frac_positions_tail_consulted": float(o["need"][c].mean()),
                       "frac_positions_exact_greedy_token_is_tail_token": float(o["tail_wins"][c].mean()),
                       "bits_per_position_when_true_token_in_list": float(bits[c & inm].mean()),
                       "bits_per_position_when_true_token_in_tail": float(bits[c & ~inm].mean()),
                       "bits_per_byte_content_from_in_list_positions": float(bits[c & inm].sum() / nb),
                       "bits_per_byte_content_from_tail_positions": float(bits[c & ~inm].sum() / nb)}
    print(OUT, k, {a: round(b, 4) for a, b in R["subsets"][k].items() if a in ("bits_per_byte_excl_first_token", "top1_acc_exact_greedy_content", "true_token_in_shortlist", "frac_positions_tail_consulted")}, flush=True)
json.dump(R, open(os.path.join(ROOT, "results", f"exp08_rescore_{OUT}.json"), "w"), indent=1)
