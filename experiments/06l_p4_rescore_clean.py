"""EXP-06l (worker p4): re-score saved TinyStories checkpoints of EXP-06d on the evaluation stories split by the
contamination flags of results/tinystories_eval_v1_flags.json (DATA CONTAMINATION NOTICE in experiments/tasks/COMMON.md):
  all    all 1,891 stories (CONTAMINATED: 602 of them are verbatim in the train file)
  clean  dup = 0                (1,289 stories, 1,042,199 bytes)   <- headline
  strict dup = 0 and near = 0   (1,133 stories,   915,266 bytes)
  dup    dup = 1                (  602 stories; how much the model has memorised)
Same scoring as 06d.evaluate (windows of T, stride T/2, second half scored, context continues across stories exactly as
in the original evaluation: only the SUM is restricted to the tokens of the subset's stories and divided by the UTF-8
bytes of those stories). Conventions as tinystories_common.split_bits: excl_first (story tokens 2.., the headline
convention), content (all story tokens), incl_eos (everything).

  python experiments/06l_p4_rescore_clean.py NAME [threads=4] [all|final]
In : results/exp06_ts_NAME.json, data/ckpt/ts_NAME_tok*.pt and data/ckpt/ts_NAME.pt   Out: results/exp06l_clean_NAME.json
Works for full=1 and for two-level models (for those it also reports, per subset, how often the true token is in the
shortlist and how often exact greedy decoding needs the tail).
"""
import glob, json, math, os, re, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tinystories_common as tc  # noqa: E402
from tiny_lm import LM  # noqa: E402

NAME = sys.argv[1]
torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else 4)
meta = json.load(open(os.path.join(ROOT, "results", f"exp06_ts_{NAME}.json")))
A = meta["args"]
d, L, T, M_, FULL = int(A["d"]), int(A["L"]), int(A["T"]), int(A["m"]), bool(int(A["full"]))
inf = tc.info(); V, SEP = inf["vocab"], inf["sep_id"]
flags = json.load(open(os.path.join(ROOT, "results", "tinystories_eval_v1_flags.json")))
stories = json.load(open(os.path.join(ROOT, "data", "tinystories", "eval_stories.json")))
nbytes = np.array([len(s.encode("utf-8")) for s in stories])
dup, near = np.array(flags["dup"]), np.array(flags["near"])
assert len(stories) == len(dup) == 1891 and nbytes.sum() == flags["utf8_bytes"]
SUB = {"all_contaminated": np.ones(len(dup), bool), "clean": dup == 0, "strict": (dup == 0) & (near == 0), "dup_only": dup == 1}
assert nbytes[SUB["clean"]].sum() == flags["bytes_clean"] and nbytes[SUB["strict"]].sum() == flags["bytes_strict"]
ev = tc.load_eval().astype(np.int64)
tg, prev = ev[1:], ev[:-1]
sid = np.cumsum(ev == SEP)[:-1] - 1            # story index of every target (the closing separator belongs to its story)
assert sid.max() == len(stories) - 1 and sid.min() == 0
is_sep = tg == SEP
first = (prev == SEP) & ~is_sep
if FULL:
    model = LM(V, d, L, T)
else:
    from escape_lm import Head
    model = Head(V, d, L, T, M_, tc.cached_index(int(meta["index_tokens"]), V), 0, bool(int(A["prior"])))
model.eval()


@torch.no_grad()
def score():
    arr = torch.from_numpy(ev); n = len(arr) - 1; half = T // 2
    starts = list(range(0, n - T + 1, half)); covered = starts[-1] + T
    lo_of = {s: (0 if s == 0 else half) for s in starts}
    if covered < n:
        starts.append(n - T); lo_of[n - T] = covered - (n - T)
    outs = [np.zeros(n) for _ in range(4)]      # log p, top-1 correct, in shortlist, needs tail
    for b in range(0, len(starts), 128):
        st = starts[b:b + 128]
        x = torch.stack([arr[s:s + T] for s in st]); y = torch.stack([arr[s + 1:s + T + 1] for s in st])
        if FULL:
            z = model(x)
            lp = torch.log_softmax(z, -1).gather(2, y[..., None])[..., 0]
            res = (lp.double(), (z.argmax(-1) == y).double(), torch.zeros_like(lp).double(), torch.zeros_like(lp).double())
        else:
            lp, in_sl, pesc, ht, et, need = model.logp(x, y)
            res = (lp.double(), (et == y).double(), in_sl.double(), need.double())
        for i, s in enumerate(st):
            lo = lo_of[s]
            for o, r in zip(outs, res):
                o[s + lo:s + T] = r[i, lo:].numpy()
    return outs


def summarise(outs):
    bits = -outs[0] / math.log(2)
    R = {}
    for k, smask in SUB.items():
        tm = smask[sid]; nb = int(nbytes[smask].sum())
        c, r = tm & ~is_sep, tm & ~is_sep & ~first
        R[k] = {"stories": int(smask.sum()), "utf8_bytes": nb, "content_tokens": int(c.sum()),
                "bits_per_byte_excl_first_token": float(bits[r].sum() / nb), "bits_per_byte_content": float(bits[c].sum() / nb),
                "bits_per_byte_incl_end_of_story": float(bits[tm].sum() / nb), "bits_per_token_content": float(bits[c].mean()),
                "top1_acc_exact_greedy_content": float(outs[1][c].mean()), "bytes_per_content_token": nb / int(c.sum())}
        if not FULL:
            R[k].update(true_token_in_shortlist=float(outs[2][tm].mean()), frac_positions_greedy_needs_tail=float(outs[3][tm].mean()))
    return R


ck = os.path.join(ROOT, "data", "ckpt")
pts = sorted((int(re.search(r"_tok(\d+)\.pt$", p).group(1)), p) for p in glob.glob(os.path.join(ck, f"ts_{NAME}_tok*.pt")))
if "eval" in meta and os.path.exists(os.path.join(ck, f"ts_{NAME}.pt")):
    pts.append((meta["steps"] * int(A["bs"]) * T, os.path.join(ck, f"ts_{NAME}.pt")))
out_path = os.path.join(ROOT, "results", f"exp06l_clean_{NAME}.json")
OUT = {"name": NAME, "flags_file": "results/tinystories_eval_v1_flags.json", "finished_run": "eval" in meta, "points": []}
MODE = sys.argv[3] if len(sys.argv) > 3 else "all"      # "final": keep the points already in the output file, add only the final checkpoint
if MODE == "final" and os.path.exists(out_path):
    OUT["points"] = [q for q in json.load(open(out_path))["points"] if not q["final"]]
    pts = [x for x in pts if x[1].endswith(f"ts_{NAME}.pt")]
for tokens, p in pts:
    t0 = time.time()
    model.load_state_dict(torch.load(p, map_location="cpu"))
    S = summarise(score())
    row = {"tokens": tokens, "final": p.endswith(f"ts_{NAME}.pt"), "seconds": time.time() - t0, **S}
    # consistency with the number 06d wrote for the same checkpoint (all stories)
    ref = [e for e in meta.get("evals", []) if e["tokens"] == tokens] or ([meta["eval"]] if row["final"] and "eval" in meta else [])
    if ref:
        row["abs_diff_vs_06d_all_stories_excl_first"] = abs(ref[0]["bits_per_byte_excl_first_token"] - S["all_contaminated"]["bits_per_byte_excl_first_token"])
    OUT["points"].append(row)
    print(tokens, {k: round(v["bits_per_byte_excl_first_token"], 4) for k, v in S.items()}, row.get("abs_diff_vs_06d_all_stories_excl_first"), flush=True)
    json.dump(OUT, open(out_path, "w"), indent=1)
