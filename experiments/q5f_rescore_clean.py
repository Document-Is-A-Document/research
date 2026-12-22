"""Task q5: re-score the trained two-level models on the CLEAN evaluation stories (DATA CONTAMINATION NOTICE, COMMON.md).

  python experiments/q5f_rescore_clean.py NAME [NAME ...] [threads=3]
In : data/ckpt/ts_NAME.pt + results/exp06_ts_NAME.json (models trained by 06d / q5_train_resumable.py on the raw
     TinyStories files), results/tinystories_eval_v1_flags.json, data/tinystories/eval_stories.json (bytes per story)
Out: results/q5_rescore_clean.json (one entry per model; entries of other models are kept)

602 of the 1,891 evaluation stories are verbatim in the raw train file and most of them are inside the n-gram index,
so the all-stories figures written by the training script are contaminated. Nothing is retrained here. The whole
evaluation stream is scored exactly as 06d scores it (windows of 128 tokens, stride 64, every position scored with
at least 64 tokens of context except the first window: the "all" group below must reproduce the stored figures),
then the per-token results are summed over the stories of each group and divided by the UTF-8 bytes of THOSE
stories (implementations/tinystories_common.py::split_bits, three conventions):
  all        the 1,891 stories                          CONTAMINATED, kept beside the others
  clean      dup = 0: 1,289 stories, 1,042,199 bytes    THE HEADLINE
  strict     dup = 0 and near = 0: 1,133 stories, 915,266 bytes (no 120-character opening shared with a train story)
  memorised  dup = 1: 602 stories                       only to show the size of the contamination
The end-of-story separator after a story belongs to that story. The context of a story's first tokens is the end of
the preceding story of the original stream, whatever its group (the same convention, restricted to the stories).
Remaining training-side flaw (not removed by this): 11% of the stories of the gradient slice also occur in the index
slice (COMMON.md); for those the count features are better than they would be on new text, which works against the
two-level model.
"""
import json, math, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tinystories_common as tc  # noqa: E402
from escape_lm import Head  # noqa: E402

names = [a for a in sys.argv[1:] if "=" not in a]
threads = int(next((a.split("=")[1] for a in sys.argv[1:] if a.startswith("threads=")), 3))
torch.set_num_threads(threads)
inf = tc.info()
V, SEP = inf["vocab"], inf["sep_id"]
ev = tc.load_eval().astype(np.int64)
flags = json.load(open(os.path.join(ROOT, "results", "tinystories_eval_v1_flags.json")))
stories = json.load(open(os.path.join(ROOT, "data", "tinystories", "eval_stories.json")))
nb = np.asarray([len(s.encode("utf-8")) for s in stories])
dup = np.asarray(flags["dup"]); near = np.asarray(flags["near"])
assert len(nb) == len(dup) == int((ev[:-1] == SEP).sum()) and nb.sum() == inf["eval"]["utf8_bytes_story_text"]
GROUPS = {"all_CONTAMINATED": np.ones(len(dup), dtype=bool), "clean": dup == 0, "strict": (dup == 0) & (near == 0), "memorised": dup == 1}
assert nb[GROUPS["clean"]].sum() == flags["bytes_clean"] and nb[GROUPS["strict"]].sum() == flags["bytes_strict"]
tg = ev[1:]; prev = ev[:-1]
story_of = np.cumsum(prev == SEP) - 1                      # story of every target (its closing separator included)
T = 128
out_path = os.path.join(ROOT, "results", "q5_rescore_clean.json")
OUT = json.load(open(out_path)) if os.path.exists(out_path) else {}
OUT["_groups"] = {k: {"stories": int(v.sum()), "utf8_bytes": int(nb[v].sum())} for k, v in GROUPS.items()}
OUT["_note"] = ("bits/byte of the same checkpoints restricted to story groups of the original evaluation set; clean is the headline, "
                "all_CONTAMINATED is what the training script wrote; cloud CPU child container (scores are hardware-independent)")


@torch.no_grad()
def score(model):
    """per-target arrays exactly as 06d::evaluate: log P, exact-greedy right, head-only-greedy right, in short list,
    P(escape), tail needed."""
    arr = torch.from_numpy(ev)
    n = len(arr) - 1
    half = T // 2
    starts = list(range(0, n - T + 1, half))
    covered = starts[-1] + T
    lo_of = {s: (0 if s == 0 else half) for s in starts}
    if covered < n:
        starts.append(n - T); lo_of[n - T] = covered - (n - T)
    outs = [np.zeros(n) for _ in range(6)]
    for b in range(0, len(starts), 128):
        st = starts[b:b + 128]
        x = torch.stack([arr[s:s + T] for s in st]); y = torch.stack([arr[s + 1:s + T + 1] for s in st])
        lp, in_sl, pesc, ht, et, need = model.logp(x, y)
        res = (lp.double(), (et == y).double(), (ht == y).double(), in_sl.double(), pesc.double(), need.double())
        for i, s in enumerate(st):
            lo = lo_of[s]
            for o, r in zip(outs, res):
                o[s + lo:s + T] = r[i, lo:].numpy()
    return outs


for name in names:
    t0 = time.time()
    meta = json.load(open(os.path.join(ROOT, "results", f"exp06_ts_{name}.json")))
    a = meta["args"]
    IDX = tc.cached_index(int(meta["index_tokens"]), V)
    model = Head(V, int(a["d"]), int(a["L"]), T, int(a["m"]), IDX, 0, bool(int(a["prior"]))).eval()
    model.load_state_dict(torch.load(os.path.join(ROOT, "data", "ckpt", f"ts_{name}.pt"), map_location="cpu"))
    outs = score(model)
    R = {"d": int(a["d"]), "L": int(a["L"]), "m": int(a["m"]), "gradient_tokens": float(a["tokens"]), "index_tokens": int(meta["index_tokens"]), "groups": {}}
    for gname, sel in GROUPS.items():
        mk = sel[story_of]
        g = tc.split_bits(outs[0][mk], tg[mk], SEP, int(nb[sel].sum()), prev[mk])
        cont = tg[mk] != SEP
        g.update(stories=int(sel.sum()),
                 top1_acc_exact_greedy_content=float(outs[1][mk][cont].mean()), top1_acc_head_only_greedy_content=float(outs[2][mk][cont].mean()),
                 true_token_in_shortlist=float(outs[3][mk].mean()), mean_p_escape=float(outs[4][mk].mean()),
                 frac_positions_greedy_needs_tail=float(outs[5][mk].mean()))
        R["groups"][gname] = g
    st = meta.get("eval", {})
    al = R["groups"]["all_CONTAMINATED"]
    R["reproduces_the_stored_all_stories_figures"] = bool(st and all(math.isclose(al[k], st[k], rel_tol=1e-6) for k in
                                                         ("bits_per_byte_content", "bits_per_byte_excl_first_token", "bits_per_token_all")))
    R["stored_all_stories_bits_per_byte_content"] = st.get("bits_per_byte_content")
    R["seconds"] = time.time() - t0
    OUT[name] = R
    json.dump(OUT, open(out_path, "w"), indent=1)
    print(name, "reproduces stored:", R["reproduces_the_stored_all_stories_figures"], {k: (round(v["bits_per_byte_content"], 4), round(v["bits_per_byte_excl_first_token"], 4),
                                                                                       round(v["top1_acc_exact_greedy_content"], 4)) for k, v in R["groups"].items()}, flush=True)
