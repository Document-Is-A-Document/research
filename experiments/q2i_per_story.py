"""EXP-q2i (worker q2): bits per evaluation STORY for a trained run, so that two runs (any tokenizers) can be compared
story by story: every tokenisation covers the same 1,891 stories and the same bytes per story.

  python experiments/q2i_per_story.py RUN [threads=2]            Out: results/expq2_perstory_<RUN>.json
  python experiments/q2i_per_story.py compare RUN_A RUN_B [...]   paired bootstrap over stories of the difference in
                                                                  bits/byte (B - A), 10,000 resamples, 95% interval
Same windows and conventions as q2c (all story tokens charged, end-of-story markers kept apart).
"""
import json, math, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
out_of = lambda run: os.path.join(ROOT, "results", f"expq2_perstory_{run}.json")

if sys.argv[1].startswith("compare"):                        # compare | compare:not_copies | compare:copies
    runs = sys.argv[2:]
    D = {r: json.load(open(out_of(r))) for r in runs}
    sub = sys.argv[1].split(":")[1] if ":" in sys.argv[1] else "all"
    keep = np.ones(len(D[runs[0]]["story_bytes"]), dtype=bool)
    if sub != "all":
        dup = np.array(json.load(open(os.path.join(ROOT, "results", "expq2_eval_duplicates.json")))["copy_of_index_text_story"])
        keep = dup if sub == "copies" else ~dup
    for r in runs:
        assert D[r]["story_bytes"] == D[runs[0]]["story_bytes"]
        D[r]["story_bits"] = np.array(D[r]["story_bits"])[keep].tolist()
    for r in runs:
        D[r]["story_bytes"] = np.array(D[r]["story_bytes"])[keep].tolist()
    print("stories:", sub, int(keep.sum()))
    nb = np.array(D[runs[0]]["story_bytes"], dtype=np.float64)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(nb), size=(10000, len(nb)))
    a = np.array(D[runs[0]]["story_bits"])
    print(f"{runs[0]}: {a.sum() / nb.sum():.4f} bits/byte")
    res = {}
    for r in runs[1:]:
        b = np.array(D[r]["story_bits"])
        diff = b - a
        boot = diff[idx].sum(1) / nb[idx].sum(1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        res[r] = {"bits_per_byte": float(b.sum() / nb.sum()), "difference_to_first": float(diff.sum() / nb.sum()),
                  "ci95": [float(lo), float(hi)], "stories_where_better": float((diff < 0).mean())}
        print(f"{r}: {b.sum() / nb.sum():.4f} bits/byte; minus {runs[0]}: {diff.sum() / nb.sum():+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]; "
              f"better on {100 * (diff < 0).mean():.1f}% of stories")
    json.dump({"first": runs[0], "stories": sub, "others": res}, open(os.path.join(ROOT, "results", f"expq2_compare_{sub}_{runs[0]}.json"), "w"), indent=1)
    sys.exit(0)

RUN = sys.argv[1]
A = dict(threads=2)
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = int(float(v))
os.environ.setdefault("NUMBA_NUM_THREADS", str(A["threads"]))
import torch  # noqa: E402
import bigvocab as bv  # noqa: E402
import q2_common as qc  # noqa: E402
from escape_lm import Head  # noqa: E402

torch.set_num_threads(A["threads"])
meta = json.load(open(os.path.join(ROOT, "results", f"expq2_run_{RUN}.json")))
a = meta["args"]
tok, d, L, T, m, order = a["tok"], int(a["d"]), int(a["L"]), int(a["T"]), int(a["m"]), int(a["order"])
MT = qc.meta(tok)
V, SEP = MT["vocab"], MT["sep_id"]
IDX = bv.load_index(qc.index_dir(tok, order))
if a["tail"] == "count":
    model = bv.TailHeadN(V, d, L, T, m, IDX, bv.load_tail(qc.tail_dir(tok, int(a.get("tailK", 129))))).eval()

    def lp_of(x, y):
        r = model.logp(x, y)
        return r["lp"], r["in_sl"]
elif a["tail"] == "class":
    import class_tail as ct
    NC = int(a.get("C", 0)) or 1 << int(math.ceil(math.log2(math.sqrt(V))))
    model = ct.ClassTailHead(V, d, L, T, m, IDX, ct.make_classes(np.bincount(qc.stream(tok, "index", mmap=True), minlength=V), NC)).eval()

    def lp_of(x, y):
        r = model.logp(x, y)
        return r["lp"], r["in_sl"]
else:
    model = Head(V, d, L, T, m, bv.as_ref_layout(IDX), 0, True).eval()
    def lp_of(x, y):
        r = model.logp(x, y)
        return r[0], r[1]
model.load_state_dict(torch.load(os.path.join(ROOT, "data", "ckpt", f"q2_{RUN}.pt"), map_location="cpu"))
ev = qc.stream(tok, "eval").astype(np.int64)
toklen = qc.toklen(tok).astype(np.int64)
arr = torch.from_numpy(ev)
n = len(ev) - 1
half = T // 2
starts = list(range(0, n - T + 1, half))
covered = starts[-1] + T
lo_of = {s: (0 if s == 0 else half) for s in starts}
if covered < n:
    starts.append(n - T); lo_of[n - T] = covered - (n - T)
lp = np.zeros(n); inl = np.zeros(n, dtype=bool)
EB = 128 if a["tail"] != "neural" else max(8, 128 * 8192 // V)
with torch.no_grad():
    for b in range(0, len(starts), EB):
        st = starts[b:b + EB]
        x = torch.stack([arr[s:s + T] for s in st]); y = torch.stack([arr[s + 1:s + T + 1] for s in st])
        r, q = lp_of(x, y)
        r, q = r.double().numpy(), q.numpy()
        for i, s in enumerate(st):
            lp[s + lo_of[s]:s + T] = r[i, lo_of[s]:]; inl[s + lo_of[s]:s + T] = q[i, lo_of[s]:]
tg = ev[1:]
bits = -lp / math.log(2)
story = np.cumsum(ev[:-1] == SEP) - 1                         # story index of every target (the marker ends its story)
ns = int(story.max()) + 1
cont = tg != SEP
R = {"run": RUN, "stories": ns, "story_bits": np.bincount(story[cont], weights=bits[cont], minlength=ns).tolist(),
     "story_bytes": np.bincount(story[cont], weights=toklen[tg[cont]], minlength=ns).astype(np.int64).tolist(),
     "end_marker_bits": bits[~cont].tolist(),
     # the same, restricted to the positions whose true token is OUTSIDE the shortlist, and token counts
     "story_bits_tail_positions": np.bincount(story[cont & ~inl], weights=bits[cont & ~inl], minlength=ns).tolist(),
     "story_tokens": np.bincount(story[cont], minlength=ns).tolist(),
     "story_tokens_tail_positions": np.bincount(story[cont & ~inl], minlength=ns).tolist()}
R["bits_per_byte_content"] = float(sum(R["story_bits"]) / sum(R["story_bytes"]))
assert abs(R["bits_per_byte_content"] - meta["eval"]["bits_per_byte_content"]) < 1e-6, (R["bits_per_byte_content"], meta["eval"]["bits_per_byte_content"])
print(RUN, ns, "stories", R["bits_per_byte_content"], flush=True)
json.dump(R, open(out_of(RUN), "w"))
