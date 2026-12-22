"""Worker p3: is the train stream homogeneous along its length, and do evaluation stories occur in it verbatim?

  python experiments/08c_p3_stream_check.py
(a) exact duplicates: every evaluation story (token sequence between separators) looked up among the train stories;
    reported per 5e7-token window of the train stream.
(b) for each window of 5e7 train tokens: mean story length, share of the 20 globally most frequent tokens.
Out: results/p3_stream_check.json
"""
import hashlib, json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tinystories_common as tc  # noqa: E402

inf = tc.info(); sep = inf["sep_id"]
tr = np.load(os.path.join(tc.TOK, "ts_bpe8k_train.npy"), mmap_mode="r")
ev = tc.load_eval()
W = 50_000_000
h = lambda a: hashlib.blake2b(np.ascontiguousarray(a).tobytes(), digest_size=12).digest()
cuts = np.flatnonzero(ev == sep)
ev_st = [ev[a + 1:b] for a, b in zip(cuts[:-1], cuts[1:])]
ev_h = {}
for i, s in enumerate(ev_st):
    ev_h.setdefault(h(s), []).append(i)
ev_tok = np.array([len(s) for s in ev_st])
first_hit = {}          # eval story -> first train position where it occurs verbatim
n_occ = np.zeros(len(ev_st), dtype=np.int64)
rows = []
top20 = None
for w0 in range(0, len(tr), W):
    x = np.asarray(tr[w0:min(len(tr), w0 + W)])
    if top20 is None:
        top20 = np.argsort(-np.bincount(x, minlength=inf["vocab"]))[:20]
    seps = np.flatnonzero(x == sep)
    hits = 0; hit_ev = set()
    prev = -1
    for e in seps:                                         # stories fully inside the window (boundary stories skipped)
        if prev >= 0 or w0 == 0:
            d = h(x[prev + 1:e])
            if d in ev_h:
                hits += 1
                for i in ev_h[d]:
                    hit_ev.add(i); n_occ[i] += 1; first_hit.setdefault(i, w0 + prev + 1)
        prev = e
    rows.append({"window_start": w0, "tokens": int(len(x)), "stories": int(len(seps)), "mean_story_tokens": float(len(x) / max(1, len(seps))),
                 "share_of_top20_tokens_of_first_window": float(np.isin(x, top20).mean()),
                 "train_stories_identical_to_an_eval_story": hits, "distinct_eval_stories_found_in_window": len(hit_ev),
                 "eval_tokens_in_those_stories": int(ev_tok[sorted(hit_ev)].sum())})
    print(rows[-1], flush=True)
found = np.array(sorted(first_hit))
R = {"eval_stories": len(ev_st), "eval_story_tokens": int(ev_tok.sum()),
     "eval_stories_occurring_verbatim_in_train": int(len(found)), "eval_tokens_in_them": int(ev_tok[found].sum()) if len(found) else 0,
     "by_first_occurrence_window": {str(w0): int(sum(1 for i in found if w0 <= first_hit[i] < w0 + W)) for w0 in range(0, len(tr), W)},
     "eval_stories_found_before": {str(n): int(sum(1 for i in found if first_hit[i] < n)) for n in (10**7, 3 * 10**7, 10**8, 2 * 10**8, 4 * 10**8, 408320100, len(tr))},
     "eval_tokens_in_stories_found_before": {str(n): int(sum(ev_tok[i] for i in found if first_hit[i] < n)) for n in (10**7, 3 * 10**7, 10**8, 2 * 10**8, 4 * 10**8, 408320100, len(tr))},
     "first_train_position_of_each_eval_story_or_minus1": [int(first_hit.get(i, -1)) for i in range(len(ev_st))],
     "verbatim_occurrences_in_train_of_each_eval_story": n_occ.tolist(),
     "utf8_bytes_of_each_eval_story": [len(t.encode("utf-8")) for t in json.load(open(os.path.join(ROOT, "data", "tinystories", "eval_stories.json")))],
     "windows": rows}
print({k: v for k, v in R.items() if k not in ("windows", "first_train_position_of_each_eval_story_or_minus1", "verbatim_occurrences_in_train_of_each_eval_story", "utf8_bytes_of_each_eval_story")})
json.dump(R, open(os.path.join(ROOT, "results", "p3_stream_check.json"), "w"), indent=1)
