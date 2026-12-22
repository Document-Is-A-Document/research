"""Worker a1, item 1: how much of WikiText-103 test / validation (8k BPE) lies inside spans of n tokens that occur
verbatim in the train split, and what those passages are (audit finding 5, M20 item 5).

  python experiments/a1_overlap_report.py [n=16,32,64] [examples=8]
In : data/tok/wt103_bpe8k_{train,test,validation}.npy, data/tok/bpe8k_tokenizer.json
Out: results/a1_overlap_wt103.json            fractions, span statistics, decoded examples with the article they sit in
     results/a1_overlap_masks_wt103_bpe8k.npz the masks themselves (np.packbits; read with overlap_mask.load_masks),
                                              so other workers need not recompute them
Hardware-independent (token counts only). One thread, ~15 s per (split, n).
"""
import json, os, re, sys, time
import numpy as np
from tokenizers import Tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from overlap_mask import overlap_mask, spans, save_masks  # noqa: E402

A = dict(n="16,32,64", examples="8")
for kv in sys.argv[1:]:
    k, v = kv.split("=", 1)
    A[k] = v
NS = [int(x) for x in A["n"].split(",")]
ld = lambda s: np.load(os.path.join(ROOT, "data", "tok", f"wt103_bpe8k_{s}.npy"))
train = ld("train")
tk = Tokenizer.from_file(os.path.join(ROOT, "data", "tok", "bpe8k_tokenizer.json"))
dec = lambda ids: tk.decode([int(x) for x in ids])
HEAD = re.compile(r"(?:^|\n) = ([^=\n]+?) = \n")           # a top-level article heading line of WikiText


def article(arr, pos):
    """title of the article that contains token position pos (nearest top-level heading before it)."""
    back = 2000
    while True:
        lo = max(0, pos - back)
        m = HEAD.findall(dec(arr[lo:pos + 1]))
        if m:
            return m[-1].strip()
        if lo == 0:
            return None
        back *= 4


R = {"note": "WikiText-103 raw, 8k byte-level BPE (experiments/04d_bpe8k.py). A token is 'covered' when it lies inside a window "
             "of n consecutive tokens of the split that occurs verbatim in the train split (implementations/overlap_mask.py, "
             "matches verified token by token). Halves: token positions below / from len // 2.",
     "train_tokens": int(len(train)), "by_split": {}}
masks = {}
for split in ("test", "validation"):
    arr = ld(split)
    half = len(arr) // 2
    R["by_split"][split] = {"tokens": int(len(arr)), "by_n": {}}
    for n in NS:
        t0 = time.time()
        m, info = overlap_mask(train, arr, n, return_info=True)
        masks[f"{split}_n{n}"] = m
        sp = spans(m)
        ln = sp[:, 1] - sp[:, 0]
        row = {"covered_tokens": int(m.sum()), "covered_fraction": float(m.mean()),
               "covered_fraction_first_half": float(m[:half].mean()), "covered_fraction_second_half": float(m[half:].mean()),
               "spans": int(len(sp)), "span_tokens_median": float(np.median(ln)) if len(ln) else 0.0,
               "span_tokens_mean": float(ln.mean()) if len(ln) else 0.0, "span_tokens_max": int(ln.max()) if len(ln) else 0,
               "span_length_histogram": {f"{a}-{b - 1}": int(((ln >= a) & (ln < b)).sum())
                                         for a, b in ((n, 2 * n), (2 * n, 4 * n), (4 * n, 8 * n), (8 * n, 16 * n), (16 * n, 10 ** 9))},
               "tokens_in_spans_of_at_least": {str(k): int(ln[ln >= k].sum()) for k in (64, 128, 256, 512, 1024)},
               "hash_collisions_found_by_verification": info["hash_collisions"], "seconds": round(time.time() - t0, 1)}
        R["by_split"][split]["by_n"][str(n)] = row
        print(split, n, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if not isinstance(v, dict)}, flush=True)
        if n == 32:
            # what the passages are: every span with the article it sits in and the article of its train copy
            start2train = dict(zip(info["match_starts"].tolist(), info["train_pos"].tolist()))
            rows = []
            for a, b in sp.tolist():
                tp = start2train[a]                                    # the window starting at a span start always matches
                # article = nearest top-level heading before the END of the first matching window (a span may begin a few
                # tokens before a heading, e.g. with the full stop that closes the previous article)
                rows.append({"start": a, "tokens": b - a, "article": article(arr, a + n - 1), "train_pos": tp,
                             "train_article": article(train, tp + n - 1), "text": dec(arr[a:b])})
            same = sum(r["tokens"] for r in rows if r["article"] == r["train_article"])
            by_art = {}
            for r in rows:
                c = by_art.setdefault(r["article"], [0, 0]); c[0] += r["tokens"]; c[1] += 1
            top = sorted(by_art.items(), key=lambda kv: -kv[1][0])
            row["n32_passages"] = {
                "tokens_whose_train_copy_is_in_an_article_of_the_same_title": int(same),
                "tokens_whose_train_copy_is_in_another_article": int(sum(r["tokens"] for r in rows) - same),
                "test_articles_with_a_span": len(by_art), "articles_in_split": len(HEAD.findall(dec(arr))),
                "top_articles_by_covered_tokens": [{"article": k, "covered_tokens": v[0], "spans": v[1]} for k, v in top[:15]],
                "share_of_covered_tokens_in_top_5_articles": float(sum(v[0] for _, v in top[:5]) / max(1, m.sum()))}
            k = int(A["examples"])
            rng = np.random.default_rng(0)
            pick = sorted(range(len(rows)), key=lambda i: -rows[i]["tokens"])[:k]
            pick += [int(i) for i in rng.permutation(len(rows)) if i not in pick][:k]
            row["n32_examples_longest_then_random"] = [
                {**{kk: rows[i][kk] for kk in ("start", "tokens", "article", "train_pos", "train_article")},
                 "text_first_400_chars": rows[i]["text"][:400]} for i in pick]
            row["n32_all_spans"] = [{kk: r[kk] for kk in ("start", "tokens", "article", "train_article")} | {"text_first_80_chars": r["text"][:80]}
                                    for r in rows]
            for e in row["n32_examples_longest_then_random"]:
                print(f"  [{split} @{e['start']}, {e['tokens']} tokens, article {e['article']!r}; train copy in {e['train_article']!r}]\n    "
                      + e["text_first_400_chars"].replace("\n", " / ")[:300], flush=True)
            print("  ", json.dumps(row["n32_passages"])[:1500], flush=True)
json.dump(R, open(os.path.join(ROOT, "results", "a1_overlap_wt103.json"), "w"), indent=1)
save_masks(os.path.join(ROOT, "results", "a1_overlap_masks_wt103_bpe8k.npz"), masks)
print("saved")
