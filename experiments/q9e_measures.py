"""q9e: automatic measures of the sampled continuations (worker q9, step 3).

  python experiments/q9e_measures.py [orders=4,6,8,12,16]
In : results/q9_samples.jsonl, results/q9_prompts.json, results/q9_scores_<28M|33M>.jsonl (q9d),
     data/tok/ts_bpe8k_train.npy (first 200M tokens = the index), data/tok/ts_bpe8k_tokenizer.json
Out: results/q9_measures.json              per source (model x temperature, human continuation)
     results/q9_measures_per_sample.jsonl  the per-sample values behind it

All text measures use the canonical layout of the continuation (q9_common.canon), identical for every source.
(a) plausibility: bits/byte of the continuations under TinyStories-28M and -33M (q9d). "pooled" = total bits /
    total bytes over the samples of a source; "per_sample_mean" = mean of the per-sample ratios. end_bits = what the
    scorer charges for ending the story where the sample ended (samples that ended only).
(b) diversity and loops, on lower-cased word tokens (q9_common.words):
    distinct-n = distinct word n-grams / word n-grams, per sample (mean over samples with >= n words) and pooled over
    all samples of the source; repeat-4 = share of a sample's word 4-grams that already occurred earlier in the same
    sample; "loop" = some word 4-gram occurs at least 3 times in the sample ("any repeat": at least twice).
(c) length: own tokens before the end-of-story marker (150 if it never came), share of samples that ended, and
    tokenizer-independent lengths (GPT-2 tokens, words, bytes of the canonical continuation).
(d) copying: the text SEP + prompt + continuation is tokenised with our 8,192-token BPE; an n-gram counts for the
    continuation if its last token starts at or after the end of the prompt; copy-n = share of those n-grams that occur
    verbatim in the first 200M tokens of the train stream. n = 4 is the task's measure (and the order of the index's
    longest successor lists: a head candidate found under a 3-token context is such a 4-gram by construction);
    larger n separate phrase reuse from copying of long passages.
(e) non-words: share of a continuation's word tokens that are not in the training vocabulary (lower-cased words
    occurring at least twice in the first 300 MB of TinyStories-train.txt). Sub-word models can glue fragments into
    strings that are not words; the human continuations give the natural rate (rare names and words).
Intervals: 95% bootstrap over the 200 prompts (2,000 resamples).
The same summary per prompt group (clean / strict / memorised, after the data-contamination notice) is made from the
per-sample file by experiments/q9o_groups.py, which calls summarise() below.
"""
import json, os, sys, time
import numpy as np
from tokenizers import Tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from ngram import keys_all  # noqa: E402
from q9_common import canon, cells, load_prompts, words  # noqa: E402

N_INDEX, B, VOCAB_MB = 200_000_000, 2000, 300


def train_keys(tok, n, chunk=20_000_000):
    """sorted 64-bit keys (ngram.keys_all) of all n-grams of tok, computed in chunks to bound memory."""
    N = len(tok) - n + 1
    out = np.empty(N, dtype=np.uint64)
    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        out[s:e] = keys_all(np.ascontiguousarray(tok[s:e + n - 1]), n)
    out.sort()
    return out


def ngrams(w, n):
    return [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]


def ci(x):
    return [float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5))]


def summarise(per, raw, pids, score_names, orders, seed=0):
    """per-source summary of the per-sample rows `per` over the prompts `pids` (bootstrap: prompts resampled within
    pids). raw: (model, temperature, prompt_id) -> canonical continuation text (for the pooled distinct-n)."""
    ix = {p: i for i, p in enumerate(pids)}
    rng = np.random.default_rng(seed)
    boot = rng.integers(0, len(pids), (B, len(pids)))
    by = {}
    for e in per:
        if e["prompt_id"] in ix:
            by.setdefault((e["model"], e["temperature"]), [None] * len(pids))[ix[e["prompt_id"]]] = e

    def col(es, k):
        return np.array([np.nan if e.get(k) is None else float(e[k]) for e in es])

    def mean_ci(x):
        return {"mean": float(np.nanmean(x)), "ci95": ci(np.nanmean(x[boot], axis=1))}

    def ratio_ci(num, den):
        return {"value": float(np.nansum(num) / np.nansum(den)), "ci95": ci(np.nansum(num[boot], 1) / np.nansum(den[boot], 1))}

    sources = {}
    order = [c for c in cells() if c in by] + [c for c in by if c not in cells()]      # extra sources (appendix runs) last
    for src in order:
        es = by[src]
        nb, ended = col(es, "bytes"), col(es, "ended")
        S = {"samples": len(es), "empty": int((nb == 0).sum())}
        for sc in score_names:
            bits = col(es, f"bits_{sc}")
            with np.errstate(invalid="ignore", divide="ignore"):
                per_s = np.where(nb > 0, bits / nb, np.nan)
            eb = col(es, f"end_bits_{sc}")
            S[f"bits_per_byte_{sc}"] = {"pooled": ratio_ci(bits, nb), "per_sample_mean": mean_ci(per_s),
                                        "pooled_first_75_gpt2_tokens": ratio_ci(col(es, f"bits_first75_{sc}"), col(es, "bytes_first75")),
                                        "pooled_after_75_gpt2_tokens": ratio_ci(col(es, f"bits_after75_{sc}"), col(es, "bytes_after75")),
                                        "end_bits_mean_over_ended": float(np.nanmean(eb)) if np.isfinite(eb).any() else None,
                                        "end_bits_median_over_ended": float(np.nanmedian(eb)) if np.isfinite(eb).any() else None}
        for n in (2, 3):
            S[f"distinct{n}_per_sample"] = mean_ci(col(es, f"distinct{n}"))
            allg = [g for e in es for g in ngrams(words(raw[(e["model"], e["temperature"], e["prompt_id"])]), n)]
            S[f"distinct{n}_pooled"] = len(set(allg)) / len(allg)
        S["repeat4_per_sample"] = mean_ci(col(es, "repeat4"))
        mx = col(es, "max_4gram_count")
        S["frac_samples_any_repeated_4gram"] = mean_ci((mx >= 2).astype(float))
        S["frac_samples_4gram_loop_3x"] = mean_ci((mx >= 3).astype(float))
        S["nonword_rate_per_sample"] = mean_ci(col(es, "nonword_rate"))
        S["nonword_rate_pooled"] = ratio_ci(col(es, "nonwords"), col(es, "words"))
        S["frac_samples_with_a_nonword"] = mean_ci((col(es, "nonwords") >= 1).astype(float))
        S["own_tokens_before_end"] = mean_ci(col(es, "own_tokens"))
        S["frac_ended_within_limit"] = mean_ci(ended)
        for k in ("gpt2_tokens", "words", "bytes", "bpe8k_tokens"):
            S[k] = mean_ci(col(es, k))
        for n in orders:
            S[f"copy{n}_per_sample"] = mean_ci(col(es, f"copy{n}"))
            S[f"copy{n}_pooled"] = ratio_ci(col(es, f"copy{n}_hits"), col(es, f"copy{n}_n"))
        if es[0].get("source_counts"):
            tot = {k: sum(e["source_counts"][k] for e in es) for k in ("3", "2", "1", "0", "-1")}
            n_all = sum(tot.values())
            S["two_level_token_sources"] = {"context_3_tokens": tot["3"] / n_all, "context_2_tokens": tot["2"] / n_all,
                                            "context_1_token": tot["1"] / n_all, "unigram_fill": tot["0"] / n_all,
                                            "tail_after_escape": tot["-1"] / n_all, "sampled_tokens_incl_end_marker": n_all,
                                            "tail_products_per_token": sum(e["tail_products"] for e in es) / n_all}
        sources[f"{src[0]}|{src[1]}"] = S
    return sources


if __name__ == "__main__":
    A = dict(orders="4,6,8,12,16", samples="results/q9_samples.jsonl", which="prompts", scores="results/q9_scores_{}.jsonl",
             out="results/q9_measures", n_index=str(N_INDEX), vocab_mb=str(VOCAB_MB))      # the last five: dry runs only
    for kv in sys.argv[1:]:
        k, v = kv.split("=", 1); A[k] = v
    ORDERS = [int(x) for x in A["orders"].split(",")]
    N_INDEX, VOCAB_MB = int(float(A["n_index"])), int(A["vocab_mb"])
    t0 = time.time()
    P = load_prompts(A["which"])
    rows = [json.loads(l) for l in open(os.path.join(ROOT, A["samples"]))]
    bpe = Tokenizer.from_file(os.path.join(ROOT, "data", "tok", "ts_bpe8k_tokenizer.json"))
    from transformers import AutoTokenizer
    gpt2 = AutoTokenizer.from_pretrained("EleutherAI/gpt-neo-125M", cache_dir=os.path.join(ROOT, "models", "hf"))
    SEP = json.load(open(os.path.join(ROOT, "results", "exp06_tinystories_data.json")))["sep_id"]
    scores = {}
    for sc in ("28M", "33M"):
        fp = os.path.join(ROOT, A["scores"].format(sc))
        if os.path.exists(fp):
            scores[sc] = {(r["model"], r["temperature"], r["prompt_id"]): r for r in map(json.loads, open(fp))}
    # ---- training vocabulary of words (for the non-word rate) ---------------------------------------------------
    import collections
    wc = collections.Counter()
    with open(os.path.join(ROOT, "data", "tinystories", "TinyStories-train.txt"), "r", encoding="utf-8", errors="replace") as f:
        for _ in range(VOCAB_MB // 20):
            buf = f.read(20 << 20)
            if not buf:
                break
            buf += f.readline()                                    # do not cut a word at the chunk boundary
            wc.update(words(buf.replace("<|endoftext|>", " ")))
    vocab = {w for w, c in wc.items() if c >= 2}
    n_train_words = sum(wc.values())
    del wc
    print("training word vocabulary", len(vocab), "of", n_train_words, "word tokens", round(time.time() - t0), "s", flush=True)
    # ---- per-sample text measures ---------------------------------------------------------------------------
    per, seqs = [], []
    for r in rows:
        p = P[r["prompt_id"]]
        cont = canon(r["text"])
        w = words(cont)
        e = {"model": r["model"], "temperature": r["temperature"], "prompt_id": r["prompt_id"], "ended": bool(r["ended"]),
             "own_tokens": int(r["n_tokens"]), "bytes": len(cont.encode("utf-8")), "words": len(w),
             "gpt2_tokens": len(gpt2(p["prompt"] + cont, add_special_tokens=False)["input_ids"]) - p["prompt_tokens_gpt2"]}
        e["nonwords"] = sum(x not in vocab for x in w)
        e["nonword_rate"] = e["nonwords"] / len(w) if w else None
        for n in (2, 3):
            g = ngrams(w, n)
            e[f"distinct{n}"] = len(set(g)) / len(g) if g else None
        g4 = ngrams(w, 4)
        cnt = {}
        for g in g4:
            cnt[g] = cnt.get(g, 0) + 1
        e["repeat4"] = (len(g4) - len(cnt)) / len(g4) if g4 else None
        e["max_4gram_count"] = max(cnt.values()) if cnt else 0
        enc = bpe.encode(p["prompt"] + cont, add_special_tokens=False)
        k = next((j for j, (s, _) in enumerate(enc.offsets) if s >= len(p["prompt"])), len(enc.ids))
        seqs.append((np.asarray([SEP] + enc.ids, dtype=np.uint16), k + 1))      # tokens, index of the first continuation token
        e["bpe8k_tokens"] = len(enc.ids) - k
        if "source_counts" in r:
            e["source_counts"] = r["source_counts"]; e["tail_products"] = r["tail_products"]
        for sc, S in scores.items():
            s = S[(r["model"], r["temperature"], r["prompt_id"])]
            e[f"bits_{sc}"] = s["bits"]; e[f"end_bits_{sc}"] = s["end_bits"]
            for part in ("first75", "after75"):
                e[f"bits_{part}_{sc}"] = s[f"bits_{part}"]; e[f"bytes_{part}"] = s[f"bytes_{part}"]
            assert s["bytes"] == e["bytes"]
        per.append(e)
    print("text measures", round(time.time() - t0), "s", flush=True)
    # ---- copying: n-grams of the continuation found in the index part of the train stream ---------------------
    train = np.load(os.path.join(ROOT, "data", "tok", "ts_bpe8k_train.npy"), mmap_mode="r")[:N_INDEX]
    for n in ORDERS:
        K = train_keys(train, n)
        for e, (seq, k) in zip(per, seqs):
            if len(seq) < n or len(seq) - max(k, n - 1) <= 0:
                e[f"copy{n}"] = None; e[f"copy{n}_n"] = 0
                continue
            q = keys_all(seq, n)[max(k, n - 1) - (n - 1):]           # n-grams ending at positions >= k
            i = np.minimum(np.searchsorted(K, q), len(K) - 1)
            hit = K[i] == q
            e[f"copy{n}"] = float(hit.mean()); e[f"copy{n}_n"] = int(len(q)); e[f"copy{n}_hits"] = int(hit.sum())
        del K
        print("copy order", n, round(time.time() - t0), "s", flush=True)
    with open(os.path.join(ROOT, A["out"] + "_per_sample.jsonl"), "w") as f:
        for e in per:
            f.write(json.dumps(e) + "\n")
    # ---- per-source summary -----------------------------------------------------------------------------------
    pids = sorted(P)
    raw = {(r["model"], r["temperature"], r["prompt_id"]): canon(r["text"]) for r in rows}
    OUT = {"definitions": __doc__, "n_prompts": len(pids), "bootstrap_resamples": B, "index_tokens": N_INDEX,
           "training_word_vocabulary": len(vocab), "training_word_tokens_read": n_train_words,
           "sources": summarise(per, raw, pids, list(scores), ORDERS)}
    json.dump(OUT, open(os.path.join(ROOT, A["out"] + ".json"), "w"), indent=1)
    print("done", round(time.time() - t0), "s")
