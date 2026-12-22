"""EXP-q2b (worker q2): per tokenizer, the successor index, the bigram tail table and the count-only Kneser-Ney
baselines, all from the index text of that tokenisation (experiments/q2a_tokenizers.py).

  python experiments/q2b_index_kn.py NAME [orders=4,5] [index_orders=4] [K=129] [kn_check=1]
     orders        Kneser-Ney orders to score on the evaluation stories (count-only baseline, as 06c)
     index_orders  orders for which the flat successor index is cached in data/idx/q2_<NAME>_o<order>/
     save_kn       orders whose Kneser-Ney table is kept in data/idx/q2_<NAME>_kn<order>/ (scored again in EXP-q2e)
     K             length of the tail table's per-context top list (>= m + 1 for every m used later)
Scoring as experiments/06c_tinystories_index_kn.py: every evaluation token after the leading separator, context =
the preceding order-1 tokens (stream padded on the left with separators). bits/byte divides by the UTF-8 bytes of
all story text; `bits_per_byte_content` charges every story token and not the end-of-story markers.
One job at a time (an order-5 table over 2e8 tokens peaks near 9 GB).
Out: results/expq2_kn_<NAME>.json, data/idx/q2_<NAME>_o<order>/, data/idx/q2_<NAME>_tail/
"""
import gc, json, os, resource, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import bigvocab as bv  # noqa: E402
import q2_common as qc  # noqa: E402
import tinystories_common as tc  # noqa: E402
from ngram import KneserNey  # noqa: E402
from escape_tail_lm import tail_q  # noqa: E402

NAME = sys.argv[1]
A = dict(orders="4,5", index_orders="4", K=129, kn_check=1, save_kn="4")
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(float(v)) if isinstance(A[k], (int, float)) else v
orders = [int(o) for o in A["orders"].split(",") if o]
index_orders = [int(o) for o in A["index_orders"].split(",") if o]
save_orders = [int(o) for o in A["save_kn"].split(",") if o]       # Kneser-Ney tables kept on disk (for EXP-q2e)
M = qc.meta(NAME)
V, sep, nbytes = M["vocab"], M["sep_id"], M["eval"]["utf8_bytes_story_text"]
rss = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
out_path = os.path.join(ROOT, "results", f"expq2_kn_{NAME}.json")
R = json.load(open(out_path)) if os.path.exists(out_path) else {}
R.update(name=NAME, vocab=V, index_tokens=M["index"]["tokens_incl_separators"], index_utf8_bytes=M["index"]["utf8_bytes_story_text"],
         bytes_per_content_token_eval=M["eval"]["bytes_per_content_token"])
R.setdefault("kn", {}); R.setdefault("index", {})
tr = qc.stream(NAME, "index")
ev = qc.stream(NAME, "eval").astype(np.int64)
t00 = time.time()

# ---- bigram tail table (and its check against ngram.KneserNey order 2) ---------------------------------------------
if not os.path.exists(os.path.join(qc.tail_dir(NAME), "top.npy")):
    t0 = time.time()
    ti = {}
    TAB = bv.build_tail_table_sparse(tr, V, int(A["K"]), ti)
    bv.save_tail(qc.tail_dir(NAME), TAB)
    ti.update(seconds=time.time() - t0, bytes=int(sum(a.nbytes for a in TAB)), peak_rss_gb_so_far=rss())
    if int(A["kn_check"]):
        kn = KneserNey(tr, 2, V)
        pos = np.random.default_rng(123).integers(1, len(ev), 20000)
        ref, _ = kn.logprob(ev, pos)
        got = np.log(np.array([tail_q(int(ev[p - 1]), int(ev[p]), *TAB[:5]) for p in pos]))
        ti["kn_check_max_abs_logprob_diff"] = float(np.abs(ref - got).max())
        ti["kn_check_positions"] = int(len(pos))
        assert ti["kn_check_max_abs_logprob_diff"] < 1e-9, ti
        del kn
    R["tail_table"] = ti
    print("tail table", ti, flush=True)
    del TAB
    gc.collect()
    json.dump(R, open(out_path, "w"), indent=1)

# ---- Kneser-Ney baselines and successor indexes ------------------------------------------------------------------
for order in sorted(set(orders) | set(index_orders) | set(save_orders)):
    want_idx = order in index_orders and not os.path.exists(os.path.join(qc.index_dir(NAME, order), "uls.npy"))
    want_kn = order in orders and str(order) not in R["kn"]
    want_save = order in save_orders and not os.path.exists(os.path.join(qc.kn_dir(NAME, order), "meta.json"))
    if not (want_idx or want_kn or want_save):
        continue
    t0 = time.time()
    kn = KneserNey(tr, order, V, keep_successors=want_idx)
    build_s = time.time() - t0
    evx = np.concatenate([np.full(order - 1, sep, dtype=np.int64), ev])
    pos = np.arange(order, len(evx))                       # every token after the leading separator
    lp = np.concatenate([kn.logprob(evx, pos[i:i + 100000])[0] for i in range(0, len(pos), 100000)])
    assert np.isfinite(lp).all(), "a token of the evaluation stories has probability 0"
    R["kn"][str(order)] = {"order": order, "table_bytes": int(kn.nbytes()), "n_grams": kn.n_grams(), "build_seconds": build_s,
                           "discounts": {str(n): float(d) for n, d in kn.D.items()},
                           "eval": tc.split_bits(lp, evx[pos], sep, nbytes, evx[pos - 1]), "peak_rss_gb_so_far": rss()}
    print("KN", order, R["kn"][str(order)]["eval"], flush=True)
    if want_save:
        bv.save_kn(qc.kn_dir(NAME, order), kn)
    if want_idx:
        IDX = bv.index_from_kn(kn, V)
        bv.save_index(qc.index_dir(NAME, order), IDX)
        b = IDX[3]
        R["index"][str(order)] = {"order": order, "index_bytes": bv.index_nbytes(IDX), "bytes_per_index_token": bv.index_nbytes(IDX) / len(tr),
                                  "bytes_per_index_text_byte": bv.index_nbytes(IDX) / M["index"]["utf8_bytes_story_text"],
                                  "successor_entries_by_context_length": [int(b[i + 1] - b[i]) for i in range(len(b) - 1)],
                                  "tokens_in_unigram_list": int(len(IDX[4])), "seconds": time.time() - t0, "peak_rss_gb_so_far": rss()}
        if NAME == "w8k" and order == 4:                   # the flat index must be the cached reference index of 06c
            p = os.path.join(ROOT, "data", "idx", "ts_bpe8k_succ4_200000000.npz")
            if os.path.exists(p):
                z = np.load(p)
                ref = [z[f"a{i}"] for i in range(len(z.files))]
                R["index"]["4"]["equals_cached_reference_index_of_06c"] = bool(all(np.array_equal(a, b_) for a, b_ in zip(bv.as_ref_layout(IDX), ref)))
                assert R["index"]["4"]["equals_cached_reference_index_of_06c"]
                del z, ref
        print("index", order, R["index"][str(order)], flush=True)
        del IDX
    del kn
    gc.collect()
    R["seconds_last_call"] = time.time() - t00
    json.dump(R, open(out_path, "w"), indent=1)
print("done", NAME, round(time.time() - t00), "s, peak RSS", rss(), "GB", flush=True)
