"""N6 same-session decoding timing (worker n6): what does reading the index through a paged working set cost per token?

  python experiments/n6i_decode_timing.py OUT runs=full,paged_f05,paged_f20,rand_f05,rand_f20 [dense=NAME] [nseq=200 K=1024]
     runs   names of n6e_paged_two_level.py runs (results/n6e_<name>.json, data/ckpt/n6e_<name>.pt)
     dense  optional name of a full-softmax model of 04e_core_memory.py (data/ckpt/<NAME>.pt) timed in the same loop
Protocol (as 05b): one thread, greedy, KV cache, 112 new tokens after a 16-token prompt, prompts at 200 random
positions of the test split; every configuration is timed in turn inside one loop (interleaved), best of 3, and the
whole loop is run a second time ("repeat"). Engines:
  paged engine     implementations/paged_infer.py for every two-level model: 1 group (mode=full), a fixed set of shard
                   tables (mode=random), or the re-selected working set (mode=paged; the selection is inside the loop)
  unpaged engine   implementations/tiny_infer.py::generate_escape on the mode=full model with its table converted to
                   the one-table format of escape_lm (successors pre-sorted by count): the cost with no paging
                   machinery at all. Its tokens must equal the paged engine's on the same model.
Shard loading from disk is not part of any timing: all tables are in memory (see the paging arithmetic in the notes).
Every timing here is of a cloud CPU child container, not target hardware.
Out: results/n6i_decode_timing_<OUT>.json
"""
import json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
os.environ["NUMBA_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import torch  # noqa: E402
torch.set_num_threads(1)
import tiny_infer as ti  # noqa: E402
from escape_lm import batch_shortlists  # noqa: E402
from paged_index import build_group_tables, paged_batch_shortlists, unigram_fill  # noqa: E402
from paged_infer import generate_escape_paged  # noqa: E402
from topic_shards import window_vectors, select_blocks, max_shards_in_budget, greedy_fill, random_articles, shard_groups  # noqa: E402

OUT = sys.argv[1]
A = dict(runs="full,paged_f05,paged_f20,rand_f05,rand_f20", dense="", nseq=200, K="1024", machine="cloud CPU child container, not target hardware")
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(v)
names = [x for x in A["runs"].split(",") if x]
V = json.load(open(os.path.join(ROOT, "results", "exp04a_tokenize_bpe8k.json")))["vocab"]
train = np.load(os.path.join(ROOT, "data", "tok", "wt103_bpe8k_train.npy"))
test = np.load(os.path.join(ROOT, "data", "tok", "wt103_bpe8k_test.npy")).astype(np.int64)
t_art = np.load(os.path.join(ROOT, "data", "n6", "articles_test.npy"))[:-1].astype(np.int64)
S = np.load(os.path.join(ROOT, "data", "n6", f"shards_wt103_K{A['K']}.npz"))
n_index = int(S["n_index"])
index = np.ascontiguousarray(train[:n_index]); del train
art_lo, art_hi, assign, shard_tokens = S["art_lo"], S["art_hi"], S["assign"], S["shard_tokens"].astype(np.int64)
K = len(shard_tokens)
idf, P, C = S["idf"], S["P"], S["C"]
metas = {n: json.load(open(os.path.join(ROOT, "results", f"n6e_{n}.json"))) for n in names}
bbs = sorted({float(m["args"]["bb"]) for m in metas.values() if float(m["args"]["bb"]) > 0 and m["args"]["mode"] != "full"})
t0 = time.time()
groups = shard_groups(art_lo, art_hi, assign)
bb_tok = {}
for bb in bbs:
    arts = sorted(random_articles(art_hi - art_lo, bb, n_index, 0))
    groups.append(np.array([[art_lo[a], art_hi[a]] for a in arts], dtype=np.int64))
    bb_tok[bb] = int(sum(art_hi[a] - art_lo[a] for a in arts))
ONE = build_group_tables(index, V, [np.array([[0, n_index]], dtype=np.int64)])    # the whole index: its own table set, built first (memory)
print("whole-index table", round(time.time() - t0), "s", flush=True)
# a fixed random set is an UNPAGED small index: it is timed as one merged table (identical lists, see n6e merge_static)
RAND_G = {}
for n_, m_ in metas.items():
    a_ = m_["args"]
    if a_["mode"] == "random":
        bbf_ = float(a_["bb"])
        budget_ = float(a_["f"]) * n_index - (bb_tok[bbf_] if bbf_ > 0 else 0)
        static_, _ = greedy_fill(np.random.default_rng(int(a_["rseed"])).permutation(K), shard_tokens, budget_)
        ids_ = sorted(set(static_) | ({K + bbs.index(bbf_)} if bbf_ > 0 else set()))
        rs = np.concatenate([groups[i] for i in ids_]); rs = rs[np.argsort(rs[:, 0])]
        merged = [[int(rs[0, 0]), int(rs[0, 1])]]
        for lo_, hi_ in rs[1:]:
            if lo_ <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], int(hi_))
            else:
                merged.append([int(lo_), int(hi_)])
        RAND_G[n_] = len(groups)
        groups.append(np.asarray(merged, dtype=np.int64))
TAB = build_group_tables(index, V, groups, log=lambda s: print(s, round(time.time() - t0), "s", flush=True))
uni, uls = unigram_fill(index, V)
gbytes = np.zeros(len(groups), dtype=np.int64)
for lv in range(3):
    gbytes += 14 * np.diff(TAB[4 * lv + 3])
del index

# the whole-index group in the one-table format of escape_lm / tiny_infer (successors of a context sorted by count)
IDX = []
for lv in range(3):
    ck, nw, cn = ONE[4 * lv], ONE[4 * lv + 1], ONE[4 * lv + 2].astype(np.int64)
    o = np.lexsort((nw, -cn, ck))
    ck, nw, cn = ck[o], nw[o], cn[o]
    new = np.r_[True, ck[1:] != ck[:-1]]
    tot = np.add.reduceat(cn.astype(np.float64), np.flatnonzero(new))
    IDX += [np.ascontiguousarray(ck), nw.astype(np.int32), np.log(cn / tot[np.cumsum(new) - 1]).astype(np.float32)]
IDX += [uni, uls]
print("tables ready", round(time.time() - t0), "s", flush=True)

PROMPT, NEW, NSEQ, block = 16, 112, int(A["nseq"]), 64
starts = np.random.default_rng(0).integers(0, len(test) - 200, NSEQ)
CFG = {}                                                  # label -> (function running all prompts, info)
INFO = {}
for n in names:
    meta = metas[n]
    a_ = meta["args"]
    m = int(a_["m"])
    Wt, heads, ew, eb, a, off = ti.load_escape(torch.load(os.path.join(ROOT, "data", "ckpt", f"n6e_{n}.pt"), map_location="cpu"))
    mode, f, bbf, W_, keep = a_["mode"], float(a_["f"]), float(a_["bb"]), int(a_["W"]), float(a_["keep"])
    fixed = np.zeros(0, dtype=np.int64)
    sel_t = None
    if mode == "full":
        fixed = np.array([0], dtype=np.int64); budget = -1.0   # group 0 of ONE
        cur_static = np.zeros(K, dtype=np.bool_)
    else:
        if bbf > 0:
            fixed = np.array([K + bbs.index(bbf)], dtype=np.int64)
        budget = f * n_index - (bb_tok[bbf] if bbf > 0 else 0)
        if mode == "random":
            fixed = np.array([RAND_G[n]], dtype=np.int64)
            cur_static = np.zeros(K, dtype=np.bool_)
            budget = -1.0
        else:
            resets = t_art if int(a_["reset"]) else np.zeros(0, dtype=np.int64)
            Q = window_vectors(test, block, W_, idf, P, resets)
            sel_t = select_blocks(Q, C, shard_tokens, float(budget), keep, max_shards_in_budget(shard_tokens, budget))
    prompts = []
    for s in starts:
        j0 = (s + PROMPT) // block
        if sel_t is not None:
            cur = np.zeros(K, dtype=np.bool_); cur[sel_t[0][j0, :sel_t[1][j0]]] = True
            reset = int(t_art[np.searchsorted(t_art, s + PROMPT, "right") - 1]) if int(a_["reset"]) else 0   # last heading in the history
        else:
            cur = cur_static; reset = 0
        base = max(0, int(s) - W_ - 2 * block)
        hist = test[base:s + PROMPT]
        prompts.append((np.concatenate([hist, np.zeros(NEW, dtype=np.int64)]), base, len(hist) - PROMPT, cur, reset))

    TB = ONE if mode == "full" else TAB

    def make(tail_mode, prompts=prompts, m=m, Wt=Wt, heads=heads, ew=ew, eb=eb, a=a, off=off, W_=W_, budget=budget, keep=keep, fixed=fixed, TB=TB):
        def run():
            res = []
            for buf, base, hp, cur, reset in prompts:
                res.append(generate_escape_paged(buf.copy(), base, hp, PROMPT, NEW, m, tail_mode, *Wt, heads, ew, eb, a, off,
                                                 block, W_, reset, idf, P, C, shard_tokens, budget, keep, cur.copy(), False, fixed,
                                                 *TB, uni, uls))
            return res
        return run
    for tm, tn in ((0, "exact"), (2, "head_only"), (1, "always_tail")):
        CFG[f"{n}|{tn}"] = make(tm)
    INFO[n] = {"mode": mode, "f": f, "bb": bbf, "test_bits_per_token": meta["test"]["bits_per_token"],
               "mean_groups_loaded": meta["mean_groups_loaded_test"], "mean_loaded_table_bytes": meta["mean_loaded_table_bytes_test"]}
    if mode == "random":
        INFO[n]["tables_consulted_in_this_timing"] = 1
        INFO[n]["merged_table_bytes"] = int(gbytes[RAND_G[n]])
    if mode == "full":
        def run_unpaged(tail_mode, Wt=Wt, heads=heads, ew=ew, eb=eb, a=a, off=off, m=m):
            def run():
                return [ti.generate_escape(test[s:s + PROMPT], NEW, m, tail_mode, *Wt, heads, ew, eb, a, off, *IDX) for s in starts]
            return run
        for tm, tn in ((0, "exact"), (2, "head_only"), (1, "always_tail")):
            CFG[f"{n}(unpaged engine)|{tn}"] = run_unpaged(tm)
if A["dense"]:
    Wd, hd = ti.load(torch.load(os.path.join(ROOT, "data", "ckpt", f"{A['dense']}.pt"), map_location="cpu"))
    z = np.zeros(1, dtype=np.uint64); zi = np.zeros(1, dtype=np.int32)
    CFG[f"{A['dense']} (full softmax)|exact"] = lambda: [(ti.generate(test[s:s + PROMPT], NEW, 0, *Wd, hd, z, zi, z, zi, z, zi, zi),) for s in starts]

R = {"name": OUT, "machine": A["machine"], "threads": 1, "prompt_tokens": PROMPT, "new_tokens": NEW, "sequences": NSEQ,
     "all_shard_table_bytes": int(gbytes[:K].sum()), "whole_index_one_table_bytes": int(sum(14 * ONE[4 * lv + 3][-1] for lv in range(3))), "models": INFO, "passes": []}
outs = {}
for k, fn in CFG.items():                                 # compile + warm up
    outs[k] = fn()
for pname in ("first", "repeat"):
    best = {k: 1e9 for k in CFG}
    for rep in range(3):
        for k, fn in CFG.items():
            t1 = time.perf_counter()
            res = fn()
            best[k] = min(best[k], time.perf_counter() - t1)
            outs[k] = res
    row = {}
    for k in CFG:
        res = outs[k]
        row[k] = {"seconds_best_of_3": best[k], "new_tokens_per_s": NSEQ * NEW / best[k], "microseconds_per_token": 1e6 * best[k] / (NSEQ * NEW)}
        if len(res[0]) > 1:
            row[k]["tail_evaluations_per_new_token"] = sum(r[1] for r in res) / (NSEQ * NEW)
        if len(res[0]) > 2:
            row[k]["reselections_per_new_token"] = sum(r[2] for r in res) / (NSEQ * NEW)
            row[k]["table_rows_read_per_new_token"] = sum(r[3] for r in res) / (NSEQ * NEW)
        print(pname, k, {a: round(b, 4) for a, b in row[k].items()}, flush=True)
    R["passes"].append({"pass": pname, "configs": row})
    json.dump(R, open(os.path.join(ROOT, "results", f"n6i_decode_timing_{OUT}.json"), "w"), indent=1)
# checks: exact == always_tail for every model; paged engine with one group == unpaged engine
chk = {}
for n in names:
    chk[f"{n}: exact == always_tail"] = bool(all((x[0] == y[0]).all() for x, y in zip(outs[f"{n}|exact"], outs[f"{n}|always_tail"])))
    chk[f"{n}: head-only sequences identical to exact"] = float(np.mean([(x[0] == y[0]).all() for x, y in zip(outs[f"{n}|head_only"], outs[f"{n}|exact"])]))
    if metas[n]["args"]["mode"] == "full":
        chk[f"{n}: paged engine (1 group) == unpaged engine"] = bool(all((x[0] == y[0]).all() for x, y in zip(outs[f"{n}|exact"], outs[f"{n}(unpaged engine)|exact"])))
R["checks"] = chk
print(chk, flush=True)

# ---- the lookup alone: microseconds per candidate list, teacher-forced test positions, one thread -----------------
x = np.stack([test[s:s + 128] for s in range(0, 64 * 128, 128)])
pos0 = np.arange(0, 64 * 128, 128).astype(np.int64)
LK = {}
for pname in ("first", "repeat"):
    for n in names:
        a_ = metas[n]["args"]
        mode, f, bbf = a_["mode"], float(a_["f"]), float(a_["bb"])
        fixed = np.zeros(0, dtype=np.int64)
        if mode == "full":
            sel, nsel, fixed = np.zeros((1, 0), dtype=np.int32), np.zeros(1, dtype=np.int32), np.array([0], dtype=np.int64)
        else:
            if bbf > 0:
                fixed = np.array([K + bbs.index(bbf)], dtype=np.int64)
            budget = f * n_index - (bb_tok[bbf] if bbf > 0 else 0)
            if mode == "random":
                sel, nsel, fixed = np.zeros((1, 0), dtype=np.int32), np.zeros(1, dtype=np.int32), np.array([RAND_G[n]], dtype=np.int64)
            else:
                resets = t_art if int(a_["reset"]) else np.zeros(0, dtype=np.int64)
                Q = window_vectors(test, block, int(a_["W"]), idf, P, resets)
                sel, nsel = select_blocks(Q, C, shard_tokens, float(budget), float(a_["keep"]), max_shards_in_budget(shard_tokens, budget))
        TB = ONE if mode == "full" else TAB
        paged_batch_shortlists(x[:1], pos0[:1], 64, V, block, sel, nsel, fixed, *TB, uni, uls)
        best = 1e9
        for rep in range(3):
            t1 = time.perf_counter()
            out = paged_batch_shortlists(x, pos0, 64, V, block, sel, nsel, fixed, *TB, uni, uls)
            best = min(best, time.perf_counter() - t1)
        LK.setdefault(n, {})[pname] = {"microseconds_per_list": 1e6 * best / x.size, "table_rows_read_per_list": float(out[3].mean())}
    batch_shortlists(x[:1], 64, V, *IDX)
    best = 1e9
    for rep in range(3):
        t1 = time.perf_counter()
        batch_shortlists(x, 64, V, *IDX)
        best = min(best, time.perf_counter() - t1)
    LK.setdefault("one table, unpaged lookup (escape_lm.batch_shortlists)", {})[pname] = {"microseconds_per_list": 1e6 * best / x.size}
R["lookup_only"] = LK
print(json.dumps(LK, indent=1), flush=True)
json.dump(R, open(os.path.join(ROOT, "results", f"n6i_decode_timing_{OUT}.json"), "w"), indent=1)
