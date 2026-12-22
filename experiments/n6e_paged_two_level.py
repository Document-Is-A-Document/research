"""N6 phase 2 (worker n6): the two-level short-list model of 04g_escape_softmax.py reading a PAGED successor index,
trained with the paging in the loop.

  python experiments/n6e_paged_two_level.py NAME mode=paged f=0.05 K=1024 [bb=0 W=1024 reset=1 keep=2 seed=0 d=128 L=2 m=64 tokens=2e7 threads=3]
     mode=full    one table on the whole index portion (the unpaged reference in this pipeline)
     mode=random  a fixed random set of shards holding f of the index tokens (the equal-RAM baseline; never changes;
                  merge_static=1 stores the set as one table: identical lists, faster lookup)
     mode=paged   the shards selected every 64 tokens from the previous W tokens of the stream (topic_shards.py),
                  within a budget of f of the index tokens, plus an always-loaded backbone of bb (inside the budget)
     mode=boost   the whole index always loaded PLUS the selected shards, whose counts are multiplied by `boost`
                  (count = count_full + boost * count_selected): not a RAM saving, a test of what the topical counts
                  add when RAM is not the constraint
Split as in M17: the index is the first 80% of WikiText-103 train (bpe8k); gradient training samples windows from the
last 20%. In mode=paged the working set of every training position is the one a streaming decoder would have at that
position of the gradient stream (selection from the tokens before its 64-token block), so the network is trained on
exactly the lists it sees at test time. Model, optimiser, batch order and evaluation are those of 04g (same seeds).
Out: results/n6e_<NAME>.json, data/ckpt/n6e_<NAME>.pt, data/n6/lp/n6e_<NAME>_test.npz (per-position ln P)
SMALL SCALE, CPU-trained. Bits are hardware-independent; seconds are of a cloud CPU child container, not target hardware.
"""
import json, math, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
NAME = sys.argv[1]
A = dict(mode="paged", f=0.05, K="1024", bb=0.0, W=1024, reset=1, keep=2.0, d=128, L=2, m=64, prior=1, tokens=2e7, seed=0, lr=3e-3, bs=64, T=128,
         index_frac=0.8, threads=3, block=64, rseed=0, eval_only=0, merge_static=0, boost=20, machine="cloud CPU child container, not target hardware")
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(float(v)) if isinstance(A[k], (int, float)) else v
os.environ["NUMBA_NUM_THREADS"] = str(int(A["threads"]))
import torch  # noqa: E402
torch.set_num_threads(int(A["threads"]))
from paged_index import build_group_tables, paged_batch_shortlists, unigram_fill  # noqa: E402
from paged_index_boost import paged_batch_shortlists_w, build_tables_with_whole  # noqa: E402
from paged_escape_lm import PagedHead  # noqa: E402
from topic_shards import window_vectors, select_blocks, max_shards_in_budget, greedy_fill, random_articles, shard_groups  # noqa: E402

d, L, T, BS, M_, block = int(A["d"]), int(A["L"]), int(A["T"]), int(A["bs"]), int(A["m"]), int(A["block"])
torch.manual_seed(int(A["seed"])); np.random.seed(int(A["seed"]))
info = json.load(open(os.path.join(ROOT, "results", "exp04a_tokenize_bpe8k.json")))
V = info["vocab"]
ld = lambda s: np.load(os.path.join(ROOT, "data", "tok", f"wt103_bpe8k_{s}.npy"))
train_all, valid, test = ld("train"), ld("validation"), ld("test")
n_index = int(len(train_all) * float(A["index_frac"]))
index = np.ascontiguousarray(train_all[:n_index])
train = train_all[n_index:]                                # gradient stream: disjoint from the index
del train_all
art = {s: np.load(os.path.join(ROOT, "data", "n6", f"articles_{s}.npy"))[:-1] for s in ("train", "validation", "test")}
art["grad"] = art["train"][art["train"] >= n_index] - n_index

# ---- groups and tables ------------------------------------------------------------------------------------------
t0 = time.time()
S = np.load(os.path.join(ROOT, "data", "n6", f"shards_wt103_K{A['K']}.npz"))
assert int(S["n_index"]) == n_index
art_lo, art_hi, assign, shard_tokens = S["art_lo"], S["art_hi"], S["assign"], S["shard_tokens"].astype(np.int64)
K = len(shard_tokens)
f, bbf = float(A["f"]), float(A["bb"])
mode = A["mode"]
SEL = {}                                                 # stream name -> (sel, nsel)
fixed = np.zeros(0, dtype=np.int64)
if mode == "full":
    groups = [np.array([[0, n_index]], dtype=np.int64)]
    fixed = np.array([0], dtype=np.int64)
    for s in ("grad", "validation", "test"):
        SEL[s] = (np.zeros((1, 0), dtype=np.int32), np.zeros(1, dtype=np.int32))
    loaded_tokens = n_index
else:
    groups = shard_groups(art_lo, art_hi, assign)
    bb_tok = 0
    if mode == "boost":                                  # the whole index is always loaded; the selected shards are added with weight `boost`
        groups.append(np.array([[0, n_index]], dtype=np.int64))
        fixed = np.array([K], dtype=np.int64)
    elif bbf > 0:
        arts = sorted(random_articles(art_hi - art_lo, bbf, n_index, 0))
        groups.append(np.array([[art_lo[a], art_hi[a]] for a in arts], dtype=np.int64))
        bb_tok = int(sum(art_hi[a] - art_lo[a] for a in arts))
        fixed = np.array([K], dtype=np.int64)
    budget = f * n_index - bb_tok
    if mode == "random":
        static, used = greedy_fill(np.random.default_rng(int(A["rseed"])).permutation(K), shard_tokens, budget)
        for s in ("grad", "validation", "test"):
            SEL[s] = (np.array([sorted(static)], dtype=np.int32), np.array([len(static)], dtype=np.int32))
        loaded_tokens = used + bb_tok
        if int(A["merge_static"]):
            # the set never changes: store its union as ONE table (same candidate lists as consulting each shard's
            # table and adding the counts: tests/test_paged_index.py), so that the lookup is not slowed by the
            # number of shards. Articles of the backbone that are also in a chosen shard are counted once.
            keepg = sorted(set(static) | set(fixed.tolist()))
            rs = np.concatenate([groups[i] for i in keepg])
            rs = rs[np.argsort(rs[:, 0])]
            merged = [[int(rs[0, 0]), int(rs[0, 1])]]
            for lo_, hi_ in rs[1:]:
                if lo_ <= merged[-1][1]:
                    merged[-1][1] = max(merged[-1][1], int(hi_))
                else:
                    merged.append([int(lo_), int(hi_)])
            groups = [np.asarray(merged, dtype=np.int64)]
            fixed = np.array([0], dtype=np.int64)
            for s in ("grad", "validation", "test"):
                SEL[s] = (np.zeros((1, 0), dtype=np.int32), np.zeros(1, dtype=np.int32))
        else:
            keepg = set(static) | set(fixed.tolist())    # build tables only for the groups that are used
            groups = [g if i in keepg else np.zeros((0, 2), dtype=np.int64) for i, g in enumerate(groups)]
    else:
        for s, arr in (("grad", train), ("validation", valid), ("test", test)):
            resets = art[s].astype(np.int64) if int(A["reset"]) else np.zeros(0, dtype=np.int64)
            Q = window_vectors(arr.astype(np.int64), block, int(A["W"]), S["idf"], S["P"], resets)
            sel_, nsel_ = select_blocks(Q, S["C"], shard_tokens, float(budget), float(A["keep"]), max_shards_in_budget(shard_tokens, budget))
            SEL[s] = (np.ascontiguousarray(sel_[:, :int(nsel_.max())]), nsel_)      # drop the unused padding columns
            del Q, sel_
        loaded_tokens = float(np.mean([shard_tokens[SEL["test"][0][j, :SEL["test"][1][j]]].sum() for j in range(len(SEL["test"][1]))])) + bb_tok
        if mode == "boost":
            loaded_tokens += n_index
    print("selection", round(time.time() - t0), "s", flush=True)
if mode == "boost":                                      # shard tables + the whole-index table, built separately (memory)
    TAB = build_tables_with_whole(index, V, groups[:-1], groups[-1])
else:
    TAB = build_group_tables(index, V, groups, log=lambda s: print(s, round(time.time() - t0), "s", flush=True))
uni, uls = unigram_fill(index, V)
gbytes = np.zeros(len(groups), dtype=np.int64)
for lv in range(3):
    gbytes += 14 * np.diff(TAB[4 * lv + 3])
sel_t, nsel_t = SEL["test"]
loaded_bytes = float(np.mean([gbytes[sel_t[j, :nsel_t[j]]].sum() for j in range(len(nsel_t))]) + gbytes[fixed].sum())
print("tables", round(time.time() - t0), "s", "all groups", round(gbytes.sum() / 1e9, 3), "GB; loaded on test (mean)", round(loaded_bytes / 1e9, 4), "GB", flush=True)
del index


def lists(x, pos0, stream):
    sel, nsel = SEL[stream]
    if mode == "boost":
        c, ft, lv, rows = paged_batch_shortlists_w(x.numpy(), np.ascontiguousarray(pos0, dtype=np.int64), M_, V, block, sel, nsel, fixed,
                                                   int(A["boost"]), 1, *TAB, uni, uls)
    else:
        c, ft, lv, rows = paged_batch_shortlists(x.numpy(), np.ascontiguousarray(pos0, dtype=np.int64), M_, V, block, sel, nsel, fixed, *TAB, uni, uls)
    return torch.from_numpy(c), torch.from_numpy(ft), torch.from_numpy(lv), rows


model = PagedHead(V, d, L, T, M_, bool(int(A["prior"])))
dense = [p for n, p in model.named_parameters() if p.requires_grad]
opt = torch.optim.AdamW(dense, lr=A["lr"], betas=(0.9, 0.98), weight_decay=0.01)
steps = int(A["tokens"] / (BS * T)); warm = min(500, steps // 10)
lr_at = lambda s: A["lr"] * (s + 1) / warm if s < warm else A["lr"] * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
train_t = torch.from_numpy(train.astype(np.int64))


@torch.no_grad()
def evaluate(arr, stream, limit=0, keep_lp=False):
    model.eval()
    arr = torch.from_numpy(arr.astype(np.int64))
    if limit:
        arr = arr[:limit]
    half = T // 2
    starts = list(range(0, len(arr) - T - 1, half))
    acc = {k: [] for k in ("lp", "in", "pesc", "head_ok", "exact_ok", "need", "rows", "pos")}
    for b in range(0, len(starts), 32):                  # 32 windows at a time: the [B, T, V] logits dominate the memory
        st = starts[b:b + 32]
        x = torch.stack([arr[s:s + T] for s in st]); y = torch.stack([arr[s + 1:s + T + 1] for s in st])
        c, ft, lv, rows = lists(x, np.asarray(st), stream)
        lp, in_sl, pesc, ht, et, need = model.logp_c(x, y, c, ft, lv)
        for i, s in enumerate(st):
            sl = slice(0 if s == 0 else half, T)
            acc["lp"].append(lp[i, sl].double()); acc["in"].append(in_sl[i, sl].float()); acc["pesc"].append(pesc[i, sl])
            acc["head_ok"].append((ht[i, sl] == y[i, sl]).float()); acc["exact_ok"].append((et[i, sl] == y[i, sl]).float())
            acc["need"].append(need[i, sl].float()); acc["rows"].append(torch.from_numpy(rows[i, sl].astype(np.float32)))
            acc["pos"].append(torch.arange(s + 1 + sl.start, s + 1 + T))
    model.train()
    c = {k: torch.cat(v) for k, v in acc.items()}
    bits = float(-c["lp"].mean() / math.log(2))
    out = {"bits_per_token": bits, "perplexity": 2 ** bits, "tokens_scored": int(len(c["lp"])),
           "true_token_in_shortlist": float(c["in"].mean()), "mean_p_escape": float(c["pesc"].mean()),
           "top1_acc_exact_greedy": float(c["exact_ok"].mean()), "top1_acc_head_only_greedy": float(c["head_ok"].mean()),
           "frac_positions_greedy_needs_tail": float(c["need"].mean()), "table_rows_read_per_position": float(c["rows"].mean())}
    if keep_lp:
        return out, c["lp"].numpy().astype(np.float32), c["pos"].numpy().astype(np.int64), c["in"].numpy().astype(np.int8)
    return out


n_core = sum(p.numel() for n, p in model.named_parameters() if ".blocks." in n or ".nf." in n)
R = {"name": NAME, "args": A, "vocab": V, "core_params": int(n_core), "index_tokens": int(n_index), "gradient_train_tokens_available": int(len(train)),
     "shards": K, "all_group_table_bytes": int(gbytes.sum()), "mean_loaded_table_bytes_test": loaded_bytes,
     "mean_loaded_tokens_test": float(loaded_tokens), "mean_loaded_fraction_test": float(loaded_tokens) / n_index,
     "mean_groups_loaded_test": float(nsel_t.mean() + len(fixed)),
     "steps": steps, "threads": torch.get_num_threads(), "curve": []}
out_path = os.path.join(ROOT, "results", f"n6e_{NAME}.json")
ckpt = os.path.join(ROOT, "data", "ckpt", f"n6e_{NAME}.pt")
print(NAME, "core", n_core, "steps", steps, flush=True)
if int(A["eval_only"]):
    model.load_state_dict(torch.load(ckpt))
    steps = 0
else:
    # leak check (M17): before any training, the loss on the gradient stream and on held-out text must be close.
    # (If the index contained the gradient positions, the count features would give the targets away.)
    R["step0_untrained_bits"] = {"gradient_stream_first_300k": evaluate(train[:300000], "grad")["bits_per_token"],
                                 "validation_first_300k": evaluate(valid[:300000], "validation")["bits_per_token"],
                                 "test_first_300k": evaluate(test[:300000], "test")["bits_per_token"]}
    print("step-0 leak check", R["step0_untrained_bits"], flush=True)
t0 = time.time(); g = torch.Generator().manual_seed(int(A["seed"])); run = 0.0; t_lists = 0.0
for s in range(steps):
    for gr in opt.param_groups:
        gr["lr"] = lr_at(s)
    ix = torch.randint(0, len(train_t) - T - 1, (BS,), generator=g)
    x = torch.stack([train_t[i:i + T] for i in ix]); y = torch.stack([train_t[i + 1:i + T + 1] for i in ix])
    tl = time.time()
    c, ft, lv, _ = lists(x, ix.numpy(), "grad")
    t_lists += time.time() - tl
    loss = -model.logp_c(x, y, c, ft, lv)[0].mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(dense, 1.0)
    opt.step()
    run = loss.item() if s == 0 else 0.98 * run + 0.02 * loss.item()
    if s % 500 == 0 or s == steps - 1:
        el = time.time() - t0
        row = {"step": s, "tokens": (s + 1) * BS * T, "train_bits": run / math.log(2), "seconds": el, "seconds_in_list_lookup": t_lists}
        if s == 0:
            row["train_bits_this_batch"] = loss.item() / math.log(2)
        if s % 2500 == 0 or s == steps - 1:
            row["valid_bits"] = evaluate(valid, "validation", 40000)["bits_per_token"]
        R["curve"].append(row)
        print(row, f"{(s + 1) * BS * T / max(el, 1e-9):.0f} tok/s", flush=True)
        json.dump(R, open(out_path, "w"), indent=1)
if not int(A["eval_only"]):
    R["train_seconds"] = time.time() - t0
    R["train_seconds_in_list_lookup"] = t_lists
    os.makedirs(os.path.dirname(ckpt), exist_ok=True)
    torch.save(model.state_dict(), ckpt)
R["machine"] = A["machine"]
R["prior_scale_a"] = float(model.a.item()); R["prior_offsets_by_context_order_0_to_3"] = model.off.tolist()
for sname, arr in (("validation", valid), ("test", test)):
    res, lp, pos, ins = evaluate(arr, sname, keep_lp=True)
    key = "valid" if sname == "validation" else "test"
    R[key] = res
    R[key]["bits_per_byte"] = res["bits_per_token"] / info["splits"][sname]["bytes_per_token"]
    R[key]["expected_output_madds_exact_greedy"] = (M_ + 1) * d + res["frac_positions_greedy_needs_tail"] * V * d
    R[key]["full_softmax_madds"] = V * d
    os.makedirs(os.path.join(ROOT, "data", "n6", "lp"), exist_ok=True)
    np.savez(os.path.join(ROOT, "data", "n6", "lp", f"n6e_{NAME}_{sname}.npz"), lp=lp, pos=pos, in_list=ins)
    print(sname, R[key], flush=True)
    json.dump(R, open(out_path, "w"), indent=1)
