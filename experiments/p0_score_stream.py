"""P0 steps 3-5: the count tier and our tiny models scored PER TOKEN on the clean evaluation stream and on the old
(raw-file) evaluation stream, then reported per group of stories (implementations/p0_common.py).

  python experiments/p0_score_stream.py kn ORDER [N=2e8] [minus]  Kneser-Ney of that order on clean train[:N]
  python experiments/p0_score_stream.py model NAME [threads=1] [index=minus]    checkpoint data/ckpt/ts_NAME.pt of 06d
"minus": counts / index from train[:N] WITHOUT the copies of the old evaluation stories (experiments/p0_index_minus.py);
the model weights are the same checkpoint. Output names get the suffix _minus / _idxminus.
Out: data/p0/tok_<kn..|NAME>.npz (per-token arrays, both streams), results/exp06clean_kn<ORDER>_<N>.json or
     results/exp06clean_ts_<NAME>.json
Scoring = 06c / 06d unchanged: every token after the leading separator once; context = the preceding tokens of the
stream (Kneser-Ney: ORDER-1; ours: windows of T, stride T/2, second half scored, so >= T/2 tokens of context except
at the very start). For a model the clean-stream totals are checked against what 06d wrote at the end of training.
"""
import json, math, os, resource, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tinystories_common as tc  # noqa: E402
import p0_common as pc  # noqa: E402

mode = sys.argv[1]
inf = tc.info()
V, SEP = inf["vocab"], inf["sep_id"]
E = pc.evalsets()
ARR = pc.streams()
t0 = time.time()
if mode == "kn":
    from ngram import KneserNey
    order = int(sys.argv[2]); N = int(float(sys.argv[3])) if len(sys.argv) > 3 else 200_000_000
    MINUS = len(sys.argv) > 4 and sys.argv[4] == "minus"
    if MINUS:
        tr = np.load(os.path.join(ROOT, "data", "tok", f"ts_bpe8k_train_minus_oldeval_{N}.npy"))
    else:
        tr, _ = tc.load_train(N)
    kn = KneserNey(tr, order, V)
    build_s = time.time() - t0
    lp, hit = {}, {}
    for s, ev in ARR.items():
        evx = np.concatenate([np.full(order - 1, SEP, dtype=np.int64), ev])
        pos = np.arange(order, len(evx))                    # every token after the leading separator
        res = [kn.logprob(evx, pos[i:i + 100000]) for i in range(0, len(pos), 100000)]
        lp[s] = np.concatenate([r[0] for r in res]); hit[s] = np.concatenate([r[1] for r in res])
    R = {"order": order, "train_tokens": int(len(tr)), "copies_of_old_evaluation_stories_removed": MINUS, "table_bytes": int(kn.nbytes()), "n_grams": kn.n_grams(), "build_seconds": build_s,
         "discounts": {str(k): float(v) for k, v in kn.D.items()}}
    R.update(pc.all_groups(E, ARR, SEP, lp, {"full_ngram_seen": {s: (hit[s] == order) for s in hit},
                                             "top1_acc": {s: np.zeros(len(lp[s])) for s in lp}}))
    for s in R:                                             # no argmax is computed for the count tier
        if s in ("clean", "old"):
            for g in R[s].values():
                for k in [k for k in g if k.startswith("top1_acc")]:
                    del g[k]
    R["whole_clean_set_as_06c"] = tc.split_bits(lp["clean"], ARR["clean"][1:], SEP, inf["eval"]["utf8_bytes_story_text"], ARR["clean"][:-1])
    R["peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    R["seconds"] = time.time() - t0
    sfx = "_minus" if MINUS else ""
    np.savez(os.path.join(pc.P0, f"tok_kn{order}_{N}{sfx}.npz"), lp_clean=lp["clean"].astype(np.float32), lp_old=lp["old"].astype(np.float32))
    out = f"exp06clean_kn{order}_{N}{sfx}.json"
else:
    import torch
    from escape_lm import Head
    from tiny_lm import LM
    NAME = sys.argv[2]
    A = dict(threads=1, index="")
    for kv in sys.argv[3:]:
        k, v = kv.split("=", 1)
        A[k] = int(v) if isinstance(A[k], int) else v
    MINUS = A["index"] == "minus"
    torch.set_num_threads(A["threads"])
    meta = json.load(open(os.path.join(ROOT, "results", f"exp06_ts_{NAME}.json")))
    a = meta["args"]
    d, L, T, M_, FULL = int(a["d"]), int(a["L"]), int(a["T"]), int(a["m"]), bool(int(a["full"]))
    if FULL:
        model = LM(V, d, L, T)
    else:
        if MINUS:
            z = np.load(os.path.join(ROOT, "data", "idx", f"ts_bpe8k_succ4_{int(a['n_index'])}_minus_oldeval.npz"))
            IDX = [z[f"a{i}"] for i in range(len(z.files))]
        else:
            IDX = tc.cached_index(int(a["n_index"]), V)
        model = Head(V, d, L, T, M_, IDX, 0, bool(int(a["prior"])))
    model.load_state_dict(torch.load(os.path.join(ROOT, "data", "ckpt", f"ts_{NAME}.pt"), map_location="cpu"))
    model.eval()

    def logp(x, y):
        if FULL:
            z = model(x)
            lp = torch.log_softmax(z, -1).gather(2, y[..., None])[..., 0]
            am = z.argmax(-1)
            zero = torch.zeros_like(lp)
            return lp, am, am, zero, zero, zero
        lp, in_sl, pesc, ht, et, need = model.logp(x, y)
        return lp, et, ht, in_sl.float(), pesc, need.float()

    @torch.no_grad()
    def score(arr):                                         # 06d.evaluate, keeping the per-token arrays
        arr = torch.from_numpy(arr)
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
            res = logp(x, y)
            res = (res[0].double(), (res[1] == y).double(), (res[2] == y).double(), res[3].double(), res[4].double(), res[5].double())
            for i, s in enumerate(st):
                lo = lo_of[s]
                for o, r in zip(outs, res):
                    o[s + lo:s + T] = r[i, lo:].numpy()
        return outs

    O = {s: score(ARR[s]) for s in ARR}
    lp = {s: O[s][0] for s in O}
    extra = {"top1_acc_exact_greedy": {s: O[s][1] for s in O}}
    if not FULL:
        extra.update(top1_acc_head_only_greedy={s: O[s][2] for s in O}, true_token_in_shortlist={s: O[s][3] for s in O},
                     mean_p_escape={s: O[s][4] for s in O}, frac_positions_greedy_needs_tail={s: O[s][5] for s in O})
    R = {"name": NAME, "args": a, "core_params": meta["core_params"], "total_trainable_params": meta["total_trainable_params"],
         "shortlist_index_bytes": meta["shortlist_index_bytes"], "train_seconds": meta.get("train_seconds"),
         "machine": meta.get("machine"), "index_without_copies_of_old_evaluation_stories": MINUS}
    R.update(pc.all_groups(E, ARR, SEP, lp, extra))
    # check against the numbers 06d wrote at the end of training (same checkpoint, same stream)
    R["training_finished"] = "eval" in meta
    R["last_curve_row"] = meta["curve"][-1] if meta.get("curve") else None
    if "eval" in meta:
        ref, mine = meta["eval"], R["clean"]["all"]
        R["check_vs_06d"] = {k: [mine[k], ref[k]] for k in ("bits_per_byte_excl_first_token", "bits_per_byte_content", "bits_per_byte_incl_end_of_story")}
        for k, (x, y) in R["check_vs_06d"].items():
            assert MINUS or abs(x - y) < 2e-5, (k, x, y)
    else:                                                   # checkpoint of an unfinished run (saved every 1,000 steps)
        R["check_vs_06d"] = None
    R["seconds"] = time.time() - t0
    sfx = "_idxminus" if MINUS else ""
    np.savez(os.path.join(pc.P0, f"tok_{NAME}{sfx}.npz"),
             **{f"{k}_{s}": O[s][i].astype(np.float32) for s in O for i, k in enumerate(("lp", "exact_ok", "head_ok", "in_sl", "p_esc", "need_tail"))})
    out = f"exp06clean_ts_{NAME}{sfx}.json"
print(json.dumps(R, indent=1), flush=True)
json.dump(R, open(os.path.join(ROOT, "results", out), "w"), indent=1)
