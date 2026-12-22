"""EXP-N3 (worker n3): single-thread greedy decoding speed, all models in ONE process, interleaved rounds.

  python experiments/n3_timing.py OUT dense=<04e ckpt> base=<04g ckpt> runs=NAME1,NAME2 onecore=NAME3 rounds=9 nseq=100 machine=...
     dense   full-softmax model of the same core (experiments/04e_core_memory.py checkpoint): the equal-vocabulary baseline
     base    the two-level baseline (experiments/04g_escape_softmax.py checkpoint), reference engine
     runs    n3_train.py runs (results/n3_<NAME>.json + data/ckpt/n3_<NAME>.pt); neural-key runs decode with TWO
             cores per token (the frozen key core and the retrained core)
     onecore n3 runs whose core is the frozen key core itself: decoded with ONE core per token (key_mode 2)
Configurations per two-level model: exact greedy (tail only when a tail token could win), head-only (approximate:
the tail is never evaluated). Greedy, KV cache, `new` tokens after a `prompt`-token prompt from the test split.
Every round times every configuration once, in a fixed order; reported: best and median over rounds, the ratio to the
baseline in the same rounds, process CPU time / wall time (must be ~1: one thread).
Out: results/n3_timing_<OUT>.json.  Timings are of the machine this runs on (cloud CPU child container: NOT target hardware).
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"
import json, sys, time  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tiny_infer as ti  # noqa: E402
import tiny_infer_keyed as tk  # noqa: E402
from escape_keyed_lm import KeyedHead, NeuralKeyFn, CatKeyFn  # noqa: E402
from n3_common import load_ckpt, load_head_state, load_literal_index, load_source, load_tokens, tok_info  # noqa: E402

torch.set_num_threads(1)
OUT = sys.argv[1]
A = dict(dense="", base="", runs="", onecore="", rounds=9, nseq=100, prompt=16, new=112, machine="unlabelled", index_frac=0.8)
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(float(v)) if isinstance(A[k], (int, float)) else v
info = tok_info(); V = info["vocab"]
test = load_tokens()[2].astype(np.int64)
PROMPT, NEW, NSEQ = int(A["prompt"]), int(A["new"]), int(A["nseq"])
starts = np.random.default_rng(0).integers(0, len(test) - 200, NSEQ)
IDX = load_literal_index(A["index_frac"])
configs = {}        # name -> callable(prompt) -> (tokens, tails)
SRC = {}
meta = {}


def madds_core(d, L):
    return L * 12 * d * d


if A["dense"]:
    W, heads = ti.load(load_ckpt(A["dense"]))
    e = np.zeros(1, dtype=np.uint64); z = np.zeros(1, dtype=np.int32)
    configs["dense_full_softmax"] = lambda p, W=W, heads=heads: (ti.generate(p, NEW, 0, *W, heads, e, z, e, z, e, z, z), NEW)
    d_, L_ = W[0].shape[1], W[4].shape[0]
    meta["dense_full_softmax"] = {"ckpt": A["dense"], "madds_per_token": madds_core(d_, L_) + V * d_, "cores_per_token": 1}
if A["base"]:
    Wb, hb, ew, eb, a, off = ti.load_escape(load_ckpt(A["base"]))
    for cname, mode in (("base_two_level_exact", 0), ("base_two_level_head_only", 2), ("base_two_level_always_tail", 1)):
        configs[cname] = lambda p, mode=mode: ti.generate_escape(p, NEW, 64, mode, *Wb, hb, ew, eb, a, off, *IDX)
        meta[cname] = {"ckpt": A["base"], "cores_per_token": 1}
for group, key_mode in (("runs", None), ("onecore", 2)):
    for name in [n for n in A[group].split(",") if n]:
        R = json.load(open(os.path.join(ROOT, "results", f"n3_{name}.json")))
        a_ = R["args"]
        assert float(a_["index_frac"]) == float(A["index_frac"])
        if a_["src"] not in SRC:                          # a source used by several runs is loaded once
            SRC[a_["src"]] = load_source(a_["src"], a_["index_frac"])
        keyfn, XL, metas = SRC[a_["src"]]
        model = KeyedHead(V, int(a_["d"]), int(a_["L"]), int(a_["T"]), int(a_["m"]), IDX, XL, keyfn, c=int(a_["c"]) if a_["src"] else 0, R=int(a_["R"]),
                          min_count=int(a_.get("minc", 1)), min_share=float(a_.get("minshare", 0.0)), untie=bool(int(a_.get("untie", 0))))
        load_head_state(model, f"n3_{name}.pt"); model.eval()
        args = tk.engine_args(model, key_mode)
        c_, R_, m_ = model.c, model.R, model.m
        lc_, ls_ = np.float32(model.min_lc), np.float32(model.min_ls)
        fns = [] if keyfn is None else (keyfn.fns if isinstance(keyfn, CatKeyFn) else [keyfn])
        nk = [f for f in fns if isinstance(f, NeuralKeyFn)]
        d_, L_ = int(a_["d"]), int(a_["L"])
        extra = 0
        if nk:
            extra = nk[0].pq.madds() + (0 if key_mode == 2 else madds_core(nk[0].km.d, nk[0].km.L))
        for cname, mode in ((f"{name}_exact", 0), (f"{name}_head_only", 2)):
            configs[cname] = lambda p, mode=mode, args=args, c_=c_, R_=R_, m_=m_, lc_=lc_, ls_=ls_: tk.generate_keyed(p, NEW, m_, c_, R_, lc_, ls_, mode, *args)
            meta[cname] = {"run": name, "src": a_["src"], "c": c_, "cores_per_token": (2 if (nk and key_mode != 2) else 1),
                           "test_bits_per_token": R.get("test", {}).get("bits_per_token"),
                           "madds_per_token_without_tail": madds_core(d_, L_) + extra + (m_ + 1) * d_,
                           "key_assignment_madds": nk[0].pq.madds() if nk else 0,
                           "keyed_lists_bytes": int(sum(x.nbytes for x in XL)) if XL is not None else 0}

names = list(configs)
print("configurations:", names, flush=True)
for n in names:                                         # compile / warm up
    configs[n](test[:PROMPT])
times = {n: [] for n in names}; cpu = {n: [] for n in names}; tails = {n: 0 for n in names}; outs = {}
for r in range(int(A["rounds"])):
    for n in names:
        c0 = time.process_time(); t0 = time.perf_counter()
        res = [configs[n](test[s:s + PROMPT]) for s in starts]
        times[n].append(time.perf_counter() - t0); cpu[n].append(time.process_time() - c0)
        if r == 0:
            outs[n] = [x[0] for x in res]; tails[n] = sum(x[1] for x in res)
    print("round", r, {n: round(NSEQ * NEW / times[n][-1]) for n in names}, flush=True)
bpt = info["splits"]["test"]["bytes_per_token"]
Rr = {"name": OUT, "machine": A["machine"], "args": A, "threads_env": {v: os.environ[v] for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS")},
      "prompt_tokens": PROMPT, "new_tokens": NEW, "sequences": NSEQ, "rounds": int(A["rounds"]), "bytes_per_token_test": bpt,
      "literal_index_bytes": int(sum(x.nbytes for x in IDX)), "configs": {}}
ref = "base_two_level_exact" if "base_two_level_exact" in times else names[0]
for n in names:
    t = np.array(times[n])
    row = dict(meta[n])
    row.update({"tok_per_s_best": NSEQ * NEW / t.min(), "tok_per_s_median": NSEQ * NEW / np.median(t),
                "tok_per_s_all_rounds": [NSEQ * NEW / x for x in t], "us_per_token_median": 1e6 * np.median(t) / (NSEQ * NEW),
                "cpu_over_wall": float(np.sum(cpu[n]) / np.sum(t)),
                "tail_evaluations_per_new_token": tails[n] / (NSEQ * NEW),
                f"ratio_to_{ref}_median_of_per_round_ratios": float(np.median(np.array(times[ref]) / t))})
    Rr["configs"][n] = row
for n in names:                                         # exactness cross-checks on the emitted tokens
    if n.endswith("_head_only"):
        ex = n[:-len("_head_only")] + "_exact"
        Rr["configs"][n]["sequences_identical_to_exact"] = float(np.mean([(x == y).all() for x, y in zip(outs[n], outs[ex])]))
if "base_two_level_always_tail" in outs:
    Rr["base_exact_equals_always_tail"] = bool(all((x == y).all() for x, y in zip(outs["base_two_level_exact"], outs["base_two_level_always_tail"])))
if "base_s0_exact" in outs and "base_two_level_exact" in outs:                    # same weights through both engines
    Rr["keyed_engine_emits_reference_engine_tokens_on_baseline"] = bool(all((x == y).all() for x, y in zip(outs["base_s0_exact"], outs["base_two_level_exact"])))
# ---- cost of the lookups alone (no network): candidate + feature construction per position, one thread ---------------
from keyed_index import batch_keyed_shortlists, no_levels  # noqa: E402
X = np.stack([test[s:s + 128] for s in range(0, 128 * 200, 128)])                 # 200 windows = 25,600 positions


def lookup_us(qk, c, XL):
    batch_keyed_shortlists(X[:2], qk[:2], 64, c, 64, V, *IDX, *XL)               # compile
    best = 1e9
    for _ in range(5):
        t0 = time.perf_counter()
        batch_keyed_shortlists(X, qk, 64, c, 64, V, *IDX, *XL)
        best = min(best, time.perf_counter() - t0)
    return 1e6 * best / X.size


Rr["lookup_us_per_position"] = {"what": "candidate and feature construction only (binary searches + list rows), best of 5 passes over 25,600 test positions, one thread; "
                                        "the key itself (pattern hash or network + quantiser) is not included",
                                "literal_index_only": lookup_us(np.zeros(X.shape + (0,), dtype=np.uint64), 0, no_levels())}
for sid, (keyfn, XL, metas) in SRC.items():
    if keyfn is None:
        continue
    qk = keyfn.batch(X)
    Rr["lookup_us_per_position"][f"{sid}_c16"] = lookup_us(qk, 16, XL)
    Rr["lookup_us_per_position"][f"{sid}_c0_features_only"] = lookup_us(qk, 0, XL)
print("lookup microseconds per position:", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in Rr["lookup_us_per_position"].items() if k != "what"}, flush=True)
json.dump(Rr, open(os.path.join(ROOT, "results", f"n3_timing_{OUT}.json"), "w"), indent=1)
for n in names:
    c = Rr["configs"][n]
    print(f"{n:44s} best {c['tok_per_s_best']:9.0f} median {c['tok_per_s_median']:9.0f} tok/s  cpu/wall {c['cpu_over_wall']:.2f}  tails/token {c['tail_evaluations_per_new_token']:.3f}", flush=True)
