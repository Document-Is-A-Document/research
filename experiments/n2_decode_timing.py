"""Task n2: single-stream decoding time of the sparse-stream model (implementations/sparse_stream_infer.py: every
matrix product a sum of weight rows; float32 rows and int8 rows) against dense two-level models in the fast engine
(implementations/tiny_infer_fast.py), ALL IN ONE PROCESS, interleaved, one thread.

  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 .venv/bin/python experiments/n2_decode_timing.py OUT "machine label" NAME [NAME ...] [reps=3 nseq=50]
  NAME: a run of experiments/n2_train.py (results/n2_NAME.json + data/ckpt/n2_NAME.pt), dense or sparse arm.
Out: results/n2_decode_timing_OUT.json; for every sparse NAME also data/ckpt/n2_NAME_int8.pt (the float32 weights the
     int8 engine corresponds to: evaluate with n2_train.py NAME_int8 <same arguments> eval_only=1).
Protocol (as experiments/06e, w7): greedy, batch 1, one thread, a 16-token prompt (the separator and the first 15
tokens of an evaluation story), 100 new tokens, the first NSEQ evaluation stories of >= 40 tokens. Each cell is
timed REPS times, the cells in alternation; best and median are stored. "us per new token" = wall time /
(sequences x 100): it includes the 15 prompt positions, as everywhere in the repository. "core only": the core
alone on the same 116-token sequences, per position. Run with nothing else on the machine.
"""
import json, os, sys, time
import numpy as np
import torch
from numba import njit
from tokenizers import Tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tiny_infer as ti  # noqa: E402
import tiny_infer_fast as tf  # noqa: E402
import tinystories_common as tc  # noqa: E402
import sparse_stream_lm as ssl  # noqa: E402
import sparse_stream_infer as SI  # noqa: E402
from escape_lm import Head  # noqa: E402

OUT, machine = sys.argv[1], sys.argv[2]
names = [a for a in sys.argv[3:] if "=" not in a]
opts = dict(a.split("=", 1) for a in sys.argv[3:] if "=" in a)
REPS, NSEQ = int(opts.get("reps", 3)), int(opts.get("nseq", 50))
torch.set_num_threads(1)
inf = tc.info()
V, SEP = inf["vocab"], inf["sep_id"]
tk = Tokenizer.from_file(os.path.join(ROOT, "data", "tok", "ts_bpe8k_tokenizer.json"))
ev = tc.load_eval().astype(np.int64)
story_starts = np.flatnonzero(ev[:-1] == SEP)
PROMPT, NEW = 16, 100
starts = [int(s) for s, e in zip(story_starts, list(story_starts[1:]) + [len(ev)]) if e - s >= 40][:NSEQ]
IDX = tc.cached_index(200000000, V)
E = tf.prepare_index_escape(*IDX)
R = {"machine": machine, "threads": 1, "prompt_tokens": PROMPT, "new_tokens": NEW, "sequences": NSEQ, "reps": REPS,
     "transparent_hugepage": open("/sys/kernel/mm/transparent_hugepage/enabled").read().strip(), "models": {}, "cells": {}}
cells = {}          # label -> function(prompt) -> (tokens, tails)
core_cells = {}     # label -> function(sequence) -> None
models = {}


def text_bytes(toks):
    return len(tk.decode([int(t) for t in toks], skip_special_tokens=False).encode("utf-8"))


for name in names:
    meta = json.load(open(os.path.join(ROOT, "results", f"n2_{name}.json")))
    A = meta["args"]
    m = int(A["m"])
    state = torch.load(os.path.join(ROOT, "data", "ckpt", f"n2_{name}.pt"), map_location="cpu")
    info = {"arm": A["arm"], "d": int(A["d"]), "L": int(A["L"]), "m": m, "madds_per_token_core": meta["madds_per_token_core"],
            "core_params": meta["core_params"], "total_params": meta["total_trainable_params"],
            "eval_bits_per_byte_excl_first_token": meta.get("eval", {}).get("bits_per_byte_excl_first_token"),
            "eval_tail_rate_teacher_forced": meta.get("eval", {}).get("frac_positions_greedy_needs_tail")}
    if A["arm"] == "dense":
        W, heads, ew, eb, a, off = ti.load_escape(state)
        FW = tf.prepare(W); SC = tf.prepare_screen(FW[0])
        info["weight_bytes_float32"] = int(sum(x.nbytes for x in W))
        mk = lambda mode, sc, FW=FW, heads=heads, ew=ew, eb=eb, a=a, off=off, m=m: (
            lambda p: tf.generate_escape_fast(p, NEW, m, mode, *FW, heads, ew, eb, a, off, *E, *sc)[:2])
        cells[f"{name}|dense fast engine|exact greedy (int8-screened tail)"] = mk(0, SC)
        cells[f"{name}|dense fast engine|exact greedy (float32 tail)"] = mk(0, tf.NO_SCREEN)
        cells[f"{name}|dense fast engine|tail at every token (int8-screened)"] = mk(1, SC)
        cells[f"{name}|dense fast engine|head only (approximate)"] = mk(2, SC)
        core_cells[f"{name}|dense fast engine|core only"] = (lambda s, FW=FW, heads=heads: tf.hidden_states_fast(s, *FW, heads))
    else:
        kw = dict(H=int(A["H"]), da=int(A["da"]), strict=bool(int(A["strict"])), pos_std=float(A["pos_std"]),
                  mix_affine=bool(int(A.get("mix_affine", 0))), out_bias=bool(int(A.get("out_bias", 0))),
                  relb_scale=float(A.get("relb_scale", 1.0)))
        for nm in ("dff", "kh", "ka", "kf"):
            if int(A.get(nm, 0)):
                kw[nm] = int(A[nm])
        model = ssl.SparseHead(V, int(A["d"]), int(A["L"]), int(A["T"]), m, IDX, int(A["k"]), bool(int(A["prior"])), head=A["head"],
                               de=int(A.get("de", 128)), **kw)
        model.load_state_dict(state); model.eval()
        models[name] = model
        Wf = SI.load_sparse(model); Wq = SI.load_sparse(model, quant="int8")
        torch.save(SI.dequantised_state(model), os.path.join(ROOT, "data", "ckpt", f"n2_{name}_int8.pt"))
        c = model.core
        info.update(k=c.k, ka_per_head=c.ka, kh=c.kh, kf_final_read=c.kf, dff=c.dff, strict=c.strict,
                    weight_bytes_float32=SI.weight_bytes(Wf), weight_bytes_int8_rows=SI.weight_bytes(Wq),
                    rows_gathered_per_token_core=c.L * (c.k + c.H * c.ka + c.k + c.kh),
                    bytes_of_rows_read_per_token_core_float32=4 * c.madds_per_token(),
                    bytes_of_rows_read_per_token_core_int8=c.madds_per_token())
        gen, SCs = SI.generator_of(model), SI.screen_of(model)            # heads with a dense tail use the int8 screen
        mk = lambda mode, W, m=m, n_new=NEW, gen=gen, SCs=SCs: (lambda p: gen(p, n_new, m, mode, *W, *E, *SCs))
        cells[f"{name}|sparse engine, float32 rows|exact greedy"] = mk(0, Wf)
        cells[f"{name}|sparse engine, float32 rows|tail at every token"] = mk(1, Wf)
        cells[f"{name}|sparse engine, float32 rows|head only (approximate)"] = mk(2, Wf)
        cells[f"{name}|sparse engine, int8 rows|exact greedy"] = mk(0, Wq)
        cells[f"{name}|sparse engine, int8 rows|head only (approximate)"] = mk(2, Wq)
        core_cells[f"{name}|sparse engine, float32 rows|core only"] = mk(3, Wf, n_new=0)      # whole sequence as prompt
        core_cells[f"{name}|sparse engine, int8 rows|core only"] = mk(3, Wq, n_new=0)
    R["models"][name] = info

prompts = [ev[s:s + PROMPT] for s in starts]
for fn in cells.values():                                             # compile
    fn(prompts[0])
times = {c: [] for c in cells}
outs = {}
for rep in range(REPS):
    for label, fn in cells.items():
        t0 = time.perf_counter()
        res = [fn(p) for p in prompts]
        times[label].append(time.perf_counter() - t0)
        outs[label] = res
seqs = {}                                                             # core-only cells run on that model's own exact-greedy output
for label in core_cells:
    name = label.split("|")[0]
    key = [c for c in cells if c.startswith(name + "|") and "exact greedy" in c][0]
    seqs[label] = [np.ascontiguousarray(r[0]) for r in outs[key]]
    core_cells[label](seqs[label][0])
ctimes = {c: [] for c in core_cells}
for rep in range(REPS):
    for label, fn in core_cells.items():
        t0 = time.perf_counter()
        for s in seqs[label]:
            fn(s)
        ctimes[label].append(time.perf_counter() - t0)
for label in cells:
    ts = times[label]; res = outs[label]
    nb = sum(text_bytes(r[0][PROMPT:]) for r in res)
    R["cells"][label] = {"seconds_all_reps": ts, "us_per_new_token_best": 1e6 * min(ts) / (NSEQ * NEW),
                         "us_per_new_token_median": 1e6 * float(np.median(ts)) / (NSEQ * NEW),
                         "new_tokens_per_s_best": NSEQ * NEW / min(ts), "generated_utf8_bytes": nb,
                         "generated_bytes_per_s_best": nb / min(ts),
                         "tail_evaluations_per_new_token": sum(int(r[1]) for r in res) / (NSEQ * NEW)}
    print(label, {k: round(v, 2) for k, v in R["cells"][label].items() if not isinstance(v, list)}, flush=True)
for label in core_cells:
    ts = ctimes[label]
    npos = NSEQ * (PROMPT + NEW - 1) if "sparse" in label else NSEQ * (PROMPT + NEW)
    R["cells"][label] = {"seconds_all_reps": ts, "positions": npos, "us_per_position_best": 1e6 * min(ts) / npos,
                         "us_per_position_median": 1e6 * float(np.median(ts)) / npos}
    print(label, {k: round(v, 2) for k, v in R["cells"][label].items() if not isinstance(v, list)}, flush=True)
try:                                                                  # are the weights on transparent huge pages?
    roll = dict(l.split(":") for l in open("/proc/self/smaps_rollup").read().split("\n")[1:] if ":" in l)
    R["process_memory"] = {"Rss_kB": int(roll["Rss"].split()[0]), "AnonHugePages_kB": int(roll["AnonHugePages"].split()[0])}
    print("memory", R["process_memory"], flush=True)
except Exception as ex:
    R["process_memory"] = {"error": str(ex)}
# ---- correctness on the real models
R["checks"] = {}
for name in names:
    ck = {}
    ex = [c for c in cells if c.startswith(name + "|") and "exact greedy" in c]
    al = [c for c in cells if c.startswith(name + "|") and "tail at every token" in c]
    ho = [c for c in cells if c.startswith(name + "|") and "head only" in c]
    same = lambda a, b: bool(all((x[0] == y[0]).all() for x, y in zip(outs[a], outs[b])))
    frac = lambda a, b: float(np.mean([(x[0] == y[0]).all() for x, y in zip(outs[a], outs[b])]))
    tokfrac = lambda a, b: float(np.mean([(x[0][PROMPT:] == y[0][PROMPT:]).mean() for x, y in zip(outs[a], outs[b])]))
    ck["exact_greedy_equals_tail_at_every_token"] = same(ex[0], al[0])
    ck["head_only_sequences_identical_to_exact"] = frac(ho[0], ex[0])
    if len(ex) > 1:
        tag = "int8_rows_vs_float32_rows" if name in models else "float32_tail_vs_int8_screened_tail"
        ck[tag + "_sequences_identical"] = frac(ex[0], ex[1])
        ck[tag + "_tokens_identical_positionwise"] = tokfrac(ex[0], ex[1])
    if name in models:                                               # the engine against the PyTorch model, 3 prompts
        model = models[name]; agree = []
        for p, r in list(zip(prompts, outs[ex[0]]))[:3]:
            ref = list(p)
            with torch.no_grad():
                for _ in range(NEW):
                    xx = torch.tensor([ref]); ref.append(int(model.logp(xx, torch.zeros_like(xx))[4][0, -1]))
            agree.append(bool((np.asarray(ref) == r[0]).all()))
        ck["float32_engine_equals_pytorch_exact_greedy_first_3_prompts"] = agree
    ck["sample"] = tk.decode([int(t) for t in outs[ex[0]][0][0][:PROMPT]]) + " || " + tk.decode([int(t) for t in outs[ex[0]][0][0][PROMPT:]])
    R["checks"][name] = ck
    print(name, ck, flush=True)


# ---- micro-benchmarks of the sparse engine's primitives (random data of the right shapes; ns per call)
@njit
def _bench_rows(W, idx, val, y, reps):
    K = idx.shape[1]
    for r in range(reps):
        for i in range(y.shape[0]):
            y[i] = np.float32(0.0)
        ssl._axpy_rows(W, idx[r % idx.shape[0]], val[r % idx.shape[0]], K, y)
    return y[0]


@njit
def _bench_topk(X, k, reps):
    D = X.shape[1]
    oi = np.empty(k, dtype=np.int32); ov = np.empty(k, dtype=np.float32)
    wk = np.empty(D, dtype=np.float32); cv = np.empty(D, dtype=np.float32); ci = np.empty(D, dtype=np.int32)
    fl = np.empty(D, dtype=np.uint8); hint = np.full(1, np.nan, dtype=np.float32)
    s = 0
    for r in range(reps):
        ssl._topk(X[r % X.shape[0]], D, k, oi, ov, wk, ci, cv, fl, hint)
        s += oi[0]
    return s


@njit
def _bench_read(X, w, b, k, reps):
    D = X.shape[1]
    oi = np.empty(k, dtype=np.int32); ov = np.empty(k, dtype=np.float32); sc = np.empty(D, dtype=np.float32)
    wk = np.empty(D, dtype=np.float32); cv = np.empty(D, dtype=np.float32); ci = np.empty(D, dtype=np.int32)
    fl = np.empty(D, dtype=np.uint8); hint = np.full(1, np.nan, dtype=np.float32)
    s = 0
    for r in range(reps):
        ssl._read_one(X[r % X.shape[0]], w, b, k, sc, wk, ci, cv, fl, hint, oi, ov)
        s += oi[0]
    return s


@njit
def _bench_mix(idx, val, p, n, D, reps):
    abuf = np.empty(D, dtype=np.float32)
    s = np.float32(0.0)
    for r in range(reps):
        ssl._mix(abuf, idx, val, 0, n, p, idx.shape[1])
        s += abuf[0]
    return s


@njit
def _bench_cand(EC, fi, fv, cand, reps):
    kf, m = fi.shape[1], cand.shape[1]
    zc = np.empty(m, dtype=np.float32)
    s = np.float32(0.0)
    for r in range(reps):
        ssl._cand_scores_v(EC, fi[r % fi.shape[0]], fv[r % fi.shape[0]], kf, cand[r % cand.shape[0]], m, zc)
        s += zc[0]
    return s


def bench(fn, *a, reps=2000):
    fn(*a, 2)
    best = 1e9
    for _ in range(3):
        t0 = time.perf_counter(); fn(*a, reps); best = min(best, (time.perf_counter() - t0) / reps)
    return 1e9 * best


R["primitives_ns"] = {}
rng = np.random.default_rng(0)
for name, model in models.items():
    c = model.core
    d, k, ka, kh, dff, H, da = c.d, c.k, c.ka, c.kh, c.dff, c.H, c.da
    Wf = SI.load_sparse(model); Wq = SI.load_sparse(model, quant="int8")
    P = {}
    X = rng.standard_normal((8, d)).astype(np.float32); U = rng.standard_normal((8, dff)).astype(np.float32)
    Am = np.maximum(rng.standard_normal((8, d)), 0).astype(np.float32) * (rng.random((8, d)) < 0.2)
    P["read: LayerNorm + top-k over d (x(2L+1) per token)"] = bench(_bench_read, X, np.ones(d, np.float32), np.zeros(d, np.float32), k)
    P["top-ka over d on a mixture with 80% zeros (xH*L)"] = bench(_bench_topk, Am.astype(np.float32), ka)
    P["top-kh over dff (xL)"] = bench(_bench_topk, U, kh)
    n_ctx = (PROMPT + NEW) // 2
    P[f"mix: {n_ctx} cached reads of k units scattered into d (xH*L)"] = bench(
        _bench_mix, rng.integers(0, d, (n_ctx, k)).astype(np.int32), rng.random((n_ctx, k)).astype(np.float32),
        rng.random(n_ctx).astype(np.float32), n_ctx, d)
    for tag, W in (("float32", Wf), ("int8", Wq)):
        Wqk, Wo, W1, W2, ET = W[10][0], W[15][0], W[19][0], W[22][0], W[SI.N_CORE]
        Wout = None if model.head == "direct" else W[SI.N_CORE + (0 if model.head == "lowrank" else 7)]
        r_ = lambda rows, K: (rng.integers(0, rows, (512, K)).astype(np.int32), rng.random((512, K)).astype(np.float32))
        P[f"rows {tag}: k={k} rows of 2*da={2 * da} (queries, keys; xL)"] = bench(_bench_rows, Wqk, *r_(d, k), np.zeros(2 * da, np.float32))
        P[f"rows {tag}: H*ka={H * ka} rows of d={d} (attention output; xL)"] = bench(_bench_rows, Wo, *r_(H * d, H * ka), np.zeros(d, np.float32))
        P[f"rows {tag}: k={k} rows of dff={dff} (feed-forward in; xL)"] = bench(_bench_rows, W1, *r_(d, k), np.zeros(dff, np.float32))
        P[f"rows {tag}: kh={kh} rows of d={d} (feed-forward out; xL)"] = bench(_bench_rows, W2, *r_(dff, kh), np.zeros(d, np.float32))
        if model.head == "direct":
            P[f"rows {tag}: kf={c.kf} rows of V={V} (tail, only when the escape can win)"] = bench(_bench_rows, ET, *r_(d, c.kf), np.zeros(V, np.float32), reps=500)
        else:
            P[f"rows {tag}: kf={c.kf} rows of de={Wout.shape[1]} (output projection, only when the escape can win)"] = bench(
                _bench_rows, Wout, *r_(d, c.kf), np.zeros(Wout.shape[1], np.float32))
        if model.head == "hybrid":
            fi_ = np.sort(np.stack([rng.permutation(d)[:c.kf] for _ in range(256)]), 1).astype(np.int32)
            P[f"candidates {tag}: m={m} rows of the candidate matrix read at kf={c.kf} units ({m * c.kf} scalar reads)"] = bench(
                _bench_cand, ET, fi_, rng.random((256, c.kf)).astype(np.float32), rng.integers(0, V, (256, m)).astype(np.int64))
    R["primitives_ns"][name] = P
    for kk, vv in P.items():
        print(f"   {vv:10.0f} ns  {kk}", flush=True)
json.dump(R, open(os.path.join(ROOT, "results", f"n2_decode_timing_{OUT}.json"), "w"), indent=1)
