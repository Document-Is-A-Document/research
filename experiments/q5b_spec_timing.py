"""Task q5, step 2: single-stream decoding speed with 1-4 threads (speculative pipelined decoder), same session,
interleaved, with the token-for-token equality check on every prompt in every round.

  python experiments/q5b_spec_timing.py NAME [set=clean] [pred=NAME0] [rounds=9] [nseq=200] [cpus=0,1,2,3] [ref_rounds=2]
                                         [only=conf,conf,...] [tag=_x] [warm_prompts=2000] [machine=...]
In : data/ckpt/ts_NAME.pt + results/exp06_ts_NAME.json; optionally NAME0 (a two-level model with L=0: the predictor);
     results/tinystories_eval_v1_flags.json (which evaluation stories are verbatim in the train file)
Out: results/q5_spec_timing_NAME[_set-SET][tag].json      (no set suffix for the headline set, clean)

Protocol of 06e: evaluation stories of >= 40 tokens, prompt = separator + 15 tokens, 100 new tokens, exact greedy
(tail on demand), batch 1; the clock runs around the Python loop over the prompts, as in 06e.
PROMPT SETS (DATA CONTAMINATION NOTICE in experiments/tasks/COMMON.md: 602 of the 1,891 evaluation stories are
verbatim in the train file, hence in the n-gram index): set=clean (stories that are not in the train file; the
headline), set=strict (clean, and not sharing the first 120 normalised characters with a train story), set=memorised
(the stories that ARE in the train file; only to show the difference). The first `nseq` DISTINCT prompts of the set
are used, and the training prompts whose continuations fill the learned guess table exclude every evaluation prompt.
Every round runs every configuration once (order rotated); best and median over rounds are reported; the time of
the first 50 prompts is taken inside the same pass. RUN WITH NOTHING ELSE ON THE MACHINE.
Configurations:
  reference        implementations/tiny_infer.py::generate_escape (the engine of 06e; ref_rounds rounds only)
  fast             implementations/tiny_infer_fast.py::generate_escape_fast with the int8 screen (as 05e ran it)
  fast16           the same with the int16 screen (prepare_screen(bits=16)); THE 1-THREAD BASELINE of a speed-up is
                   the faster of fast and fast16 in this session
  spec:<scheme>:<predictor>[:<variant>+<variant>...]   implementations/spec_decode.py; scheme single / chain2-4 /
                   wide3-4 / mixed4 / fork4; predictor index / L0 / L0m8 / self0; variants:
                     gt          guess table (2^18 entries, filled from 1M tokens of TRAINING text before every pass)
                     lt          learned guess table ("last choice"): contexts of 8 / 5 / 3 tokens; filled as gt, then
                                 with the model's own greedy continuations of `warm_prompts` TRAINING prompts; reset to
                                 that state before every pass; while decoding, every committed choice is written in.
                                 lt1 = 3-token contexts only; ltcold = empty at the start of every pass;
                                 ltfrozen = filled as lt but nothing learned while decoding
                     b<n>        the guess table has 2^n entries per row instead of 2^18 (e.g. lt+b14+s16)
                     s16         int16 screen for the tail product
                     serialtail  tail product on the main thread only
                     noprompt    prompt not pipelined
                     headonly    tail never evaluated: NOT exact greedy, timed only to separate the tail's share
                                 (compared with fast:headonly)
Also measured in the same session: the same passes with ONE new token (prompt processing alone; generation-only
speed = difference), the hand-off of one word between two spinning threads, k independent single-thread decoders
at once (what a busy neighbour core costs), and the per-stage times of the 1-thread decoder, from which
spec_sim.simulate predicts every configuration (prediction vs measurement in the output).
CPU-seconds per token = threads x wall time / tokens: every thread of a session spins or works all the time.
"""
import json, os, sys, threading, time
import numpy as np
import torch
from tokenizers import Tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tiny_infer as ti  # noqa: E402
import tiny_infer_fast as tf  # noqa: E402
import tinystories_common as tc  # noqa: E402
import spec_decode as sd  # noqa: E402
import spec_sim as ss  # noqa: E402

NAME = sys.argv[1]
A = dict(pred="", rounds=9, nseq=200, cpus="0,1,2,3", ref_rounds=2, machine="unlabelled", only="", tag="", warm_prompts=2000, set="clean")
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(v)
torch.set_num_threads(1)
T_START = time.time()
CPUS = [int(c) for c in A["cpus"].split(",")]
os.sched_setaffinity(0, {CPUS[0]})
PROMPT, NEW, NSEQ, ROUNDS = 16, 100, int(A["nseq"]), int(A["rounds"])


def load(name):
    meta = json.load(open(os.path.join(ROOT, "results", f"exp06_ts_{name}.json")))
    state = torch.load(os.path.join(ROOT, "data", "ckpt", f"ts_{name}.pt"), map_location="cpu")
    return meta, ti.load_escape(state)


meta, (W, heads, ew, eb, a, off) = load(NAME)
m = int(meta["args"]["m"])
d, L = int(W[0].shape[1]), int(W[4].shape[0])
inf = tc.info()
SEP = inf["sep_id"]
tk = Tokenizer.from_file(os.path.join(ROOT, "data", "tok", "ts_bpe8k_tokenizer.json"))
ev = tc.load_eval().astype(np.int64)
IDX = tc.cached_index(int(meta["index_tokens"]), W[0].shape[0])
FW = tf.prepare(W); E = tf.prepare_index_escape(*IDX); SC = tf.prepare_screen(FW[0])
HD = (ew, np.float32(eb), np.float32(a), off)
flags = json.load(open(os.path.join(ROOT, "results", "tinystories_eval_v1_flags.json")))
SETS, ALL_PROMPTS, SET_INFO = ss.eval_story_sets(ev, SEP, flags, PROMPT)
assert A["set"] in ("clean", "strict", "memorised"), "set= clean | strict | memorised"
starts = SETS[A["set"]][:NSEQ]
NSEQ = len(starts)
prompts = [np.ascontiguousarray(ev[s:s + PROMPT]) for s in starts]
PREDS = {"index": ("index", None), "self0": ("self0", None)}      # name -> (SpecDecoder predictor, pred_m)
own = (FW[0], FW[2], FW[13], FW[14], HD[2], HD[3])
PRED_ARRAYS = {"index": (0, own, 0), "self0": (1, own, 0)}        # name -> (code, arrays, pred_m) for spec_sim
if A["pred"]:
    meta0, (W0, _, _, _, a0, off0) = load(A["pred"])
    pr0 = (W0[0], W0[1], W0[12], W0[13], np.float32(a0), off0)
    PREDS["L0"] = (("model", (W0, a0, off0)), None); PRED_ARRAYS["L0"] = (1, pr0, 0)
    PREDS["L0m8"] = (("model", (W0, a0, off0)), 8); PRED_ARRAYS["L0m8"] = (1, pr0, 8)

# ---------------------------------------------------------------------------------------------- configurations
CONF = ["fast", "fast16", "fast:headonly", "spec:single:index:s16", "spec:single:index"]
for sch in ("chain2", "chain3", "chain4", "wide3", "wide4", "mixed4", "fork4"):
    CONF.append(f"spec:{sch}:index:gt+s16")
for sch in ("chain2", "chain3", "chain4", "mixed4", "wide4", "fork4"):
    CONF.append(f"spec:{sch}:index:lt+s16")
CONF += ["spec:chain4:index:lt1+s16", "spec:chain4:index:ltcold+s16", "spec:chain4:index:ltfrozen+s16"]
CONF += ["spec:chain4:index:s16", "spec:chain2:index:s16", "spec:chain4:index:gt"]
if "L0" in PREDS:
    for sch in ("chain2", "chain3", "chain4", "mixed4"):
        CONF.append(f"spec:{sch}:L0m8:gt+s16")
    CONF += ["spec:chain4:L0:gt+s16", "spec:chain4:L0m8:s16"]
CONF += ["spec:chain4:self0:gt+s16", "spec:chain4:index:gt+s16+serialtail", "spec:chain2:index:gt+s16+serialtail",
         "spec:chain4:index:gt+s16+noprompt", "spec:chain4:index:gt+headonly", "spec:chain2:index:gt+headonly",
         "spec:chain4:index:lt+headonly", "spec:single:index:headonly"]
if A["only"]:
    keep = A["only"].split(",")
    CONF = ([c for c in CONF if c in keep or c in ("fast", "fast16", "fast:headonly", "spec:single:index:s16", "spec:single:index:headonly")]
            + [c for c in keep if c not in CONF])            # names outside the standard list (e.g. table-size variants) are added
GT_BITS, GT_WARM = 18, 1_000_000
_train = np.load(os.path.join(ROOT, "data", "tok", "ts_bpe8k_train.npy"), mmap_mode="r")
warm_tokens = _train[:GT_WARM].astype(np.int64)
SC16 = tf.prepare_screen(FW[0], 16)
# the model's own greedy continuations of TRAINING prompts (stories of the gradient split, same shape as the timed
# prompts), for the learned guess table; generated here with the fast engine
warm_seqs, WARM_EXCLUDED = [], 0
if any(":lt" in c for c in CONF) and int(A["warm_prompts"]) > 0:
    t_w = time.time()
    wp, WARM_EXCLUDED = ss.training_prompts(_train, int(meta["index_tokens"]), SEP, int(A["warm_prompts"]), ALL_PROMPTS, PROMPT)
    warm_seqs = [tf.generate_escape_fast(p, NEW, m, 0, *FW, heads, *HD, *E, *SC16)[0] for p in wp]
    print("warm material:", len(warm_seqs), "training prompts (", WARM_EXCLUDED, "skipped: equal to an evaluation prompt ),",
          round(time.time() - t_w, 1), "s", flush=True)
DEC = {}
first = None
for name in CONF:
    if name.startswith("spec:"):
        parts = name.split(":")
        sch, pr = parts[1], parts[2]
        var = set(parts[3].split("+")) if len(parts) > 3 else set()
        lt = next((v for v in var if v.startswith("lt")), None)
        bits = next((int(v[1:]) for v in var if v[0] == "b" and v[1:].isdigit()), GT_BITS)       # b14 = a table of 2^14 entries per row
        kw = dict(par_tail="serialtail" not in var, pipeline_prompt="noprompt" not in var, tail_mode=2 if "headonly" in var else 0,
                  guess_bits=bits if ("gt" in var or lt) else 0, screen_bits=16 if "s16" in var else 8,
                  guess_orders=(1 if lt == "lt1" else 3) if lt else 1, learn=bool(lt) and lt != "ltfrozen")
        DEC[name] = sd.SpecDecoder(W, heads, ew, eb, a, off, IDX, m=m, scheme=sch, predictor=PREDS[pr][0], pred_m=PREDS[pr][1],
                                   cpus=CPUS, like=first, **kw)
        first = first or DEC[name]
        if "gt" in var or (lt and lt != "ltcold"):
            DEC[name].warm_guess_table(warm_tokens)
        if lt and lt != "ltcold":
            DEC[name].learn_from_sequences(warm_seqs, PROMPT)


def run_fast(mode, n_new, sc=SC):
    return lambda p: tf.generate_escape_fast(p, n_new, m, mode, *FW, heads, *HD, *E, *sc)[0]


def timed_pass(fn, plist):
    """seconds for all prompts (one clock around the loop, as 06e), seconds for the first 50, outputs, and the
    seconds of every prompt (clock read between the calls)."""
    outs = []
    marks = np.zeros(len(plist) + 1)
    t0 = time.perf_counter()
    marks[0] = t0
    for i, p in enumerate(plist):
        outs.append(fn(p))
        marks[i + 1] = time.perf_counter()
    return marks[-1] - t0, marks[min(50, len(plist))] - t0, outs, np.diff(marks)


# reference outputs and warm-up (compilation) ----------------------------------------------------------------------
REF = {mode: [run_fast(mode, NEW)(p) for p in prompts] for mode in (0, 2)}
REF1 = {mode: [run_fast(mode, 1)(p) for p in prompts] for mode in (0, 2)}
ti.generate_escape(prompts[0], 4, m, 0, *W, heads, ew, eb, a, off, *IDX)
nbytes = [len(tk.decode([int(t) for t in o[PROMPT:]], skip_special_tokens=False).encode("utf-8")) for o in REF[0]]
NB, NB50 = sum(nbytes), sum(nbytes[:50])
run_fast(0, 4, SC16)(prompts[0])
for dec in DEC.values():
    with dec:
        dec.generate(prompts[0], NEW)
R = {"name": NAME, "machine": A["machine"], "d": d, "L": L, "m": m, "prompt_tokens": PROMPT, "new_tokens": NEW, "sequences": NSEQ,
     "prompt_set": A["set"], "prompt_set_meaning": {"clean": "evaluation stories that are NOT in the train file (dup = 0): the headline set",
                                                    "strict": "clean, and not sharing the first 120 normalised characters with a train story",
                                                    "memorised": "evaluation stories that are verbatim in the train file, hence in the index: "
                                                                 "NOT a result, shown beside the clean numbers only"}[A["set"]],
     "prompt_sets": SET_INFO, "prompts": "the first `sequences` distinct prompts of the set",
     "warm_training_prompts_for_the_learned_guess_table": len(warm_seqs),
     "training_prompts_skipped_because_equal_to_an_evaluation_prompt": WARM_EXCLUDED,
     "rounds": ROUNDS, "cpus": CPUS,
     "predictor_model": A["pred"] or None, "generated_utf8_bytes": NB, "generated_utf8_bytes_first_50": NB50,
     "tsc_hz": sd.tsc_hz(0.2), "have_cldemote": sd.HAVE_CLDEMOTE,
     "note": "cloud CPU child container, not target hardware; shared host: compare only numbers of this file",
     "configs": {}}
out_path = os.path.join(ROOT, "results", f"q5_spec_timing_{NAME}{'' if A['set'] == 'clean' else '_set-' + A['set']}{A['tag']}.json")

# hand-off of one word between two spinning threads ------------------------------------------------------------------
R["handoff_round_trip_ns"] = {"pause": sorted(sd.handoff_ns(200000, True, (CPUS[0], CPUS[1])) for _ in range(5)),
                              "no_pause": sorted(sd.handoff_ns(200000, False, (CPUS[0], CPUS[1])) for _ in range(5))}
print("hand-off round trip ns", R["handoff_round_trip_ns"], flush=True)

# the timed rounds ---------------------------------------------------------------------------------------------------
T = {name: {"t": [], "t50": [], "t1": [], "per": [], "stats": None} for name in CONF}
T["reference"] = {"t": [], "t50": [], "t1": [], "per": [], "stats": None}
mismatch = {name: 0 for name in T}
compared = {name: 0 for name in T}
for rnd in range(ROUNDS):
    order = CONF[rnd % len(CONF):] + CONF[:rnd % len(CONF)]
    if rnd < int(A["ref_rounds"]):
        order = ["reference"] + order
    for name in order:
        mode = 2 if name.endswith("headonly") else 0
        if name == "reference":
            fn = lambda p: ti.generate_escape(p, NEW, m, 0, *W, heads, ew, eb, a, off, *IDX)[0]
            fn1 = lambda p: ti.generate_escape(p, 1, m, 0, *W, heads, ew, eb, a, off, *IDX)[0]
            dt, dt50, outs, per = timed_pass(fn, prompts); dt1, _, outs1, _ = timed_pass(fn1, prompts)
            st = None
        elif name.startswith("fast"):
            sc = SC16 if name == "fast16" else SC
            dt, dt50, outs, per = timed_pass(run_fast(mode, NEW, sc), prompts); dt1, _, outs1, _ = timed_pass(run_fast(mode, 1, sc), prompts)
            st = None
        else:
            dec = DEC[name]
            with dec:
                dec.generate(prompts[0], NEW)                         # threads warm
                dec.reset_stats()
                if dec.cfg[sd.G_GBITS]:
                    dec.reset_guess_table()                           # as filled from training text: nothing learned from these prompts
                dt, dt50, outs, per = timed_pass(lambda p: dec.generate(p, NEW)[0], prompts)
                st = dec.stats()
                dt1, _, outs1, _ = timed_pass(lambda p: dec.generate(p, 1)[0], prompts)
        bad = sum(int(not np.array_equal(x, y)) for x, y in zip(outs, REF[mode])) + sum(int(not np.array_equal(x, y)) for x, y in zip(outs1, REF1[mode]))
        mismatch[name] += bad; compared[name] += 2 * len(prompts)
        if not T[name]["t"] or dt < min(T[name]["t"]):
            T[name]["stats"] = st
        T[name]["t"].append(dt); T[name]["t50"].append(dt50); T[name]["t1"].append(dt1); T[name]["per"].append(per)
    print("round", rnd, {n: round(NSEQ * NEW / T[n]["t"][-1]) for n in ("fast", "fast16", "spec:single:index:s16", "spec:chain2:index:gt+s16", "spec:chain4:index:gt+s16", "spec:chain4:index:lt+s16") if n in T and T[n]["t"]}, flush=True)


def floor(v):
    """sum over the prompts of the fastest round of each prompt: the least disturbed estimate on a shared host."""
    return float(np.min(np.stack(v["per"]), axis=0).sum())


base_name = "fast" if min(T["fast"]["t"]) <= min(T["fast16"]["t"]) else "fast16"
base = T[base_name]
R["baseline_1_thread"] = base_name
for name, v in T.items():
    if not v["t"]:
        continue
    tb, tmed, t50, t1 = min(v["t"]), float(np.median(v["t"])), min(v["t50"]), min(v["t1"])
    threads = DEC[name].n if name in DEC else 1
    ref = T["fast:headonly"] if name.endswith("headonly") else base
    row = {"threads": threads, "seconds_best": tb, "seconds_median": tmed, "seconds_all_rounds": v["t"],
           "seconds_sum_of_per_prompt_minima": floor(v),
           "new_tokens_per_s_best": NSEQ * NEW / tb, "new_tokens_per_s_median": NSEQ * NEW / tmed,
           "new_tokens_per_s_per_prompt_minima": NSEQ * NEW / floor(v),
           "generated_bytes_per_s_best": NB / tb, "generated_bytes_per_s_median": NB / tmed,
           "first_50_prompts": {"new_tokens_per_s_best": 50 * NEW / t50, "generated_bytes_per_s_best": NB50 / t50},
           "us_per_new_token_best": tb / (NSEQ * NEW) * 1e6,
           "speedup_vs_baseline_best": min(ref["t"]) / tb, "speedup_vs_baseline_median": float(np.median(ref["t"])) / tmed,
           "speedup_vs_baseline_per_prompt_minima": floor(ref) / floor(v),
           "cpu_seconds_per_token_best": threads * tb / (NSEQ * NEW),
           "cpu_per_token_relative_to_baseline": threads * tb / min(ref["t"]),
           "prompt_only_seconds_best": t1, "us_per_prompt_position_best": t1 / (NSEQ * PROMPT) * 1e6,
           "generation_only_new_tokens_per_s": NSEQ * (NEW - 1) / (tb - t1),
           "generation_only_speedup_vs_baseline": (min(ref["t"]) - min(ref["t1"])) / (tb - t1),
           "sequences_compared_with_fast_engine": compared[name], "sequences_different": mismatch[name],
           "baseline": "fast:headonly" if name.endswith("headonly") else base_name}
    if v["stats"] is not None:
        st = v["stats"]
        row["stats_of_best_round"] = st
        row["positions_per_cycle"] = st["positions_per_cycle"]
        row["useful_fraction_of_started_steps"] = st["useful_fraction_of_started_steps"]
        gh = sum(x["guess_table_hits"] for x in st["slots"]); gm = sum(x["guess_table_misses"] for x in st["slots"])
        row["guess_table_hit_rate"] = gh / (gh + gm) if gh + gm else None
    R["configs"][name] = row
R["all_outputs_identical_to_fast_engine"] = bool(all(v == 0 for v in mismatch.values()))
print("outputs identical:", R["all_outputs_identical_to_fast_engine"], flush=True)

# k independent single-thread decoders at once: what busy neighbour cores cost ----------------------------------------
ind = {}
sdecs = [sd.SpecDecoder(W, heads, ew, eb, a, off, IDX, m=m, scheme="single", like=first, screen_bits=16) for _ in CPUS]
for dd in sdecs:
    dd.generate(prompts[0], NEW)
for k in range(1, len(CPUS) + 1):
    best = None
    for rep in range(3):
        res = [0.0] * k

        def job(i):
            os.sched_setaffinity(0, {CPUS[i]})
            barrier.wait()
            t0 = time.perf_counter()
            for p in prompts:
                sdecs[i].generate(p, NEW)
            res[i] = time.perf_counter() - t0
        barrier = threading.Barrier(k)
        ths = [threading.Thread(target=job, args=(i,)) for i in range(k)]
        [t.start() for t in ths]; [t.join() for t in ths]
        if best is None or sum(res) < sum(best):
            best = list(res)
    ind[str(k)] = {"seconds_per_decoder": best, "new_tokens_per_s_per_decoder": [NSEQ * NEW / x for x in best]}
os.sched_setaffinity(0, {CPUS[0]})
one = ind["1"]["seconds_per_decoder"][0]
for k in ind:
    ind[k]["slowdown_vs_one_decoder_alone"] = float(np.mean(ind[k]["seconds_per_decoder"]) / one)
R["independent_single_thread_decoders_at_once"] = ind
print("independent decoders:", {k: round(v["slowdown_vs_one_decoder_alone"], 3) for k, v in ind.items()}, flush=True)

# per-stage times of the 1-thread decoder, and the model's prediction for every configuration --------------------------
s1 = R["configs"]["spec:single:index:s16"]["stats_of_best_round"]
sl = s1["slots"][0]
npos = s1["positions_committed"]
ngen = NSEQ * NEW
stage = {"look": sl["us_lookup_predict_publish"] / ngen, "step": (sl["us_step"] - sl["us_sync"]) / npos, "head": sl["us_head"] / ngen,
         "fq": sl["us_step_until_first_rows_published"] / max(1e-9, sl["us_step"] / max(1, L)) if L else 0.25,
         "tail": s1["main_us_tails"] / max(1, s1["tails"]), "L": max(1, L),
         "open": max(0.0, (s1["main_us_total"] - s1["main_us_own_work"] - s1["main_us_tails"] - s1["main_us_commit_log"]) / npos),
         "clog": s1["main_us_commit_log"] / npos / max(1, L), "hoff": R["handoff_round_trip_ns"]["pause"][0] / 2e3,
         "pub": 0.1, "abort": 0.0}
stage["abort"] = stage["step"] / max(1, L) / 8
c2 = R["configs"].get("spec:chain2:index:gt+s16", {}).get("stats_of_best_round")
if c2 is not None:
    rows = sum(x["rows_copied_from_commit_log"] for x in c2["slots"])
    stage["row"] = sum(x["us_sync"] for x in c2["slots"]) / max(1, rows) / max(1, L)
else:
    stage["row"] = 0.35
stage["arow"] = stage["row"]
pt = {}
for pn, (pcode, PR, pm) in PRED_ARRAYS.items():
    pm = pm or m
    cand = np.zeros(m, dtype=np.int64); feat = np.zeros(m, dtype=np.float32); lev = np.zeros(m, dtype=np.int64)
    stamp = np.full(W[0].shape[0], -1, dtype=np.int64)
    h0 = np.zeros(PR[0].shape[1], dtype=np.float32); x0 = h0.copy(); g = np.zeros(sd.MAXS, dtype=np.int64); gs = np.zeros(sd.MAXS, dtype=np.float32)
    seq = REF[0][0]
    tf._cands_fast(seq, 60, m, *E, stamp, 1, cand, feat, lev)
    sd.guesses(pcode, 3, seq, 60, pm, cand, feat, lev, PR, h0, x0, gs, g)
    t0 = time.perf_counter()
    for i in range(20000):
        sd.guesses(pcode, 3, seq, 16 + i % 90, pm, cand, feat, lev, PR, h0, x0, gs, g)
    pt[pn] = (time.perf_counter() - t0) / 20000 * 1e6
stage["pred_us_incl_python_call"] = pt
R["stage_times_us_single_thread"] = stage
R["stage_times_note"] = ("look/step/head/tail/open/clog/fq: 1-thread decoder of this session; hoff: half the best round trip; "
                         "row (= arow): cross-core fetch of one row of one layer, from the 2-thread chain profile; pub: assumed 0.1; "
                         "pred: 0 for index order, else the measured call minus the index-order call")
kap = {str(k): v["slowdown_vs_one_decoder_alone"] for k, v in ind.items()}
ranks = {pn: [] for pn in PRED_ARRAYS}
tails = []
for o in REF[0]:
    choice, tail, inlist, head = ss.trace_sequence(o, PROMPT, m, 0, *FW, heads, *HD, *E, *SC)
    tails.append(tail)
    for pn, (pcode, PR, pm) in PRED_ARRAYS.items():
        ranks[pn].append(ss.trace_ranks(o, o[PROMPT:], PROMPT, m, E, pcode, PR, 4, pm))
no_tail = [np.zeros_like(t) for t in tails]
t_tail_by_threads = {}
for name, row in R["configs"].items():                     # measured mean time of one tail by number of threads
    st = row.get("stats_of_best_round")
    if st and st["tails"] and name.endswith(("index:gt+s16", "index:s16")):
        t_tail_by_threads.setdefault(row["threads"], []).append(st["main_us_tails"] / st["tails"])
R["us_per_tail_by_threads_measured"] = {str(k): float(np.mean(v)) for k, v in sorted(t_tail_by_threads.items())}
for name, row in R["configs"].items():
    if not name.startswith("spec:"):
        continue
    parts = name.split(":")
    sch, pn = parts[1], parts[2]
    var = set(parts[3].split("+")) if len(parts) > 3 else set()
    tm = dict(stage)
    tm["pred"] = max(0.0, pt[pn] - pt["index"]) if pn != "index" else 0.0
    tm["gthit"] = row.get("guess_table_hit_rate") or 0.0
    tm["probe"] = 0.1
    tls = no_tail if "headonly" in var else tails
    lt = next((v for v in var if v.startswith("lt")), None)
    if lt:                                                 # replay of the learned table over the prompts in order
        dec = DEC[name]
        gt = dec._gtab0.copy() if dec._gtab0 is not None else np.zeros_like(dec.gtab)
        rk_list = [ss.trace_ranks_learned(gt, int(dec.cfg[sd.G_GBITS]), int(dec.cfg[sd.G_GORD]), int(dec.cfg[sd.G_LEARN]), o, o[PROMPT:], PROMPT, m, E, 3)[0]
                   for o in (REF[2] if "headonly" in var else REF[0])]
    else:
        rk_list = ranks[pn]
    nthr = row["threads"]
    pred = {}
    for label, kappa, ttail in (("single_thread_stage_times", 1.0, stage["tail"]),
                                ("with_measured_neighbour_slowdown_and_tail", kap[str(nthr)], R["us_per_tail_by_threads_measured"].get(str(nthr), stage["tail"]))):
        tm["kappa"] = kappa
        tm["tail"] = stage["tail"] if "serialtail" in var else ttail
        tot = cyc = 0
        for rk, tl in zip(rk_list, tls):
            res = ss.simulate(rk, tl, PROMPT, sch, tm, pipeline_prompt=("noprompt" not in var))
            tot += res["time_us"]; cyc += res["cycles"]
        pred[label] = {"us_per_new_token": tot / (NSEQ * NEW), "new_tokens_per_s": NSEQ * NEW / tot * 1e6}
    one = "spec:single:index:headonly" if "headonly" in var else "spec:single:index:s16"
    one_us = R["configs"][one]["us_per_new_token_best"]
    one_model = {}
    tm1 = dict(stage); tm1["pred"] = 0.0; tm1["kappa"] = 1.0
    tot1 = sum(ss.simulate(rk, tl, PROMPT, "single", tm1)["time_us"] for rk, tl in zip(ranks["index"], tls))
    row["model"] = {"cycles": cyc, "positions_per_cycle": NSEQ * (PROMPT + NEW - 1) / cyc, "predicted": pred,
                    "predicted_speedup_vs_1_thread_decoder": {k: (tot1 / (NSEQ * NEW)) / v["us_per_new_token"] for k, v in pred.items()},
                    "measured_speedup_vs_1_thread_decoder": one_us / row["us_per_new_token_best"],
                    "measured_speedup_vs_1_thread_decoder_per_prompt_minima": floor(T[one]) / floor(T[name]),
                    "note": "both sides of the predicted ratio come from the model (no Python call per sequence in it)"}
R["seconds_total"] = time.time() - T_START
json.dump(R, open(out_path, "w"), indent=1)
print(f"{'configuration':40s} thr  tok/s best (median / floor)  bytes/s    x base (median, floor)  gen-only x  CPU/tok x  pos/cyc  model x(1-thr)   measured x(1-thr)")
for name, row in R["configs"].items():
    mo = row.get("model")
    print(f"{name:40s} {row['threads']:3d}  {row['new_tokens_per_s_best']:8.0f} ({row['new_tokens_per_s_median']:6.0f} / {row['new_tokens_per_s_per_prompt_minima']:6.0f}) {row['generated_bytes_per_s_best']:8.0f}"
          f"   {row['speedup_vs_baseline_best']:5.2f} ({row['speedup_vs_baseline_median']:4.2f}, {row['speedup_vs_baseline_per_prompt_minima']:4.2f})  {row['generation_only_speedup_vs_baseline']:9.2f}  {row['cpu_per_token_relative_to_baseline']:8.2f}"
          f"  {row.get('positions_per_cycle', 1.0):7.2f}" + (f"  {mo['predicted_speedup_vs_1_thread_decoder']['single_thread_stage_times']:6.2f} / "
                                                           f"{mo['predicted_speedup_vs_1_thread_decoder']['with_measured_neighbour_slowdown_and_tail']:.2f}  {mo['measured_speedup_vs_1_thread_decoder']:8.2f} ({mo['measured_speedup_vs_1_thread_decoder_per_prompt_minima']:.2f})" if mo else ""))
