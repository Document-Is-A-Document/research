"""Worker b1, steps 3-4: ONE-session decoding speed of the lookup-core models against the dense reference models
(tiny_infer_fast, the project's fastest exact engine), every decoder timed in ONE process, in interleaved rounds, on
one verified thread; plus the per-token cost breakdown of each model.

  python experiments/b1_timing.py "machine label" models=dense_d128,dense_d256,ff32_soft_20M [rounds=11] [out=b1_timing]
        [bits=8,16,0] [pin=1] [nseq=200] [check=20] [breakdown=1] [brounds=5]
In : data/ckpt/b1_<NAME>.pt + results/b1_<NAME>.json (experiments/b1_train.py), the clean evaluation stream, the index
Out: results/<out>.json

Protocols (both in the same rounds of the same process; 22,400 decisions per timing, as worker a1's audit timing):
  free    exact greedy generation, KV cache, 200 prompts of 16 tokens (the separator and the first 15 tokens of an
          evaluation story), 112 new tokens each. Each decoder continues ITS OWN output.
  forced  the same 200 windows of 128 evaluation tokens, teacher-forced: identical work per token (one KV-cached core
          step and the output-layer decision), but the next input is the next token of the TEXT, so every decoder
          processes the same token positions and the tail fires as often as on real text.
Decoders, all EXACT greedy of their model (tail evaluated only when a tail token could win; int8-screened tail):
  dense core:   tiny_infer_fast.generate_escape_fast / tiny_infer_forced.forced_escape_fast   ("fast_engine")
                the same model through lookup_infer.decode_lut with no product in lookup form   ("lut_engine", a check
                that the two engines cost the same when they do the same work)
  lookup core:  lookup_infer.decode_lut with int8 tables (and int16 / float32 tables when listed in bits=)
Reported: tokens/s and bytes/s, best and median over the rounds, microseconds per token (median), per-round ratios
against the dense models, tail evaluations per token.
Checks on the trained models: the engine's teacher-forced decisions against the PyTorch model's exact greedy tokens
on all 200 windows (PyTorch in deployed mode = sum of the exported integer table rows), free-running continuations
against a PyTorch greedy loop on `check` prompts, and the table rows used by the engine against PyTorch's.
Breakdown (forced protocol, tail never evaluated, `brounds` interleaved rounds, medians): time of the full decoder
minus the time with one stage switched off (lookup_infer.step_lut, skip bits) = the in-place cost of the encoding, of
the row sums (+ dense products), of the attention over the cache, of the head (candidate lookup + scores), of GELU,
of LayerNorm; "rest" = what remains; "tail" = exact decoder minus the never-tail decoder.
Timings are of the machine this runs on (label passed in): a cloud CPU child container, NOT the target hardware.
"""
import os, sys
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"
import json, time                                             # noqa: E402
import numpy as np                                            # noqa: E402
import numba                                                  # noqa: E402
import psutil                                                 # noqa: E402
import torch                                                  # noqa: E402

torch.set_num_threads(1)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tiny_infer as ti                                       # noqa: E402
import tiny_infer_fast as tf                                  # noqa: E402
import tiny_infer_forced as tfo                               # noqa: E402
import tinystories_common as tc                               # noqa: E402
import b1_common as bc                                        # noqa: E402
import lookup_lm as ll                                        # noqa: E402
import lookup_infer as li                                     # noqa: E402
from escape_lm import Head                                    # noqa: E402

machine = sys.argv[1] if len(sys.argv) > 1 else "unlabelled"
A = dict(models="dense_d128,dense_d256", rounds="11", out="b1_timing", bits="8", pin="1", nseq="200", check="20",
         breakdown="1", brounds="5", ckpt_suffix="")
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = v
ROUNDS, NSEQ = int(A["rounds"]), int(A["nseq"])
PROMPT, NEW = 16, 112
BITS = [int(b) for b in A["bits"].split(",")]

aff_before = sorted(os.sched_getaffinity(0))
if int(A["pin"]):
    os.sched_setaffinity(0, {aff_before[-1]})
aff = sorted(os.sched_getaffinity(0))

inf = tc.info()
V, SEP = inf["vocab"], inf["sep_id"]
ev = tc.load_eval().astype(np.int64)
IDX = bc.shared_index(200_000_000, V)
E = tf.prepare_index_escape(*IDX)
story_starts = np.flatnonzero(ev[:-1] == SEP)
starts = [int(s) for s, e in zip(story_starts, list(story_starts[1:]) + [len(ev)]) if e - s >= 40 and s + PROMPT + NEW <= len(ev)][:NSEQ]
assert len(starts) == NSEQ
prompts = [np.ascontiguousarray(ev[s:s + PROMPT]) for s in starts]
seqs = [np.ascontiguousarray(ev[s:s + PROMPT + NEW]) for s in starts]
vocab = json.load(open(os.path.join(ROOT, "data", "tok", "ts_bpe8k_tokenizer.json"), encoding="utf-8"))["model"]["vocab"]
tok_bytes = np.zeros(V, dtype=np.int64)
for t_, i_ in vocab.items():
    tok_bytes[i_] = len(t_)                                    # byte-level BPE: one character of the token string per byte
tok_bytes[SEP] = 0                                             # the story separator carries no story text
text_bytes = int(sum(tok_bytes[q[PROMPT:]].sum() for q in seqs))

# ---- models -------------------------------------------------------------------------------------------------------
MODELS, FREE, FORCED, PT = {}, {}, {}, {}
for name in [n for n in A["models"].split(",") if n]:
    meta = json.load(open(os.path.join(ROOT, "results", f"b1_{name}.json")))
    a = meta["args"]
    d, L, T, m = int(a["d"]), int(a["L"]), int(a["T"]), int(a["m"])
    assert T >= PROMPT + NEW
    model = Head(V, d, L, T, m, IDX, 0, bool(int(a["prior"])))
    lut = bool(a.get("lut"))
    if lut:
        ll.convert(model.lm, meta["lookup_cfg"])
    sd = torch.load(os.path.join(ROOT, "data", "ckpt", f"b1_{name}{A['ckpt_suffix']}.pt"), map_location="cpu")
    model.load_state_dict(sd)
    model.eval()
    M = {"d": d, "L": L, "m": m, "lookup": a.get("lut", ""), "C": int(a.get("C", 0)) if lut else 0,
         "training_finished": "eval" in meta, "tokens_trained": meta["curve"][-1]["tokens"] if meta.get("curve") else None,
         "eval_bits_per_byte_all_float_tables": meta.get("eval", {}).get("all", {}).get("bits_per_byte_excl_first_token"),
         "eval_bits_per_byte_strict_float_tables": meta.get("eval", {}).get("strict", {}).get("bits_per_byte_excl_first_token"),
         "engines": {}}
    if not lut:
        W, heads, ew, eb, a_, off = ti.load_escape(sd)
        FW = tf.prepare(W); SC = tf.prepare_screen(FW[0])
        key = f"{name}|fast_engine"
        FREE[key] = (lambda p, FW=FW, heads=heads, ew=ew, eb=eb, a_=a_, off=off, SC=SC, m=m:
                     tf.generate_escape_fast(p, NEW, m, 0, *FW, heads, ew, eb, a_, off, *E, *SC)[:2])
        FORCED[key] = (lambda q, FW=FW, heads=heads, ew=ew, eb=eb, a_=a_, off=off, SC=SC, m=m:
                       tfo.forced_escape_fast(q, PROMPT, m, 0, *FW, heads, ew, eb, a_, off, *E, *SC))
        PT[key] = (model, None)
        M["engines"]["fast_engine"] = {"weights_bytes_core": int(sum(x.nbytes for x in FW[5:13]))}
    for bits in (BITS if lut else BITS[:1]):
        if lut:
            ll.deploy(model, bits)
        LW, heads, ew, eb, a_, off, info = li.export(model, bits)
        SC = tf.prepare_screen(LW[0])
        ename = (f"lut_{'float32' if bits == 0 else 'int' + str(bits)}" if lut else "lut_engine")
        key = f"{name}|{ename}"
        mk = lambda forced, tail, skip, LW=LW, heads=heads, ew=ew, eb=eb, a_=a_, off=off, SC=SC, m=m: (
            lambda q: li.decode_lut(q, PROMPT, 0 if forced else NEW, forced, m, tail, *LW, heads, ew, eb, a_, off, *E, *SC, skip)[:2])
        FREE[key] = mk(0, 0, 0)
        FORCED[key] = mk(1, 0, 0)
        PT[key] = (model, bits if lut else None)
        M["engines"][ename] = {"info": info, "mk": mk, "LW": LW, "heads": heads}
    if lut:
        ll.undeploy(model)
    MODELS[name] = M

CFG, INP = {}, {}
for k, v in FREE.items():
    CFG["free:" + k] = v; INP["free:" + k] = prompts
for k, v in FORCED.items():
    CFG["forced:" + k] = v; INP["forced:" + k] = seqs
names = list(CFG)
for k in names:                                                # compile / warm up, twice
    CFG[k](INP[k][0]); CFG[k](INP[k][1])
print("compiled", len(names), "decoders", flush=True)


def thread_cpu():
    out = {}
    tck = os.sysconf("SC_CLK_TCK")
    for tid in os.listdir("/proc/self/task"):
        try:
            f = open(f"/proc/self/task/{tid}/stat").read().rsplit(")", 1)[1].split()
            out[int(tid)] = (int(f[11]) + int(f[12])) / tck
        except OSError:
            pass
    return out


def sys_busy():
    c = psutil.cpu_times()
    return sum(c) - c.idle - getattr(c, "iowait", 0.0)


# ---- the timed section ---------------------------------------------------------------------------------------------
proc = psutil.Process()
th0, busy0, cpu0, wall0, load0 = thread_cpu(), sys_busy(), time.process_time(), time.perf_counter(), os.getloadavg()
secs = {k: [] for k in names}
outs, tails = {}, {}
round_log = []
for r in range(ROUNDS):
    b0, c0, w0 = sys_busy(), time.process_time(), time.perf_counter()
    for k in names[r % len(names):] + names[:r % len(names)]:   # order rotated every round
        fn, inp = CFG[k], INP[k]
        t0 = time.perf_counter()
        res = [fn(p) for p in inp]
        secs[k].append(time.perf_counter() - t0)
        if r == 0:
            outs[k] = [x[0] for x in res]; tails[k] = sum(int(x[1]) for x in res) / (NSEQ * NEW)
    w = time.perf_counter() - w0
    round_log.append({"round": r, "wall_seconds": w, "process_cpu_over_wall": (time.process_time() - c0) / w,
                      "system_busy_cpus": (sys_busy() - b0) / w, "loadavg_1min": os.getloadavg()[0]})
    print("round", r, {k: round(NSEQ * NEW / v[-1]) for k, v in secs.items()},
          {kk: round(vv, 3) for kk, vv in round_log[-1].items() if kk != "round"}, flush=True)

# ---- breakdown: full decoder minus the decoder with one stage switched off (forced protocol, no tail) ---------------
BD = {}
STAGES = [("encoding", 1), ("row_sums_and_dense_products", 2), ("attention_over_cache", 4), ("head_lookup_and_scores", 8),
          ("gelu", 16), ("layernorm", 32)]
if int(A["breakdown"]):
    bcfg = {}
    for name, M in MODELS.items():
        for ename, e in M["engines"].items():
            if "mk" not in e:
                continue
            bcfg[(name, ename, "full_no_tail")] = e["mk"](1, 2, 0)
            bcfg[(name, ename, "exact")] = e["mk"](1, 0, 0)
            for st, bit in STAGES:
                bcfg[(name, ename, st)] = e["mk"](1, 2, bit)
    bk = list(bcfg)
    for k in bk:
        bcfg[k](seqs[0])
    bsecs = {k: [] for k in bk}
    for r in range(int(A["brounds"])):
        for k in bk[r % len(bk):] + bk[:r % len(bk)]:
            t0 = time.perf_counter()
            for q in seqs:
                bcfg[k](q)
            bsecs[k].append(time.perf_counter() - t0)
        print("breakdown round", r, flush=True)
    npos = NSEQ * (PROMPT + NEW - 1)                           # core steps per timing (prompt positions included)
    for name, M in MODELS.items():
        for ename, e in M["engines"].items():
            if "mk" not in e:
                continue
            med = lambda st: float(np.median(bsecs[(name, ename, st)]))
            full = med("full_no_tail")
            row = {"microseconds_per_position_full_no_tail": 1e6 * full / npos,
                   "microseconds_per_position_exact": 1e6 * med("exact") / npos,
                   "tail": 1e6 * (med("exact") - full) / npos}
            for st, _ in STAGES:
                row[st] = 1e6 * (full - med(st)) / npos
            row["rest"] = row["microseconds_per_position_full_no_tail"] - sum(row[st] for st, _ in STAGES)
            row["note"] = ("microseconds per processed position (127 core steps per 128-token window; 112 of them make an "
                           "output decision); stage = full minus the run with that stage switched off, medians of "
                           f"{A['brounds']} interleaved rounds")
            BD[f"{name}|{ename}"] = row

wall = time.perf_counter() - wall0
th1 = thread_cpu()
used = {tid: th1[tid] - th0.get(tid, 0.0) for tid in th1}
tot_cpu = time.process_time() - cpu0
threads = {
    "env": {v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")},
    "numba_get_num_threads": int(numba.get_num_threads()), "torch_get_num_threads": int(torch.get_num_threads()),
    "cpu_affinity_before_pinning": aff_before, "cpu_affinity_during_timing": aff,
    "os_threads_in_process": int(proc.num_threads()),
    "os_threads_that_used_more_than_1pct_of_the_cpu_time_of_the_timed_section": int(sum(u > 0.01 * tot_cpu for u in used.values())),
    "cpu_seconds_of_the_busiest_thread": float(max(used.values())), "cpu_seconds_of_all_other_threads": float(sum(used.values()) - max(used.values())),
    "process_cpu_seconds": tot_cpu, "wall_seconds": wall, "process_cpu_over_wall": tot_cpu / wall,
    "system_busy_cpus_over_timed_section": (sys_busy() - busy0) / wall, "system_cpus": psutil.cpu_count(),
    "loadavg_before": list(load0), "loadavg_after": list(os.getloadavg()),
    "verdict_single_thread": bool(tot_cpu / wall <= 1.02 and len(aff) == 1 and numba.get_num_threads() == 1)}
print("threads", json.dumps(threads), flush=True)

# ---- results ---------------------------------------------------------------------------------------------------------
cpu_model = [l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][:1]
R = {"machine": machine, "cpu_model": cpu_model[0] if cpu_model else None, "note": "cloud CPU child container, not target hardware",
     "protocol": {"prompt_tokens": PROMPT, "new_tokens": NEW, "sequences": NSEQ, "rounds": ROUNDS, "order": "rotated by one decoder every round",
                  "decisions_per_timing": NSEQ * NEW,
                  "free": "each decoder continues its own exact greedy output after the 16-token prompt (separator + first 15 tokens of a clean evaluation story)",
                  "forced": "teacher-forced over the same 200 windows of 128 clean evaluation tokens; the same token positions for every decoder",
                  "forced_text_bytes": text_bytes, "forced_text_bytes_per_token": text_bytes / (NSEQ * NEW),
                  "microseconds_per_token": "wall time of a timing / 22,400 decisions (the 15 prompt steps of each sequence are included in the time, as in EXP-05 / a1)"},
     "threads": threads, "rounds": round_log, "models": {}, "configs": {}, "breakdown_microseconds_per_position": BD}
for name, M in MODELS.items():
    R["models"][name] = {k: v for k, v in M.items() if k != "engines"}
    R["models"][name]["engines"] = {en: {kk: vv for kk, vv in e.items() if kk in ("info", "weights_bytes_core")} for en, e in M["engines"].items()}
truth = np.concatenate([q[PROMPT:] for q in seqs])
for k in names:
    v = np.array(secs[k])
    forced = k.startswith("forced:")
    row = {"protocol": "forced" if forced else "free", "seconds_all_rounds": [float(x) for x in v],
           "tokens_per_s_best": NSEQ * NEW / float(v.min()), "tokens_per_s_median": NSEQ * NEW / float(np.median(v)),
           "tokens_per_s_worst": NSEQ * NEW / float(v.max()),
           "microseconds_per_token_median": 1e6 * float(np.median(v)) / (NSEQ * NEW),
           "microseconds_per_token_best": 1e6 * float(v.min()) / (NSEQ * NEW),
           "tail_evaluations_per_token": tails[k]}
    if forced:
        row.update({"bytes_per_s_best": text_bytes / float(v.min()), "bytes_per_s_median": text_bytes / float(np.median(v)),
                    "top1_accuracy_on_these_positions": float((np.concatenate([o[PROMPT:] for o in outs[k]]) == truth).mean())})
    else:
        nb = int(sum(tok_bytes[o[PROMPT:]].sum() for o in outs[k]))
        row.update({"generated_bytes": nb, "generated_bytes_per_token": nb / (NSEQ * NEW),
                    "bytes_per_s_best": nb / float(v.min()), "bytes_per_s_median": nb / float(np.median(v))})
    R["configs"][k] = row

# ratios against the dense models, per round (interleaved)
R["ratios_tokens_per_s"] = {}
dense_keys = [k for k in FREE if k.endswith("|fast_engine")]
for pre in ("free:", "forced:"):
    rr = {}
    for k in FREE:
        for dk in dense_keys:
            if k == dk:
                continue
            sx, sy = np.array(secs[pre + k]), np.array(secs[pre + dk])
            per_round = sy / sx
            rr[f"{k} / {dk}"] = {"median_over_median": float(np.median(sy) / np.median(sx)), "best_over_best": float(sy.min() / sx.min()),
                                 "per_round_median": float(np.median(per_round)), "per_round_min": float(per_round.min()),
                                 "per_round_max": float(per_round.max())}
    R["ratios_tokens_per_s"][pre[:-1]] = rr

# ---- checks against PyTorch on the trained models ------------------------------------------------------------------
R["checks"] = {}
NCHK = int(A["check"])
for k in FREE:
    model, bits = PT[k]
    name, ename = k.split("|")
    if bits is not None:
        ll.deploy(model, bits)
    C = {}
    with torch.no_grad():
        X = torch.from_numpy(np.stack(seqs))
        et = torch.cat([model.logp(X[i:i + 25], torch.zeros_like(X[i:i + 25]))[4] for i in range(0, NSEQ, 25)]).numpy()
    pt_forced = et[:, PROMPT - 1:PROMPT + NEW - 1]              # exact greedy token after each position, teacher-forced
    en_forced = np.stack([o[PROMPT:] for o in outs["forced:" + k]])
    C["forced_decisions"] = int(pt_forced.size)
    C["forced_decisions_equal_to_pytorch"] = int((pt_forced == en_forced).sum())
    C["forced_windows_identical_to_pytorch"] = int((pt_forced == en_forced).all(1).sum())
    ident = 0
    with torch.no_grad():
        for i in range(NCHK):
            ref = list(prompts[i])
            for _ in range(NEW):
                xx = torch.tensor([ref])
                ref.append(int(model.logp(xx, torch.zeros_like(xx))[4][0, -1]))
            ident += int(ref == list(outs["free:" + k][i]))
    C["free_continuations_checked"] = NCHK
    C["free_continuations_identical_to_pytorch"] = ident
    if bits is not None:
        e = MODELS[name]["engines"][ename]
        mism = tot = 0
        gap_min = float("inf")
        for i in range(min(NSEQ, 40)):
            Hpt, Rpt, gaps = ll.forward_rows(model, torch.from_numpy(seqs[i])[None])
            Hen, Ren = li.hidden_states_lut(seqs[i], *e["LW"], e["heads"])
            Ren = Ren[..., :Rpt.shape[-1]]
            mism += int((Ren != Rpt).sum()); tot += int((Rpt >= 0).sum())
            gap_min = min(gap_min, min(float(g.min()) for g in gaps.values()))
        C["table_rows_compared"] = tot
        C["table_rows_different_from_pytorch"] = mism
        C["smallest_score_gap_between_best_two_prototypes"] = gap_min
        ll.undeploy(model)
    R["checks"][k] = C
    print("check", k, C, flush=True)
json.dump(R, open(os.path.join(ROOT, "results", A["out"] + ".json"), "w"), indent=1)

print(f"{'decoder':58s} {'tok/s best':>10s} {'median':>8s} {'us/tok med':>10s} {'bytes/s med':>11s} {'tails/tok':>9s}")
for k in names:
    c = R["configs"][k]
    print(f"{k:58s} {c['tokens_per_s_best']:10.0f} {c['tokens_per_s_median']:8.0f} {c['microseconds_per_token_median']:10.1f} "
          f"{c['bytes_per_s_median']:11.0f} {c['tail_evaluations_per_token']:9.3f}")
for k, row in BD.items():
    print("breakdown", k, {kk: round(vv, 2) for kk, vv in row.items() if kk != "note"})
