"""Worker a1, item 3 (audit finding 3): ONE-session, like-for-like decoding speed of the full-softmax model and
the two-level model of the same dense core (d=128, L=2, 8,192-token vocabulary), every decoder timed in ONE
process, in interleaved rounds, on one thread.

  python experiments/a1_timing_one_session.py "machine label" [rounds=15] [full=a1_d128L2_dense_g80] [two=a1_esc64_prior]
                                              [out=a1_timing_one_session] [pin=1] [forced=1] [note=...]
     note= (worker r2): the text of the "note" field of the result (default: the cloud note this script always wrote),
     so that a run on other hardware does not carry a cloud label. On systems without /proc and os.sched_setaffinity
     (Windows) the same quantities are taken from psutil; on Linux nothing changes.
In : data/ckpt/<full>.pt (04e), data/ckpt/<two>.pt + results/exp04g_<two>.json (04g), data/tok/*
Out: results/<out>.json

Two protocols, both in the same rounds of the same process, 22,400 decisions per timing in each:
  free    greedy generation, KV cache, 200 prompts of 16 test tokens, 112 new tokens each (the protocol of EXP-05 /
          05b / 05e). Each decoder continues ITS OWN output, so different models process different text.
  forced  the same 200 windows of 128 test tokens, teacher-forced (implementations/tiny_infer_forced.py): identical
          work per token (one KV-cached core step + the output-layer decision), but the next input is the next token of
          the TEXT. Every decoder processes the SAME 22,400 token positions = the same bytes, and the two-level model's
          tail fires as often as it does on real text (a tiny model's own greedy text loops, which changes that rate).
Decoders:
  full softmax of the dense core        reference engine (tiny_infer.generate); faster engine (tiny_infer_fast) with
                                        and without the int8 screen of the vocabulary product
  two-level, exact greedy               both engines (tail computed only when a tail token could win); plus the same
                                        model computing the tail at every token (same tokens; the cost without the test)
  two-level, head-only                  both engines. APPROXIMATE: not the model's greedy output when a tail token wins
  post-hoc 64-candidate shortlist       on the FULL-SOFTMAX model, both engines. NOT A DISTRIBUTION: an argmax
                                        restricted to the candidates; no loss is defined for it
  count-only greedy                     most frequent successor of the longest matching context; no network
All shortlists / candidate lists come from the SAME index: order-4 successor lists of the first index_tokens
tokens of train (the two-level model's index).

Like for like: same process, same prompts, same thread; in round r the decoders run one after the other, in an
order rotated by r, so drift of the shared machine hits all of them. Reported: best AND median over the rounds,
in tokens/s and in bytes/s (free: UTF-8 bytes of the tokens each decoder actually generated, and, as a common
unit, tokens/s x the test split's mean bytes per token; forced: the bytes of the 22,400 text tokens, identical for
every decoder), and the per-round ratios (median, min, max).

Single thread: the BLAS / OpenMP / numba thread limits are set to 1 before anything is imported, the process is
pinned to one CPU (pin=1), and this is VERIFIED from inside the process: CPU time of the whole process divided by
wall time over the timed section (must be <= ~1), the number of OS threads that consumed CPU during it, the
thread limits the libraries report, and the affinity mask. "Nothing else running" is checked with the
system-wide busy CPU time over the timed section (in units of CPUs; ~1.0 = only this thread) and the load average.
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
from numba import njit                                        # noqa: E402

torch.set_num_threads(1)
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tiny_infer as ti                                       # noqa: E402
import tiny_infer_fast as tf                                  # noqa: E402
import tiny_infer_forced as tfo                               # noqa: E402
from escape_lm import build_index                             # noqa: E402

machine = sys.argv[1] if len(sys.argv) > 1 else "unlabelled"
A = dict(rounds="15", full="a1_d128L2_dense_g80", two="a1_esc64_prior", out="a1_timing_one_session", pin="1", forced="1",
         note="cloud CPU child container, not target hardware")
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = v
ROUNDS = int(A["rounds"])
PROMPT, NEW, NSEQ = 16, 112, 200

# ---- pin to one CPU -----------------------------------------------------------------------------------------------
if hasattr(os, "sched_getaffinity"):
    aff_before = sorted(os.sched_getaffinity(0))
    if int(A["pin"]):
        os.sched_setaffinity(0, {aff_before[-1]})
    aff = sorted(os.sched_getaffinity(0))
else:                                               # Windows (worker r2): the same through psutil
    _p = psutil.Process()
    aff_before = sorted(_p.cpu_affinity())
    if int(A["pin"]):
        _p.cpu_affinity([aff_before[-1]])
    aff = sorted(_p.cpu_affinity())

# ---- data, models, index ----------------------------------------------------------------------------------------
meta2 = json.load(open(os.path.join(ROOT, "results", f"exp04g_{A['two']}.json")))
metaf = json.load(open(os.path.join(ROOT, "results", f"exp04e_{A['full']}.json")))
m = int(meta2["args"]["m"])
V = int(meta2["vocab"])
train = np.load(os.path.join(ROOT, "data", "tok", "wt103_bpe8k_train.npy"))
test = np.load(os.path.join(ROOT, "data", "tok", "wt103_bpe8k_test.npy")).astype(np.int64)
t0 = time.time()
IDX = build_index(train[:meta2["index_tokens"]], V)          # the index the two-level model was trained with
del train
print("index", round(time.time() - t0), "s", flush=True)
E = tf.prepare_index_escape(*IDX)
S = (IDX[0], IDX[1], IDX[3], IDX[4], IDX[6], IDX[7], IDX[9])   # same successor lists without the share feature
SF = tf.prepare_index(*S)

Wf, heads_f = ti.load(torch.load(os.path.join(ROOT, "data", "ckpt", f"{A['full']}.pt"), map_location="cpu"))
FWf = tf.prepare(Wf); SCf = tf.prepare_screen(FWf[0])
W2, heads_2, ew, eb, a_, off = ti.load_escape(torch.load(os.path.join(ROOT, "data", "ckpt", f"{A['two']}.pt"), map_location="cpu"))
FW2 = tf.prepare(W2); SC2 = tf.prepare_screen(FW2[0])
assert Wf[0].shape == W2[0].shape == (V, int(meta2["args"]["d"])) and Wf[4].shape == W2[4].shape, "the two models must share the core shape"


@njit(cache=True)
def count_gen(prompt, n_new, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls):
    """greedy from counts alone (as experiments/05c_count_only_decode.py)."""
    toks = np.zeros(len(prompt) + n_new, dtype=np.int64)
    toks[:len(prompt)] = prompt
    stamp = np.full(8192, -1, dtype=np.int64)
    cand = np.zeros(1, dtype=np.int64); feat = np.zeros(1, dtype=np.float32); lev = np.zeros(1, dtype=np.int64)
    for t in range(len(prompt) - 1, len(prompt) + n_new - 1):
        ti._cands(toks, t, 1, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls, stamp, t, cand, feat, lev)
        toks[t + 1] = cand[0]
    return toks


@njit(cache=True)
def count_forced(seq, P, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls):
    """the same lookups over a given text: pred[i] = most frequent successor of the longest context ending at seq[i-1]."""
    pred = seq.copy()
    stamp = np.full(8192, -1, dtype=np.int64)
    cand = np.zeros(1, dtype=np.int64); feat = np.zeros(1, dtype=np.float32); lev = np.zeros(1, dtype=np.int64)
    for t in range(P - 1, len(seq) - 1):
        ti._cands(seq, t, 1, ck2, nt2, ls2, ck3, nt3, ls3, ck4, nt4, ls4, uni, uls, stamp, t, cand, feat, lev)
        pred[t + 1] = cand[0]
    return pred


EX, EXT, APPROX, NOTDIST, CNT = ("exact", "exact (tail at every token)", "APPROXIMATE (tail never computed)",
                                 "NOT A DISTRIBUTION (argmax restricted to 64 candidates)", "no network (most frequent successor)")
FREE = {   # name: (callable prompt -> tokens [, tail evaluations, ...], label, model)
    "full_softmax__reference_engine": (lambda p: ti.generate(p, NEW, 0, *Wf, heads_f, *S), EX, "full_softmax"),
    "full_softmax__fast_engine_int8_screen": (lambda p: tf.generate_fast(p, NEW, 0, *FWf, heads_f, *SF, *SCf), EX, "full_softmax"),
    "full_softmax__fast_engine_no_screen": (lambda p: tf.generate_fast(p, NEW, 0, *FWf, heads_f, *SF, *tf.NO_SCREEN), EX, "full_softmax"),
    "two_level_exact__reference_engine": (lambda p: ti.generate_escape(p, NEW, m, 0, *W2, heads_2, ew, eb, a_, off, *IDX), EX, "two_level"),
    "two_level_exact__fast_engine_int8_screen": (lambda p: tf.generate_escape_fast(p, NEW, m, 0, *FW2, heads_2, ew, eb, a_, off, *E, *SC2), EX, "two_level"),
    "two_level_exact__fast_engine_no_screen": (lambda p: tf.generate_escape_fast(p, NEW, m, 0, *FW2, heads_2, ew, eb, a_, off, *E, *tf.NO_SCREEN), EX, "two_level"),
    "two_level_always_tail__reference_engine": (lambda p: ti.generate_escape(p, NEW, m, 1, *W2, heads_2, ew, eb, a_, off, *IDX), EXT, "two_level"),
    "two_level_always_tail__fast_engine_int8_screen": (lambda p: tf.generate_escape_fast(p, NEW, m, 1, *FW2, heads_2, ew, eb, a_, off, *E, *SC2), EXT, "two_level"),
    "two_level_head_only__reference_engine": (lambda p: ti.generate_escape(p, NEW, m, 2, *W2, heads_2, ew, eb, a_, off, *IDX), APPROX, "two_level"),
    "two_level_head_only__fast_engine": (lambda p: tf.generate_escape_fast(p, NEW, m, 2, *FW2, heads_2, ew, eb, a_, off, *E, *SC2), APPROX, "two_level"),
    "posthoc_shortlist64_on_full_softmax__reference_engine": (lambda p: ti.generate(p, NEW, 64, *Wf, heads_f, *S), NOTDIST, "full_softmax"),
    "posthoc_shortlist64_on_full_softmax__fast_engine": (lambda p: tf.generate_fast(p, NEW, 64, *FWf, heads_f, *SF, *SCf), NOTDIST, "full_softmax"),
    "count_only_greedy": (lambda p: count_gen(p, NEW, *IDX), CNT, "counts"),
}
P_ = PROMPT
FORCED = {  # the same decoders, teacher-forced over a 128-token window q of the test text
    "full_softmax__reference_engine": (lambda q: tfo.forced_full(q, P_, 0, *Wf, heads_f, *S), EX, "full_softmax"),
    "full_softmax__fast_engine_int8_screen": (lambda q: tfo.forced_full_fast(q, P_, 0, *FWf, heads_f, *SF, *SCf), EX, "full_softmax"),
    "full_softmax__fast_engine_no_screen": (lambda q: tfo.forced_full_fast(q, P_, 0, *FWf, heads_f, *SF, *tf.NO_SCREEN), EX, "full_softmax"),
    "two_level_exact__reference_engine": (lambda q: tfo.forced_escape(q, P_, m, 0, *W2, heads_2, ew, eb, a_, off, *IDX), EX, "two_level"),
    "two_level_exact__fast_engine_int8_screen": (lambda q: tfo.forced_escape_fast(q, P_, m, 0, *FW2, heads_2, ew, eb, a_, off, *E, *SC2), EX, "two_level"),
    "two_level_exact__fast_engine_no_screen": (lambda q: tfo.forced_escape_fast(q, P_, m, 0, *FW2, heads_2, ew, eb, a_, off, *E, *tf.NO_SCREEN), EX, "two_level"),
    "two_level_always_tail__reference_engine": (lambda q: tfo.forced_escape(q, P_, m, 1, *W2, heads_2, ew, eb, a_, off, *IDX), EXT, "two_level"),
    "two_level_always_tail__fast_engine_int8_screen": (lambda q: tfo.forced_escape_fast(q, P_, m, 1, *FW2, heads_2, ew, eb, a_, off, *E, *SC2), EXT, "two_level"),
    "two_level_head_only__reference_engine": (lambda q: tfo.forced_escape(q, P_, m, 2, *W2, heads_2, ew, eb, a_, off, *IDX), APPROX, "two_level"),
    "two_level_head_only__fast_engine": (lambda q: tfo.forced_escape_fast(q, P_, m, 2, *FW2, heads_2, ew, eb, a_, off, *E, *SC2), APPROX, "two_level"),
    "posthoc_shortlist64_on_full_softmax__reference_engine": (lambda q: tfo.forced_full(q, P_, 64, *Wf, heads_f, *S), NOTDIST, "full_softmax"),
    "posthoc_shortlist64_on_full_softmax__fast_engine": (lambda q: tfo.forced_full_fast(q, P_, 64, *FWf, heads_f, *SF, *SCf), NOTDIST, "full_softmax"),
    "count_only_greedy": (lambda q: count_forced(q, P_, *IDX), CNT, "counts"),
}
starts = np.random.default_rng(0).integers(0, len(test) - 200, NSEQ)
prompts = [np.ascontiguousarray(test[s:s + PROMPT]) for s in starts]
seqs = [np.ascontiguousarray(test[s:s + PROMPT + NEW]) for s in starts]
CFG, INP = {}, {}
for k, v in FREE.items():
    CFG["free:" + k] = v; INP["free:" + k] = prompts
if int(A["forced"]):
    for k, v in FORCED.items():
        CFG["forced:" + k] = v; INP["forced:" + k] = seqs
names = list(CFG)
for k in names:                                                # compile / warm up, twice
    CFG[k][0](INP[k][0]); CFG[k][0](INP[k][1])

vocab = json.load(open(os.path.join(ROOT, "data", "tok", "bpe8k_tokenizer.json"), encoding="utf-8"))["model"]["vocab"]
tok_bytes = np.zeros(V, dtype=np.int64)
for t_, i_ in vocab.items():
    tok_bytes[i_] = len(t_)                                    # byte-level BPE: one character of the token string per byte
info = json.load(open(os.path.join(ROOT, "results", "exp04a_tokenize_bpe8k.json")))
BPT_TEST = info["splits"]["test"]["bytes_per_token"]


# ---- thread / load accounting from inside the process -------------------------------------------------------------
def thread_cpu():
    """CPU seconds (user + system) per OS thread of this process, from /proc."""
    out = {}
    if not os.path.isdir("/proc/self/task"):         # Windows (worker r2): per-thread CPU times from psutil
        return {int(t.id): float(t.user_time + t.system_time) for t in psutil.Process().threads()}
    tck = os.sysconf("SC_CLK_TCK")
    for tid in os.listdir("/proc/self/task"):
        try:
            f = open(f"/proc/self/task/{tid}/stat").read().rsplit(")", 1)[1].split()
            out[int(tid)] = (int(f[11]) + int(f[12])) / tck      # utime, stime
        except OSError:
            pass
    return out


def sys_busy():
    c = psutil.cpu_times()
    return sum(c) - c.idle - getattr(c, "iowait", 0.0)


def loadavg():
    """os.getloadavg where it exists; (None, None, None) on Windows, which has no load average."""
    return os.getloadavg() if hasattr(os, "getloadavg") else (None, None, None)


proc = psutil.Process()
th0, busy0, cpu0, wall0, load0 = thread_cpu(), sys_busy(), time.process_time(), time.perf_counter(), loadavg()
secs = {k: [] for k in names}
outs, tails = {}, {}
round_log = []
for r in range(ROUNDS):
    b0, c0, w0 = sys_busy(), time.process_time(), time.perf_counter()
    for k in names[r % len(names):] + names[:r % len(names)]:   # order rotated every round
        fn = CFG[k][0]
        inp = INP[k]
        t0 = time.perf_counter()
        res = [fn(p) for p in inp]
        secs[k].append(time.perf_counter() - t0)
        if r == 0:
            if isinstance(res[0], tuple):
                outs[k] = [x[0] for x in res]; tails[k] = sum(int(x[1]) for x in res) / (NSEQ * NEW)
            else:
                outs[k] = res
    w = time.perf_counter() - w0
    round_log.append({"round": r, "wall_seconds": w, "process_cpu_over_wall": (time.process_time() - c0) / w,
                      "system_busy_cpus": (sys_busy() - b0) / w, "loadavg_1min": loadavg()[0]})
    print("round", r, [round(NSEQ * NEW / v[-1]) for v in secs.values()],
          {kk: round(vv, 3) for kk, vv in round_log[-1].items() if kk != "round"}, flush=True)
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
    "loadavg_before": list(load0), "loadavg_after": list(loadavg()),
    "verdict_single_thread": bool(tot_cpu / wall <= 1.02 and len(aff) == 1 and numba.get_num_threads() == 1)}
print("threads", json.dumps(threads), flush=True)

# ---- results ---------------------------------------------------------------------------------------------------------
if os.path.exists("/proc/cpuinfo"):
    cpu_model = [l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][:1]
else:
    import platform
    cpu_model = [platform.processor()]
text_bytes = int(sum(tok_bytes[q[PROMPT:]].sum() for q in seqs))          # bytes of the 22,400 forced text tokens
R = {"machine": machine, "cpu_model": cpu_model[0] if cpu_model else None, "note": A["note"],
     "protocol": {"prompt_tokens": PROMPT, "new_tokens": NEW, "sequences": NSEQ, "rounds": ROUNDS, "order": "rotated by one decoder every round",
                  "decisions_per_timing": NSEQ * NEW,
                  "free": "each decoder continues its own greedy output after the 16-token prompt",
                  "forced": "teacher-forced over the same 200 windows of 128 test tokens; the same token positions for every decoder",
                  "forced_text_bytes": text_bytes, "forced_text_bytes_per_token": text_bytes / (NSEQ * NEW)},
     "threads": threads, "rounds": round_log,
     "models": {"full_softmax": {"run": A["full"], "test_bits_per_token": metaf["test"]["bits_per_token"], "core_params": metaf["core_params"],
                                 "train_from": metaf["args"].get("train_from")},
                "two_level": {"run": A["two"], "m": m, "test_bits_per_token": meta2["test"]["bits_per_token"], "core_params": meta2["core_params"],
                              "test_top1_exact_greedy": meta2["test"]["top1_acc_exact_greedy"], "test_top1_head_only": meta2["test"]["top1_acc_head_only_greedy"],
                              "test_frac_positions_greedy_needs_tail_teacher_forced": meta2["test"]["frac_positions_greedy_needs_tail"]}},
     "index": {"tokens": int(meta2["index_tokens"]), "bytes_reference_engine": int(sum(x.nbytes for x in IDX)),
               "bytes_fast_engine_incl_directories": int(sum(x.nbytes for x in E if isinstance(x, np.ndarray)))},
     "test_bytes_per_token": BPT_TEST, "configs": {}}
truth = np.concatenate([q[PROMPT:] for q in seqs])
for k in names:
    v = np.array(secs[k])
    forced = k.startswith("forced:")
    row = {"protocol": "forced" if forced else "free", "label": CFG[k][1], "model": CFG[k][2], "seconds_all_rounds": [float(x) for x in v],
           "tokens_per_s_best": NSEQ * NEW / float(v.min()), "tokens_per_s_median": NSEQ * NEW / float(np.median(v)),
           "tokens_per_s_worst": NSEQ * NEW / float(v.max())}
    if forced:
        row.update({"bytes_per_s_best": text_bytes / float(v.min()), "bytes_per_s_median": text_bytes / float(np.median(v)),
                    "top1_accuracy_on_these_positions": float((np.concatenate([o[PROMPT:] for o in outs[k]]) == truth).mean())})
    else:
        nb = int(sum(tok_bytes[o[PROMPT:]].sum() for o in outs[k]))
        row.update({"generated_bytes": nb, "generated_bytes_per_token": nb / (NSEQ * NEW),
                    "bytes_per_s_best": nb / float(v.min()), "bytes_per_s_median": nb / float(np.median(v)),
                    "bytes_per_s_at_test_bytes_per_token_best": BPT_TEST * NSEQ * NEW / float(v.min()),
                    "bytes_per_s_at_test_bytes_per_token_median": BPT_TEST * NSEQ * NEW / float(np.median(v))})
    if k in tails:
        row["tail_evaluations_per_token"] = tails[k]
    R["configs"][k] = row


def checks(pre):
    same = lambda x, y: bool(all((p == q).all() for p, q in zip(outs[pre + x], outs[pre + y])))
    ident = lambda x, y: float(np.mean([(p == q).all() for p, q in zip(outs[pre + x], outs[pre + y])]))
    agree = lambda x, y: float(np.mean(np.concatenate([p[PROMPT:] == q[PROMPT:] for p, q in zip(outs[pre + x], outs[pre + y])])))
    def first_div(x, y):
        return float(np.mean([int(np.argmax(p[PROMPT:] != q[PROMPT:])) if (p[PROMPT:] != q[PROMPT:]).any() else NEW
                              for p, q in zip(outs[pre + x], outs[pre + y])]))
    C = {
        "full_softmax: fast engine (int8 screen) tokens == reference engine": same("full_softmax__fast_engine_int8_screen", "full_softmax__reference_engine"),
        "full_softmax: fast engine (no screen) tokens == reference engine": same("full_softmax__fast_engine_no_screen", "full_softmax__reference_engine"),
        "two_level exact: fast engine (int8 screen) tokens == reference engine": same("two_level_exact__fast_engine_int8_screen", "two_level_exact__reference_engine"),
        "two_level exact: fast engine (no screen) tokens == reference engine": same("two_level_exact__fast_engine_no_screen", "two_level_exact__reference_engine"),
        "two_level exact tokens == always-tail tokens (reference engine)": same("two_level_exact__reference_engine", "two_level_always_tail__reference_engine"),
        "two_level always-tail: fast engine tokens == reference engine": same("two_level_always_tail__fast_engine_int8_screen", "two_level_always_tail__reference_engine"),
        "two_level head-only: fast engine tokens == reference engine": same("two_level_head_only__fast_engine", "two_level_head_only__reference_engine"),
        "posthoc shortlist: fast engine tokens == reference engine": same("posthoc_shortlist64_on_full_softmax__fast_engine", "posthoc_shortlist64_on_full_softmax__reference_engine"),
        "head-only: fraction of decisions equal to exact greedy": agree("two_level_head_only__reference_engine", "two_level_exact__reference_engine"),
        "posthoc shortlist: fraction of decisions equal to the full softmax": agree("posthoc_shortlist64_on_full_softmax__reference_engine", "full_softmax__reference_engine")}
    if pre == "free:":
        C["head-only: fraction of 112-token continuations identical to exact greedy"] = ident("two_level_head_only__reference_engine", "two_level_exact__reference_engine")
        C["head-only: mean new tokens before the first difference from exact greedy"] = first_div("two_level_head_only__reference_engine", "two_level_exact__reference_engine")
        C["posthoc shortlist: fraction of continuations identical to the full softmax"] = ident("posthoc_shortlist64_on_full_softmax__reference_engine", "full_softmax__reference_engine")
        C["posthoc shortlist: mean new tokens before the first difference from the full softmax"] = first_div("posthoc_shortlist64_on_full_softmax__reference_engine", "full_softmax__reference_engine")
    return C


PAIRS = [   # (numerator, denominator): like-for-like ratios, same engine on both sides unless the name says otherwise
    ("two_level_exact__reference_engine", "full_softmax__reference_engine"),
    ("two_level_head_only__reference_engine", "full_softmax__reference_engine"),
    ("posthoc_shortlist64_on_full_softmax__reference_engine", "full_softmax__reference_engine"),
    ("two_level_exact__reference_engine", "two_level_always_tail__reference_engine"),
    ("two_level_head_only__reference_engine", "two_level_always_tail__reference_engine"),
    ("two_level_exact__fast_engine_int8_screen", "full_softmax__fast_engine_int8_screen"),
    ("two_level_exact__fast_engine_no_screen", "full_softmax__fast_engine_no_screen"),
    ("two_level_head_only__fast_engine", "full_softmax__fast_engine_int8_screen"),
    ("two_level_head_only__fast_engine", "full_softmax__fast_engine_no_screen"),
    ("posthoc_shortlist64_on_full_softmax__fast_engine", "full_softmax__fast_engine_int8_screen"),
    ("two_level_exact__fast_engine_int8_screen", "two_level_always_tail__fast_engine_int8_screen"),
    ("two_level_exact__fast_engine_int8_screen", "two_level_exact__fast_engine_no_screen"),
    ("full_softmax__fast_engine_int8_screen", "full_softmax__reference_engine"),
    ("full_softmax__fast_engine_no_screen", "full_softmax__reference_engine"),
    ("full_softmax__fast_engine_int8_screen", "full_softmax__fast_engine_no_screen"),
    ("two_level_exact__fast_engine_int8_screen", "two_level_exact__reference_engine"),
    ("two_level_head_only__fast_engine", "two_level_head_only__reference_engine"),
    ("count_only_greedy", "full_softmax__reference_engine"),
    ("count_only_greedy", "two_level_exact__fast_engine_int8_screen"),
]
R["checks"], R["ratios_tokens_per_s"] = {}, {}
for pre in (["free:", "forced:"] if int(A["forced"]) else ["free:"]):
    R["checks"][pre[:-1]] = checks(pre)
    rr = {}
    for x, y in PAIRS:
        sx, sy = np.array(secs[pre + x]), np.array(secs[pre + y])
        per_round = sy / sx                                      # speed ratio x / y in each round (interleaved)
        row = {"best_over_best": float(sy.min() / sx.min()), "median_over_median": float(np.median(sy) / np.median(sx)),
               "per_round_median": float(np.median(per_round)), "per_round_min": float(per_round.min()), "per_round_max": float(per_round.max())}
        if pre == "free:":                                       # bytes of each decoder's own continuation differ
            bx, by = R["configs"][pre + x]["generated_bytes"], R["configs"][pre + y]["generated_bytes"]
            row["own_bytes_per_s_ratio_median_over_median"] = float(np.median(sy) / np.median(sx) * bx / by)
        rr[f"{x} / {y}"] = row
    R["ratios_tokens_per_s"][pre[:-1]] = rr

# ---- hardware-independent quality of the decoders that are not the model's exact greedy (teacher-forced, as EXP-05) --
MS = np.array([64], dtype=np.int64)
T = Wf[1].shape[0]
acc = []
for s0 in range(0, 40000, T):
    o = ti.teacher_forced(test[s0:s0 + T + 1], MS, *Wf, heads_f, *S)
    acc.append(o[T // 2:] if s0 else o[4:])
acc = np.concatenate(acc)
R["teacher_forced_full_softmax_model_first_40k_test_tokens"] = {
    "positions": int(len(acc)), "full_softmax_top1_acc": float(acc[:, 0].mean()),
    "posthoc_shortlist64_top1_acc": float(acc[:, 1].mean()), "posthoc_shortlist64_equals_full_argmax": float(acc[:, 2].mean())}
json.dump(R, open(os.path.join(ROOT, "results", A["out"] + ".json"), "w"), indent=1)
print(json.dumps(R["checks"], indent=1))
print(json.dumps(R["teacher_forced_full_softmax_model_first_40k_test_tokens"]))
print(f"{'decoder':66s} {'tok/s best':>10s} {'median':>9s} {'bytes/s best':>12s} {'median':>9s}  label")
for k in names:
    c = R["configs"][k]
    print(f"{k:66s} {c['tokens_per_s_best']:10.0f} {c['tokens_per_s_median']:9.0f} {c['bytes_per_s_best']:12.0f} {c['bytes_per_s_median']:9.0f}  {c['label']}"
          + (f"  tails/token {c['tail_evaluations_per_token']:.3f}" if "tail_evaluations_per_token" in c else "")
          + (f"  top-1 {c['top1_accuracy_on_these_positions']:.4f}" if "top1_accuracy_on_these_positions" in c else ""))
for pre, rr in R["ratios_tokens_per_s"].items():
    print("ratios,", pre)
    for k, v in rr.items():
        print(f"  {k:103s} best {v['best_over_best']:.2f}  median {v['median_over_median']:.2f}  per-round median {v['per_round_median']:.2f} [{v['per_round_min']:.2f}, {v['per_round_max']:.2f}]")
