"""P0 step 6: decoding speed of every model in ONE process, interleaved rounds, one thread (worker p0).

  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \\
  python experiments/p0_timing.py OUT [rounds=11] [tf_stories=150] [fr_prompts=100] [esc=clean_esc64_prior,clean_esc64_prior_40M]
                                  [full=clean_full_d128L2] [dense=1M,3M] [machine=...]
Out: results/exp06clean_timing_<OUT>.json            Run with NOTHING else on the machine.

Two workloads, every model on both, every configuration once per round, the order rotated from round to round:
 TF  teacher-forced over THE SAME evaluation bytes: the first tf_stories stories of the clean evaluation set. Every model
     emits its greedy next token at every scored position, fed the true text, exactly as its bits/byte was scored:
       published models  each story from its start, no leading token, tokens 2.. predicted (06b convention), KV cache
                         over the whole story, local attention window implemented (implementations/gptneo_engine.py);
       ours              the stream SEP story SEP ..., windows of T=128; "s64" = stride 64, the scored configuration
                         (>= 64 tokens of context: every token is read twice, once as re-read context), "s128" = no
                         re-reading (context 0..127: NOT the configuration that was scored; a lower bound on cost).
     tokens/s = predictions/s; bytes/s = UTF-8 bytes of those stories / s (the same bytes for every model).
 FR  free-running greedy on the 06e/06f protocol: 100 new tokens after a 16-token prompt, KV cache, batch 1; the
     prompts are the starts of the first fr_prompts clean evaluation stories that are long enough in both tokenisers.
     tokens/s = new tokens/s (time includes reading the prompt, as in 06e/06f); bytes/s = UTF-8 bytes of the model's
     OWN continuation / s (not the same text for different models: use TF to compare models).
Engines: published models = w7's numba engine (06f) + local attention; ours = reference engine (tiny_infer.py) and the
faster engine (tiny_infer_fast.py) with and without its int8 screen of the full-vocabulary product.
Two-level model: "exact" = exact greedy (tail only when the escape probability exceeds the best candidate);
"headonly" = the tail is never computed: an APPROXIMATION (different tokens where a tail token would win).
Multiply-adds are analytic (attention over the cache ignored, as elsewhere in the repository), with the measured
numbers of core steps and tail evaluations of each workload.
"""
import json, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import numba  # noqa: E402
import tiny_infer as ti  # noqa: E402
import tiny_infer_fast as tf  # noqa: E402
import tiny_infer_tf as tt  # noqa: E402
import gptneo_engine as ge  # noqa: E402
import tinystories_common as tc  # noqa: E402
import p0_common as pc  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

OUT = sys.argv[1]
A = dict(rounds=11, tf_stories=150, fr_prompts=100, esc="clean_esc64_prior,clean_esc64_prior_40M", full="clean_full_d128L2",
         dense="1M,3M", machine="unlabelled")
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = int(v) if isinstance(A[k], int) else v
torch.set_num_threads(1)
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

ROUNDS, K, NSEQ, PROMPT, NEW = A["rounds"], A["tf_stories"], A["fr_prompts"], 16, 100
inf = tc.info()
SEP, V = inf["sep_id"], inf["vocab"]
E = pc.evalsets()
stories = json.load(open(os.path.join(ROOT, "data", "tinystories", "eval_stories.json")))
ev = pc.streams()["clean"]
sep_pos = np.flatnonzero(ev == SEP)
arr_tf = np.ascontiguousarray(ev[:sep_pos[K] + 1])               # SEP story_1 SEP ... story_K SEP
TF_BYTES = sum(len(s.encode("utf-8")) for s in stories[:K])
tk8 = Tokenizer.from_file(os.path.join(ROOT, "data", "tok", "ts_bpe8k_tokenizer.json"))
gtok = AutoTokenizer.from_pretrained("EleutherAI/gpt-neo-125M", cache_dir=os.path.join(ROOT, "models", "hf"))
gids = [np.asarray(gtok(s, add_special_tokens=False)["input_ids"], dtype=np.int64) for s in stories[:max(K, 4 * NSEQ)]]
fr_idx = [i for i in range(len(gids)) if sep_pos[i + 1] - sep_pos[i] >= 40 and len(gids[i]) >= PROMPT][:NSEQ]
assert len(fr_idx) == NSEQ
fr_ours = [np.ascontiguousarray(ev[sep_pos[i]:sep_pos[i] + PROMPT]) for i in fr_idx]     # SEP + first 15 story tokens
fr_dense = [np.ascontiguousarray(gids[i][:PROMPT]) for i in fr_idx]
R = {"machine": A["machine"], "args": A, "threads": {"torch": torch.get_num_threads(), "numba": numba.get_num_threads(),
                                                    "env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")}},
     "loadavg_start": os.getloadavg(), "rounds": ROUNDS,
     "workload_tf": {"stories": K, "utf8_bytes": TF_BYTES, "tokens_8k_predicted": int(len(arr_tf) - 1),
                     "tokens_gpt2_predicted": int(sum(len(g) - 1 for g in gids[:K])), "longest_story_gpt2_tokens": int(max(len(g) for g in gids[:K]))},
     "workload_fr": {"prompts": NSEQ, "prompt_tokens": PROMPT, "new_tokens": NEW}, "checks": {}, "configs": {}}
assert numba.get_num_threads() == 1 and torch.get_num_threads() == 1, "run with NUMBA_NUM_THREADS=1 OMP_NUM_THREADS=1"
CFG = []                                                        # (name, workload, fn, meta)


def add(name, wl, fn, **meta):
    CFG.append((name, wl, fn, meta))


# ---- published models ----------------------------------------------------------------------------------------
for M in [m for m in A["dense"].split(",") if m]:
    model = AutoModelForCausalLM.from_pretrained(f"roneneldan/TinyStories-{M}", cache_dir=os.path.join(ROOT, "models", "hf")).eval()
    cfg = model.config
    W, heads, local, window = ge.load(model)
    d, L, Vd = cfg.hidden_size, cfg.num_layers, cfg.vocab_size
    core, outl = L * (4 * d * d + 2 * d * (cfg.intermediate_size or 4 * d)), Vd * d
    # checks: logits on the longest timing story (exercises the local window when > 256 tokens), greedy vs PyTorch
    j = int(np.argmax([len(g) for g in gids[:K]]))
    mine = ge.logits_tf(gids[j], *W, heads, local, window)
    with torch.no_grad():
        ref = model(input_ids=torch.from_numpy(gids[j])[None]).logits[0].numpy()

    def gen_manual(p, model=model):
        out = model(input_ids=p, use_cache=True)
        pkv = out.past_key_values
        nxt = out.logits[0, -1].argmax()
        res = [int(nxt)]
        for _ in range(NEW - 1):
            out = model(input_ids=nxt.view(1, 1), past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            nxt = out.logits[0, -1].argmax()
            res.append(int(nxt))
        return np.asarray(res)
    with torch.no_grad():
        same = [bool((ge.generate(p, NEW, *W, heads, local, window)[PROMPT:] == gen_manual(torch.from_numpy(p)[None])).all()) for p in fr_dense[:20]]
    pred = [ge.teacher_forced(g, *W, heads, local, window) for g in gids[:K]]
    corr = int(sum(int((p == g[1:]).sum()) for p, g in zip(pred, gids[:K])))
    chk = {"logits_story_gpt2_tokens": int(len(gids[j])), "logits_max_abs_diff_vs_pytorch": float(np.abs(mine - ref).max()),
           "logits_argmax_agreement_vs_pytorch": float((mine.argmax(-1) == ref.argmax(-1)).mean()),
           "greedy_sequences_identical_to_pytorch_of_20": int(sum(same)), "tf_top1_engine": corr / R["workload_tf"]["tokens_gpt2_predicted"]}
    pp = os.path.join(pc.P0, f"dense_{M}_perstory.json")
    if os.path.exists(pp):                                      # top-1 of the PyTorch evaluation on the same stories
        ps = json.load(open(pp))
        chk["tf_top1_pytorch_eval"] = sum(ps["correct_tokens_2on"][E["clean"][i]["union"]] for i in range(K)) / R["workload_tf"]["tokens_gpt2_predicted"]
    R["checks"][f"dense_{M}"] = chk
    print("check dense", M, chk, flush=True)
    del model, mine, ref
    npred = R["workload_tf"]["tokens_gpt2_predicted"]
    add(f"dense_{M}|TF", "tf", lambda W=W, heads=heads, local=local, window=window: [ge.teacher_forced(g, *W, heads, local, window) for g in gids[:K]],
        model=f"TinyStories-{M}", engine="w7 numba engine + local attention", predictions=npred, core_steps=npred, tails=npred,
        madds_core=core, madds_output_full=outl, madds_head=0)
    add(f"dense_{M}|FR", "fr", lambda W=W, heads=heads, local=local, window=window: [ge.generate(p, NEW, *W, heads, local, window) for p in fr_dense],
        model=f"TinyStories-{M}", engine="w7 numba engine + local attention", predictions=NSEQ * NEW, core_steps=NSEQ * (PROMPT + NEW - 1),
        tails=NSEQ * NEW, madds_core=core, madds_output_full=outl, madds_head=0, decode="gpt2")

# ---- ours ----------------------------------------------------------------------------------------------------
IDXC = {}
for NAME in [n for n in (A["esc"] + "," + A["full"]).split(",") if n]:
    meta = json.load(open(os.path.join(ROOT, "results", f"exp06_ts_{NAME}.json")))
    a_ = meta["args"]
    FULL, m, d, L, T = bool(int(a_["full"])), int(a_["m"]), int(a_["d"]), int(a_["L"]), int(a_["T"])
    state = torch.load(os.path.join(ROOT, "data", "ckpt", f"ts_{NAME}.pt"), map_location="cpu")
    core, outl = L * 12 * d * d, V * d
    npred = len(arr_tf) - 1
    tokp = os.path.join(pc.P0, f"tok_{NAME}.npz")
    tokz = np.load(tokp) if os.path.exists(tokp) else None
    chk = {}
    if FULL:
        W, heads = ti.load(state)
        FW = tf.prepare(W); SC = tf.prepare_screen(FW[0])
        z = np.zeros(1, dtype=np.uint64); zi = np.zeros(1, dtype=np.int32)
        S0 = tf.prepare_index(z, zi, z, zi, z, zi, zi)
        variants = {
            "ref": (lambda s, W=W, heads=heads: tt.tf_full_ref(arr_tf, s, *W, heads),
                    lambda p, W=W, heads=heads: ti.generate(p, NEW, 0, *W, heads, z, zi, z, zi, z, zi, zi)),
            "fast_noscreen": (lambda s, FW=FW, heads=heads: tt.tf_full_fast(arr_tf, s, *FW, heads, *tf.NO_SCREEN),
                              lambda p, FW=FW, heads=heads: tf.generate_fast(p, NEW, 0, *FW, heads, *S0, *tf.NO_SCREEN)),
            "fast_int8screen": (lambda s, FW=FW, heads=heads, SC=SC: tt.tf_full_fast(arr_tf, s, *FW, heads, *SC),
                                lambda p, FW=FW, heads=heads, SC=SC: tf.generate_fast(p, NEW, 0, *FW, heads, *S0, *SC))}
        ref_tf = None
        for vn, (ftf, ffr) in variants.items():
            for s in (T // 2, T):
                p, _, st = ftf(s)
                if ref_tf is None:
                    ref_tf = {}
                if s not in ref_tf:
                    ref_tf[s] = p
                chk[f"tf_s{s}_{vn}_identical_to_ref_engine"] = bool((p == ref_tf[s]).all())
                if vn == "ref" or s == T // 2 or vn == "fast_int8screen":
                    add(f"{NAME}|full|{vn}|TF_s{s}", "tf", lambda ftf=ftf, s=s: ftf(s), model=NAME, engine=vn, predictions=npred, core_steps=int(st),
                        tails=npred, madds_core=core, madds_output_full=outl, madds_head=0, scored_configuration=bool(s == T // 2))
            fr = [ffr(p) for p in fr_ours]
            if vn == "ref":
                ref_fr = fr
            chk[f"fr_{vn}_identical_to_ref_engine"] = bool(all((x == y).all() for x, y in zip(fr, ref_fr)))
            add(f"{NAME}|full|{vn}|FR", "fr", lambda ffr=ffr: [ffr(p) for p in fr_ours], model=NAME, engine=vn, predictions=NSEQ * NEW,
                core_steps=NSEQ * (PROMPT + NEW - 1), tails=NSEQ * NEW, madds_core=core, madds_output_full=outl, madds_head=0, decode="bpe8k")
        chk["tf_top1_engine"] = float((ref_tf[T // 2] == arr_tf[1:]).mean())
        if tokz is not None:
            ok = tokz["exact_ok_clean"][:npred] > 0.5
            chk["tf_positions_where_engine_and_pytorch_eval_disagree_on_correctness"] = int(((ref_tf[T // 2] == arr_tf[1:]) != ok).sum())
            chk["tf_top1_pytorch_eval"] = float(ok.mean())
    else:
        W, heads, ew, eb, aa, off = ti.load_escape(state)
        n_index = int(meta["index_tokens"])
        if n_index not in IDXC:
            IDX = tc.cached_index(n_index, V)
            IDXC[n_index] = (IDX, tf.prepare_index_escape(*IDX))
        IDX, EI = IDXC[n_index]
        FW = tf.prepare(W); SC = tf.prepare_screen(FW[0])
        variants = {
            "ref": (lambda s, mode, W=W, heads=heads, ew=ew, eb=eb, aa=aa, off=off, IDX=IDX: tt.tf_escape_ref(arr_tf, s, m, mode, *W, heads, ew, eb, aa, off, *IDX),
                    lambda p, mode, W=W, heads=heads, ew=ew, eb=eb, aa=aa, off=off, IDX=IDX: ti.generate_escape(p, NEW, m, mode, *W, heads, ew, eb, aa, off, *IDX)),
            "fast_noscreen": (lambda s, mode, FW=FW, heads=heads, ew=ew, eb=eb, aa=aa, off=off, EI=EI: tt.tf_escape_fast(arr_tf, s, m, mode, *FW, heads, ew, eb, aa, off, *EI, *tf.NO_SCREEN),
                              lambda p, mode, FW=FW, heads=heads, ew=ew, eb=eb, aa=aa, off=off, EI=EI: tf.generate_escape_fast(p, NEW, m, mode, *FW, heads, ew, eb, aa, off, *EI, *tf.NO_SCREEN)),
            "fast_int8screen": (lambda s, mode, FW=FW, heads=heads, ew=ew, eb=eb, aa=aa, off=off, EI=EI, SC=SC: tt.tf_escape_fast(arr_tf, s, m, mode, *FW, heads, ew, eb, aa, off, *EI, *SC),
                                lambda p, mode, FW=FW, heads=heads, ew=ew, eb=eb, aa=aa, off=off, EI=EI, SC=SC: tf.generate_escape_fast(p, NEW, m, mode, *FW, heads, ew, eb, aa, off, *EI, *SC))}
        ref_tf, ref_fr = {}, {}
        for vn, (ftf, ffr) in variants.items():
            for mode, mn in ((0, "exact"), (2, "headonly")):
                if mode == 2 and vn == "fast_noscreen":
                    continue                                    # the screen plays no part when the tail is never computed
                for s in (T // 2, T):
                    p, tl, st = ftf(s, mode)
                    ref_tf.setdefault((s, mode), p)
                    chk[f"tf_s{s}_{mn}_{vn}_identical_to_ref_engine"] = bool((p == ref_tf[(s, mode)]).all())
                    if s == T // 2 or (mode == 0 and vn in ("ref", "fast_int8screen")):
                        add(f"{NAME}|{mn}|{vn}|TF_s{s}", "tf", lambda ftf=ftf, s=s, mode=mode: ftf(s, mode), model=NAME, engine=vn, predictions=npred,
                            core_steps=int(st), tails=int(tl), madds_core=core, madds_output_full=outl, madds_head=(m + 1) * d,
                            approximate=bool(mode == 2), scored_configuration=bool(s == T // 2))
                fr = [ffr(p, mode) for p in fr_ours]
                ref_fr.setdefault(mode, fr)
                chk[f"fr_{mn}_{vn}_identical_to_ref_engine"] = bool(all((x[0] == y[0]).all() for x, y in zip(fr, ref_fr[mode])))
                add(f"{NAME}|{mn}|{vn}|FR", "fr", lambda ffr=ffr, mode=mode: [ffr(p, mode) for p in fr_ours], model=NAME, engine=vn,
                    predictions=NSEQ * NEW, core_steps=NSEQ * (PROMPT + NEW - 1), tails=int(sum(int(x[1]) for x in fr)), madds_core=core,
                    madds_output_full=outl, madds_head=(m + 1) * d, approximate=bool(mode == 2), decode="bpe8k")
        at_tf = variants["ref"][0](T // 2, 1)[0]                # always-tail: must give the exact-greedy tokens
        at_fr = [variants["ref"][1](p, 1) for p in fr_ours]
        chk["tf_exact_identical_to_always_tail"] = bool((at_tf == ref_tf[(T // 2, 0)]).all())
        chk["fr_exact_identical_to_always_tail"] = bool(all((x[0] == y[0]).all() for x, y in zip(at_fr, ref_fr[0])))
        chk["fr_headonly_sequences_identical_to_exact"] = float(np.mean([(x[0] == y[0]).all() for x, y in zip(ref_fr[2], ref_fr[0])]))
        chk["tf_headonly_tokens_identical_to_exact"] = float((ref_tf[(T // 2, 2)] == ref_tf[(T // 2, 0)]).mean())
        chk["tf_top1_engine_exact"] = float((ref_tf[(T // 2, 0)] == arr_tf[1:]).mean())
        chk["tf_top1_engine_headonly"] = float((ref_tf[(T // 2, 2)] == arr_tf[1:]).mean())
        if tokz is not None:
            ok = tokz["exact_ok_clean"][:npred] > 0.5
            chk["tf_positions_where_engine_and_pytorch_eval_disagree_on_correctness"] = int(((ref_tf[(T // 2, 0)] == arr_tf[1:]) != ok).sum())
            chk["tf_top1_pytorch_eval_exact"] = float(ok.mean())
            chk["tf_tail_rate_pytorch_eval"] = float(tokz["need_tail_clean"][:npred].mean())
    R["checks"][NAME] = chk
    print("check", NAME, chk, flush=True)

# ---- timing: every configuration once per round, order rotated ----------------------------------------------------
for name, wl, fn, meta in CFG:
    fn()                                                        # everything compiled and warm before round 0
secs = {name: [] for name, _, _, _ in CFG}
outs = {}
import psutil  # noqa: E402


def others_running():
    """other processes in state running (stopped processes do not count), as [pid, name, first arguments]."""
    out = []
    for pr in psutil.process_iter(["pid", "name", "status", "cmdline"]):
        if pr.info["pid"] != os.getpid() and pr.info["status"] == psutil.STATUS_RUNNING:
            out.append([pr.info["pid"], pr.info["name"], " ".join((pr.info["cmdline"] or [])[:3])[:80]])
    return out


R["other_processes_in_running_state_at_start"] = others_running()
cpu0 = psutil.cpu_times()
t_start = time.time()
for r in range(ROUNDS):
    order = CFG[r % len(CFG):] + CFG[:r % len(CFG)]
    if r % 2:
        order = order[::-1]
    for name, wl, fn, meta in order:
        t0 = time.perf_counter()
        o = fn()
        secs[name].append(time.perf_counter() - t0)
        outs[name] = o
    print("round", r, round(time.time() - t_start), "s", flush=True)
R["timing_seconds_total"] = time.time() - t_start
cpu1 = psutil.cpu_times()
busy = (sum(cpu1) - cpu1.idle - getattr(cpu1, "iowait", 0.0)) - (sum(cpu0) - cpu0.idle - getattr(cpu0, "iowait", 0.0))
R["cores_busy_during_rounds_system_wide"] = busy / R["timing_seconds_total"]      # 1.0 = this process alone on the machine
R["cores_stolen_by_hypervisor_during_rounds"] = (getattr(cpu1, "steal", 0.0) - getattr(cpu0, "steal", 0.0)) / R["timing_seconds_total"]   # included in "busy"
R["other_processes_in_running_state_at_end"] = others_running()
R["loadavg_end"] = os.getloadavg()
for name, wl, fn, meta in CFG:
    s = np.array(secs[name]); o = outs[name]
    if wl == "tf":
        nbytes, ntok = TF_BYTES, meta["predictions"]
    else:
        ntok = NSEQ * NEW
        if meta["decode"] == "gpt2":
            nbytes = sum(len(gtok.decode(x[PROMPT:]).encode("utf-8")) for x in o)
        else:
            nbytes = sum(len(tk8.decode([int(t) for t in (x[0] if isinstance(x, tuple) else x)[PROMPT:]], skip_special_tokens=False).encode("utf-8")) for x in o)
    madds = meta["core_steps"] * meta["madds_core"] + meta["predictions"] * meta["madds_head"] + meta["tails"] * meta["madds_output_full"]
    row = dict(meta)
    row.pop("decode", None)
    row.update(workload=wl, seconds=[float(x) for x in s], seconds_best=float(s.min()), seconds_median=float(np.median(s)),
               tokens=int(ntok), utf8_bytes=int(nbytes), bytes_per_token=nbytes / ntok,
               tokens_per_s_best=ntok / float(s.min()), tokens_per_s_median=ntok / float(np.median(s)),
               bytes_per_s_best=nbytes / float(s.min()), bytes_per_s_median=nbytes / float(np.median(s)),
               spread_max_over_min=float(s.max() / s.min()), tail_evaluations_per_prediction=meta["tails"] / meta["predictions"],
               core_steps_per_prediction=meta["core_steps"] / meta["predictions"],
               madds_per_token=madds / ntok, madds_per_byte=madds / nbytes, madds_per_s_best=madds / float(s.min()))
    R["configs"][name] = row
    print(f"{name:55s} {wl} tok/s best {row['tokens_per_s_best']:9.0f} med {row['tokens_per_s_median']:9.0f}  bytes/s best {row['bytes_per_s_best']:9.0f} "
          f"med {row['bytes_per_s_median']:9.0f}  madds/byte {row['madds_per_byte'] / 1e3:8.1f}k  spread {row['spread_max_over_min']:.2f}", flush=True)
json.dump(R, open(os.path.join(ROOT, "results", f"exp06clean_timing_{OUT}.json"), "w"), indent=1)
