"""Laptop kit: our two-level TinyStories model and the published TinyStories dense models timed in ONE process,
interleaved over several rounds, on one thread, all in compiled engines of the same kind (worker r2). This gives
same-machine, same-session speed ratios; separate runs of the single scripts (06e, 06f) differed by 10-25% in the cloud.

  python laptop/ts_same_session.py NAME "machine label" out=PATH [full=NAME2] [models=1M,3M] [rounds=5] [nseq=50] [check=20] [hf_cache=DIR]
     full=NAME2: also time the full-softmax model of the SAME core and the same 8,192-token vocabulary (06d ... full=1),
     the equal-vocabulary opponent the audit of 2026-12-22 asks for (M20.2: the factor over the published models is
     their 50,257-token output layer).
In : data/ckpt/ts_NAME.pt, results/exp06_ts_NAME.json (from experiments/06d_tinystories_escape.py), the successor
     index, data/tinystories/eval_stories.json; the published models are downloaded from the Hugging Face hub
     (roneneldan/TinyStories-<size>; tokenizer EleutherAI/gpt-neo-125M) into models/hf.
Out: the JSON named by out=.
Protocol (that of 06e and 06f): greedy, KV cache, batch 1, one thread; 100 new tokens after a 16-token prompt;
ours: the separator plus the first 15 tokens of each of the first nseq evaluation stories with >= 40 tokens;
published models: the first 16 GPT-2 tokens of each of the first nseq evaluation stories with >= 16 tokens.
Bytes/s = UTF-8 bytes of the decoded new tokens / seconds (the tokenizers differ, so tokens/s are not comparable).
Engines: ours = implementations/tiny_infer.py (reference engine) and implementations/tiny_infer_fast.py (w8's
faster engine, same tokens); published = laptop/laptop_gptneo_engine.py (06f's engine). Checks stored in the output:
the fast engine's tokens equal the reference engine's; exact greedy equals always-tail; the GPT-Neo engine's logits
and greedy tokens equal PyTorch's.
"""
import json, os, sys, time
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"        # before numpy is imported: the BLAS behind np.dot inside numba otherwise threads the vocabulary products
import numpy as np
import torch
from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "implementations"))
sys.path.insert(0, HERE)
import tiny_infer as ti  # noqa: E402
import tiny_infer_fast as tf  # noqa: E402
import tinystories_common as tc  # noqa: E402
import laptop_gptneo_engine as gn  # noqa: E402

NAME = sys.argv[1]
machine = sys.argv[2] if len(sys.argv) > 2 else "unlabelled"
opt = dict(a.split("=", 1) for a in sys.argv[3:])
assert not set(opt) - {"out", "models", "rounds", "nseq", "check", "hf_cache", "full"}, f"unknown options {sorted(opt)}"
MODELS = [m for m in opt.get("models", "1M,3M").split(",") if m]
ROUNDS, NSEQ, NCHECK = int(opt.get("rounds", 5)), int(opt.get("nseq", 50)), int(opt.get("check", 20))
out_path = os.path.join(ROOT, opt.get("out", os.path.join("results", f"exp06_same_session_{NAME}.json")))
hf_cache = opt.get("hf_cache", os.path.join(ROOT, "models", "hf"))
torch.set_num_threads(1)
PROMPT, NEW = 16, 100
_cpu0, _wall0 = time.process_time(), time.perf_counter()
R = {"machine": machine, "threads": 1, "prompt_tokens": PROMPT, "new_tokens": NEW, "sequences": NSEQ, "rounds": ROUNDS,
     "protocol": "one process, configs interleaved in every round, greedy, KV cache, batch 1, one thread",
     "thread_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")},
     "configs": {}, "checks": {}}

# ---- our two-level model -------------------------------------------------------------------------------------------
meta = json.load(open(os.path.join(ROOT, "results", f"exp06_ts_{NAME}.json")))
assert not int(meta["args"]["full"]), "NAME must be a two-level model (full=0)"
m = int(meta["args"]["m"])
state = torch.load(os.path.join(ROOT, "data", "ckpt", f"ts_{NAME}.pt"), map_location="cpu")
inf = tc.info()
SEP = inf["sep_id"]
tk = Tokenizer.from_file(os.path.join(ROOT, "data", "tok", "ts_bpe8k_tokenizer.json"))
ev = tc.load_eval().astype(np.int64)
story_starts = np.flatnonzero(ev[:-1] == SEP)
starts = [int(s) for s, e in zip(story_starts, list(story_starts[1:]) + [len(ev)]) if e - s >= 40][:NSEQ]
W, heads, ew, eb, a, off = ti.load_escape(state)
IDX = tc.cached_index(int(meta["index_tokens"]), W[0].shape[0])
FW = tf.prepare(W); SC = tf.prepare_screen(FW[0]); E = tf.prepare_index_escape(*IDX)
ours_bytes = lambda res: sum(len(tk.decode([int(t) for t in r[0][PROMPT:]], skip_special_tokens=False).encode("utf-8")) for r in res)
ref = lambda mode: (lambda: [ti.generate_escape(ev[s:s + PROMPT], NEW, m, mode, *W, heads, ew, eb, a, off, *IDX) for s in starts])
fast = lambda mode: (lambda: [tf.generate_escape_fast(ev[s:s + PROMPT], NEW, m, mode, *FW, heads, ew, eb, a, off, *E, *SC) for s in starts])
cfg = {"ours_exact_reference_engine": (ref(0), ours_bytes), "ours_exact_fast_engine": (fast(0), ours_bytes),
       "ours_head_only_reference_engine": (ref(2), ours_bytes), "ours_head_only_fast_engine": (fast(2), ours_bytes),
       "ours_always_tail_reference_engine": (ref(1), ours_bytes), "ours_always_tail_fast_engine": (fast(1), ours_bytes)}
R["ours"] = {"name": NAME, "m": m, "d": int(meta["args"]["d"]), "L": int(meta["args"]["L"]), "core_params": meta["core_params"],
             "index_bytes": meta["shortlist_index_bytes"], "index_tokens": meta["index_tokens"], "trained_tokens": meta["args"]["tokens"],
             "trained_on": meta.get("machine"), "training_device": meta.get("device", "cpu"),
             "eval_bits_per_byte_excl_first_token": meta["eval"].get("bits_per_byte_excl_first_token"),
             "eval_bits_per_byte_content": meta["eval"].get("bits_per_byte_content")}
R["data"] = {"clean_marker_present": os.path.exists(os.path.join(ROOT, "data", "tinystories", ".clean_v1")),
             "eval_stories": inf["eval"]["stories"], "train_tokens": inf["train"]["tokens_incl_separators"],
             "note": "clean_marker_present false means the RAW TinyStories files (30% of validation stories verbatim in train: contaminated, M20.1)"}

# ---- the same core with a full softmax over the same vocabulary (equal-vocabulary opponent) -------------------------
if opt.get("full"):
    metaF = json.load(open(os.path.join(ROOT, "results", f"exp06_ts_{opt['full']}.json")))
    assert int(metaF["args"]["full"]), "full= must name a model trained with full=1"
    WF, headsF = ti.load(torch.load(os.path.join(ROOT, "data", "ckpt", f"ts_{opt['full']}.pt"), map_location="cpu"))
    FWF = tf.prepare(WF); SCF = tf.prepare_screen(FWF[0])
    _z, _zi = np.zeros(1, dtype=np.uint64), np.zeros(1, dtype=np.int32)
    S0 = tf.prepare_index(_z, _zi, _z, _zi, _z, _zi, _zi)
    cfg["full_softmax_same_core_reference_engine"] = ((lambda: [(ti.generate(ev[s:s + PROMPT], NEW, 0, *WF, headsF, _z, _zi, _z, _zi, _z, _zi, _zi), 0) for s in starts]), ours_bytes)
    cfg["full_softmax_same_core_fast_engine"] = ((lambda: [(tf.generate_fast(ev[s:s + PROMPT], NEW, 0, *FWF, headsF, *S0, *SCF), 0) for s in starts]), ours_bytes)
    R["full_softmax_same_core"] = {"name": opt["full"], "d": int(metaF["args"]["d"]), "L": int(metaF["args"]["L"]), "core_params": metaF["core_params"],
                                   "trained_tokens": metaF["args"]["tokens"], "trained_on": metaF.get("machine"), "training_device": metaF.get("device", "cpu"),
                                   "eval_bits_per_byte_excl_first_token": metaF["eval"].get("bits_per_byte_excl_first_token")}

# ---- published dense models ----------------------------------------------------------------------------------------
if MODELS:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    gtok = AutoTokenizer.from_pretrained("EleutherAI/gpt-neo-125M", cache_dir=hf_cache)
    stories = json.load(open(os.path.join(ROOT, "data", "tinystories", "eval_stories.json")))
    gprompts = []
    for s in stories:
        t = gtok(s, add_special_tokens=False)["input_ids"]
        if len(t) >= PROMPT:
            gprompts.append(np.asarray(t[:PROMPT], dtype=np.int64))
        if len(gprompts) == NSEQ:
            break
    gbytes = lambda res: sum(len(gtok.decode(r[PROMPT:]).encode("utf-8")) for r in res)
    R["published"] = {}
for M in MODELS:
    repo = f"roneneldan/TinyStories-{M}"
    hf = AutoModelForCausalLM.from_pretrained(repo, cache_dir=hf_cache).eval()
    c = hf.config
    assert PROMPT + NEW <= c.window_size
    GW, gh = gn.load_weights(hf)
    key = f"TinyStories-{M}_engine"
    cfg[key] = ((lambda GW=GW, gh=gh: [gn.generate(p, NEW, *GW, gh) for p in gprompts]), gbytes)
    d, V = c.hidden_size, c.vocab_size
    qp = os.path.join(ROOT, "results", f"exp06clean_dense_{M}.json")          # p0's evaluation on the de-duplicated data
    q = json.load(open(qp)).get("clean", {}) if os.path.exists(qp) else {}
    R["published"][M] = {"repo": repo, "d": d, "layers": c.num_layers, "heads": gh, "vocab": V,
                         "madds_per_token_core": int(c.num_layers * (4 * d * d + 2 * d * (c.intermediate_size or 4 * d))),
                         "madds_per_token_output_layer": int(V * d),
                         "eval_bits_per_byte_excl_first_token": (q.get("all") or {}).get("bits_per_byte_excl_first_token"),
                         "eval_bits_per_byte_excl_first_token_strict": (q.get("strict_flag0") or {}).get("bits_per_byte_excl_first_token"),
                         "quality_source": f"results/exp06clean_dense_{M}.json (hardware-independent, clean evaluation set, evaluated in the cloud by worker p0)" if q else None}
    # check 1: logits against PyTorch, one teacher-forced story
    seq = np.asarray(gtok(stories[0], add_special_tokens=False)["input_ids"][:120], dtype=np.int64)
    mine = gn.logits_tf(seq, *GW, gh)
    with torch.no_grad():
        pt = hf(input_ids=torch.from_numpy(seq)[None]).logits[0].numpy()
    ck = {"logits_max_abs_diff": float(np.abs(mine - pt).max()), "logits_argmax_agreement": float((mine.argmax(-1) == pt.argmax(-1)).mean())}
    # check 2: greedy continuations against the PyTorch KV-cache loop of 06f (the cache object is passed back as returned)
    res = [gn.generate(p, NEW, *GW, gh) for p in gprompts[:NCHECK]]
    same = 0
    with torch.no_grad():
        for p, r in zip(gprompts[:NCHECK], res):
            o = hf(input_ids=torch.from_numpy(p)[None], use_cache=True)
            nxt = o.logits[0, -1].argmax(); pt_out = [int(nxt)]
            for _ in range(NEW - 1):
                o = hf(input_ids=nxt.view(1, 1), past_key_values=o.past_key_values, use_cache=True)
                nxt = o.logits[0, -1].argmax(); pt_out.append(int(nxt))
            same += int(np.array_equal(np.asarray(pt_out), r[PROMPT:]))
    ck.update(greedy_sequences_identical_to_pytorch=same, greedy_sequences_checked=len(res))
    R["checks"][key] = ck
    print(key, ck, flush=True)
    del hf

# ---- warm up (compile), then interleaved rounds ----------------------------------------------------------------------
outs, nbytes = {}, {}
for k, (fn, bfn) in cfg.items():
    outs[k] = fn(); nbytes[k] = bfn(outs[k])
secs = {k: [] for k in cfg}
for r in range(ROUNDS):
    for k, (fn, _) in cfg.items():
        t0 = time.perf_counter()
        fn()
        secs[k].append(time.perf_counter() - t0)
    print("round", r, {k: round(nbytes[k] / v[-1]) for k, v in secs.items()}, "bytes/s", flush=True)
ntok = len(starts) * NEW
for k, v in secs.items():
    n = (len(starts) if k.startswith(("ours", "full")) else len(gprompts)) * NEW
    R["configs"][k] = {"seconds_all_rounds": v, "generated_utf8_bytes": nbytes[k], "new_tokens": n,
                       "bytes_per_s_best": nbytes[k] / min(v), "bytes_per_s_median": nbytes[k] / float(np.median(v)),
                       "new_tokens_per_s_best": n / min(v), "new_tokens_per_s_median": n / float(np.median(v))}
    if k.startswith("ours"):
        R["configs"][k]["tail_evaluations_per_new_token"] = sum(int(x[1]) for x in outs[k]) / n
eq = lambda x, y: bool(all(np.array_equal(p[0], q[0]) for p, q in zip(outs[x], outs[y])))
R["checks"]["ours"] = {"fast_engine_tokens_equal_reference_engine_exact": eq("ours_exact_fast_engine", "ours_exact_reference_engine"),
                       "fast_engine_tokens_equal_reference_engine_head_only": eq("ours_head_only_fast_engine", "ours_head_only_reference_engine"),
                       "exact_equals_always_tail": eq("ours_exact_reference_engine", "ours_always_tail_reference_engine"),
                       "head_only_sequences_identical_to_exact": float(np.mean([np.array_equal(p[0], q[0]) for p, q in
                                                                                 zip(outs["ours_head_only_reference_engine"], outs["ours_exact_reference_engine"])]))}
R["ratios_bytes_per_s"] = {}
for key in ("best", "median"):
    f = lambda x, y: R["configs"][x][f"bytes_per_s_{key}"] / R["configs"][y][f"bytes_per_s_{key}"]
    rr = {"ours_exact_fast_engine / ours_exact_reference_engine": f("ours_exact_fast_engine", "ours_exact_reference_engine"),
          "ours_exact_reference_engine / ours_always_tail_reference_engine": f("ours_exact_reference_engine", "ours_always_tail_reference_engine")}
    if opt.get("full"):                           # equal vocabulary, same core, same engine on both sides
        rr["ours_exact_reference_engine / full_softmax_same_core_reference_engine"] = f("ours_exact_reference_engine", "full_softmax_same_core_reference_engine")
        rr["ours_exact_fast_engine / full_softmax_same_core_fast_engine"] = f("ours_exact_fast_engine", "full_softmax_same_core_fast_engine")
        rr["ours_head_only_reference_engine / full_softmax_same_core_reference_engine (head-only is approximate)"] = f("ours_head_only_reference_engine", "full_softmax_same_core_reference_engine")
        rr["ours_head_only_fast_engine / full_softmax_same_core_fast_engine (head-only is approximate)"] = f("ours_head_only_fast_engine", "full_softmax_same_core_fast_engine")
    for M in MODELS:
        for o in ("ours_exact_reference_engine", "ours_exact_fast_engine", "ours_head_only_reference_engine", "ours_head_only_fast_engine"):
            rr[f"{o} / TinyStories-{M}_engine"] = f(o, f"TinyStories-{M}_engine")
    R["ratios_bytes_per_s"][key] = rr
if opt.get("full"):
    R["checks"]["full_softmax_fast_engine_tokens_equal_reference_engine"] = eq("full_softmax_same_core_fast_engine", "full_softmax_same_core_reference_engine")
R["note"] = ("The published models run in the 06f engine, which is of the same kind as our REFERENCE engine; ratios with our fast engine "
             "compare a tuned engine with an untuned one and say so in their name. Quality (bits/byte) is hardware-independent: ours is "
             "from the training run named in ours.trained_on, the published models' from the files named in quality_source. "
             "Free-running protocol: every model continues its own text, so bytes/s of different models are over different text "
             "(experiments/p0_timing.py has the teacher-forced workload over identical bytes). The ratio over the published models is "
             "mostly their 50,257-token output layer (M20.2); the like-for-like ratio is the one over full_softmax_same_core.")
R["process_cpu_seconds_over_wall_seconds"] = (time.process_time() - _cpu0) / (time.perf_counter() - _wall0)
R["sample_continuation"] = (tk.decode([int(t) for t in outs["ours_exact_reference_engine"][0][0][:PROMPT]]) + " || "
                            + tk.decode([int(t) for t in outs["ours_exact_reference_engine"][0][0][PROMPT:]]))
sys.path.insert(0, HERE)
import kit  # noqa: E402
kit.write_json_atomic(out_path, R)              # replaces with retries (Windows file locks)
print(json.dumps(R["ratios_bytes_per_s"], indent=1))
print({k: round(v["bytes_per_s_best"]) for k, v in R["configs"].items()}, "bytes/s (best)")
