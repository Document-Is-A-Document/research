#!/usr/bin/env python
"""Laptop kit (worker r2): ONE command that runs every pending target-hardware measurement, in priority order.

    .venv\\Scripts\\python.exe laptop\\run_all.py            (Windows; or double-click laptop\\run_all.bat)
    .venv/bin/python laptop/run_all.py                     (Linux)

  --list            show the steps, their time estimates and what is already done; run nothing
  --dry-run         show what would run, with the exact commands; run nothing, write nothing
  --only A,B        run only these steps        --skip A,B     leave these out
  --force           run steps again even if their output exists
  --quick           10-minute smoke run of every step with small sizes, inside the sandbox data/quick_root/
                    (copies of the scripts and truncated data: it cannot touch a real result)
  --max-minutes N   do not start a step whose estimate would take the run past N minutes
  --machine TEXT    override the machine label        --target   declare that this IS the i5-10300H laptop
  --quiet           do not echo the steps' output (it is always in logs/)

What it does: a step is skipped when its output file exists and is complete (and its last recorded run did not
fail); the others run in order, each with stdout/stderr in logs/<tag>_<step>.log; start/end time, exit code, CPU
seconds, GPU power (nvidia-smi) and the machine facts go to results/<tag>_run_manifest.json after every step; a
failed step does not stop the run; an interrupted run (Ctrl-C, power loss, closed window) is continued by running
the same command again. <tag> is "laptop" on the target laptop and "nontarget" on any other machine, and every
result file carries a machine label that starts with TARGET LAPTOP or NOT TARGET HARDWARE, so a number from
another machine can never sit in a laptop_* file. Standard library only (psutil is used when present).
"""
import argparse, ast, json, os, shutil, struct, subprocess, sys, threading, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kit  # noqa: E402

REAL_ROOT = kit.ROOT
M135, M360 = "SmolLM2-135M-Instruct", "SmolLM2-360M-Instruct"
ONE_THREAD = {"OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "NUMBA_NUM_THREADS": "1",
              "TOKENIZERS_PARALLELISM": "false"}
BAD = ("running", "failed", "interrupted", "timeout")
SUSPEND_GAP = 45.0      # seconds between two polls of a running step that can only mean the machine was asleep


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime())


def say(*a):
    try:
        print(*a, flush=True)
    except UnicodeEncodeError:
        print(*[str(x).encode("ascii", "replace").decode() for x in a], flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# completeness checks for output files (no numpy here: the runner must start in any environment)
# ---------------------------------------------------------------------------------------------------------------------
def npy_complete(path):
    """True when a .npy file has the size its header promises (np.save is not atomic: a killed run leaves a short file)."""
    try:
        with open(path, "rb") as f:
            if f.read(6) != b"\x93NUMPY":
                return False
            major = f.read(2)[0]
            hlen = struct.unpack("<H", f.read(2))[0] if major == 1 else struct.unpack("<I", f.read(4))[0]
            head = ast.literal_eval(f.read(hlen).decode("latin1"))
            n = 1
            for s in head["shape"]:
                n *= s
            return os.path.getsize(path) == f.tell() + n * int(head["descr"][2:])
    except Exception:
        return False


def zip_complete(path):
    try:
        import zipfile
        with zipfile.ZipFile(path) as z:
            return len(z.namelist()) > 0
    except Exception:
        return False


def output_complete(path, key=None):
    """(ok, reason) for one declared output; key: a top-level key a JSON result must contain to count as finished."""
    if not os.path.exists(path):
        return False, "missing"
    if path.endswith(".npy"):
        return (True, "") if npy_complete(path) else (False, "incomplete .npy")
    if path.endswith(".npz"):
        return (True, "") if zip_complete(path) else (False, "incomplete .npz")
    if path.endswith(".json") or path.endswith(".json.gz"):
        obj = kit.read_json(path)
        if obj is None:
            return False, "not complete JSON"
        if key and (not isinstance(obj, dict) or key not in obj):
            return False, f"no '{key}' in it yet (unfinished run)"
        return True, ""
    return (True, "") if os.path.getsize(path) > 0 else (False, "empty")


class Step:
    def __init__(self, name, title, cmd, outputs, minutes, gpu="no", threads=None, requires=(), when=None, protect=(),
                 fallback=None, device="cpu", keep_outputs=False, skip=None, timeout_min=None, data_ref=None, label_from=None):
        self.name, self.title, self.cmd, self.minutes = name, title, cmd, minutes
        self.outputs = [(o, None) if isinstance(o, str) else o for o in outputs]     # (relative path, required JSON key)
        self.gpu, self.threads, self.requires, self.when, self.protect = gpu, threads, tuple(requires), when, tuple(protect)
        self.fallback, self.device, self.keep_outputs, self.skip, self.timeout_min = fallback, device, keep_outputs, skip, timeout_min
        self.data_ref = data_ref        # this machine's tokenisation record: a difference from the reference is noted on the step
        self.label_from = label_from    # the script takes no label and copies it from this earlier result of the kit (documented per step)


# ---------------------------------------------------------------------------------------------------------------------
# the steps
# ---------------------------------------------------------------------------------------------------------------------
def build_steps(c):
    """c: context (quick, tag, label, cuda, root, real_root, py, facts). Commands are argument lists (no shell)."""
    q, tag, py = c.quick, c.tag, c.py
    res = lambda name: f"results/{name}"
    exp = lambda *p: os.path.join("experiments", *p)
    lap = lambda *p: os.path.join("laptop", *p)
    lab = lambda note: f"{c.label}; {note}"
    model = lambda m: os.path.join(c.real_root, "models", m)        # absolute: the sandbox of --quick has no models/
    nthr = c.facts.get("cores_physical") or c.facts.get("torch_threads") or 4
    S = []

    def out_json(path):
        return kit.read_json(os.path.join(c.root, path))

    # 0. --quick only: small inputs for the sandbox
    if q:
        S.append(Step("quick_prep", "sandbox inputs for the smoke run (truncated WikiText, reference files)",
                      [py, lap("quick_prep.py"), f"source_root={c.real_root}", "out=" + res(f"{tag}_quick_prep.json"), f"machine={c.label}"],
                      [res(f"{tag}_quick_prep.json")], 0.2))

    # 1. environment
    S.append(Step("env_check", "imports, CUDA, free VRAM, numba, files, unit tests",
                  [py, lap("env_check.py"), "out=" + res(f"{tag}_env_check.json"), f"machine={c.label}", f"models_root={c.real_root}",
                   f"tests_root={c.real_root}"],
                  [(res(f"{tag}_env_check.json"), "ok")], 3 if not q else 2))

    # 2. EXP-03c on the GPU, 3. on the CPU
    n_gpu, n_cpu, ks = ("100", "30", "2,4,8,16") if not q else ("2", "2", "2,8")
    areps = "30" if not q else "3"

    def spec(name, m, dev, n, out, extra, minutes, title, **kw):
        note = "GPU fp32" if dev == "cuda" else f"CPU, torch default threads ({nthr} physical cores)"
        return Step(name, title, [py, exp("03c_speculative_loop.py"), model(m), n, "16", lab(note), f"ks={ks}", f"device={dev}",
                                  f"out={out}", "warmup=1", "greedy_again=1", f"alpha_reps={areps}", "dedup_prompts=1"] + extra,
                    [(out, "alpha_by_k")], minutes, device=dev, **kw)

    def differs(path):
        r = out_json(path)
        if r is None:
            return None
        return int(r["configs"]["greedy"]["prompts_differing_from_reference"])

    for m, short, mg, mc in ((M135, "135M", 20, 15), (M360, "360M", 25, 22)):
        g_out = res(f"{tag}_exp03c_{m}_gpu.json")
        S.append(spec(f"spec_gpu_{short}", m, "cuda", n_gpu, g_out, [], mg if not q else 0.7,
                      f"EXP-03c lossless speculation, {m}, GPU, k = {ks}", gpu="required"))
        regen = res(f"{tag}_exp03_gen_{m}_gpu.json.gz")

        def need_regen(g_out=g_out):
            n = differs(g_out)
            if n is None:
                return False, "the GPU run has not finished"
            return (n > 0), (f"{n} prompt(s) differ from the cloud reference on this GPU" if n else
                             "not needed: plain greedy on this GPU equals the cloud reference on every prompt")

        S.append(Step(f"spec_regen_{short}", f"regenerate the greedy reference of the test prompts on the GPU ({m})",
                      [py, exp("03a_generate.py"), model(m), "0", n_gpu, "1", lab("GPU fp32"), "test_only=1", "device=cuda", f"out={regen}"],
                      [(regen, "test_prompts_differing_from_reference_file")], 3 if not q else 0.3, gpu="required", device="cuda",
                      requires=[f"spec_gpu_{short}"], when=need_regen))
        S.append(spec(f"spec_gpu_{short}_ownref", m, "cuda", n_gpu, res(f"{tag}_exp03c_{m}_gpu_ownref.json"),
                      [f"ref={regen}", "configs=self+context"], (mg * 0.6) if not q else 0.5,
                      f"EXP-03c again against the laptop-generated reference ({m})", gpu="required",
                      requires=[f"spec_regen_{short}"], when=need_regen))
    for m, short, mg, mc in ((M135, "135M", 20, 15), (M360, "360M", 25, 22)):
        S.append(spec(f"spec_cpu_{short}", m, "cpu", n_cpu, res(f"{tag}_exp03c_{m}_cpu.json"), [], mc if not q else 1.5,
                      f"EXP-03c, {m}, CPU, k = {ks} (comparison)"))

    # 4. WikiText: tokenise, train the two-level model, time it on one CPU thread
    wt_name = f"{tag}_esc64_prior"
    fs_name = f"{tag}_d128L2_dense_g80"
    tok_ref = res(f"{tag}_exp04a_tokenize_bpe8k.json")
    S.append(Step("wt_tokenize", "8k BPE and token streams of WikiText-103 (04d)", [py, exp("04d_bpe8k.py")],
                  ["data/tok/wt103_bpe8k_train.npy", "data/tok/wt103_bpe8k_test.npy", "data/tok/wt103_bpe8k_validation.npy", tok_ref],
                  6 if not q else 0.3, protect=[res("exp04a_tokenize_bpe8k.json")], requires=["quick_prep"] if q else []))
    tr = [py, exp("04g_escape_softmax.py"), wt_name, "d=128", "L=2", "m=64", "prior=1", "seed=0", "index_frac=0.8"]
    tok_gpu, tok_cpu = ("2e7", "5e6") if not q else ("2e5", "2e5")
    gpu_cmd = tr + [f"tokens={tok_gpu}", "device=cuda", "eval_bs=64", "machine=" + lab("trained on the GPU, fp32")]
    cpu_cmd = tr + [f"tokens={tok_cpu}", "device=cpu", "machine=" + lab("trained on the CPU (reduced budget)")]
    wt_out = [(res(f"exp04g_{wt_name}.json"), "test"), f"data/ckpt/{wt_name}.pt"]
    if c.cuda:
        S.append(Step("wt_train", "two-level model d=128 L=2 m=64 on WikiText-103 (04g; a1's reference configuration), GPU", gpu_cmd, wt_out,
                      15 if not q else 2, gpu="preferred", device="cuda", requires=["wt_tokenize"], data_ref=tok_ref,
                      fallback={"cmd": cpu_cmd, "device": "cpu", "minutes": 15 if not q else 2, "note": "the GPU run failed: CPU with a reduced budget"}))
    else:
        S.append(Step("wt_train", "two-level model d=128 L=2 m=64 on WikiText-103 (04g), CPU with a reduced budget (no CUDA)",
                      cpu_cmd, wt_out, 15 if not q else 2, gpu="preferred", requires=["wt_tokenize"], data_ref=tok_ref))
    S.append(Step("wt_timing", "decoding speed of that model, one CPU thread, reference and fast engine (05e)",
                  [py, exp("05e_fast_engine_real_models.py"), lab("1 CPU thread"), wt_name, "out=" + res(f"{tag}_exp05e_fast_engine.json"), "full=none"]
                  + (["nseq=10", "reps=2"] if q else []),
                  [(res(f"{tag}_exp05e_fast_engine.json"), "process_cpu_seconds_over_wall_seconds")], 8 if not q else 1.5,
                  threads=1, requires=["wt_train"]))

    # 5. TinyStories on the DE-DUPLICATED data (audit of 2026-12-22, M20.1): download, de-duplicate, tokenise, index,
    #    train the two-level model and the same core with a full softmax, time everything in one session
    ts_name, tsf_name = f"{tag}_clean_esc64_prior_40M", f"{tag}_clean_full_d128L2_40M"
    n_index, n_grad, ts_tokens = ("2e8", "6e7", "4e7") if not q else ("6e6", "3e6", "2e5")
    ts_ref = res(f"{tag}_exp06_tinystories_data.json")
    S.append(Step("ts_download", "TinyStories text files (raw) from the Hugging Face hub",
                  [py, lap("ts_setup.py"), "download", "out=" + res(f"{tag}_ts_download.json"), f"machine={c.label}"]
                  + ([f"quick_mb=48", f"source_root={c.real_root}"] if q else []),
                  [res(f"{tag}_ts_download.json")], 6 if not q else 0.5, keep_outputs=True, timeout_min=240))   # 1.9 GB: a slow line must not be cut off
    S.append(Step("ts_dedup", "remove verbatim duplicates from TinyStories (06a0): 30% of the validation stories are in the train file",
                  [py, lap("ts_setup.py"), "dedup", "out=" + res(f"{tag}_ts_dedup.json"), f"machine={c.label}"],
                  [res(f"{tag}_ts_dedup.json"), "data/tinystories/.clean_v1", res(f"{tag}_exp06a0_tinystories_dedup.json")],
                  4 if not q else 0.3, protect=[res("exp06a0_tinystories_dedup.json")], requires=["ts_download"]))
    S.append(Step("ts_tokenize", "evaluation set, 8k BPE and token streams of the clean TinyStories (06a)",
                  [py, exp("06a_tinystories_data.py")] + (["16"] if q else []),
                  ["data/tok/ts_bpe8k_train.npy", "data/tok/ts_bpe8k_eval.npy", "data/tinystories/eval_stories.json", ts_ref],
                  8 if not q else 0.5, protect=[res("exp06_tinystories_data.json")], requires=["ts_dedup"]))
    S.append(Step("ts_index", f"successor index over the first {n_index} clean tokens, with a memory check",
                  [py, lap("ts_setup.py"), "index", n_index, "out=" + res(f"{tag}_exp06_index_{int(float(n_index))}.json"), f"machine={c.label}"],
                  [res(f"{tag}_exp06_index_{int(float(n_index))}.json"), f"data/idx/ts_bpe8k_succ4_{int(float(n_index))}.npz"],
                  4 if not q else 0.3, requires=["ts_tokenize"]))

    def ts_training(step, name, title, extra, need, gpu_min, cpu_min):
        tr = [py, exp("06d_tinystories_escape.py"), name, "d=128", "L=2"] + extra + [f"tokens={ts_tokens}", "seed=0",
              f"n_index={n_index}", f"n_grad={n_grad}", f"threads={nthr}"]
        gpu_cmd = tr + ["device=cuda", "eval_bs=64", "machine=" + lab("trained on the GPU, fp32")]
        cpu_cmd = tr + ["device=cpu", "machine=" + lab(f"trained on the CPU, {nthr} threads")]
        out = [(res(f"exp06_ts_{name}.json"), "eval"), f"data/ckpt/ts_{name}.pt"]
        if c.cuda:
            S.append(Step(step, title + ", GPU", gpu_cmd, out, gpu_min if not q else 2, gpu="preferred", device="cuda", requires=need, data_ref=ts_ref,
                          fallback={"cmd": cpu_cmd, "device": "cpu", "minutes": cpu_min if not q else 2, "note": "the GPU run failed: same budget on the CPU"}))
        else:
            S.append(Step(step, title + ", CPU (no CUDA)", cpu_cmd, out, cpu_min if not q else 2, gpu="preferred", requires=need, data_ref=ts_ref))

    ts_training("ts_train", ts_name, f"two-level model d=128 L=2 on clean TinyStories, {ts_tokens} tokens (06d)", ["m=64", "prior=1"], ["ts_index"], 20, 60)
    ts_training("ts_train_full", tsf_name, f"the same core with a full softmax over the same 8,192 tokens, {ts_tokens} tokens (06d full=1)",
                ["full=1"], ["ts_tokenize"], 12, 45)
    S.append(Step("ts_timing", "our model, the same core with a full softmax, and the published TinyStories-1M/3M in one session, one CPU thread",
                  [py, lap("ts_same_session.py"), ts_name, lab("1 CPU thread"), "out=" + res(f"{tag}_exp06_same_session.json"), f"full={tsf_name}",
                   "models=1M,3M", "hf_cache=" + os.path.join(c.real_root, "models", "hf")]
                  + (["rounds=1", "nseq=6", "check=2"] if q else ["rounds=7", "nseq=50", "check=20"]),
                  [(res(f"{tag}_exp06_same_session.json"), "ratios_bytes_per_s")], 6 if not q else 1.5, threads=1, requires=["ts_train", "ts_train_full"]))
    S.append(Step("ts_evalsets", "p0's evaluation-set files (needed by its timing harness)",
                  [py, exp("p0_evalsets.py"), f"n_index={n_index}", f"n_grad={n_grad}"],
                  ["data/p0/evalsets.json", "data/tok/ts_bpe8k_evalold.npy", res(f"{tag}_exp06clean_evalsets.json")], 6 if not q else 0.5,
                  protect=[res("exp06clean_evalsets.json")], requires=["ts_tokenize"]))
    for step, name in (("ts_score", ts_name), ("ts_score_full", tsf_name)):
        S.append(Step(step, f"p0's scoring of {name} per group of stories (all / strict subset): the quality that goes with the timings",
                      [py, lap("run_portable.py"), exp("p0_score_stream.py"), "model", name, f"threads={nthr}"],
                      [(res(f"exp06clean_ts_{name}.json"), "clean")], 5 if not q else 0.5,
                      requires=["ts_train" if step == "ts_score" else "ts_train_full", "ts_evalsets"], label_from=res(f"exp06_ts_{name}.json")))
    S.append(Step("ts_timing_p0", "p0's audited timing harness: teacher-forced over identical bytes and free-running, all models in one process",
                  [py, lap("run_portable.py"), exp("p0_timing.py"), f"{tag}_run", f"esc={ts_name}", f"full={tsf_name}", "dense=1M,3M",
                   "machine=" + lab("1 CPU thread")] + (["rounds=1", "tf_stories=8", "fr_prompts=4"] if q else ["rounds=7"]),
                  [(res(f"exp06clean_timing_{tag}_run.json"), "configs")], 30 if not q else 2, threads=1,     # a round took 3.8 min in the cloud
                  requires=["ts_train", "ts_train_full", "ts_evalsets", "ts_score", "ts_score_full"]))

    # 6. hardware calibration (M0) again
    S.append(Step("hw_calibration", "hardware calibration re-run (confirms M0 on the day)",
                  [py, os.path.join("benchmarks", "hardware_calibration.py"), "out=" + res(f"{tag}_hardware_calibration.json"), f"machine={c.label}"]
                  + (["quick=1"] if q else []),
                  [(res(f"{tag}_hardware_calibration.json"), "cpu_sgemm_gflops_2048")], 4 if not q else 0.7))

    # 6b. WikiText like for like (audit finding 3, M22 c): the same core with a full softmax (a1's baseline, CPU training,
    #     so late in the order), then a1's one-process harness: full softmax and two-level, both engines, one pinned thread
    S.append(Step("wt_full_train", "full-softmax model of the same core on WikiText-103 (04e; a1's baseline configuration), CPU",
                  [py, exp("04e_core_memory.py"), fs_name, "d=128", "L=2", "mem_in=0", "mem_out=0", f"tokens={'2e7' if not q else '2e5'}", "seed=0",
                   "kn=0", "sl=0", "train_from=0.8", "machine=" + lab("trained on the CPU")],
                  [(res(f"exp04e_{fs_name}.json"), "test"), f"data/ckpt/{fs_name}.pt"], 30 if not q else 1.5, requires=["wt_tokenize"], data_ref=tok_ref))
    a1_out = res(f"{tag}_a1_timing_one_session.json")
    S.append(Step("wt_like_for_like", "a1's audited one-session timing: full softmax against two-level, same core, same vocabulary, one pinned thread",
                  [py, exp("a1_timing_one_session.py"), lab("1 CPU thread, pinned"), f"rounds={'15' if not q else '1'}", f"full={fs_name}",
                   f"two={wt_name}", f"out={tag}_a1_timing_one_session", "note=timings are of the machine named in the machine field"],
                  [(a1_out, "ratios_tokens_per_s")], 35 if not q else 4, threads=1, requires=["wt_train", "wt_full_train"]))

    def need_05e_fallback():
        if q:
            return True, "smoke run: exercised as well"
        ok = output_complete(os.path.join(c.root, a1_out), "ratios_tokens_per_s")[0]
        return (not ok), ("a1's harness did not produce its result: the simpler same-session timing instead" if not ok else
                          "not needed: a1's harness produced the like-for-like timing")

    S.append(Step("wt_full_timing", "fallback for the step before: both models timed in one session with 05e",
                  [py, exp("05e_fast_engine_real_models.py"), lab("1 CPU thread"), wt_name, f"full={fs_name}",
                   "out=" + res(f"{tag}_exp05e_with_full_softmax.json")] + (["nseq=10", "reps=2"] if q else []),
                  [(res(f"{tag}_exp05e_with_full_softmax.json"), "process_cpu_seconds_over_wall_seconds")], 12 if not q else 1.5,
                  threads=1, requires=["wt_train", "wt_full_train"], when=need_05e_fallback))

    # 7. optional, last: llama.cpp
    S.append(Step("llama_cpp", "llama.cpp baseline for SmolLM2-135M/360M (only if the llama_cpp module is installed)",
                  [py, lap("llama_baseline.py"), "out=" + res(f"{tag}_llama_cpp.json"), "machine=" + lab(f"llama.cpp, {nthr} threads"),
                   f"threads={nthr}", f"models_root={c.real_root}", f"n_test={'30' if not q else '2'}"],
                  [(res(f"{tag}_llama_cpp.json"), "runs")], 10 if not q else 1,
                  skip=None if c.facts.get("llama_cpp") else "the llama_cpp module is not installed (optional step)"))

    # 8. one page with the key numbers
    S.append(Step("summary", "collect the key numbers of all finished steps into one page",
                  [py, lap("summarize.py"), f"tag={tag}", f"machine={c.label}"], [res(f"{tag}_summary.md")], 0.1, skip="always"))
    return S


# ---------------------------------------------------------------------------------------------------------------------
class Ctx:
    pass


class Runner:
    def __init__(self, a):
        self.a = a
        c = self.c = Ctx()
        c.quick, c.py, c.real_root = a.quick, sys.executable, REAL_ROOT
        c.facts = kit.machine_facts(c.py)
        c.target = True if a.target else kit.is_target(c.facts)
        c.tag = "laptop" if c.target else "nontarget"
        c.label = a.machine if a.machine else kit.base_label(c.facts, c.target, c.quick)
        if a.machine and not a.machine.startswith((kit.TARGET_PREFIX, kit.OTHER_PREFIX)):
            c.label = (kit.TARGET_PREFIX if c.target else kit.OTHER_PREFIX) + ": " + a.machine + ("; QUICK SMOKE RUN, NOT A MEASUREMENT" if c.quick else "")
        c.prefix = kit.TARGET_PREFIX if c.target else kit.OTHER_PREFIX
        c.cuda = bool(c.facts.get("cuda_available"))
        c.root = os.path.join(REAL_ROOT, "data", "quick_root") if c.quick else REAL_ROOT
        sfx = "_quick" if c.quick else ""
        self.manifest_path = os.path.join(REAL_ROOT, "results", f"{c.tag}{sfx}_run_manifest.json")
        self.log_dir = os.path.join(REAL_ROOT, "logs")
        self.log_name = lambda step: os.path.join(self.log_dir, f"{c.tag}{sfx}_{step}.log")
        self.lock_path = os.path.join(self.log_dir, f"{c.tag}{sfx}_run_all.lock")
        self.protect_dir = os.path.join(c.root, "logs", f"{c.tag}_protect")
        self.steps = build_steps(c)
        self.by_name = {s.name: s for s in self.steps}
        self.manifest = kit.read_json(self.manifest_path) or {"kit": "laptop/run_all.py (worker r2)", "steps": {}, "runs": []}
        self.numba_layer = None
        self.rows = []
        home = os.path.expanduser("~")
        pairs = [(REAL_ROOT, "<repo>"), (REAL_ROOT.replace("\\", "/"), "<repo>"), (REAL_ROOT.replace("\\", "\\\\"), "<repo>")]
        if len(home) > 3:
            pairs += [(home, "~"), (home.replace("\\", "/"), "~"), (home.replace("\\", "\\\\"), "~")]
        self.scrub_pairs = sorted(set(pairs), key=lambda t: -len(t[0]))
        try:
            import psutil
            self.psutil = psutil
        except Exception:
            self.psutil = None

    # ---- bookkeeping ---------------------------------------------------------------------------------------------
    def scrub(self, x):
        """the repository path and the home directory (they contain the account name) are replaced in everything
        that is written to the manifest and the logs, which are meant to be pushed."""
        if isinstance(x, str):
            for full, short in self.scrub_pairs:
                x = x.replace(full, short)
            return x
        if isinstance(x, list):
            return [self.scrub(v) for v in x]
        if isinstance(x, dict):
            return {k: self.scrub(v) for k, v in x.items()}
        return x

    def save(self):
        m, c = self.manifest, self.c
        m.update(mode="quick smoke run (NOT measurements)" if c.quick else "full", tag=c.tag, machine_label=c.label,
                 is_target_laptop=c.target, machine=c.facts, root=c.root, updated_utc=now())
        kit.write_json_atomic(self.manifest_path, self.scrub(m))

    def path(self, rel):
        return rel if os.path.isabs(rel) else os.path.join(self.c.root, rel)

    def done(self, step):
        """(True, '') when every declared output exists and is complete."""
        for rel, key in step.outputs:
            ok, why = output_complete(self.path(rel), key)
            if not ok:
                return False, f"{rel}: {why}"
        return True, ""

    def label_problem(self, step):
        """every JSON result of a step must carry this machine's label prefix."""
        for rel, _ in step.outputs:
            if not rel.startswith("results/") or not (rel.endswith(".json") or rel.endswith(".json.gz")):
                continue                            # data files (data/...) are inputs of later steps, not results
            obj = kit.read_json(self.path(rel))
            if not isinstance(obj, dict):
                continue
            lab = obj.get("machine") or (obj.get("args") or {}).get("machine")
            if not isinstance(lab, str) or not lab.startswith(self.c.prefix):
                return f"{rel} carries the machine label {lab!r}, expected one starting with {self.c.prefix!r}"
        return None

    def decide(self, step, planned=()):
        """('run'|'skip'|'done', reason). planned: steps that --list / --dry-run assume will have run by then."""
        a, rec = self.a, self.manifest["steps"].get(step.name, {})
        if step.skip and step.skip != "always":
            return "skip", step.skip
        if step.gpu == "required" and not self.c.cuda:
            return "skip", "no CUDA GPU on this machine (the CPU steps cover the CPU)"
        for r in step.requires:
            if r in planned:
                return "run", f"after {r}" + (" (and only if needed: see the step's title)" if step.when else "")
        if step.when:
            ok, why = step.when()
            if not ok:
                return "skip", why
        for r in step.requires:
            if r in self.by_name and not self.done(self.by_name[r])[0]:
                return "skip", f"needs step {r}, which has not produced its output"
        ok, why = self.done(step)
        if step.skip == "always":
            return "run", "always refreshed"
        if ok and not a.force and rec.get("status") not in BAD:
            for r in step.requires:                 # an input step that ran again later makes this output stale
                rr = self.manifest["steps"].get(r, {})
                if rr.get("ended_ts") and rec.get("started_ts") and rr["ended_ts"] > rec["started_ts"]:
                    return "run", f"step {r} ran again after this output was made"
            if rec.get("command") and rec.get("machine_label"):     # the kit was updated: a step whose command changed runs again
                norm = lambda cmd, label: [str(x).replace(label, "<label>") for x in cmd]
                old_cmd = norm(rec["command"], rec["machine_label"])
                now = [norm(self.scrub(step.cmd), self.c.label)] + ([norm(self.scrub(step.fallback["cmd"]), self.c.label)] if step.fallback else [])
                if old_cmd not in now:
                    return "run", "the step's command has changed since its output was made (the kit was updated)"
            lp = self.label_problem(step)
            if lp is None:
                if step.gpu == "preferred" and self.c.cuda and rec.get("device") == "cpu":
                    return "done", f"output exists, made on the CPU; CUDA is available now: --only {step.name} --force redoes it on the GPU"
                return "done", "output exists"
            return "run", "existing output has another machine's label: " + lp
        if ok and a.force:
            return "run", "--force"
        if ok:
            return "run", f"last recorded run was '{rec.get('status')}'"
        return "run", why

    # ---- files ---------------------------------------------------------------------------------------------------
    def restore_protected(self):
        """committed reference files that a data step rewrites are restored from the backup taken before the step."""
        if not os.path.isdir(self.protect_dir):
            return
        for name in os.listdir(self.protect_dir):
            src = os.path.join(self.protect_dir, name)
            if not name.endswith(".tmp") and kit.read_json(src) is not None:      # never restore from an incomplete backup
                tmp = os.path.join(self.c.root, "results", name + ".restore.tmp")
                shutil.copyfile(src, tmp)
                kit.replace_retry(tmp, os.path.join(self.c.root, "results", name))
            kit.remove_retry(src)

    def protect_before(self, step):
        for rel in step.protect:
            p = self.path(rel)
            if os.path.exists(p) and self.c.quick:
                kit.remove_retry(p)             # the sandbox has no committed references, only an earlier smoke run's file
            elif os.path.exists(p):
                os.makedirs(self.protect_dir, exist_ok=True)
                bak = os.path.join(self.protect_dir, os.path.basename(p))
                if os.path.exists(bak) and kit.read_json(bak) is not None:
                    continue                            # an older backup is the original: never replace it with a rewritten file
                shutil.copyfile(p, bak + ".tmp")        # the backup appears under its name only when it is complete
                kit.replace_retry(bak + ".tmp", bak)

    def protect_after(self, step, ok):
        """keep this machine's version as results/<tag>_<name> with its label, say whether it equals the committed
        reference, and put the committed reference back (existing result files are never changed)."""
        notes = []
        for rel in step.protect:
            p = self.path(rel)
            base = os.path.basename(p)
            backup = os.path.join(self.protect_dir, base)
            new = kit.read_json(p) if ok else None
            ref = kit.read_json(backup) if os.path.exists(backup) else None
            if isinstance(new, dict):
                strip = lambda d: {k: v for k, v in d.items() if k not in ("seconds",)}
                same = None if ref is None else (strip(new) == strip(ref))
                mine = dict(new)
                mine.update(machine=self.c.label, identical_to_committed_reference=same, committed_reference=rel.replace(os.sep, "/"))
                kit.write_json_atomic(os.path.join(os.path.dirname(p), f"{self.c.tag}_{base}"), mine)
                if same is False:
                    notes.append(f"WARNING: {base} produced here DIFFERS from the committed reference (data or tokenizer version differ); "
                                 f"this machine's version is results/{self.c.tag}_{base}")
                elif same:
                    notes.append(f"{base} identical to the committed reference")
            if os.path.exists(backup):
                shutil.copyfile(backup, p + ".restore.tmp")
                kit.replace_retry(p + ".restore.tmp", p)
                kit.remove_retry(backup)
        return notes

    def remove_outputs(self, step):
        if step.keep_outputs:
            return
        for rel, _ in step.outputs:
            p = self.path(rel)
            if os.path.isfile(p):
                kit.remove_retry(p)

    def prepare_sandbox(self):
        """--quick: fresh copies of the code in data/quick_root/ (its data/ and results/ are kept between runs)."""
        root = self.c.root
        os.makedirs(root, exist_ok=True)
        for d in ("experiments", "implementations", "benchmarks", "laptop", "tests"):
            # copied over the old copies (not deleted first: a locked file on Windows must not stop the run, and
            # unchanged sources keep their compiled numba cache, because copy2 preserves modification times)
            shutil.copytree(os.path.join(REAL_ROOT, d), os.path.join(root, d), dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        for d in ("results", "logs", "data"):
            os.makedirs(os.path.join(root, d), exist_ok=True)

    # ---- processes -----------------------------------------------------------------------------------------------
    def kill_tree(self, pid):
        ps = self.psutil
        if ps is None:
            return
        try:
            parent = ps.Process(pid)
            procs = parent.children(recursive=True) + [parent]
        except Exception:
            return
        for p in procs:
            try:
                p.terminate()
            except Exception:
                pass
        _, alive = ps.wait_procs(procs, timeout=5)
        for p in alive:
            try:
                p.kill()
            except Exception:
                pass

    def cpu_seconds(self, pid):
        """(CPU seconds, resident memory in GB) of the step's process tree, or (None, None)."""
        ps = self.psutil
        if ps is None:
            return None, None
        try:
            parent = ps.Process(pid)
            tot, rss = 0.0, 0
            for p in [parent] + parent.children(recursive=True):
                try:
                    t = p.cpu_times()
                    tot += t.user + t.system
                    rss += p.memory_info().rss
                except Exception:
                    pass
            return tot, rss / 1e9
        except Exception:
            return None, None

    def clean_stale(self):
        """a previous runner that was killed may have left a step process alive: stop it before running anything."""
        for name, rec in self.manifest["steps"].items():
            if rec.get("status") == "running":
                pid = rec.get("pid")
                if pid and self.psutil is not None and self.psutil.pid_exists(pid):
                    try:
                        cl = " ".join(self.psutil.Process(pid).cmdline())
                    except Exception:
                        cl = ""
                    if any(os.path.basename(x) in cl for x in rec.get("command", [])[1:2]):
                        say(f"stopping the leftover process {pid} of step {name} from an earlier, interrupted run")
                        self.kill_tree(pid)
                rec["status"] = "interrupted"
                rec["note"] = "the runner stopped while this step was running (found at the next start)"

    def lock(self):
        os.makedirs(self.log_dir, exist_ok=True)
        if os.path.exists(self.lock_path):
            try:
                pid = int(open(self.lock_path).read().strip() or 0)
            except Exception:
                pid = 0
            if pid and pid != os.getpid() and self.psutil is not None and self.psutil.pid_exists(pid):
                try:
                    cl = " ".join(self.psutil.Process(pid).cmdline())
                except Exception:
                    cl = ""
                if "run_all" in cl:
                    sys.exit(f"another laptop/run_all.py is running (process {pid}); wait for it or stop it first")
        with open(self.lock_path, "w") as f:
            f.write(str(os.getpid()))

    def unlock(self):
        try:
            os.remove(self.lock_path)
        except OSError:
            pass

    def execute(self, step, cmd, device, rec, timeout_s):
        """run one command; returns (exit code or None, outcome) with outcome in ok/failed/timeout/suspended."""
        env = dict(os.environ)
        env.update(PYTHONUNBUFFERED="1", PYTHONUTF8="1", PYTHONIOENCODING="utf-8", HF_HUB_DISABLE_SYMLINKS_WARNING="1")
        if step.threads == 1:
            env.update(ONE_THREAD)
        if self.numba_layer:
            env["NUMBA_THREADING_LAYER"] = self.numba_layer
        rec["thread_env"] = {k: env.get(k) for k in ONE_THREAD}
        log_path = self.log_name(step.name)
        t0 = time.time()
        with open(log_path, "a", encoding="utf-8", errors="replace") as log:
            log.write(f"\n===== {now()} UTC  step {step.name}  machine: {self.c.label}\n===== {self.scrub(subprocess.list2cmdline(cmd))}\n")
            log.flush()
            proc = subprocess.Popen(cmd, cwd=self.c.root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, encoding="utf-8", errors="replace", bufsize=1)
            rec["pid"] = proc.pid
            self.save()

            def pump():
                for line in proc.stdout:
                    line = self.scrub(line)
                    log.write(line); log.flush()
                    if not self.a.quiet:
                        say("    | " + line.rstrip()[:230])

            th = threading.Thread(target=pump, daemon=True)
            th.start()
            power, util, mem, cpu, last, last_cpu, peak_rss = [], [], [], None, 0.0, 0.0, 0.0
            outcome = "ok"
            tick = time.time()
            try:
                while proc.poll() is None:
                    time.sleep(0.5)
                    if time.time() - tick > SUSPEND_GAP:        # the wall clock jumped: the machine slept during the step,
                        outcome = "suspended"                   # so its timings are worthless; stop it and run it again
                        self.kill_tree(proc.pid)
                        try:
                            proc.kill()
                        except Exception:
                            pass
                        break
                    tick = time.time()
                    if time.time() - last_cpu >= 5.0:           # CPU seconds of the step's process tree (cheap, every 5 s)
                        last_cpu = time.time()
                        cs, rss = self.cpu_seconds(proc.pid)
                        cpu = cs if cs is not None else cpu
                        peak_rss = max(peak_rss, rss or 0.0)
                    if time.time() - last >= 2.0:
                        last = time.time()
                        if device == "cuda" and self.c.facts.get("nvidia_smi"):
                            g = kit.gpu_sample()
                            if g:
                                for lst, k in ((power, "power_w"), (util, "util_pct"), (mem, "mem_used_mb")):
                                    if g[k] is not None:
                                        lst.append(g[k])
                    if timeout_s and time.time() - t0 > timeout_s:
                        outcome = "timeout"
                        self.kill_tree(proc.pid)
                        try:
                            proc.kill()
                        except Exception:
                            pass
                        break
            except KeyboardInterrupt:
                self.kill_tree(proc.pid)
                try:
                    proc.kill()
                except Exception:
                    pass
                th.join(timeout=5)
                log.write(f"===== interrupted {now()} UTC\n")
                raise
            proc.wait()
            th.join(timeout=10)
            log.write(f"===== exit code {proc.returncode}, {time.time() - t0:.1f} s ({outcome})\n")
        rec["seconds"] = round(time.time() - t0, 1)
        if cpu is not None:
            rec["cpu_seconds_sampled"] = round(cpu, 1)
            rec["cpu_seconds_over_wall_seconds"] = round(cpu / max(rec["seconds"], 1e-9), 2)
            rec["peak_memory_gb_sampled"] = round(peak_rss, 2)      # resident memory of the step's processes, sampled every 5 s
        if power or util:
            avg = lambda v: round(sum(v) / len(v), 1) if v else None
            rec["gpu_nvidia_smi"] = {"samples": max(len(power), len(util)), "power_w_mean": avg(power), "power_w_max": max(power) if power else None,
                                     "util_pct_mean": avg(util), "mem_used_mb_max": max(mem) if mem else None,
                                     "note": "board power as reported by nvidia-smi every 2 s during the step; not a wall-socket measurement"}
        if outcome == "ok" and proc.returncode != 0:
            outcome = "failed"
        return proc.returncode, outcome

    def run_step(self, step, why):
        c, rec_old = self.c, self.manifest["steps"].get(step.name, {})
        rec = {"title": step.title, "status": "running", "started_utc": now(), "started_ts": time.time(), "attempts": rec_old.get("attempts", 0) + 1,
               "command": step.cmd, "log": os.path.relpath(self.log_name(step.name), REAL_ROOT).replace(os.sep, "/"),
               "outputs": [o for o, _ in step.outputs], "device": step.device, "machine_label": c.label, "run_because": why}
        if self.psutil is not None:
            rec["cpu_busy_percent_before"] = self.psutil.cpu_percent(interval=0.5)
            try:
                rec["cpu_mhz_before"] = round(self.psutil.cpu_freq().current)
                b = self.psutil.sensors_battery()
                rec["on_ac_power"] = None if b is None else bool(b.power_plugged)
            except Exception:
                pass
        self.manifest["steps"][step.name] = rec
        if rec_old.get("status") in BAD or self.a.force or step.skip == "always" or "ran again" in why or "has changed" in why:
            self.remove_outputs(step)
        self.protect_before(step)
        self.save()
        tmo = lambda minutes: None if self.a.no_timeout else (step.timeout_min * 60.0 if step.timeout_min else max(1800.0, minutes * 60 * 6))
        say(f"\n=== {step.name}: {step.title}\n    estimate {step.minutes:g} min; log {rec['log']}")
        t0 = time.time()
        notes = []

        def attempt(cmd, device, minutes):
            """one command; a run during which the machine slept is repeated (twice at most)."""
            for again in range(3):
                code, outcome = self.execute(step, cmd, device, rec, tmo(minutes))
                if outcome != "suspended":
                    return code, outcome
                rec["restarts_after_suspend"] = rec.get("restarts_after_suspend", 0) + 1
                say(f"    {step.name}: the machine was suspended during the step; running it again")
                self.remove_outputs(step)
            return code, "interrupted"

        try:
            code, outcome = attempt(step.cmd, step.device, step.minutes)
            if outcome == "failed" and step.fallback and self.done(step)[0] and not self.label_problem(step):
                # e.g. a crash while the interpreter shuts down, after everything was written: keep the GPU result
                outcome = "ok"
                notes.append(f"the process ended with exit code {code} after writing complete, correctly labelled outputs; they are kept")
            if outcome in ("failed", "timeout") and step.fallback:
                say(f"    {step.name} {outcome} (exit code {code}); fallback: {step.fallback['note']}")
                rec["fallback_used"] = step.fallback["note"]
                rec["first_attempt"] = {"command": step.cmd, "exit_code": code, "outcome": outcome, "device": step.device, "seconds": rec.get("seconds"),
                                        "gpu_nvidia_smi": rec.pop("gpu_nvidia_smi", None)}
                rec["command"], rec["device"] = step.fallback["cmd"], step.fallback["device"]
                self.remove_outputs(step)
                code, outcome = attempt(step.fallback["cmd"], step.fallback["device"], step.fallback.get("minutes", step.minutes))
        except KeyboardInterrupt:
            rec.update(status="interrupted", ended_utc=now(), seconds=round(time.time() - t0, 1), note="interrupted from the keyboard")
            self.protect_after(step, False)
            self.save()
            raise
        notes += self.protect_after(step, outcome == "ok")
        rec.update(exit_code=code, ended_utc=now(), ended_ts=time.time(), seconds=round(time.time() - t0, 1))
        rec.pop("pid", None)
        if outcome == "ok":
            ok, miss = self.done(step)
            lp = self.label_problem(step) if ok else None
            if not ok:
                outcome, notes = "failed", notes + [f"exit code 0 but the output is not complete: {miss}"]
            elif lp:
                outcome, notes = "failed", notes + ["LABEL PROBLEM: " + lp]
        rec["status"] = {"ok": "done"}.get(outcome, outcome)
        if outcome == "interrupted":
            notes.append("the machine was suspended during every attempt; the step will run again at the next start")
        if outcome == "ok" and step.data_ref:
            dr = kit.read_json(self.path(step.data_ref)) or {}
            if dr.get("identical_to_committed_reference") is False:
                notes.append(f"NOTE: this machine's tokenisation differs from the committed reference ({step.data_ref}); bits/byte in this "
                             "result use the reference's bytes per token, timings are not affected")
        if step.name == "llama_cpp" and outcome == "ok" and (kit.read_json(self.path(step.outputs[0][0])) or {}).get("skipped"):
            rec["status"] = "skipped"; notes.append("llama_cpp is not importable")
        if notes:
            rec["note"] = "; ".join(notes)
        self.save()
        return rec

    # ---- main ----------------------------------------------------------------------------------------------------
    def table(self):
        w = max(len(r[0]) for r in self.rows) if self.rows else 10
        lines = [f"{'step':<{w}}  {'status':<12} {'min':>6}  note / output"]
        for name, status, mins, note in self.rows:
            lines.append(f"{name:<{w}}  {status:<12} {mins:>6}  {note}")
        return "\n".join(lines)

    def banner(self):
        c, f = self.c, self.c.facts
        say("=" * 100)
        say("laptop kit:", "QUICK SMOKE RUN (sandbox data/quick_root, nothing here is a measurement)" if c.quick else "full run")
        say("machine label:", c.label)
        say(f"python {f.get('python')}  torch {f.get('torch')}  transformers {f.get('transformers')}  numba {f.get('numba')}  "
            f"CUDA {'yes: ' + str(f.get('gpu')) + ', ' + str(f.get('gpu_vram_free_gb')) + ' GB free' if c.cuda else 'no'}")
        say(f"RAM {f.get('ram_available_gb')} GB available of {f.get('ram_total_gb')}; power plan {f.get('power_plan')}; battery {f.get('battery')}")
        if not c.target:
            say(f"NOTE: this machine was not recognised as the target laptop ({kit.TARGET_CPU}); results are tagged '{c.tag}'. "
                "If it IS the laptop, run again with --target.")
        if f.get("battery") and not f["battery"]["on_ac_power"]:
            say("WARNING: on battery power. Plug the laptop in: timings on battery are not the machine's speed.")
        if f.get("nvidia_smi") and not c.cuda:
            say("WARNING: nvidia-smi sees a GPU but torch reports no CUDA: the GPU steps will be skipped and training will run on the CPU. "
                "If that is unexpected, stop now (Ctrl-C) and check the torch installation.")
        if f.get("probe_error") or not f.get("torch"):
            say("WARNING: torch could not be imported by", c.py, "-", f.get("probe_error") or f.get("import_errors"))
        say("=" * 100)

    def main(self):
        a, c = self.a, self.c
        names = lambda v: {x for part in v for x in part.split(",") if x}      # "--only A,B" and "--only A B" both work
        sel = names(a.only) or None
        skip = names(a.skip)
        unknown = ((sel or set()) | skip) - set(self.by_name)
        if unknown:
            sys.exit(f"unknown step(s) {sorted(unknown)}; known: {', '.join(self.by_name)}")
        chosen = [s for s in self.steps if (sel is None or s.name in sel or (s.name == "summary" and not a.list)) and s.name not in skip]
        self.banner()
        if a.list or a.dry_run:
            tot, planned = 0.0, set()
            for s in chosen:
                act, why = self.decide(s, planned)
                if act == "run":
                    planned.add(s.name)
                    tot += 0.0 if s.when else s.minutes
                rec = self.manifest["steps"].get(s.name, {})
                say(f"\n{s.name:<24} [{'GPU' if s.device == 'cuda' else 'CPU'}{', 1 thread' if s.threads == 1 else ''}]  ~{s.minutes:g} min  ->  "
                    f"{('WOULD RUN' if not s.when else 'CONDITIONAL') if act == 'run' else act.upper()} ({why})")
                say(f"    {s.title}")
                say(f"    output: {', '.join(o for o, _ in s.outputs)}" + (f"   last run: {rec.get('status')}" if rec else ""))
                if a.dry_run:
                    say("    command: " + subprocess.list2cmdline(s.cmd))
                    if s.fallback:
                        say("    fallback: " + subprocess.list2cmdline(s.fallback["cmd"]))
            say(f"\nestimated time for the steps that would run: {tot:.0f} min "
                "(estimates from cloud timings and guesses for the GPU; the first run also compiles the numba engines)")
            return 0
        if os.name == "nt":
            try:
                import ctypes
                k32 = ctypes.windll.kernel32
                k32.SetThreadExecutionState(0x80000001)      # keep Windows from going to sleep during a long unattended run
                # a click in a classic console window ("QuickEdit" selection) freezes every program writing to it:
                # switch that mode off for this window while the kit runs
                h, mode = k32.GetStdHandle(-10), ctypes.c_uint32()
                if k32.GetConsoleMode(h, ctypes.byref(mode)):
                    k32.SetConsoleMode(h, (mode.value & ~0x0040) | 0x0080)
            except Exception:
                pass
        import signal

        def _stop(signum, frame):                # a polite kill (SIGTERM) or Ctrl-Break is handled like Ctrl-C:
            raise KeyboardInterrupt              # the step is stopped and recorded as interrupted

        for name in ("SIGTERM", "SIGBREAK"):
            if hasattr(signal, name):
                try:
                    signal.signal(getattr(signal, name), _stop)
                except Exception:                # not in the main thread (tests), or not settable here
                    pass
        self.lock()
        failures = 0
        try:
            if c.quick:
                self.prepare_sandbox()
            self.clean_stale()               # first stop a leftover step process: it could rewrite a file restored next
            self.restore_protected()
            run = {"started_utc": now(), "argv": sys.argv[1:], "git_commit": c.facts.get("git_commit")}
            self.manifest["runs"].append(run)
            self.save()
            t_run = time.time()
            ec = kit.read_json(self.path(f"results/{c.tag}_env_check.json")) or {}      # from an earlier run, when env_check is skipped now
            self.numba_layer = (ec.get("numba") or {}).get("threading_layer_env")
            for s in chosen:
                act, why = self.decide(s)
                est_end = (time.time() - t_run) / 60 + s.minutes
                if act == "run" and a.max_minutes and est_end > a.max_minutes and s.name != "summary":
                    act, why = "skip", f"--max-minutes {a.max_minutes:g}: this step's estimate would end at minute {est_end:.0f}"
                if act == "done":
                    rec = self.manifest["steps"].setdefault(s.name, {"title": s.title, "status": "done", "outputs": [o for o, _ in s.outputs],
                                                                     "note": "output was already there when the kit first looked"})
                    self.rows.append((s.name, "already done", f"{rec.get('seconds', 0) / 60:.1f}", why if "CPU" in why else s.outputs[0][0]))
                    continue
                if act == "skip":
                    rec = self.manifest["steps"].get(s.name, {})
                    if rec.get("status") in BAD:        # the failure stays on record, so the step is retried when it can run
                        rec.update(skipped_utc=now(), skip_note=why)
                    elif rec.get("status") != "done" or not self.done(s)[0]:
                        self.manifest["steps"][s.name] = {"title": s.title, "status": "skipped", "note": why, "checked_utc": now()}
                    self.rows.append((s.name, "skipped", "-", why))
                    self.save()
                    continue
                try:
                    rec = self.run_step(s, why)
                except Exception as e:           # e.g. a file locked by another program: this step fails, the run goes on
                    import traceback
                    rec = self.manifest["steps"].setdefault(s.name, {"title": s.title})
                    rec.update(status="failed", ended_utc=now(), note=f"the runner hit an error around this step: {e!r}",
                               traceback=traceback.format_exc()[-2000:])
                    rec.pop("pid", None)
                    try:
                        self.protect_after(s, False)
                        self.save()
                    except Exception:
                        pass
                if s.name == "env_check":
                    ec = kit.read_json(self.path(s.outputs[0][0])) or {}
                    self.numba_layer = (ec.get("numba") or {}).get("threading_layer_env")
                failures += rec["status"] not in ("done", "skipped")
                note = rec.get("note") or s.outputs[0][0]
                if rec.get("fallback_used"):
                    note = "FALLBACK (" + rec["fallback_used"] + "); " + note
                self.rows.append((s.name, rec["status"], f"{rec.get('seconds', 0) / 60:.1f}", note))
                say(f"    -> {rec['status']} in {rec.get('seconds', 0) / 60:.1f} min" + (f" ({rec.get('note')})" if rec.get("note") else ""))
            run.update(ended_utc=now(), failures=failures, table=[list(r) for r in self.rows])
            self.save()
        except KeyboardInterrupt:
            say("\ninterrupted. Run the same command again to continue: finished steps are skipped.")
            self.manifest["runs"][-1].update(ended_utc=now(), interrupted=True, table=[list(r) for r in self.rows])
            self.save()
            say(self.table())
            return 130
        finally:
            self.unlock()
        say("\n" + "=" * 100)
        say(self.table())
        say("=" * 100)
        say(f"manifest: {os.path.relpath(self.manifest_path, REAL_ROOT)}    logs: logs/{c.tag}{'_quick' if c.quick else ''}_<step>.log")
        if c.quick:
            say("This was the smoke run: nothing above is a measurement. Start the real run without --quick.")
        else:
            say(f"key numbers: results/{c.tag}_summary.md.   To send the results back: see laptop/README.md")
        return 1 if failures else 0


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="laptop kit: run every pending target-hardware measurement (see laptop/README.md)")
    p.add_argument("--list", action="store_true"); p.add_argument("--dry-run", action="store_true")
    p.add_argument("--only", nargs="+", default=[]); p.add_argument("--skip", nargs="+", default=[])
    p.add_argument("--force", action="store_true"); p.add_argument("--quick", action="store_true")
    p.add_argument("--max-minutes", type=float, default=0.0); p.add_argument("--no-timeout", action="store_true")
    p.add_argument("--machine", default=""); p.add_argument("--target", action="store_true")
    p.add_argument("--quiet", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    sys.exit(Runner(parse_args()).main())
