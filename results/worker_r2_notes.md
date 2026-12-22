# Worker r2 notes: the laptop kit (`laptop/run_all.py`)

Branch `main-io9rgj-r2`. Nothing in this file is a target-hardware measurement: the kit was built and tested in a **cloud CPU child container (4 vCPU Xeon, 15 GB, no GPU), not target hardware**. No file under `research/` was edited and no existing result file was changed.

## What the owner does on the laptop

```
git fetch origin main-io9rgj-r2 && git merge origin/main-io9rgj-r2      (or main-io9rgj once the parent has merged this branch)
laptop\run_all.bat --quick        smoke run of every step in a sandbox, about 10 minutes; nothing it writes is a measurement
laptop\run_all.bat                the real run; interrupted? run it again, finished steps are skipped
git add results && git add -f logs/laptop_*.log && git commit -m "Laptop measurements" && git push origin HEAD:refs/heads/laptop-results
```

`laptop/README.md` has the same in five lines. `--list` shows every step with its estimate and state, `--dry-run` prints the exact commands, `--only A,B`, `--skip A,B`, `--force`, `--max-minutes N` (do not start a step that would not fit), `--target` (declare the machine to be the laptop if it is not recognised), `--machine TEXT`, `--quiet`, `--no-timeout`.

## The steps, in the order they run

Estimates are for the laptop and are guesses wherever a GPU is involved (nothing has been timed there). "Proof" is the file whose presence and completeness makes the runner skip the step.

| # | Step | What runs | Proof of completion | Est. min | Device |
|---|---|---|---|---|---|
| 1 | `env_check` | `laptop/env_check.py`: imports and versions, CUDA + free VRAM + a GPU product, numba (BLAS product and parallel loop, with a fallback threading layer), needed files, disk, RAM, battery, `python -m pytest tests -q` | `results/laptop_env_check.json` with `ok` | 3 | - |
| 2 | `spec_gpu_135M`, `spec_gpu_360M` | `experiments/03c_speculative_loop.py <model> 100 16 <label> ks=2,4,8,16 device=cuda warmup=1 greedy_again=1 alpha_reps=30`: plain greedy once, then own-answer store + context and context-only at each k, greedy again at the end, alpha by k | `results/laptop_exp03c_<model>_gpu.json` with `alpha_by_k` | 20 + 25 | GPU |
| 2b | `spec_regen_<m>`, `spec_gpu_<m>_ownref` | only if plain greedy on the GPU differs from the cloud reference on some prompt: `03a_generate.py ... test_only=1 device=cuda` writes `results/laptop_exp03_gen_<model>_gpu.json.gz` (test prompts regenerated, store kept), then 03c again against it (`configs=self+context`) | those files | 3 + 12-15 each | GPU |
| 3 | `spec_cpu_135M`, `spec_cpu_360M` | the same loop with `device=cpu`, 30 prompts | `results/laptop_exp03c_<model>_cpu.json` | 15 + 22 | CPU |
| 4 | `wt_tokenize` | `experiments/04d_bpe8k.py` (the committed `results/exp04a_tokenize_bpe8k.json` is compared and restored; the laptop's copy is `results/laptop_exp04a_tokenize_bpe8k.json` with `identical_to_committed_reference`) | token streams complete + that copy | 6 | CPU |
| 4 | `wt_train` | `experiments/04g_escape_softmax.py laptop_esc64_prior d=128 L=2 m=64 prior=1 tokens=2e7 device=cuda eval_bs=64`; if there is no CUDA or the GPU run fails: `tokens=5e6 device=cpu` (reduced budget, recorded as a fallback) | `results/exp04g_laptop_esc64_prior.json` with `test` | 15 | GPU, else CPU |
| 4 | `wt_timing` | `experiments/05e_fast_engine_real_models.py <label> laptop_esc64_prior out=results/laptop_exp05e_fast_engine.json full=none` with all thread variables set to 1: reference and fast engine, exact / head-only / always-tail | that file | 8 | 1 CPU thread |
| 5 | `ts_download` | `laptop/ts_setup.py download`: the two TinyStories text files (huggingface_hub, urllib with resume as fallback), sizes checked against the committed reference | `results/laptop_ts_download.json` + the files | 6 (1.9 GB) | - |
| 5 | `ts_tokenize` | `experiments/06a_tinystories_data.py` (committed `results/exp06_tinystories_data.json` compared and restored, as in `setup_tinystories.sh`) | streams complete + `results/laptop_exp06_tinystories_data.json` | 8 | CPU |
| 5 | `ts_index` | `laptop/ts_setup.py index 2e8`: memory check (needs about 10 GB free; the cloud build peaked at 8.6 GB), then the cached successor index | `results/laptop_exp06_index_200000000.json` + the index file | 4 | CPU |
| 5 | `ts_train` | `experiments/06d_tinystories_escape.py laptop_esc64_prior_40M d=128 L=2 m=64 prior=1 tokens=4e7 n_index=2e8 n_grad=6e7 device=cuda eval_bs=64`; fallback: the same on the CPU | `results/exp06_ts_laptop_esc64_prior_40M.json` with `eval` | 20 (GPU) / 60 (CPU) | GPU, else CPU |
| 5 | `ts_timing` | `laptop/ts_same_session.py`: our model (reference and fast engine; exact, head-only, always-tail) and the published TinyStories-1M and -3M (06f's engine) in ONE process, 5 interleaved rounds, one thread; bytes/s, ratios, and equality checks against PyTorch | `results/laptop_exp06_same_session.json` | 8 | 1 CPU thread |
| 6 | `hw_calibration` | `benchmarks/hardware_calibration.py out=results/laptop_hardware_calibration.json` (the M0 file is not overwritten) | that file | 4 | CPU + GPU |
| 6b | `wt_full_train`, `wt_full_timing` | NEXT_ACTIONS section 1 item 2: `04e_core_memory.py laptop_d128L2_min18 d=128 L=2 mem_in=18 tokens=2e7 kn=0 sl=0` (CPU), then 05e with the two-level model and this full-softmax baseline in one session | `results/exp04e_laptop_d128L2_min18.json`, `results/laptop_exp05e_with_full_softmax.json` | 35 + 12 | CPU |
| 7 | `llama_cpp` | `laptop/llama_baseline.py`, only if `import llama_cpp` works (skipped cleanly otherwise): f16 GGUF of both SmolLM2 models, greedy on 30 test prompts, CPU and (if the build can) GPU | `results/laptop_llama_cpp.json` | 10 | CPU / GPU |
| 8 | `summary` | `laptop/summarize.py`: `results/laptop_summary.md` and `.json`, one page with the key numbers of whatever finished | always refreshed | 0 | - |

Total about 3.5 hours with the GPU working; the first 50 minutes give the EXP-03c GPU answer for both models (the measurement NEXT_ACTIONS ranks first).

## How the runner behaves (`laptop/run_all.py`, standard library only)

- **Skips finished steps**: a step is done when every declared output exists and is complete. "Complete" is checked, because several scripts write their JSON while they run and `np.save` / `np.savez` are not atomic: a `.npy` must have the size its header promises, a `.npz` must open as a zip, a training result must contain its final key (`test`, `eval`).
- **Survives interruption**: the manifest marks a step `running` (with its process id) before it starts. At the next start a step still marked `running`, or `failed` / `interrupted` / `timeout`, has its partial outputs deleted and runs again; a step process left alive by a killed runner is stopped first; a lock file refuses a second runner. A step that ran again makes the steps that depend on it run again (their outputs are stale).
- **Continues after a failure**: the exit code and the reason go to the manifest, the next step runs; steps that need a missing output are skipped with that reason. Per-step timeout: six times the estimate, at least 30 minutes (4 hours for the download); `--no-timeout` turns it off.
- **Manifest** `results/laptop_run_manifest.json`, rewritten atomically after every state change: machine facts (CPU name from the Windows registry, cores, RAM, GPU name / VRAM / CUDA version from torch, versions of python / torch / transformers / numpy / numba / tokenizers, Windows power plan from `powercfg`, battery / AC state, git commit), and per step: command, start, end, seconds, exit code, log file, device, thread variables, CPU load, CPU frequency and AC state just before the step, CPU seconds of the step's process tree (so a "one thread" step can be checked: CPU seconds / wall seconds about 1), and for GPU steps the board power, utilisation and memory reported by `nvidia-smi` every 2 s (NEXT_ACTIONS item 4; not a wall-socket measurement; a laptop driver may report N/A).
- **Logs**: `logs/laptop_<step>.log`, appended with a header per attempt; the output is also echoed to the console unless `--quiet`.
- **Machine label**: built from the facts. It starts with `TARGET LAPTOP` only when the CPU name contains `i5-10300H` (or the processor string recorded in `results/hardware_calibration.json` is found together with a GTX 1650 Ti), or with `--target`; otherwise with `NOT TARGET HARDWARE`. The file tag follows: `laptop_*` on the laptop, `nontarget_*` elsewhere, so a number from another machine can never be in a `laptop_*` file. Every script gets the label as an argument; after each step the runner opens the JSON outputs and fails the step if the label is missing or belongs to another machine; an existing output with another machine's label is not accepted as done.
- **No existing result file is changed**: every output path carries the tag (checked by a test against the files in the repository); the two data scripts that rewrite a committed JSON (04d, 06a) run under a backup-compare-restore guard that also recovers after a kill.
- **`--quick`**: the scripts are copied to `data/quick_root/` and run there with small arguments on truncated data (first 60,000 lines of WikiText-103 train, first 48 MiB of TinyStories train, 2 prompts for EXP-03c, 2e5 training tokens). Models are read from the real `models/`. Everything it writes stays in the sandbox, except its manifest `results/laptop_quick_run_manifest.json` and logs `logs/laptop_quick_<step>.log`; all labels end in `QUICK SMOKE RUN, NOT A MEASUREMENT`.
- Sets `PYTHONUTF8=1` / `PYTHONIOENCODING=utf-8` for the steps (Windows consoles and pipes default to cp1252, and the scripts print model text), keeps Windows awake while it runs (`SetThreadExecutionState`), and sets `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `NUMBA_NUM_THREADS` to 1 for the one-thread timing steps (numba's `np.dot` goes to a BLAS that would otherwise thread the large products).

## Changes to existing code (all backward compatible: without the new arguments the scripts do what they did)

| File | Change |
|---|---|
| `implementations/spec_decode.py` (new) | the decode loop and the alpha measurement of 03c as importable functions, logic unchanged |
| `implementations/hf_compat.py` (new) | `load_causal_lm` (`dtype=` on new transformers, `torch_dtype=` on old, result always converted to the requested dtype), `crop_cache` for the three KV-cache forms (DynamicCache with `.crop`, DynamicCache without it, legacy tuple of tuples), `cache_len`, `versions` |
| `experiments/03c_speculative_loop.py` | uses the two modules; new `key=value` arguments after the four positional ones: `device=`, `ks=2,4,8,16` (one greedy run, all k in one process; results under `by_k`), `out=`, `ref=`, `configs=`, `threads=`, `warmup=`, `greedy_again=`, `alpha_reps=`; new output fields: `prompts_differing_from_same_run_greedy` (exactness against this machine's own greedy run, which does not depend on the cloud reference), versions, GPU name and peak memory, which machine generated the reference; the result is written atomically |
| `experiments/03a_generate.py` | `test_only=1 ref= out= device=`: regenerates the first `n_test` test prompts of an existing file from the stored prompt token ids and keeps its store; refuses to overwrite the reference; records per prompt whether the output changed and which machine generated what; model loading through `hf_compat` (was `torch_dtype=`, deprecated on 5.x) |
| `experiments/04g_escape_softmax.py`, `experiments/06d_tinystories_escape.py` | `device=cpu\|cuda\|auto` (default `cpu`), `eval_bs=` (default 128); checkpoints are saved as CPU tensors; `device`, `gpu`, `torch` recorded |
| `implementations/tiny_lm.py`, `implementations/escape_lm.py` | position indices and shortlist tensors are created on the input's device (identical on the CPU); the candidate lookup stays on the CPU |
| `experiments/05e_fast_engine_real_models.py` | `out=`, `reps=`, `nseq=`, `full=NAME\|none`; records process CPU seconds / wall seconds and the thread variables |
| `experiments/06c_tinystories_index_kn.py` | peak memory without the Unix-only `resource` module (the script could not even be imported on Windows) |
| `benchmarks/hardware_calibration.py` | `out=`, `machine=`, `quick=1` |
| `laptop/gptneo_engine.py` (new) | the three compiled functions of `06f_tinystories_dense_engine.py`, copied verbatim, plus its weight extraction, so that the published models can be timed in the same process as ours (06f runs its experiment at import) |

New tests (the suite went from 94 to 126 tests, all passing): `tests/test_spec_decode.py` (16: greedy with cache = greedy without, the speculative loop is lossless for k = 1..16 with and without the store and does accept drafts, cache cropping against a fresh pass, the legacy tuple format, dtype loading, and `03a test_only=1` + `03c ks= out= ref=` end to end on a random tiny Llama model), `tests/test_laptop_gptneo_engine.py` (2: logits and greedy tokens against PyTorch on a random GPT-Neo), `tests/test_laptop_kit.py` (14: completeness checks, target detection, skip / fail / continue / resume, the label guard, the fallback, protection of committed files, re-running an interrupted step and its dependants, `--dry-run` / `--list` write nothing, `--max-minutes`, the conditional regeneration logic, and properties of the real step list on laptop and cloud facts).

## Windows / version problems found by reading, and what was done

| Problem | Where | Fix |
|---|---|---|
| `import resource` does not exist on Windows | 06c | psutil fallback (`peak_wset`); the kit's own index step does the same |
| `cache.crop(...)` on whatever `forward()` returns: on transformers 4.44.2 that is a tuple of tuples, which has no `.crop` (checked; 4.48.3 and 5.27.1 return a DynamicCache) | 03c | `hf_compat.crop_cache`; the loop was run on all three versions |
| `from_pretrained(dtype=...)` (what 03c used) raises TypeError on transformers 4.44.2 and 4.48.3; `torch_dtype=` (what 03a used) is deprecated on 5.x; without either, 5.27.1 loads SmolLM2 in its stored bfloat16 while 4.x loads float32 (all checked) | 03a, 03c | `hf_compat.load_causal_lm`: tries `dtype=`, then `torch_dtype=`, then converts if the result is not the requested dtype |
| every script writes to a fixed result path, some of which hold cloud results (03c, 05e, hardware calibration, 06c index, 04d / 06a info files) | several | `out=` options, tagged names, protect-and-restore for 04d / 06a |
| the first GPU passes include CUDA start-up and would be charged to the greedy baseline | 03c | `warmup=1`, `greedy_again=1` |
| output written while running, so "file exists" does not mean "finished"; `np.save` / `np.savez` not atomic | 04g, 06d, 04e, data scripts, index cache | completeness checks in the runner; a damaged index cache is detected and rebuilt |
| console and pipe encoding cp1252: printing decoded model text can raise UnicodeEncodeError | 06e-style prints, HF progress bars | `PYTHONUTF8=1`, `PYTHONIOENCODING=utf-8`, tolerant printing in the runner |
| bash-only setup (`setup_tinystories.sh`: curl, `diff <(...)`, `cp`) | TinyStories side | `laptop/ts_setup.py` + runner steps |
| `nohup`, `&`, `sleep` polling in the worker shell scripts | `06_run_w7*.sh`, `w4_queue.sh` | not used by the kit; the runner is the job control |
| thread counts: BLAS inside numba may thread large products; torch defaults to all physical cores | timing scripts | thread variables set to 1 by the runner for timing steps, CPU-seconds / wall-seconds recorded as evidence |
| numba on Windows: the parallel threading layer can fail to load | `escape_lm.batch_shortlists` (prange) | `env_check` tests it in a subprocess and, if only `workqueue` works, the runner sets `NUMBA_THREADING_LAYER=workqueue` for all later steps |
| files left open (`json.load(gzip.open(...))`) block deletion or replacement on Windows | 03c, tests | context managers in the changed code and in the new tests |
| paths: `os.path.join` everywhere in the changed code; absolute model paths are accepted (needed by the sandbox) | 03a, 03c | checked by the tests (absolute temporary paths) |
| multiprocessing start method | - | no script the kit runs uses multiprocessing; nothing to fix |
| laptop goes to sleep in a long unattended run | runner | `SetThreadExecutionState`; README says plug in and keep the lid open |

## What was tested here (cloud CPU container, Linux, no GPU)

1. `python -m pytest tests -q`: 126 passed (cloud environment: Python 3.13, torch 2.16, transformers 5.27.1).
2. **A laptop-like environment** built for the purpose: Python 3.12, torch 2.6.0 (the laptop's version, CPU only here), transformers 4.48.3, tokenizers 0.21.4. The new tests pass there; `run_all.py --quick --force` ran every CPU-path step to completion there, including the llama.cpp step (llama-cpp-python was compiled into that environment).
3. **transformers 4.44.2** (where `forward()` returns legacy tuple caches) on top of torch 2.6.0: the 18 tests of the speculative loop and the GPT-Neo engine pass, and the real SmolLM2-135M ran through 03c (3 prompts, k = 2 and 16): 0 prompts differ from the cloud reference and from the same run's greedy in every configuration.
4. `--list`, `--dry-run` (they write nothing; tested), `--only`, `--force`, `--max-minutes`.
5. `--quick` end to end on the CPU path in the cloud environment: all 15 CPU-path steps done in about 8 minutes of step time; the six GPU steps were skipped with "no CUDA GPU on this machine" in the manifest; the training steps took the CPU variant and said so in their title and label.
6. **Resumability**: (a) `kill -9` of the runner in the middle of a training step: the next start stopped the orphaned step process, re-ran that step and skipped the finished ones; (b) Ctrl-C (SIGINT to the process group): exit code 130, step marked `interrupted`, no step process left, lock released, the next start re-ran it; (c) a second runner started while one was running was refused by the lock.
7. Both download paths (huggingface_hub for the validation file, urllib with a Range request for the truncated train file).
8. Tokenisation determinism across tokenizers versions on the smoke-run data: the BPE files and token streams made with tokenizers 0.21.4 and 0.23.3 are byte-identical (md5), for the WikiText and the TinyStories pipeline.
9. A full-size (not `--quick`) run of the kit on this container as a validation of the full-size paths: see "Full-size validation run" below.

## What could not be tested without Windows or a GPU

- **Every CUDA path**: `device=cuda` in 03c / 03a (model and inputs on the GPU, timings), in 04g / 06d (`Head.logp` with tensors on the GPU and the lookup on the CPU, memory use within about 2.9 GB of free VRAM), the GPU part of the hardware calibration, `nvidia-smi` sampling, the regenerate-and-re-run branch being triggered by a real difference (its logic is tested with a made-up result file, and 03a `test_only=1` + 03c `ref=` are tested on the CPU). The code was written by reading every tensor creation on the forward path; the smoke run (`--quick`) exercises all of it on the laptop in about two minutes of GPU time, and a failed GPU training run falls back to the CPU automatically.
- **Windows specifics**: the `.bat` file, the registry CPU name, `powercfg`, `SetThreadExecutionState`, `peak_wset`, Ctrl-C delivery to the step process (on Windows the console sends it to both; the runner also kills the process tree), file locking by a virus scanner (the manifest write retries), numba's threading layer and cache on Windows, console encoding. All of these degrade to a recorded `None` or a warning rather than stopping the run, by construction, but none was executed.
- **The laptop's actual transformers version** is not recorded anywhere in the repository; 4.44.2, 4.48.3 and 5.27.1 were tested. `env_check` records the version.
- **Whether the laptop's tokenisation equals the cloud's**: the runner compares and reports (`identical_to_committed_reference`). If it differs, the laptop's models are trained and timed on the laptop's own token streams (timings stay valid), the committed info file is restored, and the warning is in the manifest and the final table; bits/byte of laptop-trained WikiText models would then use the reference's bytes-per-token.
- **A prebuilt llama-cpp-python wheel for Windows**: the step was run on Linux with a compiled build. Without the module the step reports "skipped".
- **The time estimates** for GPU steps.

## Things the parent should know

- The laptop's results will be in `results/laptop_*`, `results/exp04g_laptop_*`, `results/exp04e_laptop_*`, `results/exp06_ts_laptop_*`; read `results/laptop_summary.md` and `results/laptop_run_manifest.json` first. Step states to look for: `failed`, `timeout`, a `fallback_used` field (GPU training fell back to the CPU: for `wt_train` that means a 5e6-token model, not 2e7), and `note` fields containing `DIFFERS`.
- EXP-03c on the GPU: the decisive fields are `by_k.<k>.self+context.wall_clock_speedup_vs_greedy_same_machine`, `prompts_differing_from_same_run_greedy` (must be 0 for "lossless on this machine"), `prompts_differing_from_reference` of the greedy run (cloud CPU reference; a non-zero value triggers the regenerate-and-re-run steps), `alpha_by_k`, and `configs.greedy_repeat_at_end.tok_per_s_ratio_to_first_greedy_run` (drift, e.g. thermal throttling).
- GPU-trained models are not bit-identical to CPU-trained ones; their quality numbers are new measurements with their own label, not replications of the cloud numbers to the last digit.
- There is no official `HuggingFaceTB/SmolLM2-135M-Instruct-GGUF` repository (checked 2026-12-22); the llama.cpp step takes the f16 file from `bartowski/SmolLM2-<size>-Instruct-GGUF` and records the source. A smoke-run observation, 2 prompts, cloud container, not a measurement: llama.cpp with the f16 file decoded the 135M model at about 90 tok/s on 4 threads where PyTorch greedy did about 37 tok/s in the same container, and its output equalled the fp32 reference on 1 of 2 prompts (135M) and 2 of 2 (360M). If that ratio holds on the laptop, the "strong baseline" of NEXT_ACTIONS item 3 is more than twice PyTorch on the CPU, which matters for how any speculative gain measured in PyTorch is described.
