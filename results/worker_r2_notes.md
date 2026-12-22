# Worker r2 notes: the laptop kit (`laptop/run_all.py`)

Branch `main-io9rgj-r2`. Nothing in this file is a target-hardware measurement: the kit was built and tested in a **cloud CPU child container (4 vCPU Xeon, 15 GB, no GPU), not target hardware**. No file under `research/` was edited and no existing result file was changed.

## State at stop (2026-12-22 10:33 UTC, on the coordinator's request to wrap up)

**Finished and checked**
- The kit: `laptop/run_all.py`, `laptop/README.md`, `laptop/run_all.bat` and its helper scripts; the backward-compatible changes to existing scripts listed below. 248 tests pass on this branch in the cloud environment and in the laptop-like one (Python 3.12, torch 2.6.0, transformers 4.48.3).
- Smoke run (`--quick`) with the audited step list: all 21 CPU-path steps completed (13 minutes, cloud environment, 07:05-07:18 UTC); the steps added after that (`ts_score`, `ts_score_full`) and the label-guard correction were each verified by a smoke run of the affected steps.
- Two full-size passes on this container; every committed result file comes from a step that finished. By-products: the clean 4e7-token two-level TinyStories model (0.7233 all / 0.7439 strict bits/byte), the same core with a full softmax (0.7657 / 0.7849), and their one-process timings (two-level exact over full softmax 1.5-1.9x teacher-forced on identical bytes, 2.0-2.2x free-running; cloud CPU, one seed).

**Partial or not done**
- `main-io9rgj` moved on at 10:25 UTC (p9 and r3 merged, 290 tests there). That state is NOT merged into this branch: the merge was about to start when the stop arrived. This branch contains `main-io9rgj` as of 06:38 UTC plus its own work; whether the newer merges touch files the kit runs is unchecked.
- A last regression smoke run on the final code (started 10:28 UTC) was stopped at its fourth step: `quick_prep`, `env_check` (248 tests) and `spec_cpu_135M` had finished, `spec_cpu_360M` was running. The only change it would have covered for the first time is the 7-round setting of p0's harness, which applies to the full run only.
- The WikiText like-for-like steps (`wt_full_train`, `wt_like_for_like`) were run at smoke-run size and with the Windows fallbacks simulated, not at full size here.
- Nothing was run on Windows or on a GPU (see "What could not be tested").

**Also committed at the stop:** the remaining `results/*nontarget*` files of the validation runs (data checks, the WikiText timings of the 5e6-token model, the generated summary, the smoke-run manifest), so that the working tree is clean. All carry the label NOT TARGET HARDWARE; the two `nontarget_exp03c_*_cpu.json` files and the generated summary carry a note that their timings were made on a shared CPU and are not measurements (their token, pass and exactness counts are valid).

**Running at the stop:** only that smoke run; it was stopped, and nothing it wrote is a result (sandbox `data/quick_root/`, git-ignored).

**State of the branches:** `main-io9rgj` merged this branch at commit `bd256bd` (05:12 UTC) and renamed the engine module. This branch merged `main-io9rgj` back at 06:38 UTC (no conflicts; 248 tests pass on the merged tree in the cloud environment and in the laptop-like one) and has changed a great deal since, so **one more merge of `main-io9rgj-r2` is needed before the laptop pulls**. What `main-io9rgj` does not have yet:

1. **The kit now follows the audit (M20, M22), which reached this worker only through the merge:** TinyStories is built from de-duplicated data (`ts_dedup`), the same core with a full softmax is trained as the equal-vocabulary opponent on both corpora, the two audited one-process timing harnesses (a1's for WikiText, p0's for TinyStories) are steps of the kit and were made to run on Windows, and the EXP-03c store is cleared of entries that hold a test prompt (`dedup_prompts=1`). The version on `main-io9rgj` would have measured the withdrawn comparison on contaminated data.
2. A fix found by repeating the smoke run on the merged tree: the unit tests of `env_check` run in the real repository, not in the `--quick` sandbox (six tests of `tests/test_research_controller.py` read `research/` files).
3. The validation runs and their by-products (`results/worker_r2_validation.json`, `results/worker_r2_validation_clean.json`, the `nontarget_*` files named below).

## What the owner does on the laptop

```
git fetch origin main-io9rgj && git merge origin/main-io9rgj            (after the parent has merged this branch once more; see above)
laptop\run_all.bat --quick        smoke run of every step in a sandbox, 15 to 20 minutes; nothing it writes is a measurement
laptop\run_all.bat                the real run; interrupted? run it again, finished steps are skipped
git add results && git add -f logs/laptop_*.log && git commit -m "Laptop measurements" && git push origin HEAD:refs/heads/laptop-results
```

`laptop/README.md` has the same in five lines (its commands are written one per line, because `&&` does not work in Windows PowerShell 5.1). `--list` shows every step with its estimate and state, `--dry-run` prints the exact commands, `--only A,B` (or `--only A B`), `--skip A,B`, `--force`, `--max-minutes N` (do not start a step that would not fit), `--target` (declare the machine to be the laptop if it is not recognised), `--machine TEXT`, `--quiet`, `--no-timeout`.

## The steps, in the order they run

Estimates are for the laptop and are guesses wherever a GPU is involved (nothing has been timed there). "Proof" is the file whose presence and completeness makes the runner skip the step.

| # | Step | What runs | Proof of completion | Est. min | Device |
|---|---|---|---|---|---|
| 1 | `env_check` | `laptop/env_check.py`: imports and versions, CUDA + free VRAM + a GPU product, numba (BLAS product and parallel loop, with a fallback threading layer), needed files, disk, RAM, battery, `python -m pytest tests -q` | `results/laptop_env_check.json` with `ok` | 3 | - |
| 2 | `spec_gpu_135M`, `spec_gpu_360M` | `experiments/03c_speculative_loop.py <model> 100 16 <label> ks=2,4,8,16 device=cuda warmup=1 greedy_again=1 alpha_reps=30 dedup_prompts=1` (store entries with a test prompt removed, as in M22 d): plain greedy once, then own-answer store + context and context-only at each k, greedy again at the end, alpha by k | `results/laptop_exp03c_<model>_gpu.json` with `alpha_by_k` | 20 + 25 | GPU |
| 2b | `spec_regen_<m>`, `spec_gpu_<m>_ownref` | only if plain greedy on the GPU differs from the cloud reference on some prompt: `03a_generate.py ... test_only=1 device=cuda` writes `results/laptop_exp03_gen_<model>_gpu.json.gz` (test prompts regenerated, store kept), then 03c again against it (`configs=self+context`) | those files | 3 + 12-15 each | GPU |
| 3 | `spec_cpu_135M`, `spec_cpu_360M` | the same loop with `device=cpu`, 30 prompts | `results/laptop_exp03c_<model>_cpu.json` | 15 + 22 | CPU |
| 4 | `wt_tokenize` | `experiments/04d_bpe8k.py` (the committed `results/exp04a_tokenize_bpe8k.json` is compared and restored; the laptop's copy is `results/laptop_exp04a_tokenize_bpe8k.json` with `identical_to_committed_reference`) | token streams complete + that copy | 6 | CPU |
| 4 | `wt_train` | `experiments/04g_escape_softmax.py laptop_esc64_prior d=128 L=2 m=64 prior=1 seed=0 index_frac=0.8 tokens=2e7 device=cuda eval_bs=64` (a1's reference configuration); if there is no CUDA or the GPU run fails: `tokens=5e6 device=cpu` (reduced budget, recorded as a fallback) | `results/exp04g_laptop_esc64_prior.json` with `test` | 15 | GPU, else CPU |
| 4 | `wt_timing` | `experiments/05e_fast_engine_real_models.py <label> laptop_esc64_prior out=results/laptop_exp05e_fast_engine.json full=none` with all thread variables set to 1: reference and fast engine, exact / head-only / always-tail | that file | 8 | 1 CPU thread |
| 5 | `ts_download` | `laptop/ts_setup.py download`: the two raw TinyStories text files (huggingface_hub, urllib with resume as fallback) | `results/laptop_ts_download.json` | 6 (1.9 GB) | - |
| 5 | `ts_dedup` | `laptop/ts_setup.py dedup`: the de-duplication step of `setup_tinystories.sh` (M20.1): deletes anything made from the raw files, runs `experiments/06a0_tinystories_dedup.py`, writes the marker `data/tinystories/.clean_v1`; counts compared with the committed `results/exp06a0_tinystories_dedup.json` | marker + `results/laptop_exp06a0_tinystories_dedup.json` | 4 | CPU |
| 5 | `ts_tokenize` | `experiments/06a_tinystories_data.py` on the clean files (committed clean `results/exp06_tinystories_data.json` compared and restored) | streams complete + `results/laptop_exp06_tinystories_data.json` | 8 | CPU |
| 5 | `ts_index` | `laptop/ts_setup.py index 2e8`: memory check (needs about 10 GB free), then the cached successor index of the clean stream | `results/laptop_exp06_index_200000000.json` + the index file | 4 | CPU |
| 5 | `ts_train` | `experiments/06d_tinystories_escape.py laptop_clean_esc64_prior_40M d=128 L=2 m=64 prior=1 tokens=4e7 seed=0 n_index=2e8 n_grad=6e7 device=cuda eval_bs=64` (p0's `clean_esc64_prior_40M` configuration); fallback: the same on the CPU | `results/exp06_ts_laptop_clean_esc64_prior_40M.json` with `eval` | 20 (GPU) / 60 (CPU) | GPU, else CPU |
| 5 | `ts_train_full` | the same core with a full softmax over the same 8,192 tokens: `06d ... laptop_clean_full_d128L2_40M d=128 L=2 full=1 tokens=4e7 ...` (the equal-vocabulary opponent of M20.2; p0's `clean_full_d128L2_40M`) | `results/exp06_ts_laptop_clean_full_d128L2_40M.json` with `eval` | 12 (GPU) / 45 (CPU) | GPU, else CPU |
| 5 | `ts_timing` | `laptop/ts_same_session.py ... full=laptop_clean_full_d128L2_40M`: two-level (both engines; exact, head-only, always-tail), the same core with a full softmax (both engines), published TinyStories-1M and -3M (06f's engine), ONE process, 7 interleaved rounds, one thread, free-running protocol of 06e / 06f | `results/laptop_exp06_same_session.json` | 6 | 1 CPU thread |
| 5 | `ts_evalsets`, `ts_score`, `ts_score_full` | `experiments/p0_evalsets.py`, then p0's per-group scoring `experiments/p0_score_stream.py model <name>` of both laptop-trained models: bits/byte on all clean evaluation stories and on the strict subset, the quality that belongs next to the timings (the script copies the machine label from the training result) | `results/exp06clean_ts_laptop_clean_*.json` | 6 + 5 + 5 | CPU |
| 5 | `ts_timing_p0` | p0's audited harness `experiments/p0_timing.py laptop_run esc=... full=... dense=1M,3M rounds=7` (p0's default is 11; a round took 3.8 minutes in the cloud): teacher-forced over identical bytes and free-running, every model in one process (p0's scripts run through `laptop/run_portable.py`, which supplies `os.getloadavg` and the `resource` module on Windows) | `results/exp06clean_timing_laptop_run.json` | 30 | 1 CPU thread |
| 6 | `hw_calibration` | `benchmarks/hardware_calibration.py out=results/laptop_hardware_calibration.json` (the M0 file is not overwritten) | that file | 4 | CPU + GPU |
| 6b | `wt_full_train` | the same core with a full softmax on WikiText: `04e_core_memory.py laptop_d128L2_dense_g80 d=128 L=2 mem_in=0 mem_out=0 tokens=2e7 seed=0 kn=0 sl=0 train_from=0.8` (a1's baseline configuration; CPU) | `results/exp04e_laptop_d128L2_dense_g80.json` with `test` | 30 | CPU |
| 6b | `wt_like_for_like` | a1's audited harness (audit finding 3, M22 c): `experiments/a1_timing_one_session.py <label> rounds=15 full=laptop_d128L2_dense_g80 two=laptop_esc64_prior out=laptop_a1_timing_one_session note=...`: full softmax against two-level, same core, same vocabulary, both engines, free and teacher-forced, one pinned and verified thread | `results/laptop_a1_timing_one_session.json` with `ratios_tokens_per_s` | 35 | 1 CPU thread |
| 6b | `wt_full_timing` | only if the step before did not produce its result: both models in one 05e session | `results/laptop_exp05e_with_full_softmax.json` | 12 | 1 CPU thread |
| 7 | `llama_cpp` | `laptop/llama_baseline.py`, only if `import llama_cpp` works (skipped cleanly otherwise): f16 GGUF of both SmolLM2 models, greedy on 30 test prompts, CPU and (if the build can) GPU | `results/laptop_llama_cpp.json` | 10 | CPU / GPU |
| 8 | `summary` | `laptop/summarize.py`: `results/laptop_summary.md` and `.json`, one page with the key numbers of whatever finished | always refreshed | 0 | - |

Total about 5 hours with the GPU working (the estimates add up to 289 minutes; `--list` shows them); the first 50 minutes give the EXP-03c GPU answer for both models (the measurement NEXT_ACTIONS ranks first). The step list follows the audit (M20, M22): TinyStories on de-duplicated data, an equal-vocabulary full-softmax opponent on both corpora, the two audited one-process timing harnesses, and no duplicate prompts in the speculation store.

## How the runner behaves (`laptop/run_all.py`, standard library only)

- **Skips finished steps**: a step is done when every declared output exists and is complete. "Complete" is checked, because several scripts write their JSON while they run and `np.save` / `np.savez` are not atomic: a `.npy` must have the size its header promises, a `.npz` must open as a zip, a training result must contain its final key (`test`, `eval`).
- **Survives interruption**: the manifest marks a step `running` (with its process id) before it starts. At the next start a step still marked `running`, or `failed` / `interrupted` / `timeout`, has its partial outputs deleted and runs again; a step process left alive by a killed runner is stopped first; a lock file refuses a second runner. A step that ran again makes the steps that depend on it run again (their outputs are stale).
- **Continues after a failure**: the exit code and the reason go to the manifest, the next step runs; steps that need a missing output are skipped with that reason; a failure stays on record when the step is skipped later (so it is retried, not mistaken for done). An error inside the runner itself around a step (for example a file locked by another program) fails that step with the traceback in the manifest and the run goes on. Per-step timeout: six times the estimate, at least 30 minutes (4 hours for the download); `--no-timeout` turns it off.
- **Sleep during a step**: if the wall clock jumps by more than 45 s between two polls, the machine was suspended; the step's timings would be wrong without any sign of it, so the step is stopped and run again (twice at most, then marked `interrupted`), and no fallback is taken because of it.
- **GPU training fallback**: only after a real failure or timeout of the GPU command; a GPU run that wrote complete, correctly labelled outputs and then exited with an error is kept. A step that was finished on the CPU while CUDA is available now is shown as such in the final table with the command that redoes it on the GPU.
- **Manifest** `results/laptop_run_manifest.json`, rewritten atomically after every state change: machine facts (CPU name from the Windows registry, cores, RAM, GPU name / VRAM / CUDA version from torch, versions of python / torch / transformers / numpy / numba / tokenizers, Windows power plan from `powercfg`, battery / AC state, git commit), and per step: command, start, end, seconds, exit code, log file, device, thread variables, CPU load, CPU frequency and AC state just before the step, CPU seconds of the step's process tree (so a "one thread" step can be checked: CPU seconds / wall seconds about 1), and for GPU steps the board power, utilisation and memory reported by `nvidia-smi` every 2 s (NEXT_ACTIONS item 4; not a wall-socket measurement; a laptop driver may report N/A).
- **Logs**: `logs/laptop_<step>.log`, appended with a header per attempt; the output is also echoed to the console unless `--quiet`.
- **Machine label**: built from the facts. It starts with `TARGET LAPTOP` only when the CPU name contains `i5-10300H` (or the processor string recorded in `results/hardware_calibration.json` is found together with a GTX 1650 Ti), or with `--target`; otherwise with `NOT TARGET HARDWARE`. The file tag follows: `laptop_*` on the laptop, `nontarget_*` elsewhere, so a number from another machine can never be in a `laptop_*` file. Every script gets the label as an argument; after each step the runner opens the JSON outputs and fails the step if the label is missing or belongs to another machine; an existing output with another machine's label is not accepted as done.
- **No existing result file is changed**: every output path carries the tag (checked by a test against the files in the repository); the two data scripts that rewrite a committed JSON (04d, 06a) run under a backup-compare-restore guard that also recovers after a kill.
- **`--quick`**: the scripts are copied to `data/quick_root/` and run there with small arguments on truncated data (the unit tests of `env_check` run in the real repository, because tests of other workers read files the sandbox does not have; they write nothing there) (first 60,000 lines of WikiText-103 train, first 48 MiB of TinyStories train, 2 prompts for EXP-03c, 2e5 training tokens). Models are read from the real `models/`. Everything it writes stays in the sandbox, except its manifest `results/laptop_quick_run_manifest.json` and logs `logs/laptop_quick_<step>.log`; all labels end in `QUICK SMOKE RUN, NOT A MEASUREMENT`.
- **Nothing personal in what is pushed**: the repository path and the home directory (which contain the Windows account name) are replaced by `<repo>` and `~` in the manifest and in the logs.
- File replacements and deletions wait up to 30 s for a transient Windows file lock (virus scanner, search indexer, a synced Documents folder); the QuickEdit mode of a classic console window, in which one click freezes every program writing to it, is switched off while the kit runs.
- Sets `PYTHONUTF8=1` / `PYTHONIOENCODING=utf-8` for the steps (Windows consoles and pipes default to cp1252, and the scripts print model text), keeps Windows awake while it runs (`SetThreadExecutionState`), and sets `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `NUMBA_NUM_THREADS` to 1 for the one-thread timing steps (numba's `np.dot` goes to a BLAS that would otherwise thread the large products).

## Changes to existing code (all backward compatible: without the new arguments the scripts do what they did)

| File | Change |
|---|---|
| `implementations/spec_decode.py` (new) | the decode loop and the alpha measurement of 03c as importable functions, logic unchanged |
| `implementations/hf_compat.py` (new) | `load_causal_lm` (`dtype=` on new transformers, `torch_dtype=` on old, result always converted to the requested dtype), `crop_cache` for the three KV-cache forms (DynamicCache with `.crop`, DynamicCache without it, legacy tuple of tuples), `cache_len`, `versions` |
| `experiments/03c_speculative_loop.py` | `dedup_prompts=1` (the rule of a1's `03b_replay.py` option: store entries whose prompt equals a test prompt's are removed; 8 entries, 919 answer tokens for the 135M file, the numbers a1 reports); uses the two modules; with `out=` the result is also saved after every configuration (complete when it has `alpha_by_k`); new `key=value` arguments after the four positional ones: `device=`, `ks=2,4,8,16` (one greedy run, all k in one process; results under `by_k`), `out=`, `ref=`, `configs=`, `threads=`, `warmup=`, `greedy_again=`, `alpha_reps=`; new output fields: `prompts_differing_from_same_run_greedy` (exactness against this machine's own greedy run, which does not depend on the cloud reference), versions, GPU name and peak memory, which machine generated the reference; the result is written atomically |
| `experiments/03a_generate.py` | `test_only=1 ref= out= device=`: regenerates the first `n_test` test prompts of an existing file from the stored prompt token ids and keeps its store; refuses to overwrite the reference; records per prompt whether the output changed and which machine generated what; model loading through `hf_compat` (was `torch_dtype=`, deprecated on 5.x) |
| `experiments/04g_escape_softmax.py`, `experiments/06d_tinystories_escape.py` | `device=cpu\|cuda\|auto` (default `cpu`), `eval_bs=` (default 128); checkpoints are saved as CPU tensors; `device`, `gpu`, `torch` recorded |
| `implementations/tiny_lm.py`, `implementations/escape_lm.py` | position indices and shortlist tensors are created on the input's device (identical on the CPU); the candidate lookup stays on the CPU |
| `experiments/05e_fast_engine_real_models.py` | `out=`, `reps=`, `nseq=`, `full=NAME\|none`; records process CPU seconds / wall seconds and the thread variables |
| `experiments/06c_tinystories_index_kn.py` | peak memory without the Unix-only `resource` module (the script could not even be imported on Windows) |
| `benchmarks/hardware_calibration.py` | `out=`, `machine=`, `quick=1` |
| `experiments/a1_timing_one_session.py` (worker a1's harness) | runs on Windows: CPU affinity and per-thread CPU times through psutil where `os.sched_setaffinity` and `/proc` do not exist, no load average there, CPU name from `platform`; new `note=` argument, because the script wrote the fixed text "cloud CPU child container, not target hardware" into every result. On Linux and without `note=` nothing changes (checked: the smoke run's result still says single thread verified, affinity `[3]`) |
| `experiments/06a0_tinystories_dedup.py` | the cleaned text files are written with `newline="\n"`: in Windows text mode they would get CRLF line ends, other file sizes, and 06a's record would differ from the committed reference although the stories are the same |
| `laptop/run_portable.py` (new) | runs a script unchanged after adding `os.getloadavg` and a stand-in for the Unix-only `resource` module where they are missing (used for `experiments/p0_timing.py` and `experiments/p0_score_stream.py`, which p0 is still working on, so they are not edited here) |
| `implementations/gpu_info.py` (new) | `cuda_memory(tag)`: free and total GPU memory, peak allocated / reserved, and a `cuda_memory_nearly_full` flag; recorded by 03c, 04g and 06d at start and end when they run on the GPU (empty on the CPU). Reason: on Windows a full GPU does not raise an error, the driver spills into shared system memory and the run becomes many times slower with nothing to show it |
| `laptop/laptop_gptneo_engine.py` (new) | the three compiled functions of `06f_tinystories_dense_engine.py`, copied verbatim, plus its weight extraction, so that the published models can be timed in the same process as ours (06f runs its experiment at import) |

New tests (this branch adds 53; the merged suite has 248, all passing):

- `tests/test_spec_decode.py` (16): greedy with the KV cache equals greedy without one; the speculative loop is lossless for k = 1..16 with and without the store and does accept drafts; cache cropping against a fresh pass; the legacy tuple format; dtype loading; and `03a test_only=1` + `03c ks= out= ref=` end to end on a random tiny Llama model (no download).
- `tests/test_laptop_gptneo_engine.py` (2): logits and greedy tokens of the GPT-Neo engine against PyTorch on a random GPT-Neo.
- `tests/test_device_discipline.py` (13): the forward passes of `LM` and `Head.logp` on PyTorch's `meta` device (shapes without data) with same-device assertions wrapped around embedding, gather, scatter and tensor indexing. The test checks itself: the model with the old bug (position indices made on the CPU) fails, and so does `Head.logp` when any one of the three lookup results is left on the CPU. This is the only evidence for the GPU path of the model code that could be produced without a GPU; it does not cover the training scripts' own loops or the Hugging Face model on CUDA.
- `tests/test_laptop_kit.py` (22): completeness checks of `.npy` / `.npz` / JSON outputs; target detection and labels; skip / fail / continue / resume; the label guard; the fallback and its rules; protection of committed files including recovery after a kill; re-running an interrupted step and the steps that depend on it; a failure is not erased by a later skip; `--dry-run` / `--list` write nothing; `--only` / `--skip` / `--max-minutes`; suspend detection; an error inside the runner fails one step only; no repository path in the manifest or logs; download resume against a local server that drops the connection; the conditional regeneration logic; the Windows-only helper branches (registry CPU name, `powercfg`, `nvidia-smi` parsing) with stand-in modules; a step whose command changed after a kit update runs again (a changed label alone does not count); and properties of the real step list on laptop and cloud facts (order, dependencies, every result path tagged, the label passed to every script or copied from a kit result, GPU commands never started without CUDA, de-duplication before tokenising, `dedup_prompts=1` on every EXP-03c command, no cloud note in a1's harness command).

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
| `os.sched_getaffinity` / `os.sched_setaffinity`, `/proc/self/task`, `/proc/cpuinfo`, `os.getloadavg` do not exist on Windows | a1's and p0's timing harnesses | psutil equivalents inside a1's script; `laptop/run_portable.py` for p0's |
| a result field with a fixed cloud label ("cloud CPU child container, not target hardware") | `a1_timing_one_session.py` | `note=` argument, set by the kit; no other script the kit runs writes such a field (searched) |
| text-mode writes turn `\n` into CRLF on Windows and change file sizes that are compared with a reference | `06a0_tinystories_dedup.py` | `newline="\n"` |
| multiprocessing start method | - | no script the kit runs uses multiprocessing; nothing to fix |
| numba cache on Windows | all `@njit(cache=True)` code | nothing to change: the steps run one at a time, so there are no concurrent cache writes; the cache lives next to the sources (`__pycache__`, git-ignored) and is keyed by source time stamp and CPU; the sandbox of `--quick` copies the sources with their time stamps, so its cache stays valid between smoke runs. The first run on the laptop compiles everything (a few minutes in total, included in the estimates) |
| laptop goes to sleep in a long unattended run | runner | `SetThreadExecutionState`; README says plug in and keep the lid open |

## What was tested here (cloud CPU container, Linux, no GPU)

1. `python -m pytest tests -q`: 248 passed on the merged tree (cloud environment: Python 3.13, torch 2.16, transformers 5.27.1), and the same 248 in the laptop-like environment of item 2 (113 s). Repeating the smoke run after the merge of `main-io9rgj` showed that the unit tests must not run inside the sandbox (six tests of another worker need `research/` files); fixed.
2. **A laptop-like environment** built for the purpose: Python 3.12, torch 2.6.0 (the laptop's version, CPU only here), transformers 4.48.3, tokenizers 0.21.4. The 52 new tests pass there; `run_all.py --quick --force` with the final code ran all 16 CPU-path steps to completion there, including the llama.cpp step (llama-cpp-python was compiled into that environment).
3. **transformers 4.44.2** (where `forward()` returns legacy tuple caches) on top of torch 2.6.0: the 18 tests of the speculative loop and the GPT-Neo engine pass, and the real SmolLM2-135M ran through 03c (3 prompts, k = 2 and 16): 0 prompts differ from the cloud reference and from the same run's greedy in every configuration.
4. `--list`, `--dry-run` (they write nothing; tested), `--only`, `--force`, `--max-minutes`.
5. `--quick` end to end on the CPU path in the cloud environment: all 15 CPU-path steps done in about 8 minutes of step time on an otherwise idle machine (the first run; the last run with the final code took 15 minutes next to another job); the six GPU steps were skipped with "no CUDA GPU on this machine" in the manifest; the training steps took the CPU variant and said so in their title and label.
6. **Resumability**: (a) `kill -9` of the runner in the middle of a training step: the next start stopped the orphaned step process, re-ran that step and skipped the finished ones; (b) Ctrl-C (SIGINT to the process group) and a polite kill (SIGTERM): exit code 130, step marked `interrupted`, no step process left, lock released, the next start re-ran it; (c) a second runner started while one was running was refused by the lock; (d) unplanned: **the container itself was restarted at 03:27 UTC in the middle of the full-size run** (all processes gone, a `running` step and a lock file left behind, and the replacement host has a different CPU, 2.10 GHz instead of 2.30 GHz). Running the same command again skipped the two finished steps and re-ran the one that had been cut off; outputs made before the restart were still accepted because the label check compares the prefix, and each file keeps the label of the machine that wrote it.
7. Both download paths (huggingface_hub for the validation file, urllib with a Range request for the truncated train file).
8. Tokenisation determinism across tokenizers versions on the smoke-run data: the BPE files and token streams made with tokenizers 0.21.4 and 0.23.3 are byte-identical (md5), for the WikiText and the TinyStories pipeline.
9. Two full-size (not `--quick`) passes of the kit on this container, the second with the audited steps on clean data: every CPU-path step that was run finished; details and by-products in the two "Full-size validation" sections below.
10. The smoke run with the final, audited step list: all 21 CPU-path steps done in 13 minutes on an idle machine (cloud environment).
11. **The Windows fallbacks of the two audited harnesses, on Linux with the POSIX-only functions taken away** (`os.sched_getaffinity`, `os.sched_setaffinity`, `os.getloadavg` deleted, `/proc` reported absent, `import resource` failing): a1's harness pinned itself through psutil (affinity `[0, 1, 2, 3]` to `[3]`), counted one busy OS thread from psutil's per-thread times and reported `verdict_single_thread: true`; p0's timing harness and scoring script ran through `laptop/run_portable.py`. What this cannot show is psutil's own behaviour on Windows.

## Full-size validation, first run (cloud CPU child container, not target hardware; BEFORE the audit fixes were merged: its TinyStories part is on the raw, contaminated data and is superseded by the second pass below)

`laptop/run_all.py` without `--quick`, in the cloud environment, to exercise the full-size paths: real downloads, the 200M-token index with its memory check, the comparison against the committed reference files, the timeouts, the CPU variants of the training steps. It ran from 03:13 to 06:34 UTC, across the container restart (see "Resumability" above). Every CPU-path step finished; the six GPU steps were skipped ("no CUDA GPU on this machine"), `llama_cpp` was skipped (module not installed in that environment). Facts collected in `results/worker_r2_validation.json`; the run record is `results/nontarget_run_manifest.json`.

| Step | Result | Minutes | Note |
|---|---|---|---|
| `env_check` | done | 0.9 | tests passed |
| `spec_cpu_135M` | done | 11.8 | 30 prompts, k = 2, 4, 8, 16; CPU shared with other jobs of mine: its timings are not measurements |
| `spec_cpu_360M` | done | 31.7 | same; re-run from the start after the container restart |
| `wt_tokenize` | done | 3.5 | **identical to the committed reference** |
| `wt_train` | done | 19.4 | CPU variant, 5e6 tokens (no CUDA): 5.833 bits/token on test; step 0: train 6.90, held-out 6.60 bits |
| `wt_timing` | done | 3.9 | machine idle; process CPU / wall 0.996 |
| `ts_download` | done | 0.1 | 1,924,281,556 and 19,447,282 bytes through huggingface_hub in 8.6 s, sizes equal to the reference |
| `ts_tokenize` | done | 4.3 | raw data identical to the raw-data reference of that time (w7's); superseded: see the clean pass below |
| `ts_index` | done | 1.7 | 200M tokens: 812,299,528 bytes (the reference's size exactly), peak memory 8.58 GB (reference 8.57), 16.0 GB were available |
| `ts_train` | done | 81.2 | 4e7 tokens on the CPU, shared with other jobs (51 min in w7's run) |
| `ts_timing` | done | 2.5 | machine idle; process CPU / wall 0.976 |
| `hw_calibration` | done | 0.1 | Linux: CPU and memory parts only |
| `wt_full_train` | done | 24.8 | 2e7 tokens on the CPU |
| `wt_full_timing` | done | 8.4 | machine idle; process CPU / wall 0.996 |
| `summary` | done | 0.0 | |

No tracked file was modified by the run (`git status` clean apart from new `nontarget_*` files, of which only the three named here are committed).

### By-products of that run

All hardware-independent, or cloud CPU and labelled so; none is a laptop number. **The TinyStories items (a, first row) and (c) are on the raw data, which the audit showed to be contaminated (M20.1: 602 of the 1,891 evaluation stories are verbatim in the train file and 552 of them in the index): they say something about reproducibility and about speed, nothing about quality, and the speed of exact decoding is itself flattered (the tail is needed less often on memorised text).**

**(a) The retrained models reproduce the cloud results digit for digit**, so the Python pipeline of the kit is the same pipeline (and CPU training is deterministic across two hosts and two sessions here):

| Model | This run | Cloud result |
|---|---|---|
| TinyStories two-level, d=128 L=2 m=64, 4e7 tokens, RAW data (contaminated, superseded) (`results/exp06_ts_nontarget_esc64_prior_40M.json`) | 0.7010382468 bits/byte (story tokens 2.., as in the table of M18 i); top-1 51.16637%; tail needed on 9.6536% of positions | 0.7010382470; 51.16637%; 9.6536% (`results/exp06_ts_esc64_prior_40M.json`, w7) |
| WikiText full softmax + input memory, d=128 L=2, 2e7 tokens | 6.22476811 bits/token | 6.22476807 (`results/exp04e_d128L2_min18.json`) |

This is a reproducibility check, not a second seed.

**(b) EXP-03c in the real loop at k = 2, 4, 8, 16** (first 30 test prompts; token and pass counts, hardware-independent; transformers 5.27.1; the 135M run on the host before the restart, the 360M run on the host after it). Plain greedy equalled the cloud reference on 30 of 30 prompts for both models, and every speculative configuration equalled both the reference and the same run's greedy on 30 of 30.

| Model | k | tokens per pass, own answers + context | tokens per pass, context only |
|---|---|---|---|
| SmolLM2-135M (2,802 tokens) | 2 / 4 / 8 / 16 | 1.664 / 1.829 / 1.939 / 1.983 | 1.266 / 1.329 / 1.370 / 1.389 |
| SmolLM2-360M (2,229 tokens) | 2 / 4 / 8 / 16 | 1.740 / 1.952 / 2.105 / 2.183 | 1.336 / 1.426 / 1.487 / 1.518 |

(M15's 2.064 at k = 16 is over the first 100 prompts; these are the first 30. None of the first 30 test prompts has a duplicate in the store: a1 lists the duplicates at test indices 75, 77, 82, 121, 185, 189, 263, so these counts contain no replayed answer; the store of this run still held the 8 entries, which the kit now removes with `dedup_prompts=1`.) About two thirds of the gain of k = 16 is already there at k = 2 (0.66 of 0.98 extra tokens per pass for the 135M model, 0.74 of 1.18 for the 360M model): on a machine where a verified position is not free, short drafts lose little.

**(c) Same-session speed ratios on TinyStories, RAW data (contaminated, superseded by the clean pass below), cloud CPU, one thread** (`results/nontarget_exp06_same_session_rawdata.json`: machine otherwise idle, 50 prompts, 100 new tokens, 5 interleaved rounds, process CPU / wall 0.976; our model is the 4e7-token model of (a), 0.701 bits/byte; published models' bits/byte 0.783 and 0.627):

| Config | bytes/s best | bytes/s median |
|---|---|---|
| ours, exact greedy, reference engine | 39,389 | 34,796 |
| ours, exact greedy, fast engine (w8) | 70,101 | 59,420 |
| ours, head only, reference / fast engine | 40,236 / 85,442 | 37,501 / 71,632 |
| ours, tail always computed, reference / fast engine | 11,085 / 23,151 | 10,945 / 21,281 |
| TinyStories-1M, 06f engine | 4,092 | 3,823 |
| TinyStories-3M, 06f engine | 2,083 | 1,969 |

Ratios, best / median: ours exact (reference engine) over TinyStories-1M 9.63 / 9.10; over TinyStories-3M 18.9 / 17.7; with the fast engine 17.1 / 15.5 and 33.7 / 30.2, but that compares a tuned engine with an untuned one. The fast engine's tokens equal the reference engine's; exact greedy equals always-tail; the GPT-Neo engine equals PyTorch on 20 of 20 continuations for both published models; 60% of head-only continuations equal exact greedy. This agrees with the 9.9-10.2 of M18 (i), which rested on one timing run of separate scripts; here both sides are in one process. It inherits everything M20 says about that comparison: contaminated evaluation and index (exact decoding needed the tail on 5.5% of tokens here, against the clean figure below), and the factor is the published models' 50,257-token output layer.

**(d) Session-to-session variation on these hosts**: the same model and protocol timed in two processes 2 hours apart (`wt_timing` and `wt_full_timing`, both with the machine idle and one thread confirmed): exact greedy 5,498 against 4,532 tok/s in the reference engine, 9,938 against 8,905 in the fast engine, i.e. 10-20% apart. Same-session ratios are the only ones to quote.

## Full-size validation, second pass: the audited steps on de-duplicated data (cloud CPU child container, not target hardware)

After merging `main-io9rgj` (06:38 UTC) and changing the kit, the TinyStories steps were run again at full size with the final step list (07:21 UTC onwards). Facts in `results/worker_r2_validation_clean.json`; run record `results/nontarget_run_manifest.json`.

| Step | Result | Minutes | Note |
|---|---|---|---|
| `ts_dedup` | done | 3.2 | the raw-data token streams, tokenizer, evaluation set and index left by the first run were deleted by the step; 320,241 of 2,119,489 train stories and 6,601 of 21,990 validation stories removed: **counts identical to the committed reference** |
| `ts_tokenize` | done | 4.8 | **TinyStories CLEAN data identical to the reference** (386,421,480 train tokens, 1,888 evaluation stories) |
| `ts_index` | done | 2.0 | 850,906,632 bytes, the size in p0's `results/exp06clean_index_200000000.json` exactly; peak memory 8.63 GB |
| `ts_evalsets` | done | 3.1 | identical to p0's committed `results/exp06clean_evalsets.json` |
| `ts_train` | done | 66.6 | 4e7 tokens on the CPU (machine otherwise idle for most of it) |
| `ts_train_full` | done | 49.5 | the same core with a full softmax, 4e7 tokens on the CPU |
| `ts_timing` | done | 3.4 | machine idle; 7 interleaved rounds, 50 prompts; process CPU / wall 0.985 |
| `ts_score`, `ts_score_full` | done | 1.6 + 0.9 | p0's per-group scoring (the first was started by hand with the same command before the step existed, the second by the runner); its totals equal what 06d wrote at the end of training |
| `ts_timing_p0` | done | 46.1 | p0's harness at its default 11 rounds (3.5 min per round; the kit now passes `rounds=7`); system-wide busy CPUs 1.01 during the rounds |

The WikiText like-for-like steps (`wt_full_train`, `wt_like_for_like`) were run in the smoke run only (one round) and, for the harness, once more with the POSIX-only functions hidden (see the tests); a1 has the full-size cloud numbers from the same script (M22 c), so a third full-size run here was not worth an hour.

### By-products of the second pass (clean data; one seed; cloud CPU where a speed is given)

p0 is producing the project's reference numbers for these configurations; what follows is an independent early data point made with the kit's own steps, same arguments as p0's `clean_esc64_prior_40M` and `clean_full_d128L2_40M` (d = 128, 2 layers, 0.40 M core parameters, 8,192 tokens, 4e7 gradient tokens, seed 0, index on the first 2e8 clean tokens, gradient data from the next 6e7).

**(e) Quality, bits per UTF-8 byte, first token of each story not charged** (`results/exp06clean_ts_nontarget_clean_*.json`, p0's scoring script; published models from p0's `results/exp06clean_dense_*.json`):

| Model | all 1,888 clean evaluation stories | strict subset (1,641 stories) | old evaluation set: stories in train / not in train |
|---|---|---|---|
| Two-level short-list model, 4e7 tokens | **0.7233** | **0.7439** | 0.6457 / 0.7213 |
| Same core, full softmax over the same 8,192 tokens, 4e7 tokens | 0.7657 | 0.7849 | 0.8051 / 0.7628 |
| Published TinyStories-1M (p0) | 0.7729 | 0.7892 | |
| Published TinyStories-3M (p0) | 0.6172 | 0.6330 | |
| Two-level, 2e7 tokens (p0's reference run) | 0.7612 | 0.7826 | |

At equal core, vocabulary and training tokens the two-level model is 0.042 bits/byte better than the full softmax on all clean stories and 0.041 on the strict subset. With 4e7 tokens it is 0.050 / 0.045 better than the published 1M model (it was level at 2e7 tokens in M22 e). The full-softmax model of the same small core is itself level with the published 1M model (0.766 against 0.773), which is M20.2 seen from the quality side. The contamination shows in the last column: on the old evaluation stories that are in the train file the two-level model scores 0.646 and the full softmax 0.805. One seed each; no interval.

**(f) Speed, one thread, one process, machine otherwise idle** (p0's harness, `results/exp06clean_timing_nontarget_run.json`: 11 rounds, medians; teacher-forced over the SAME 118,979 bytes of the first 150 clean evaluation stories with the scored stride of 64, and free-running 100 new tokens after 16-token prompts):

| Decoder | Engine | teacher-forced, bytes/s median | free-running, bytes/s median | tail evaluations per prediction (TF / FR) |
|---|---|---|---|---|
| Two-level, exact greedy | reference | 17,454 | 24,399 | 0.068 / 0.048 |
| Two-level, exact greedy | fast (w8), int8 screen | 27,941 | 40,986 | |
| Two-level, head only (approximate) | reference / fast | 18,532 / 32,899 | 25,811 / 46,578 | 0 |
| Full softmax, same core | reference | 9,794 | 12,048 | 1 |
| Full softmax, same core | fast, int8 screen / no screen | 18,320 / 14,600 | 18,554 / 15,039 | 1 |
| Published TinyStories-1M | 06f engine + local attention | 3,861 | 3,687 | 1 |
| Published TinyStories-3M | same | 2,017 | 1,716 | 1 |

Ratios of medians on identical bytes (teacher-forced): **two-level exact over the full softmax of the same core 1.78 in the reference engine, 1.53 in the fast engine with its int8 screen on both sides, 1.89 in the fast engine without the screen**; head-only (approximate) 1.89 in the reference engine. Free-running, where each model continues its own text and the tail fires less often: 2.03 and 2.21. Two-level exact (reference engine) over the published 1M model 4.5, over the 3M model 8.7; the same-core full softmax over the published 1M model 2.5, so more than half of the factor over the published model is the vocabulary, as M20.2 says. Within-session spread (slowest round over fastest) was 1.2 to 2.4 on this host, which is why only medians are quoted.

The kit's own free-running timing of the same models (`results/nontarget_exp06_same_session.json`: 7 rounds, 50 prompts, process CPU / wall 0.985) gives, best / median bytes/s: two-level exact 34,464 / 29,815 (reference engine) and 66,499 / 58,303 (fast engine); full softmax of the same core 13,247 / 12,474 and 23,960 / 22,886; published 1M 4,158 / 3,841, 3M 2,064 / 1,942; ratio two-level exact over full softmax 2.39 (reference engine) and 2.55 (fast engine) at the median. It agrees with the free-running column above within the 20% these hosts vary from run to run, and it is the less fair of the two protocols for the reason given.

**Reading, for the parent to check against p0's own runs:** on clean TinyStories, with the same core, the same vocabulary and the same training budget, the short-list head is better by 0.04 bits/byte and its exact decoding is 1.5 to 1.9 times faster on identical bytes (2.0 to 2.2 free-running). That is under the 2x of Level 1 in the fair protocol, on a cloud CPU, with one seed.

## Independent review of the untestable paths

Because nothing here could execute the CUDA or Windows code, two independent review passes (separate agent sessions given the code and the laptop's description, not my conclusions) read every file of the kit and every changed script for defects that would only appear on Windows with a GPU. Neither found a device mismatch in the model code, the training loops, 03a / 03c or the timing script, nor a transformers-version problem; both estimated the GPU memory of the training runs at 1.0-1.6 GB and of the 360M model at 1.5-1.8 GB (estimates from tensor sizes, not measurements; about 2.9 GB should be free). They did find runner weaknesses, all fixed and covered by tests where a test is possible:

| Finding | Fix |
|---|---|
| a unit test looked at the real `results/` folder, so `env_check` would have failed on every run after the first | the test builds its step list in an empty temporary root |
| a later skip (for example `--max-minutes`) replaced a `failed` status by `skipped`, after which a complete-looking output counted as done | failures stay on record |
| the numba threading-layer fallback chosen by `env_check` was lost when `env_check` was skipped on a resumed run | read from the stored `env_check` result at every start |
| a sleep or hibernate during a step would have inflated its wall-clock time silently, and on waking could trip the timeout and the CPU fallback | suspend detection: the step is stopped and repeated |
| any non-zero exit of a GPU training run triggered the CPU fallback, even with complete outputs; the fallback inherited the GPU step's timeout | complete, correctly labelled outputs are kept; the fallback has its own time estimate |
| one `PermissionError` from a transient Windows file lock in the runner's own file handling would have aborted the whole run | retrying replace / remove (30 s), and any runner error around a step fails only that step |
| a download cut off by a cleanly closed connection would have been renamed to the final name | size checked against `Content-Range` / `Content-Length` before the rename; the partial file is kept for resume |
| a damaged index cache was deleted inside the `except` block, where Windows still holds the file open | deleted after the block |
| `os.path.relpath` across Windows drives raises | caught (03c), avoided (03a) |
| the backup of a committed file was not atomic; restore ran before a leftover step process was stopped | backup via a temporary name, validated before any restore; order swapped |
| a full GPU on Windows spills into shared memory instead of raising | free / peak GPU memory recorded by 03c, 04g, 06d; flagged in the summary |
| a click in a classic console window (QuickEdit) freezes the run | that mode is switched off while the kit runs |
| `&&` in the README commands fails in Windows PowerShell 5.1; `--only A,B` may be split there | one command per line; `--only` takes several words too |
| manifest and logs contained absolute paths with the account name and are pushed | scrubbed to `<repo>` and `~` |
| a failed machine probe (cold start) would silently drop the GPU for the whole run | the probe is tried twice with a longer limit; a warning when `nvidia-smi` sees a GPU that torch cannot use; a CPU-made training result is pointed out when CUDA is available |
| partial 03c results (now saved after every configuration) looked complete in the summary | marked INCOMPLETE without `alpha_by_k` |

Not changed, by decision: if the laptop's tokenisation differs from the cloud's, the committed info file is still restored (as `setup_cloud.sh` and `setup_tinystories.sh` do) and the laptop's training results get a note; the alternative, pointing 04g / 04e at another info file, would need an option in two more shared scripts for a case that the cross-version check below makes unlikely.

## What could not be tested without Windows or a GPU

- **Every CUDA path**: `device=cuda` in 03c / 03a (model and inputs on the GPU, timings), in 04g / 06d (`Head.logp` with tensors on the GPU and the lookup on the CPU, memory use within about 2.9 GB of free VRAM), the GPU part of the hardware calibration, `nvidia-smi` sampling, the regenerate-and-re-run branch being triggered by a real difference (its logic is tested with a made-up result file, and 03a `test_only=1` + 03c `ref=` are tested on the CPU). The code was written by reading every tensor creation on the forward path; the smoke run (`--quick`) exercises all of it on the laptop in about two minutes of GPU time, and a failed GPU training run falls back to the CPU automatically.
- **Windows specifics**: the `.bat` file, the registry CPU name, `powercfg`, `SetThreadExecutionState`, `peak_wset`, Ctrl-C delivery to the step process (on Windows the console sends it to both; the runner also kills the process tree), file locking by a virus scanner (the manifest write retries), numba's threading layer and cache on Windows, console encoding. All of these degrade to a recorded `None` or a warning rather than stopping the run, by construction, but none was executed.
- **The laptop's actual transformers version** is not recorded anywhere in the repository; 4.44.2, 4.48.3 and 5.27.1 were tested. `env_check` records the version.
- **Whether the laptop's tokenisation equals the cloud's**: the runner compares and reports (`identical_to_committed_reference`). If it differs, the laptop's models are trained and timed on the laptop's own token streams (timings stay valid), the committed info file is restored, and the warning is in the manifest and the final table; bits/byte of laptop-trained WikiText models would then use the reference's bytes-per-token.
- **A prebuilt llama-cpp-python wheel for Windows**: the step was run on Linux with a compiled build. Without the module the step reports "skipped".
- **The time estimates** for GPU steps.

## Things the parent should know

- **The step list was changed after the audit, without a new brief** (the brief r2.md predates it; this worker saw M20 / M22 only when it merged `main-io9rgj`). The reasoning: a laptop session is scarce, so it should measure what the project now considers valid. Differences from the brief and from NEXT_ACTIONS section 1: (1) TinyStories runs on de-duplicated data and against the same core with a full softmax as well as against the published 1M / 3M models; (2) NEXT_ACTIONS item 2 (`04e d128L2_min18` + `05_cpu_inference.py`) is replaced by a1's like-for-like pair (`04g ... esc64_prior` and `04e ... d128L2_dense_g80 train_from=0.8`) timed by a1's harness, with the 05e session as its fallback; the old commands still work by hand; (3) the EXP-03c store has no entries with a test prompt.
- **`ts_timing_p0` depends on a script that p0 was still working on** (`experiments/p0_timing.py`, `experiments/p0_evalsets.py` at the state merged at 06:38 UTC). If p0 changes their arguments or file names, that step will fail on the laptop; the run goes on, and `ts_timing` (the kit's own free-running timing of the same models in one process) does not depend on p0's files. If p0's final harness differs, the one line to adapt is the `ts_timing_p0` command in `build_steps` of `laptop/run_all.py`.

- The laptop's results will be in `results/laptop_*`, `results/exp04g_laptop_*`, `results/exp04e_laptop_*`, `results/exp06_ts_laptop_*`; read `results/laptop_summary.md` and `results/laptop_run_manifest.json` first. Step states to look for: `failed`, `timeout`, a `fallback_used` field (GPU training fell back to the CPU: for `wt_train` that means a 5e6-token model, not 2e7), and `note` fields containing `DIFFERS`.
- EXP-03c on the GPU: the decisive fields are `by_k.<k>.self+context.wall_clock_speedup_vs_greedy_same_machine`, `prompts_differing_from_same_run_greedy` (must be 0 for "lossless on this machine"), `prompts_differing_from_reference` of the greedy run (cloud CPU reference; a non-zero value triggers the regenerate-and-re-run steps), `alpha_by_k`, and `configs.greedy_repeat_at_end.tok_per_s_ratio_to_first_greedy_run` (drift, e.g. thermal throttling).
- **"One thread" needs the BLAS variables, not only `torch.set_num_threads(1)`.** Checked here: a numba-compiled loop of `np.dot(W, x)` with W of 50,257 x 64 and of 8,192 x 128 (the vocabulary products of the published 1M model and of ours) used two or more threads in the default environment (process CPU seconds / wall seconds = 2.03 for both shapes, measured while another job held the other cores) and exactly one with `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1` (1.00). `06_run_w7_timing.sh` exports these variables; `05e`, `06e` and `06f` themselves only call `torch.set_num_threads(1)` or nothing, so a run of them started by hand without the variables is not single-threaded in the full-vocabulary products (which is most of the published models' cost and all of the "always tail" mode). The kit sets the variables for its timing steps, `laptop/ts_same_session.py` sets them itself, and both timing outputs record `thread_env` and `process_cpu_seconds_over_wall_seconds`. Worth checking for any cloud timing that was not started through a script that exports them.
- GPU-trained models are not bit-identical to CPU-trained ones; their quality numbers are new measurements with their own label, not replications of the cloud numbers to the last digit.
- There is no official `HuggingFaceTB/SmolLM2-135M-Instruct-GGUF` repository (checked 2026-12-22); the llama.cpp step takes the f16 file from `bartowski/SmolLM2-<size>-Instruct-GGUF` and records the source. A smoke-run observation, 2 prompts, cloud container, not a measurement: llama.cpp with the f16 file decoded the 135M model at about 90 tok/s on 4 threads where PyTorch greedy did about 37 tok/s in the same container, and its output equalled the fp32 reference on 1 of 2 prompts (135M) and 2 of 2 (360M). If that ratio holds on the laptop, the "strong baseline" of NEXT_ACTIONS item 3 is more than twice PyTorch on the CPU, which matters for how any speculative gain measured in PyTorch is described.
