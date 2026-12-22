# Worker x1 notes: lossless speculation on repetitive workloads (code edits, rewriting); graph node A2-REP

## State at stop (2026-12-22 10:31 UTC; stopped on the coordinator's request, about 2 h 20 min into a task planned to 18:00)

All jobs were stopped at 10:31 UTC. **The task is NOT complete: every number below is PARTIAL** (fewer prompts than the task asks for, two of four workloads not measured). Every timing is "cloud CPU child container, not target hardware".

**Finished and checked**
- Code and tests: `implementations/edit_drafts.py` (copy-pointer draft policies, oracle copy bound, the loop with a drafter), backward-compatible options in `experiments/03b_replay.py` and `03c_speculative_loop.py`, `experiments/x1a..x1g`, `tests/test_edit_drafts.py`. `python -m pytest tests -q`: 314 passed at 09:48 UTC (247 existing + 67 new); the 67 new ones passed again at 10:00 UTC after the last code change. 03b with default options reproduces the committed SmolLM2-135M replay file in every key except `seconds`.
- Prompts for all four workloads (`results/x1_prompts_meta.json`), stores for canitedit/hefix (300 EditPackFT prompts, 57,645 answer tokens) and wikifix (300 prompts, 44,882 tokens).
- Policy development on development prompts only: `results/x1_policy_dev.json` (round 1; written with the canitedit store 192/252 complete and no wikifix store: the final rerun did not happen), `x1_policy_dev2.json`, `x1_policy_dev3.json`.

**Partial (files are complete for the prompts they contain; the prompts are the FIRST ones of each test set, not a random sample)**
- Test outputs + real loop: canitedit 44 of 195 test prompts (22 problems, 14,577 tokens), hefix 45 of 164 (2,832 tokens). The task asked for >= 150 replay prompts and >= 50 loop prompts per workload. Files: `results/exp03_gen_Qwen2.5-Coder-0.5B-Instruct_x1-{canitedit,hefix}.json.gz`, `results/exp03b_replay_..._x1-{canitedit,hefix}_dedup.json` (sections=sources only, k = 4..64), `results/x1_loop_Qwen2.5-Coder-0.5B-Instruct.json`, `results/x1_quality.json`, `results/x1_tables.md`, `results/x1_summary.json`.
- hesynth store: 216 of 300 prompts (file `..._x1-hesynth.json.gz` has a store and no test part); `..._x1-wikifix.json.gz` has the full store and no test part.

**Not done**
- Workloads (b) wikifix and (c) hesynth (the control): no test prompt was decoded. So there is no within-experiment contrast with "little to copy"; the only reference is Dolly (2.0, M22(d)), another model and prompt set.
- Quiet-machine measurements: alpha by k (`x1e_alpha.py`) and the 4-thread / 1-thread `03c` runs never started. The only pass-cost numbers are from inside the loop with the other three cores busy.
- The round-2 arm `sync2+self_k64` was added to the loop at 09:37 UTC; the catch-up pass for the prompts decoded before that did not run (it has 25 / 26 prompts instead of 44 / 45). `sync_k64_kweak1` (round 3) exists in the replay only.
- The 03b sections scaling / min_order / policy / confidence on the final data, k = 128 and 256, the final report.

**Partial numbers (replay: token and pass counts, hardware-independent)**

| Tokens per weight pass | canitedit, 44 prompts, k=16 | k=64 | hefix, 45 prompts, k=16 | k=64 |
|---|---|---|---|---|
| context only | 6.60 | 8.80 | 7.15 | 9.83 |
| own-answer store only | see `x1_tables.md` (about 1.2) | | | |
| own-answer store + context (EXP-03 rule) | 6.88 (95% interval 5.32-8.71) | 9.23 (6.48-13.28) | 6.74 (5.51-7.98) | 8.80 (6.60-11.32) |
| round-1 policy `sync+self_k64` | 7.11 | 9.64 | 6.86 | 8.99 |
| round-2 policy `sync2+self_k64` | 7.25 | 10.01 | 8.85 | 13.55 |
| oracle copy bound (not a policy) | 9.85 | 15.62 | 10.37 | 17.27 |
| prompts at or below 2.5 tokens/pass (store + context) | 9% | 9% | 4% | 4% |

Intervals: cluster bootstrap over problems. Full tables with k = 4..64, accepted lengths, passes that accept nothing and the acceptance-length distribution: `results/x1_tables.md`.

**Real loop (1 thread pinned to a core, the other three cores busy with jobs of this experiment; plain greedy in the same process 5.05 tok/s):** every arm reproduced plain greedy token for token on every prompt: 44/44 (canitedit) and 45/45 (hefix) for `context_k16`, `self+context_k16`, `sync+self_k64`, `sync_k32_kweak4`; 25/25 and 26/26 for `sync2+self_k64`. Wall-clock against plain greedy, end to end (95% interval): canitedit `context_k16` 2.73x (2.30-3.18), `self+context_k16` 2.25x, `sync+self_k64` 2.06x, `sync_k32_kweak4` 3.23x (2.59-3.95), `sync2+self_k64` 2.51x on its 25 prompts; hefix 2.73x, 2.24x, 1.95x, 2.97x (2.58-3.38), 2.64x on its 26 prompts. Cost of a pass by drafted positions, in one-token passes (canitedit loop): 1-2 positions 1.37, 3-4: 2.35, 5-8: 2.99, 9-16: 3.15, 17-32: 3.50, 33-64: 4.75: not linear, so no single alpha describes it.

**What the tokens are (automatic checks, all partial outputs):** canitedit: 15 of 44 outputs hit 512 tokens (cut files), 34 parse, 7 are the input file unchanged, 79% of output tokens are in the longest common subsequence with the input file. hefix: 22 of 45 outputs are the buggy file unchanged (no fix made), 12 equal the reference fix exactly. No output shows a degenerate loop. No manual reading of a sample was done.

**Reading, with the limits above**
- The falsifier of A2-REP ("tokens per pass <= 2.5 on such a workload") is NOT met on the partial code-edit data: 6.9 (lower bound of the interval 5.3) on CanItEdit and 6.7 (5.5) on HumanEvalFix with the unchanged EXP-03 drafts at k = 16, 9.2 and 8.8 at k = 64. This rests on 44 and 45 prompts that are the first of each set; the document-rewriting workload and the control were not measured.
- PREDICTION, not a measurement: on a GPU where a pass over 16 drafted positions costs about one 1-position pass, the lossless speed-up at k = 16 would be about the tokens per pass, i.e. roughly 6.9x (CanItEdit) and 6.7x (HumanEvalFix) on these partial sets.
- For edits the own-answer store adds little (CanItEdit +0.3 at k = 16) and with the "longer match wins" rule it lowers HumanEvalFix (7.15 -> 6.74). The round-2 policy's gain on HumanEvalFix (6.74 -> 8.85 at k = 16) comes mostly from drafting the start of the answer (code fence + file) in one pass.
- About half of the HumanEvalFix outputs are the input copied unchanged, which makes them easy to draft: a better model that really edits may accept less; one that rewrites less gratuitously than this 0.5B model on CanItEdit may accept more. Not tested.

**To resume:** `bash experiments/x1_supervisor.sh` (path inside is the scratch copy's; it restarts loop workers on free cores once the stores are complete: first finish the hesynth store with `x1b_generate.py worker only=hesynth`), then `bash experiments/x1_final.sh`. `data/x1/gen` (per-prompt records, claim files) is not in git and is lost with the container; the merged `.json.gz` files are in git.

Branch `main-io9rgj-x1`. Started 2026-12-22 08:12 UTC. **Stopped early at 10:31 UTC on the coordinator's wrap-up request; see "State at stop". Every result is PARTIAL.** Every timing in this file is "cloud CPU child container, not target hardware" (4 vCPU Xeon, ~15 GB, no GPU). Token and pass counts are hardware-independent.

## Design as built

- **Model:** `Qwen/Qwen2.5-Coder-0.5B-Instruct` (Apache-2.0, revision `ea3f2471cf1b1f0db85067f1ef93848e38e88c25`), fp32 on CPU, the model's chat template with its default system prompt, one user message. Greedy = argmax of the logits (the model's `generation_config.json` asks for sampling with repetition penalty 1.05; it is not used). EOS = `<|im_end|>`, at most 512 new tokens, prompts under 1,024 tokens.
- **Workloads** (`experiments/x1a_build_prompts.py`, pinned dataset revisions and templates in `results/x1_prompts_meta.json`):

| | Test prompts | Store prompts (disjoint) | Prompt |
|---|---|---|---|
| (a) `canitedit`: code editing | `nuprl/CanItEdit` @ `3c07f38b`: 105 problems x {descriptive, lazy} instruction; 195 prompts are under 1,024 tokens (98 problems) | 300 commits of `nuprl/EditPackFT` @ `067b4c88` (old file 40-450 tokens), same template | "Edit the following Python file according to the instruction. Return the complete edited file in a single ```python code block, with no explanation." + fenced file + instruction |
| (a2) `hefix`: bug fixing | `bigcode/humanevalpack` @ `9a41762f`, python, HumanEvalFix: declaration + buggy solution, "Fix bugs in <entry_point>."; 164 prompts | the EditPackFT store of (a) | same template as (a) |
| (b) `wikifix`: document rewriting | 150 WikiText-103 (raw) paragraphs of the TEST split (60-160 words), de-tokenised, with seeded synthetic spelling / agreement errors (mean 5.2 per paragraph) | 300 paragraphs of the VALIDATION split, same construction | "Fix the spelling and grammar mistakes in the following text. Return only the corrected text, without any explanation." + text |
| (c) `hesynth`: control, little to copy | `bigcode/humanevalpack` python, the dataset's HumanEvalSynthesize `instruction` (signature + docstring); 164 prompts | 300 problems of `google-research-datasets/mbpp` @ `4bb6404f` rendered in the same form | "Write a Python function `sig` to solve the following problem:" + docstring |

  (a2) and (c) are the same 164 functions, once as an edit and once as generation from the docstring.
- **Store:** the model's own greedy answers to the store prompts (batched, left-padded; draft material only), built exactly as in EXP-03 (16-token prompt tail + answer + separator, suffix orders 1..16). No store prompt is token-identical to a test prompt (`dedup_prompts=1` removes none).
- **Reference outputs and the real loop in one process** (`experiments/x1c_loop.py`): for every test prompt, plain greedy with a KV cache (one token per pass) gives the reference; for the first 50 prompts of each workload every speculative arm runs right after it in the same process and is compared token by token. Workers are single-threaded, pinned to one core each; the other cores run the same kind of job (stated in every machine label). A quiet-machine check follows at the end (`experiments/x1e_alpha.py`, `03c_speculative_loop.py`).
- **Replay** (`experiments/03b_replay.py`, new backward-compatible options): tokens per weight pass for context-only drafts, the own-answer store, both; draft lengths 4..256; acceptance-length distribution; cluster bootstrap (the two instructions of one CanItEdit problem, or the paragraphs of one article, are resampled together).
- **Better drafts for edits** (`implementations/edit_drafts.py`): a copy-pointer policy ("sync"): continue the copy position instead of looking up n-grams; after a rejected token keep the position as an anchor and re-synchronise on the nearest match after it (order-1 matches allowed inside a short forward window); hypothesis drafts ("one token was replaced"); evidence-dependent draft length; round 2: store drafts chained into the context copy, context matches after the anchor outrank store matches. All parameters were chosen on DEVELOPMENT prompts (48 EditPackFT and 32 WikiText-validation store prompts, never test prompts): `experiments/x1d_policy_dev.py`, `x1d2_policy_dev.py` -> `results/x1_policy_dev*.json`. The arms that were then frozen: `results/x1_arms.json`.

## Code changes (all backward compatible)

- `experiments/03b_replay.py`: options `hist=`, `cluster=`, `sections=`, `ks=`, `policies=`, `tag=`. Regression: run with default options on the committed SmolLM2-135M generation file, the output equals `results/exp03b_replay_SmolLM2-135M-Instruct.json` in every key except `seconds`.
- `experiments/03c_speculative_loop.py`: options `arms=`, `skip=`, `alpha_ctx=`.
- New: `implementations/edit_drafts.py`, `tests/test_edit_drafts.py` (67 tests: the loop with every policy reproduces plain greedy token for token on a tiny model, pass counts of the loop equal the replay, policies are causal, the baseline mode reproduces `spec_decode.decode`, 03b/03c options end to end), `experiments/x1a..x1g_*.py`, `experiments/x1_supervisor.sh`, `experiments/x1_final.sh`.
- `tests/`: 314 passed (247 existing + 67 new) at 09:48 UTC.

## Earlier interim numbers (09:50 UTC, first 24 test prompts; superseded by "State at stop")

- Tokens per weight pass, own-answer store + context, k = 16 / 64: canitedit 6.55 / 8.65, hefix 7.42 / 10.15; context only: 6.18 / 8.08 and 8.12 / 11.96. Round-2 policy: 6.84 / 9.24 and 10.02 / 16.96.
- Real loop, 1 thread: every arm token-identical to plain greedy on every prompt so far (24/24 per arm and workload; round-2 arm 5/5).
- Development set (not test): baseline context-only k = 64: 8.56 (code edits) / 17.06 (typo fixing); round-2 policy 10.29 / 22.35.

## Incidents

- 08:38 UTC: one of four store-generation workers was killed by the memory limit while a functional test and a regression check ran beside them (4 x 2.7 GB + 2.3 GB + 0.8 GB). Its batch was regenerated; nothing was lost. Since then at most four model processes run at once.
