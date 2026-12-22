# Worker x1 notes: lossless speculation on repetitive workloads (code edits, rewriting); graph node A2-REP

Branch `main-io9rgj-x1`. Started 2026-12-22 08:12 UTC. **INTERIM VERSION (09:50 UTC): the test runs are still in progress; every number in the section "Interim numbers" is from a PARTIAL test set and will be replaced.** Every timing in this file is "cloud CPU child container, not target hardware" (4 vCPU Xeon, ~15 GB, no GPU). Token and pass counts are hardware-independent.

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

## Interim numbers (PARTIAL: first 24 test prompts of canitedit and of hefix; to be replaced)

- Tokens per weight pass, own-answer store + context, k = 16 / 64: canitedit 6.55 / 8.65, hefix 7.42 / 10.15; context only: 6.18 / 8.08 and 8.12 / 11.96. Round-2 policy: 6.84 / 9.24 and 10.02 / 16.96.
- Real loop, 1 thread: every arm token-identical to plain greedy on every prompt so far (24/24 per arm and workload; round-2 arm 5/5).
- Development set (not test): baseline context-only k = 64: 8.56 (code edits) / 17.06 (typo fixing); round-2 policy 10.29 / 22.35.

## Incidents

- 08:38 UTC: one of four store-generation workers was killed by the memory limit while a functional test and a regression check ran beside them (4 x 2.7 GB + 2.3 GB + 0.8 GB). Its batch was regenerated; nothing was lost. Since then at most four model processes run at once.
