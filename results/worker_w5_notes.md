# Worker w5 notes — EXP-03 replicated on SmolLM2-360M-Instruct

Branch `main-io9rgj-w5`. Run 2026-12-21 22:02 UTC → 2026-12-22 ~01:00 UTC.

**Every timing below is "cloud CPU child container, not target hardware"** (4 vCPU, 15 GB RAM, no GPU, torch 2.16.0+cu132 CPU path, 4 threads). Token and pass counts are hardware-independent. Nothing here is estimated: every number is read from the result files named beside it; the few derived quantities are marked "derived" with their formula.

## Commands and wall-clock

| Step | Command (from repo root) | Start → end (UTC) | Wall-clock |
|---|---|---|---|
| Setup | `bash experiments/setup_cloud.sh` | 22:02 → 22:07 | ~5 min, 21 tests passed |
| 1. Generation | `OMP_NUM_THREADS=4 nohup .venv/bin/python experiments/03a_generate.py models/SmolLM2-360M-Instruct 5000 300 32 "cloud CPU child container 4 threads, not target hardware" > logs/03a_360.log 2>&1 &` | 22:07 → ~23:55 | test phase 1,535 s, store phase 4,784 s (from the file) |
| 2a. Real loop k=16 | `OMP_NUM_THREADS=4 .venv/bin/python experiments/03c_speculative_loop.py models/SmolLM2-360M-Instruct 100 16 "cloud CPU child container 4 threads, not target hardware"` | 23:56 → ~00:21 | 443 + 506 + 387 s for the three configurations |
| 2b. Real loop k=4 | same with third argument `4` | 00:21 → ~00:45 | 467 + 473 + 448 s |
| 3. Offline replay | `OMP_NUM_THREADS=1 .venv/bin/python experiments/03b_replay.py SmolLM2-360M-Instruct` | 00:46 → 00:51 | 309 s |
| 4. Comparison (added) | `OMP_NUM_THREADS=1 .venv/bin/python experiments/03d_compare_models.py` | 00:52 | < 1 min |

One job ran at a time; nothing else was running during step 2.

Generation completed in full, nothing was cut: 300 test prompts (23,992 tokens, batch 1, 15.6 tok/s) and 4,999 store prompts (407,021 generated tokens, batch 32, 85.1 tok/s). One of the 5,000 store prompts was skipped by the script's existing `MAX_PROMPT = 1024` rule (`store_prompts_skipped_too_long = 1`).

## Files

- `results/exp03_gen_SmolLM2-360M-Instruct.json.gz` — greedy outputs.
- `results/exp03b_replay_SmolLM2-360M-Instruct.json` — offline replay.
- `results/exp03c_loop_SmolLM2-360M-Instruct_k16.json`, `..._k4.json` — the real loop. `results/exp03c_loop_SmolLM2-360M-Instruct.json` is a byte-identical copy of the k=16 file (same convention as the 135M file, which is k=16).
- `experiments/03d_compare_models.py` (new) → `results/exp03d_compare_SmolLM2-360M-Instruct_vs_SmolLM2-135M-Instruct.json`. Reads existing result files only; puts both models side by side, picks the 135M scaling subset nearest in size to the 360M store, and re-counts replay passes on the first 100 test prompts to compare with the real loop.

No shared code was changed. No existing results file was changed. Nothing under `research/` was touched. No script crashed.

## Set-up differences from the 135M run (M15) that matter for the comparison

| | 135M (M15) | 360M (this run) |
|---|---|---|
| Test prompts / generated tokens | 300 / 29,757 | 300 (same prompts) / 23,992 |
| Store prompts | 7,712 | 4,999 |
| Store tokens, own answers (incl. 16-token prompt tail + separator) | 931,245 | 492,004 |
| Store tokens, human answers | 588,057 | 380,765 |
| Generation threads | 3 | 4 |

The 360M store is about half the size of the 135M one, so full-store numbers are not like for like. The "comparable store size" rows below use the 135M scaling subset of 3,856 prompts (3 seeds, mean 465 k own-answer tokens / 292 k human tokens), taken from the existing 135M replay file.

## Key numbers, k = 16, all 300 test prompts (replay)

Tokens per weight pass (= lossless speed ratio if extra verified positions were free, α = 0):

| Draft source | 135M, full store (931 k) | 135M, ~465 k subset | 360M, full store (492 k) |
|---|---|---|---|
| none | 1.00 | 1.00 | 1.00 |
| context only (prompt lookup) | 1.449 | 1.449 (no store) | 1.393 |
| human answers | 1.230 (588 k) | 1.209 (292 k) | 1.219 (381 k) |
| own answers | 1.476 | 1.408 | 1.392 (1.396 in the scaling section, see "suspicious" 3) |
| own answers + context | 2.056, CI 1.96–2.15 | 1.980 | 1.903, CI 1.80–2.02 (1.910 in the scaling section) |
| own + human + context | 2.050 | — | 1.900 |

| Other quantities (own + context, k = 16) | 135M | 360M |
|---|---|---|
| Mean accepted length L | 1.065 | 0.913 |
| Decision fraction (passes / tokens) | 48.6% | 52.6% |
| Passes that accept nothing | 63.2% | 68.2% |
| Accepted L, own answers alone / human alone | 0.480 / 0.233 | 0.398 / 0.224 |

By task (own + context, tokens/pass), 135M → 360M: information extraction 3.70 → 3.54, closed QA 3.24 → 2.63, summarisation 2.43 → 2.04, classification 1.98 → 1.90, brainstorming 1.83 → 1.84, general QA 1.80 → 1.60, open QA 1.69 → 1.58, creative writing 1.73 → 1.54.

## Scaling with store size (`scaling_fit`, linear in log10 of store tokens)

| Fit | 135M (3.3 k – 931 k tokens) | 360M (1.5 k – 492 k tokens, 2.5 decades) |
|---|---|---|
| own + context, tokens/pass | 1.051 + 0.161 per decade | 1.030 + 0.150 per decade |
| own answers, tokens/pass per decade | 0.131 | 0.116 |
| own answers, accepted L per decade | 0.132 | 0.117 |
| human answers, accepted L per decade | 0.065 | 0.065 |
| own / human slope ratio (derived) | 2.0 | 1.8 |
| own answers, power-law exponent of L | 0.221 | 0.248 |
| own + context, power-law exponent of L | 0.087 | 0.096 |

## Unverified emission (confidence table, unanimous successors, own-answer store)

Coverage is the share of the test tokens; precision is how often the stored successor equals the model's token.

| min order | min count | 135M coverage | 135M precision | 360M coverage | 360M precision (n) |
|---|---|---|---|---|---|
| 8 | 1 | 8.92% | 80.5% | 8.22% | 83.6% (1,971) |
| 12 | 1 | 5.49% | 94.2% | 5.56% | 94.1% (1,334) |
| 16 | 1 | 4.51% | 97.1% | 4.63% | 96.0% (1,111) |
| 16 | 2 | 0.93% | 97.1% | 2.01% | 98.8% (482) |
| 16 | 4 | 0.29% | 97.7% | 1.25% | 99.0% (299) |
| 12 | 8 | 0.39% | 116/116 | 1.00% | 239/239 |
| 16 | 8 | 0.18% | 54/54 | 0.78% | 188/188 |

Top-1 precision of any match: 33.9% (135M), 29.8% (360M).

## Real loop (100 test prompts, 8,100 tokens)

| | 135M, k=16 | 360M, k=16 | 360M, k=4 |
|---|---|---|---|
| `prompts_differing_from_reference`, greedy | 0 | 0 | 0 |
| same, own + context | 0 | 0 | 0 |
| same, context only | 0 | 0 | 0 |
| tokens/pass, own + context | 2.064 | 2.035 | 1.848 |
| tokens/pass, context only | 1.459 | 1.501 | 1.413 |
| passes loop = passes replay (own + context) | 4,655 = 4,655 | 3,981 = 3,981 | 4,383 = 4,383 |
| passes loop = passes replay (context only) | 6,586 = 6,586 | 5,398 = 5,398 | 5,733 = 5,733 |
| plain greedy tok/s | 28.3 | 18.3 | 17.3 |
| own + context tok/s (ratio to greedy, same run) | 28.7 (1.015×) | 16.0 (0.876×) | 17.1 (0.988×) |
| context only tok/s (ratio) | 34.6 (1.222×) | 20.9 (1.145×) | 18.1 (1.044×) |
| α in the loop, own + context (derived) | 0.073 | 0.097 | 0.228 |
| α in the loop, context only (derived) | 0.084 | 0.133 | 0.423 |

"α in the loop" = (model seconds per pass ÷ greedy model seconds per pass − 1) ÷ drafted positions per pass, computed from the 03c files by `03d_compare_models.py`.

`alpha_by_k` (the script's microbenchmark: one pass over 1 + k positions on a ~150-token cache, median of 12):

| k | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| 135M | 0.135 | 0.081 | 0.140 | 0.106 | 0.061 | 0.047 | 0.038 |
| 360M, measured after the k=16 run | 0.142 | 0.114 | 0.195 | 0.130 | 0.073 | 0.061 | 0.047 |
| 360M, measured after the k=4 run | 0.071 | 0.066 | 0.161 | 0.179 | 0.108 | 0.084 | 0.056 |

One-token pass: 55.7 ms and 59.2 ms in the two 360M runs (135M: 39.8 ms).

Replay policy grid for the 360M (300 prompts, `best_policy`): at α = 0.02 k=4 min order 1 → 1.64×; α = 0.05 k=4 min order 2 → 1.48×; α = 0.1 k=2 min order 2 → 1.35×; α = 0.2 k=2 min order 3 → 1.20×. Only k=16 and k=4 with min order 1 were run in the real loop; k=2 is untested.

## Does each 135M finding replicate?

| 135M finding (M15) | 360M | Verdict |
|---|---|---|
| The real loop is exact | 0 of 100 prompts differ in all six speculative runs and both greedy runs; pass counts equal the replay exactly | **Replicates.** No floating-point tie between batched and single-token passes showed up, so there was nothing to investigate |
| Own answers + context ≈ 2 tokens/pass | 1.90 at 492 k tokens (CI 1.80–2.02); 135M at the same store size 1.98 | **Replicates**, about 4% lower at matched store size; the 135M matched value lies inside the 360M interval |
| Own answers beat human answers; accepted L about double | L 0.398 vs 0.224 (1.8×); at matched size own 1.396 vs 135M 1.408 | **Replicates** |
| Slope with store size twice as steep for own answers | 0.117 vs 0.065 accepted tokens per decade (1.8×) | **Replicates** |
| Adding the human store on top adds nothing | 1.900 vs 1.903 | **Replicates** |
| Logarithmic scaling, ~0.16 tokens/pass per decade | 1.03 + 0.150 per decade over 2.5 decades | **Replicates**; slope and intercept both slightly lower. The 135M conclusion that self-distilled stores do not reach 10× on open-ended answers carries over unchanged |
| Copy-heavy tasks gain most | information extraction 3.54, closed QA 2.63, summarisation 2.04; open QA 1.58, creative 1.54 | **Replicates**, same ordering, lower values in 7 of 8 categories |
| Model must be consulted on ~49% of tokens; 63% of passes accept nothing | 52.6%; 68.2% | **Replicates**, slightly worse |
| Unverified emission is not exact at useful coverage | order ≥ 16 unanimous: 4.6% coverage at 96.0% precision; order ≥ 12 with ≥ 8 matches: 239/239 correct at 1.0% coverage | **Replicates.** The error-free region is 2.5× wider than on the 135M (1.0% vs 0.39%) but still covers 1% of tokens |
| On this CPU long drafts cost as much as they save (own + context, k=16: 1.02×) | 0.88× at k=16, 0.99× at k=4 | **Replicates, and is worse**: own + context is slower than plain greedy at k=16 |
| Context-only drafts give ~1.2× on CPU | 1.145× (k=16), 1.044× (k=4) | **Replicates in direction**, smaller |
| α ≈ 0.04–0.14 | microbenchmark 0.047–0.195 and 0.056–0.179; in the loop 0.10–0.13 at k=16 and 0.23–0.42 at k=4 | **Replicates**, α is somewhat higher on the larger model |

## Suspicious or worth a second look

1. **α at k=4 is much higher in the loop than in the microbenchmark** (0.23 and 0.42 vs 0.16–0.195). The measured 0.988× for own + context at k=4 agrees with the replay's prediction for α = 0.2 on 300 prompts (0.997×), so the loop number is self-consistent; the microbenchmark understates the cost of short drafts. Both models show a step in pass time between k=2 and k=4 (360M: 68 → 99 ms; 135M: 46 → 62 ms), so the cost is not linear in the number of positions. Cause not investigated. The context-only value 0.42 rests on only 0.84 drafted positions per pass and is sensitive to the baseline drift in item 2.
2. **Run-to-run drift of the baseline:** plain greedy on the same 100 prompts ran at 18.30 tok/s in the k=16 run and 17.33 tok/s in the k=4 run (5.6% apart), and `alpha_by_k` differs between the two runs by up to a factor 2 at k=1. Wall-clock ratios within one run are therefore good to about ±5%; the 0.988× at k=4 is indistinguishable from 1.0×, the 0.876× at k=16 is not.
3. **Full-store own-answer value appears twice with different third decimals** (1.392 in `sources`, 1.396 in `scaling`; own + context 1.903 vs 1.910). The scaling section shuffles the store documents, which changes which of several equal-order matches supplies the draft. The 135M file shows the same thing (1.476 vs 1.480). It is a tie-breaking effect of the store, not a model effect.
4. **Higher-count matches are far more frequent on the 360M** (order ≥ 16 with ≥ 2 matches: 2.0% of tokens vs 0.9% on the 135M, with a store half the size). The 360M repeats long exact phrases across answers more often. Which phrases was not examined.
5. **The 360M writes shorter answers:** 80 tokens per test prompt vs 99 for the 135M, and 81 vs about 104 per store prompt. Fewer tokens per prompt means the prompt-copy opportunities are a different share of the output, so the two models' test sets are not token-for-token comparable even though the prompts are identical.
6. Harmless warnings: transformers reports `past_key_values` and `torch_dtype` as deprecated, and the tokenizer warned about one 8,499-token Dolly instruction while prompt lengths were being computed (that prompt is the one skipped).
7. 135M generation used 3 threads and this run used 4, so the batch-1 generation rates (16.8 vs 15.6 tok/s) are not a model-size comparison. The loop files (both 4 threads) are: 28.3 vs 18.3 tok/s plain greedy.

## Reading

Every M15 finding holds on a model 2.7× larger, with the same shape and slightly smaller gains. Losslessness is confirmed outright: eight runs, zero differing prompts, pass counts identical to the replay. The token-count ceiling is 1.90 tokens/pass at half the 135M store size and 1.98 for the 135M at that size, with the same logarithmic slope (0.15 vs 0.16 per decade), so the larger model is marginally less predictable from suffix memory, not more.

On this CPU the method does not pay for the 360M: verification costs more per position than on the 135M, and own + context at k=16 is 12% slower than plain greedy. The only wall-clock gain measured is context-only lookup at k=16, 1.15×. The replay predicts k=2 with a minimum match order of 2 as the best CPU policy (1.35× at α = 0.1); given that the in-loop α at k=4 came out near 0.2, the expected gain at k=2 on this machine is closer to the α = 0.2 column, 1.20×. That configuration is the next thing to run, and the GPU value of α on the laptop remains the measurement that decides whether the 1.9–2.0× ceiling is reachable in wall-clock.

The one place the larger model looks better is unverified emission: the error-free region (order ≥ 12, ≥ 8 unanimous matches) covers 1.0% of tokens with 239 of 239 correct, against 0.39% for the 135M. Zero errors in 239 trials still allows an error rate above 1%, and 1% coverage is too small to matter, so the 135M conclusion stands.
