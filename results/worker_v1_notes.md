# Worker v1 notes: three replication / falsification checks (V-D256-MIX, AN3, AN5)

Branch `main-io9rgj-v1`. Container: cloud CPU child container, 4 vCPU (Intel Xeon 2.1 GHz), 15.7 GB RAM, no GPU.
**Every timing below is "cloud CPU child container, not target hardware".** Bits/token and token counts are
hardware-independent. All times UTC, 2026-12-22. Sections are added as items finish; a section that is not there
yet has not been run.

## State at stop (10:31 UTC; the coordinator asked for the project to be wrapped up; message read at 10:31)

**Finished and checked (pushed):**
- Item 1, V-D256-MIX (seed 0, 2e7 gradient tokens): the two-level model at d = 256 is 0.179 [0.159, 0.198] bit/token behind
  the plain mixture with the order-4 count tier and 0.270 [0.257, 0.284] behind the order-5 mixture on the same 321,472
  test tokens (clean tokens: 0.208 and 0.256); at d = 128 it was 0.014 and 0.116 (clean 0.031 and 0.087). The gap widens
  with width. Files: `results/v1_d256_mix.json`, `v1_clean_tokens_d256.json` (+ `_lp.npz`), `v1_d256_escape_split.json`,
  `v1_two_level_plus_count.json`, `exp04g_v1_esc64_prior_d256.json`, `exp04e_v1_d256L2_dense_g80.json`.
- Item 2, AN3: the pass-time step is real, a matrix-product kernel threshold at 4 positions (between k = 2 and k = 3),
  present with 1 thread and with the cache held fixed; in the real loop k = 2 gives 1.16× (1 thread) and 1.20× (4 threads),
  k = 4 is break-even, longer drafts lose. Files: `results/v1_an3_pass_time.json` (raw samples), `v1_an3_summary.json`.
- Item 3, AN5: nothing is wrong; 0.127 of the 0.130-bit gap between running training loss and evaluation loss on clean
  TinyStories is the scoring convention. Files: `results/v1_an5_gap_v1_esc64_prior.json`, `exp06_ts_v1_esc64_prior.json`.
  Extra: the same one-protocol check on the WikiText d = 256 run of item 1 (`results/v1_wt_protocol_check_v1_esc64_prior_d256.json`).
- Tests: 264 passed (247 before + 17 new in `tests/test_v1_scoring.py`), run at 10:20.

**Partial (kept, labelled `"partial": true` inside the files):**
- The extra of the brief, both d = 256 models with 6e7 gradient tokens: stopped at 10:31. Two-level run
  (`results/exp04g_v1_esc64_prior_d256_60M.json`): last logged step 1,000 of 7,324 (running training loss 5.784);
  full-softmax run (`results/exp04e_v1_d256L2_dense_g80_60M.json`): last logged step 500 of 7,324 (7.826).
  Neither has a final evaluation, a checkpoint or a dump: **no 6e7 number exists**, only the two training curves.

**Not started:**
- The second seed of both d = 256 models (it was queued behind the 6e7 runs).
- The one-protocol seen / unseen check on a 2.2-pass WikiText run (needs the 6e7 checkpoint).

Nothing is running in this container. Everything below was written before the stop and is unchanged, except that the
rows of the status table about the extras are superseded by this section.

## Status

| Item | State |
|---|---|
| 1. V-D256-MIX (two-level against a plain mixture at d = 256) | **done (seed 0, 2e7 tokens): the statement breaks at d = 256.** Extra runs: see the end of item 1 |
| 2. AN3 (pass time against draft length) | **done: the step is real, it is a matrix-product kernel threshold at 4 positions (between k = 2 and k = 3), present with 1 thread, with the cache held fixed and on single matrices** |
| 3. AN5 (training loss above evaluation loss, TinyStories) | **done: nothing is wrong; 0.127 of the 0.130-bit gap is the scoring convention (window positions with fewer than 65 tokens of context)** |
| Extra (brief, "if you finish early") | both d = 256 models with 6e7 gradient tokens: training since 09:34 / 10:00 (2 threads each), expected about 13:45 / 14:05; then the second seed of both d = 256 models (2e7 tokens) if it fits before 16:00 |
| Extra (own) | one-protocol seen / unseen check on WikiText (end of item 3): done for the 2e7 run, queued for the 6e7 run |

## Setup

- `bash experiments/setup_cloud.sh` (06:47-06:54): 247 tests passed. Tokenisation identical to the reference
  (`results/exp04a_tokenize_bpe8k.json`): train 134,705,784 / validation 281,272 / test 321,519 tokens;
  `sha256sum data/tok/bpe8k_tokenizer.json` = `64b529b2...fdd7592` (the value in worker w2's notes).
- `bash experiments/setup_tinystories.sh` (de-duplication run by hand at 07:16 with the script's own commands,
  the rest by the script 08:08-08:18): de-duplication counts identical to `results/exp06a0_tinystories_dedup.json`
  (1,799,248 train stories and 15,389 validation stories kept); the script printed
  **`TinyStories CLEAN data identical to the reference`** (386,421,480 train tokens, 1,888 evaluation stories,
  1,500,161 bytes). Index over the first 200 M tokens: 122 s, 0.851 GB, peak resident memory 8.91 GB.
  (The script rewrote `results/exp06_index_200000000.json` with this container's seconds; I restored the committed file.)

## Code added or changed (nothing under `research/`, no existing result file, no default behaviour)

| File | What |
|---|---|
| `experiments/v1_d256_mix_report.py` | item 1: the d = 256 analysis next to a1's d = 128 analysis, change of every margin with width (paired bootstrap), multiply-adds, split by list membership |
| `experiments/v1_d256_escape_split.py` | item 1: the two-level loss split into the list-membership decision and the two softmaxes |
| `experiments/v1_an3_pass_time.py`, `experiments/v1_an3_report.py` | item 2: interleaved pass-time benchmark, one process, 1 and 4 threads; statistics |
| `implementations/v1_scoring.py`, `tests/test_v1_scoring.py` (17 tests) | item 3: the evaluation and the training protocol as functions with per-token metadata |
| `experiments/v1_an5_gap.py` | item 3: the decomposition |
| `experiments/06d_tinystories_escape.py` | new option `steplog=1` (default 0 = unchanged; the training trajectory is the same with it): per-step, per-position training loss and batch window starts to `data/dump/` |

`experiments/a1_clean_tokens.py` already takes the run names as options (`two=`, `full=`, `out=`); it was used unchanged.

## Item 1. V-D256-MIX: the two-level model is NOT level with a plain mixture at d = 256

**Answer.** At d = 256 (2 layers, 1.58 M core parameters, 2e7 gradient tokens, M17 split, seed 0) the two-level
short-list model is **0.18 bit/token behind the plain mixture with the order-4 count tier and 0.27 behind the
mixture with the order-5 tier** on identical test tokens (0.21 and 0.26 on clean tokens). At d = 128 the same
comparison gave 0.01 and 0.12 (0.03 and 0.09 clean). **The gap widened by 0.15-0.18 bit; every interval is far
from zero.** The falsifier of the controller ("the head is within 0.03 bit of the same-index mixture at d = 256")
fails by a factor of 6-9. The reason is visible in the table: quadrupling the core buys the full softmax 0.56 bit,
the mixtures 0.21-0.23 bit and the two-level model 0.055 bit.

**Runs** (8k BPE; count index = first 80% of train = 107,764,627 tokens; gradient data = last 20% = 26,941,157
tokens; seed 0; 2e7 gradient tokens; learning rate 3e-3 (the default, as a1); both trained side by side, 2 threads each):

```
python experiments/04g_escape_softmax.py v1_esc64_prior_d256 d=256 L=2 m=64 prior=1 tokens=2e7 seed=0 index_frac=0.8 dump=1     # index 110 s, training 5,486 s
python experiments/04e_core_memory.py v1_d256L2_dense_g80 d=256 L=2 mem_in=0 mem_out=0 tokens=2e7 seed=0 kn=0 sl=0 train_from=0.8 dump=1   # training 4,411 s
python experiments/a1_clean_tokens.py two=v1_esc64_prior_d256 full=v1_d256L2_dense_g80 out=v1_clean_tokens_d256     # count tiers 101 s + 156 s, alone
python experiments/v1_d256_mix_report.py                 # -> results/v1_d256_mix.json
python experiments/v1_d256_escape_split.py               # -> results/v1_d256_escape_split.json
```

(Training wall-clock includes about 10 minutes during which a test of mine took CPU from both runs.)
Leak check at step 0: two-level training batch 6.94 against validation 6.67 bits (a1 at d = 128: 6.90 / 6.69;
the first batch is one sample of 8,192 tokens, the validation figure is the first 40,000 validation tokens);
full softmax 13.08 / 13.07. At the end: two-level running training loss 5.47, validation 5.42 (whole set);
full softmax 6.04 / 6.01. The count tiers rebuilt here reproduce a1's to four digits (5.7231 / 5.6063 on test).
Mixture weight on the count tier, fitted on validation only: 0.53 (order 4) and 0.55 (order 5); at d = 128 it was
0.66 / 0.67: the better network gets more weight.

**All six models on the SAME 321,472 test tokens, d = 256 next to a1's d = 128** (bits/token; "clean" = outside
the n = 32 overlap spans of `results/a1_overlap_masks_wt103_bpe8k.npz`):

| Core | Test tokens | Count | Two-level | Full softmax | Count tier 4 | Count tier 5 | Full softmax + tier 4 | Full softmax + tier 5 |
|---|---|---|---|---|---|---|---|---|
| d = 128 (a1) | all | 321,472 | 5.477 | 6.516 | 5.723 | 5.606 | 5.462 | 5.361 |
| **d = 256** | all | 321,472 | **5.421** | 5.960 | 5.723 | 5.606 | **5.243** | **5.151** |
| d = 128 (a1) | clean | 301,006 | 5.618 | 6.538 | 5.880 | 5.813 | 5.587 | 5.531 |
| **d = 256** | clean | 301,006 | **5.561** | 5.981 | 5.880 | 5.813 | **5.353** | **5.304** |
| d = 128 (a1) | inside the spans | 20,466 | 3.391 | 6.187 | 3.421 | 2.566 | 3.629 | 2.850 |
| d = 256 | inside the spans | 20,466 | 3.375 | 5.649 | 3.421 | 2.566 | 3.628 | 2.899 |

Other subsets at d = 256 (two-level / mixture 4 / mixture 5): first half 5.249 / 5.096 / 4.984; second half
5.594 / 5.390 / 5.318; clean at n = 16: 5.627 / 5.410 / 5.373; clean at n = 64: 5.522 / 5.321 / 5.262.
Validation (281,216 tokens): two-level 5.420, full softmax 6.006, mixtures 5.251 / 5.170 (clean: 5.514, 6.025, 5.330 / 5.275).
Bits/byte on all test tokens: two-level 1.354, full softmax 1.488, mixtures 1.309 / 1.286.
Top-1 of the two-level model 34.6% (34.2% at d = 128); true token in the list 76.5% (the list does not depend on the core).

**Margin of the two-level model** (bits/token, positive = two-level better; 95% interval from a paired bootstrap
over blocks of 2,000 consecutive test tokens; "change" = d = 256 minus d = 128, paired over the same blocks; one
training seed per model):

| Against | Core | All tokens | Clean tokens | Inside the spans |
|---|---|---|---|---|
| full softmax, same core, same gradient data | d = 128 | +1.039 [+0.978, +1.110] | +0.920 [+0.880, +0.960] | +2.80 |
| | d = 256 | +0.539 [+0.481, +0.605] | +0.421 [+0.387, +0.455] | +2.27 |
| | change | −0.501 [−0.521, −0.480] | −0.499 [−0.521, −0.478] | −0.52 |
| count tier, order 4 | d = 128 | +0.246 [+0.229, +0.264] | +0.261 [+0.244, +0.278] | +0.03 |
| | d = 256 | +0.302 [+0.283, +0.320] | +0.319 [+0.301, +0.336] | +0.05 |
| count tier, order 5 | d = 128 | +0.130 [+0.095, +0.161] | +0.195 [+0.177, +0.212] | −0.83 |
| | d = 256 | +0.185 [+0.149, +0.217] | +0.252 [+0.233, +0.271] | −0.81 |
| **full softmax + tier 4 (mixture)** | d = 128 | −0.014 [−0.028, −0.000] | −0.031 [−0.041, −0.021] | +0.24 |
| | **d = 256** | **−0.179 [−0.198, −0.159]** | **−0.208 [−0.222, −0.195]** | +0.25 |
| | change | −0.164 [−0.176, −0.153] | −0.177 [−0.188, −0.167] | +0.02 [−0.01, +0.04] |
| **full softmax + tier 5 (mixture)** | d = 128 | −0.116 [−0.133, −0.101] | −0.087 [−0.097, −0.077] | −0.54 |
| | **d = 256** | **−0.270 [−0.284, −0.257]** | **−0.256 [−0.269, −0.245]** | −0.48 |
| | change | −0.154 [−0.166, −0.142] | −0.169 [−0.180, −0.159] | +0.07 [+0.04, +0.09] |

**What the wider core buys each model** (d = 128 → 256, bits/token, same test tokens, paired interval):

| Model | All tokens | Clean tokens |
|---|---|---|
| Two-level | 0.055 [0.051, 0.059] | 0.058 [0.054, 0.061] |
| Full softmax | 0.556 [0.536, 0.576] | 0.557 [0.536, 0.578] |
| Full softmax + tier 4 | 0.220 [0.208, 0.231] | 0.234 [0.224, 0.245] |
| Full softmax + tier 5 | 0.209 [0.197, 0.222] | 0.227 [0.217, 0.238] |

**Multiply-adds per token** (KV cache, attention over the cache ignored, as elsewhere in the repository; core =
L·12·d²; the count lookups of either side are not multiply-adds and are not counted):

| | d = 128 | d = 256 |
|---|---|---|
| core | 393,216 | 1,572,864 |
| head, 65·d | 8,320 | 16,640 |
| vocabulary product, 8,192·d | 1,048,576 | 2,097,152 |
| two-level, exact greedy (tail on 37.9% / 37.7% of teacher-forced test positions) | 798,585 | 2,379,707 |
| two-level, sampling (tail with probability P(ESC) = 0.229 / 0.228) | 641,342 | 2,068,270 |
| two-level, head-only (APPROXIMATE) | 401,536 | 1,589,504 |
| **mixture (or plain full softmax): core + vocabulary product at every token** | 1,441,792 | 3,670,016 |
| mixture ÷ two-level exact greedy | 1.81 | 1.54 |

So at d = 256 the mixture costs 1.54× the multiply-adds of exact two-level decoding and is 0.18-0.27 bit better.
Read across the widths, the comparison is worse for the two-level model: **the d = 128 mixture with the order-5
tier (1.44 M multiply-adds, 5.361 bits/token; clean 5.531) is better than the d = 256 two-level model (2.38 M,
5.421; clean 5.561) at 0.61× the multiply-adds.** Against the order-4 mixture at d = 128 (5.462 / 5.587) the
d = 256 two-level model is 0.04 / 0.03 bit better for 1.65× the multiply-adds. (Multiply-adds are not time:
no decoding path for a mixture exists in this repository; the count tier needs the Kneser-Ney probability of
every vocabulary token that the context has seen to rank the vocabulary, which was not built or timed.)

**Where the deficit is** (all 321,472 test tokens split by whether the true token is in the 64-candidate list,
which is the same for both widths; "contribution" = that group's part of the whole-set margin):

| Core | Positions | Share | Two-level | Full softmax | Tier 4 | Tier 5 | Mixture 4 | Mixture 5 | Margin vs mixture 4: contribution | vs mixture 5 |
|---|---|---|---|---|---|---|---|---|---|---|
| d = 128 | true token in the list | 76.5% | 3.528 | 5.126 | 3.638 | 3.512 | 3.638 | 3.520 | +0.084 | −0.006 |
| d = 128 | true token not in the list | 23.5% | 11.815 | 11.036 | 12.506 | 12.421 | 11.398 | 11.349 | −0.098 | −0.110 |
| d = 256 | true token in the list | 76.5% | 3.497 | 4.517 | 3.638 | 3.512 | 3.497 | 3.387 | −0.000 | −0.084 |
| d = 256 | true token not in the list | 23.5% | 11.682 | 10.655 | 12.506 | 12.421 | 10.923 | 10.891 | −0.178 | −0.186 |

Split of the d = 256 two-level loss (`results/v1_d256_escape_split.json`): 5.421 = 0.634 (the decision "in the
list or not", i.e. the escape unit; the entropy of that decision at its base rate is 0.787) + 2.427 (softmax
inside the list) + 2.361 (tail softmax). On the 23.5% out-of-list positions the model pays 1.64 bits for the escape
(mean P(ESC) there 0.39) and 10.04 bits in the tail softmax, 11.68 together; the plain full softmax of the same
core pays 10.66 on those positions and the mixtures 10.9.

**Diagnostic: mixing the count tier into the two-level model** (`experiments/v1_two_level_plus_count.py` →
`results/v1_two_level_plus_count.json`; weights fitted on validation only; all test tokens / clean tokens; such
a mixture needs the vocabulary product at every token, so it is a diagnostic, not a decoder):

| Model | d = 128 | d = 256 |
|---|---|---|
| two-level | 5.477 / 5.618 | 5.421 / 5.561 |
| two-level + count tier 4 (weight on counts 0.35 / 0.31) | 5.387 / 5.532 | 5.342 / 5.485 |
| full softmax + count tier 4 (the plain mixture) | 5.462 / 5.587 | 5.243 / 5.353 |
| two-level + count tier 5 (weight 0.43 / 0.39) | 5.312 / 5.489 | 5.272 / 5.445 |
| full softmax + count tier 5 (the plain mixture) | 5.361 / 5.531 | 5.151 / 5.304 |
| all three (count tier 5, two-level, full softmax; weights 0.40, 0.45, 0.15 / 0.35, 0.30, 0.35) | 5.267 / 5.433 | 5.098 / 5.246 |

The two-level model does lack count information (smoothing over orders, counts outside the list): a count tier
mixed into it is worth 0.08-0.17 bit at both widths. At d = 128 that makes "two-level + counts" BETTER than the
plain mixture (by 0.05-0.08); at d = 256 it is still 0.10 (tier 4) and 0.12 (tier 5) behind. So of the 0.18-0.27
deficit at d = 256, 0.08-0.15 is missing count information and **0.10-0.12 is the network: the d = 256 core trained
through the two-level output contributes less than the same core trained with a full softmax.**

Reading:

1. **The hypothesis holds: the gap to the mixture widens with width.** A better network profits from a full
   output layer on every token; the two-level model lets it speak only through 64 re-ranked candidates and,
   after an escape, through the tail. From d = 128 to 256 the network itself improved by 0.56 bit, the mixture
   passed 0.21-0.23 of that on, the two-level model 0.055.
2. **Two thirds to all of the deficit is on the tokens outside the list.** Against the order-4 mixture the
   in-list positions are level at d = 256 (3.497 both) and the whole 0.18 comes from the 23.5% out-of-list
   positions, where the two-level model is 1.03 bit WORSE than the plain network of the same core (0.78 worse
   at d = 128): the escape costs more than the smaller tail softmax saves. Against the order-5 mixture a further
   0.08 is lost inside the list, because the head sees raw order-4 shares and the mixture a smoothed order-5 model.
3. **The corrected M17 / M22 sentence ("mixture quality or slightly worse, without the vocabulary product") is
   true only at d = 128.** At d = 256 it is "0.2-0.3 bit worse than the mixture for 1.5× fewer multiply-adds",
   and the narrower mixture beats the wider two-level model per multiply-add. M20.4's guess ("loses by more than
   0.1 bit") is confirmed and now has a size and intervals.
4. What still stands at d = 256: better than the count tiers alone (+0.30 / +0.19; +0.32 / +0.25 clean), far
   better than the same core with a plain softmax (+0.54; +0.42 clean), and no conclusion changes sign between
   all and clean tokens.
5. Caveats. One seed per model (seed spread of the two-level model at d = 128: 0.004, M18(a)); one learning rate
   (3e-3, a1's) for both models and nothing tuned, so a width-specific optimum is not excluded for either side
   (w2 / w3 used 2e-3 at d = 256 with 3e7 tokens and a 50% index: two-level 5.384, full softmax 5.688; the sign
   of the comparison there was the same); 2e7 gradient tokens = 0.74 pass over the gradient data, both models
   still improving; m = 64 only (m = 256 raises coverage to 86% and was worth 0.016 bit at d = 256 in w2's runs);
   the inside-span numbers rest on 20,466 tokens.

## Item 2. AN3: the pass-time step between k = 2 and k = 4 is real; it is a kernel threshold at 4 positions

**Answer.** With one process, everything interleaved, a fixed 200-token cache and medians of 40 repeats, a pass
over 4 positions (k = 3 drafts) costs 31 ms more than a pass over 3 positions (k = 2) on one thread, where every
other added position up to 13 costs 9-15 ms; with 4 threads it costs 12.4 ms more, where the neighbouring
increments are 2 ms. The step does not move with the thread count, does not change when the cache is replaced
by a fresh copy for every pass or has 50 or 400 tokens, and shows up in every single matrix product of the model
timed by itself (input of 3 rows against 4 rows). **It is a threshold in the matrix-product kernel (PyTorch 2.16
CPU build, Intel MKL 2026.2) at 4 rows, not drift, not thread scheduling, not the cache.** Consequence for
lossless speculation on this CPU: only k = 2 sits below the step; it gained 1.16× (1 thread) and 1.20×
(4 threads) in the real loop, k = 4 is break-even (0.88× / 1.03×), longer drafts lose.

**Method** (`experiments/v1_an3_pass_time.py`, `experiments/v1_an3_report.py`; 09:11-09:34, 1,355 s;
machine: cloud CPU child container, 4 vCPU Xeon 2.1 GHz, nothing else running; 1-minute load average 1.9-2.6
during part A, which is this process alone: with 4 threads all four cores are busy, with 1 thread one):

```
python experiments/v1_an3_pass_time.py models/SmolLM2-135M-Instruct "<machine label>" rounds=40 loop_prompts=16 loop_ks=0,2,4,8,16   # -> results/v1_an3_pass_time.json (all raw samples)
python experiments/v1_an3_report.py                                                                                           # -> results/v1_an3_summary.json
```

SmolLM2-135M-Instruct, fp32 (134.5 M parameters; 30 layers, width 576, vocabulary 49,152). A "pass at k" is what
the loop of `implementations/spec_decode.py` does: the model runs over 1 + k new positions on top of the KV cache
and the arg-max of every position is taken. Part A: 40 rounds; in each round, for 1 thread and for 4 threads
(order alternating, thread count switched inside the process and asserted, one untimed pass after each switch),
every k of 0..8, 12, 16 once, in an order rotated by one each round; four timings per (threads, k): the full pass
with the cache cropped back afterwards (as the loop does), the full pass on a fresh deep copy of the pristine cache,
the transformer stack alone, the output layer alone. Wall and process-CPU time per pass (CPU / wall = 1.00 with one
thread, 3.93-4.00 with four at every k). Part B: the same on caches of 50 and 400 tokens (12 rounds). Part C: each
weight matrix shape of the model by itself (`torch.nn.functional.linear`, input of 1..17 rows, 30 repeats,
interleaved). Part D: the real loop on the first 16 Dolly test prompts (1,525 generated tokens; suffix store of
EXP-03), every k and both thread counts interleaved per prompt, every model call recorded (positions fed, cache
length, seconds). Intervals: bootstrap over rounds (2,000 resamples).

**Pass time against k** (cache 200 tokens; milliseconds, median of 40 [95% interval]; ratio = break-even tokens per pass):

| k (drafts) | positions | 1 thread: ms | ratio to a one-token pass | 4 threads: ms | ratio to a one-token pass |
|---|---|---|---|---|---|
| 0 | 1 | 78.6 [76.0, 79.8] | 1.000 | 35.6 [34.5, 37.3] | 1.000 |
| 1 | 2 | 93.5 [91.9, 98.1] | 1.190 [1.165, 1.248] | 45.7 [43.0, 47.2] | 1.283 [1.208, 1.336] |
| 2 | 3 | 106.4 [99.6, 110.9] | 1.353 [1.273, 1.436] | 47.8 [46.2, 52.0] | 1.342 [1.293, 1.435] |
| **3** | **4** | **137.7 [134.8, 140.5]** | 1.752 [1.704, 1.819] | **60.2 [58.8, 63.0]** | 1.689 [1.619, 1.776] |
| 4 | 5 | 148.5 [145.7, 153.7] | 1.889 [1.843, 1.978] | 62.0 [60.3, 63.6] | 1.739 [1.662, 1.814] |
| 5 | 6 | 161.4 [155.5, 168.3] | 2.053 [1.975, 2.174] | 66.3 [64.2, 68.6] | 1.862 [1.768, 1.940] |
| 6 | 7 | 176.3 [170.1, 180.5] | 2.243 [2.154, 2.340] | 68.2 [65.2, 70.7] | 1.913 [1.786, 2.016] |
| 7 | 8 | 185.4 [180.6, 191.0] | 2.359 [2.282, 2.448] | 69.9 [67.7, 72.4] | 1.963 [1.864, 2.067] |
| 8 | 9 | 197.9 [187.2, 204.4] | 2.518 [2.393, 2.645] | 73.2 [71.4, 80.5] | 2.055 [1.959, 2.240] |
| 12 | 13 | 251.0 [243.2, 257.6] | 3.193 [3.094, 3.317] | 81.3 [80.6, 84.9] | 2.281 [2.181, 2.397] |
| 16 | 17 | **181.6** [177.5, 188.7] | 2.311 [2.261, 2.404] | 83.1 [79.6, 86.4] | 2.331 [2.213, 2.429] |

Cost of one added position between consecutive k (ms): 1 thread 14.9, 12.8, **31.3**, 10.8, 12.9, 15.0, 9.1, 12.5,
13.3 (8→12), **−17.3** (12→16); 4 threads 10.1, 2.1, **12.4**, 1.8, 4.4, 1.8, 1.8, 3.3, 2.0, 0.5.
t(4) / t(2) = 1.40 [1.34, 1.49] (1 thread), 1.30 [1.20, 1.34] (4 threads); the earlier files had 62.1 / 46.3 = 1.34.

**Fitted fixed and per-position costs.** One straight line does not describe either curve (rms residual 27.9 ms
with 1 thread, 5.7 ms with 4), so the costs are given per regime:

| | 1 thread | 4 threads |
|---|---|---|
| one-token pass | 78.6 ms | 35.6 ms |
| 1-3 positions: fixed + per position | 64.7 + 13.9 ms | first extra position +10.1 ms, the next +2.1 ms |
| step at 4 positions (increment 3→4 minus the mean of its neighbours) | +19.5 ms | +10.4 ms |
| 4-13 positions: per position | 12.6 ms | 2.3 ms (1.8 ms over 4-17) |
| one line + one jump at k ≥ 3: jump | (poor fit, see k = 16) | +14.8 ms [12.6, 17.1], line 39.2 + 1.91 ms per position, rms residual 2.6 ms |
| 17 positions | 181.6 ms: 69 ms LESS than 13 positions | 83.1 ms (no drop) |

Single-line fit for the record (all k): 1 thread 97.9 ms [95.5, 100.3] + 8.55 ms [8.21, 8.97] per position;
4 threads 43.7 ms [42.2, 45.5] + 2.83 ms [2.67, 3.04] per position. Marginal cost per drafted position relative
to a one-token pass (alpha) by k = 1, 2, 3, 4, 8, 12, 16: 1 thread 0.190, 0.177, 0.251, 0.222, 0.190, 0.183, 0.082;
4 threads 0.283, 0.171, 0.230, 0.185, 0.132, 0.107, 0.083.

**Is it the cache, drift or threads? No.**
- Same cache object cropped back (the loop's way) against a fresh deep copy of the pristine cache for every pass:
  the two curves agree within their intervals at every k and both thread counts (step 2→3: 31.3 / 32.8 ms with
  1 thread, 12.4 / 11.0 ms with 4).
- Caches of 50 and 400 tokens (12 rounds): the step is at the same place (1 thread: 100.1 → 144.2 ms and
  107.2 → 140.4 ms from k = 2 to 3; 4 threads: 49.4 → 57.1 and 49.3 → 60.8). A 400-token cache costs about 4 ms more per pass than a 50-token one with 1 thread and 1-2 ms more with 4 (fitted intercepts 99.4 against 95.3 ms and 45.4 against 44.0 ms).
- Interleaving over 40 rounds leaves the step with an interval far from zero, so it is not drift. It is there
  with ONE thread (CPU / wall = 1.00), so it is not thread scheduling; the thread count changes its size
  (19 ms against 10 ms) but not its place.
- Where it is: both parts of the model. Stack alone, 1 thread: 92.7 → 115.7 ms from k = 2 to 3 (+23.0, neighbours
  +12.9 and +5.9); output layer alone: 15.1 → 24.9 ms (+9.7, neighbours +2.6 and +2.7), and a second step of the
  same size from 6 to 7 positions (29.7 → 39.8 ms).
- **Single matrix products show it directly** (part C; one `linear` call on one weight matrix that stays in the
  cache, so these are kernel timings, not pass costs; median microseconds for an input of 1 / 2 / 3 / **4** / 5 / 6 /
  **7** / 9 / 13 / **17** rows):

| Matrix (out × in), uses per pass | threads | 1 | 2 | 3 | **4** | 5 | 6 | **7** | 9 | 13 | **17** |
|---|---|---|---|---|---|---|---|---|---|---|---|
| output layer 49,152 × 576, ×1 | 1 | 8,387 | 10,603 | 12,772 | **21,331** | 21,396 | 24,229 | **32,318** | 37,757 | 59,675 | **27,123** |
| output layer | 4 | 1,584 | 1,695 | 1,844 | **3,141** | 3,293 | 3,642 | **4,779** | 5,289 | 8,438 | 6,361 |
| MLP gate 1,536 × 576, ×30 | 1 | 180 | 223 | 261 | **373** | 420 | 434 | **583** | 656 | 970 | **665** |
| MLP down 576 × 1,536, ×30 | 1 | 134 | 133 | 138 | **243** | 276 | 280 | **389** | 397 | 626 | **488** |
| attention query 576 × 576, ×30 | 1 | 46 | 41 | 44 | **59** | 68 | 76 | 89 | 120 | 157 | 218 |
| attention query | 4 | 15 | 18 | 18 | **48** | 48 | 50 | 54 | 53 | 58 | 70 |

  Summed over the matrices of one pass these in-cache products take 26.8 / 30.0 / 34.7 / **54.6** / 58.8 / 63.5 /
  **83.4** / 94.4 / 144.1 / **96.6** ms with 1 thread: the +20 ms at 4 rows is the step of the full pass; a second
  threshold at 7 rows and a faster kernel somewhere between 14 and 17 rows are visible too (in the full pass the
  7-row threshold is weak, +4 ms, and the fast kernel at 17 rows is the 69 ms drop). What the library does
  differently from 4 rows on (packing the matrix, another blocking) was not looked up: the statement is that the
  cost is set by row-count thresholds of the kernel.
- The loop agrees with the benchmark: in part D the median time of a pass over n positions is 0.92-1.00 (1 thread)
  and 0.95-1.04 (4 threads) of the benchmark's median at the same n (5,025 passes per thread count; the loop's cache
  averages 107 tokens instead of 200). Regression over all loop passes: 1 thread 80.1 ms + 7.2 ms per position
  + 5.0 ms per 100 cache tokens; 4 threads 35.2 + 3.0 + 2.7 (the cache coefficient is larger than part B's direct
  comparison of two cache lengths gives; in the loop the cache length is confounded with the prompt).

**Why the earlier microbenchmark looked non-monotonic.** `results/exp03c_loop_SmolLM2-135M-Instruct.json`
(4 threads, blocks of 12 passes per k, k ascending): 39.8, 45.2, 46.3, 62.1, 73.7, 78.9 ms for k = 0, 1, 2, 4, 8, 16.
For k ≥ 1 these agree with the table above within about 5%; its one-token pass (39.8 ms, the first block of the run) is
12% above the interleaved 35.6 ms. With 35.6 ms as the baseline the old pass times give alpha = 0.150, 0.186, 0.134,
0.076 at k = 2, 4, 8, 16, which is this benchmark's curve (0.171, 0.185, 0.132, 0.083). So the "non-monotonic alpha"
was the real step at 4 positions seen through a baseline that was measured first and came out slow.

**What tokens per pass is needed to break even, and what that leaves.** A pass with k drafts costs
t(k) / t(0) one-token passes, so speculation pays only above that many tokens per pass (column "ratio" above):
1.19 / 1.28 at k = 1 (1 / 4 threads), **1.35 / 1.34 at k = 2**, 1.75 / 1.69 at k = 3, 1.89 / 1.74 at k = 4,
2.52 / 2.06 at k = 8, 3.19 / 2.28 at k = 12, 2.31 / 2.33 at k = 16.

| k | break-even, 1 thread | break-even, 4 threads | replay tokens per pass, 300 prompts, duplicates removed (a1) | predicted speed 1 / 4 threads | **measured in the loop, 16 prompts: tokens per pass** | **measured speed vs plain greedy, 1 / 4 threads** |
|---|---|---|---|---|---|---|
| 2 | 1.35 | 1.34 | 1.681 | 1.25 / 1.26 | 1.580 | **1.156 / 1.199** |
| 4 | 1.89 | 1.74 | 1.850 | 0.99 / 1.07 | 1.698 | **0.877 / 1.032** |
| 8 | 2.52 | 2.06 | 1.952 | 0.80 / 0.97 | 1.767 | **0.726 / 0.868** |
| 16 | 2.31 | 2.33 | 2.001 | 0.76 / 0.87 | 1.786 | **0.771 / 0.824** |

("Predicted" = replay tokens per pass ÷ the measured pass cost at the replay's mean number of drafted positions;
a prediction, not a measurement. Measured: plain greedy 13.04 tok/s with 1 thread and 27.04 with 4; k = 2: 15.07 and
32.43 tok/s; all ten loop runs reproduced the stored greedy reference token for token, 0 of 16 prompts differ.
The 16 prompts yield fewer tokens per pass than the 300-prompt replay, 1.58 against 1.68 at k = 2, which is why
the measured gain is below the predicted one.)

Reading:

1. **k = 2 is the only draft length that pays on this CPU, and it is below the step**: 1.16-1.20× measured on 16
   prompts, about 1.25× predicted for the 300-prompt workload. The policy the replay predicted (k = 2) is real;
   its size is closer to the replay's alpha = 0.2 column (1.21-1.23×) than to the alpha = 0.1 column (1.40×),
   because the true marginal cost of a drafted position at k = 2 is 0.17-0.18 of a one-token pass, not 0.08.
2. **The step takes k = 3 and 4 out of the game.** Without it (the measured k = 4 time minus the step) a k = 4
   pass would cost about 1.64 (1 thread) and 1.45 (4 threads) one-token passes instead of 1.89 and 1.74, and with
   4 threads k = 4 would be the best policy (1.85 / 1.45 ≈ 1.28× predicted on the replay's token counts); as
   measured it is break-even with 4 threads and a loss with 1.
3. Draft lengths of 8-16 lose 13-27% even though they certify 1.77-1.79 tokens per pass: a pass over 9-17
   positions costs 2.1-2.5 one-token passes. Lossless speculation with suffix-store drafts cannot reach 2× on this
   CPU with this kernel; the ceiling measured here is 1.2×.
4. Not a property of the method: the thresholds belong to the matrix-product library for inputs of 4-16 rows.
   The one-thread pass over 17 positions runs at 6.9 ms per position beyond the fixed part, against 12.6 ms for
   4-13 positions, so a kernel that treated 4-13 rows like 17 would roughly halve the marginal cost there. Not
   tried here (no change of library or build was made); on the laptop the same benchmark (`laptop/` kit) will show
   whether its BLAS has the same thresholds. A GPU has a different cost curve altogether.
5. Scope: one model (135M; w5 saw the same step on the 360M: 68 → 99 ms), one machine, fp32, PyTorch + MKL as
   installed by `setup_cloud.sh`; 16 prompts for the loop speeds (1,525 tokens), so the loop ratios carry a few
   percent of prompt-sampling noise; the benchmark table does not depend on prompts.

## Item 3. AN5: the training loss is above the evaluation loss because of the scoring convention; nothing is wrong

**One sentence.** Nothing is wrong: on clean data the running training loss ends 0.130 bit/token above the
evaluation loss, and 0.127 of that is the convention (training charges all 128 positions of a random window, the
evaluation only positions with at least 65 tokens of context); scored the same way, evaluation stories, held-out
train text and the gradient slice agree within the variation of the text itself (3.16-3.23 bits/token), and the
only real train-side effect has the opposite sign (text the optimiser has seen is 0.03-0.07 bit easier).

**Runs** (clean data; index = train tokens [0, 2e8), gradient slice = [2e8, 2.6e8), 386,421,480 tokens in the stream):

```
python experiments/06d_tinystories_escape.py v1_esc64_prior d=128 L=2 m=64 prior=1 tokens=2e7 n_index=2e8 n_grad=6e7 seed=0 threads=4 steplog=1   # 2,145 s
python experiments/v1_an5_gap.py v1_esc64_prior threads=2          # 1,543 s (beside a training job) -> results/v1_an5_gap_v1_esc64_prior.json
python experiments/v1_an5_report.py                                 # tables
```

The reference model is reproduced: 0.7612 bits/byte on all 1,888 evaluation stories and 0.7826 on the 1,641
strict ones (p0: 0.761 / 0.783); 3.1958 bits/token (all tokens after the leading separator), identical to what 06d
printed. (A first start of this training on 2 threads was stopped after 500 steps and restarted on 4 threads when
the machine became free; the two starts agree to 8 digits at step 0 and step 500.) `steplog=1` recorded the loss
of every step at every window position and the window starts of every batch; the window starts replayed from the
seed are identical to the log, and the running loss recomputed from the log equals the printed one to 4e-8.

**The table** (FINAL model unless stated; bits/token; ± = standard error from blocks of 2,000 tokens or 16 windows):

| | Quantity | Tokens | bits/token | Step to the next row | What changes |
|---|---|---|---|---|---|
| A | running training loss printed at the last step (decay 0.98, about the last 50 steps, weights of that time) | — | 3.326 | +0.046 | averaging over the last 1,000 steps instead of the last ~50 |
| B | plain mean of the training-time losses of the last 1,000 steps | 8,192,000 | 3.372 ± 0.003 | −0.082 | final weights instead of the weights of that time (and the final model has trained on these windows) |
| C | **(d) the windows of the last 1,000 training batches, training protocol, every position** | 8,192,000 | 3.291 ± 0.003 | **−0.127** | **only positions with ≥ 65 tokens of context** |
| D | the same windows, positions 64-127 | 4,096,000 | 3.163 ± 0.003 | +0.065 | fresh random windows of the gradient slice instead of windows the optimiser saw |
| E | fresh random windows of the gradient slice, positions 64-127 | 512,000 | 3.228 ± 0.009 | −0.047 | contiguous text instead of random windows |
| F | **(c) gradient slice, its first and its last million tokens, evaluation protocol** | 2,000,000 | 3.181 (3.163 ± 0.020, 3.199 ± 0.020) | +0.021 | train text after the gradient slice |
| G | **(b) held-out train text right after the gradient slice, evaluation protocol** | 1,000,000 | 3.202 ± 0.021 | −0.006 | evaluation stories instead of train-file text |
| H | **(a) evaluation stories, evaluation protocol** (06d's number) | 359,054 | 3.196 ± 0.037 | | |

A − H = +0.130. The convention step is 0.127; the six other steps sum to +0.003 and none of them is a leak:

- **Short context (C → D, 0.127).** Loss by position in the window, final model, training protocol:

  | Windows | position 0 | 1 | 2 | 3-7 | 8-15 | 16-31 | 32-63 | 64-127 |
  |---|---|---|---|---|---|---|---|---|
  | last 1,000 training batches | 5.812 | 4.846 | 4.075 | 3.839 | 3.546 | 3.352 | 3.214 | 3.163 |
  | fresh, gradient slice | 5.879 | 4.863 | 4.122 | 3.854 | 3.586 | 3.397 | 3.271 | 3.228 |
  | fresh, held-out train text | 5.791 | 4.932 | 4.044 | 3.841 | 3.573 | 3.374 | 3.232 | 3.193 |
  | fresh, evaluation stories | 5.811 | 4.792 | 4.053 | 3.844 | 3.572 | 3.364 | 3.240 | 3.186 |

  Positions 0-63 average 3.42-3.47 and positions 64-127 3.16-3.23 on every kind of text. **Cross-check: the
  evaluation stories scored under the TRAINING protocol (8,000 random windows, 1,024,000 tokens) give 3.311
  (positions 0-63: 3.437, positions 64-127: 3.186), against 3.196 under the evaluation protocol**: the evaluation
  set shows the same 0.12 bit "gap" against itself.
- **Story-start tokens are not the cause.** First tokens of stories and end-of-story separators are 0.5% of the
  charged tokens each under both protocols and cost 1.6-2.1 and 1.3-1.8 bits; together they contribute 0.015 bit to
  the evaluation loss and 0.017 to the training-protocol loss. Inside a story the loss RISES with distance from
  the start (evaluation stories: first token 1.58, tokens 2-8 1.02, 9-32 2.75, 33-64 3.16, 65-128 3.38, later
  3.47 bits): openings are formulaic. What the training protocol adds is windows that begin in the middle of
  a story: with fewer than 9 tokens of the current story visible, positions 0-63 cost 3.44-4.94 bits where the
  true beginning of a story costs 1.2-1.9.
- **Index coverage is the same on every slice that is not in the index.** True token among the 64 candidates:
  evaluation stories 92.2% (strict 91.7%), held-out train text 92.1% / 92.5%, gradient slice 92.2% / 92.1%; a
  3-token context found in the index 96.0-96.6% (93.1% at window positions 0-63, because positions 0 and 1 have
  a shorter context); tokens inside 32-token spans that occur verbatim in the index slice: 2.1%, 1.8% / 1.9%,
  1.7% / 1.6% (they cost 1.0-1.3 bits against 3.1-3.2 outside). Control: a million tokens of the index slice itself
  score 2.718 ± 0.012 (list coverage 96.2%), 0.45-0.5 bit below everything else, which is what gradient training
  on index text would have learned from (the M17 leak; avoided by the split).
- **No dropout or other train-mode penalty.** The model has no dropout module; train() and eval() mode give
  identical log-probabilities (maximum difference 0.0); weight decay 0.01 and gradient clipping are the only
  regularisers.
- **Weights in motion (B → C, −0.082) and memorisation (D → E, +0.065) nearly cancel.** The final model scores
  the last 1,000 batches 0.082 bit better than the weights of the time did (by quarter of those batches: 0.143,
  0.096, 0.056, 0.032), but 0.065 of that is that it has since trained on exactly these windows: fresh windows
  of the same slice cost 0.065 more (0.057 over all positions: 3.347 against 3.291). The same effect inside
  the contiguous pieces: tokens that some training window charged (28.3% of the gradient slice, 1.18 times on
  average) score 3.139 / 3.161 against 3.173 / 3.214 for tokens never charged. So there IS a small
  generalisation gap, 0.03-0.07 bit after a third of a pass over the gradient data, and it works against the
  anomaly, not for it.
- **The text varies along the stream by a few hundredths of a bit**, with no step at any boundary: gradient slice
  3.163 / 3.199, right after it 3.202, the last million tokens of the stream 3.109, evaluation stories 3.196
  (strict subset 3.286 ± 0.038; the near-duplicate stories are the easier ones). A → B (+0.046) is of this kind
  too: the mean of the last 50 step losses (3.322) happens to be lower than that of the last 1,000 (3.372), with
  a standard deviation of 0.09 bit per step.
- **Step 0** (the "gap is already there at initialisation" observation): the first training batch scores 5.199
  (positions 0-63: 5.324, positions 64-127: 5.073) and the progress number printed beside it 4.660. That progress
  number is the first 40,000 evaluation tokens, which are easier than the set (2.828 at the end against 3.196 for
  the whole set), scored under the evaluation protocol; the 0.54 "gap" at step 0 is that subset (about 0.37 at the
  end of training), the convention (0.125 at step 0) and one batch of 8,192 tokens.

Reading:

1. **AN5 is closed: convention.** The leading explanation holds and is essentially the whole effect on clean data.
   The competing explanation (contamination lowering the evaluation loss) does not apply to the clean set:
   held-out train text scores the same as the evaluation stories (3.202 ± 0.021 against 3.196 ± 0.037).
   [w7's 0.18 bit on the raw files was not re-measured here; the convention alone accounts for 0.13.]
2. **"Training loss stays above validation loss" is not evidence against overfitting** (M18(b) used it that way):
   with this convention the running training loss is about 0.13 bit above the evaluation loss when nothing is
   memorised, so a model would have to memorise more than that before the sign flipped. The like-for-like check
   is seen text against fresh text under ONE protocol; here it shows a generalisation gap of 0.03-0.07 bit at
   0.33 pass. For the WikiText runs that pass over the gradient data 2.2 times (60 M tokens on 27 M) the check
   was not made by anyone; the next subsection makes it for this worker's d = 256 runs.
3. For comparisons between runs: the printed `train_bits` and `eval_first40k_bits` are not comparable with each
   other or with the final evaluation number (protocol, subset); only the final evaluation and a same-protocol
   train-slice number are.

### The same check on WikiText (extra; `experiments/v1_wt_protocol_check.py`)

AN5 cites WikiText too (training loss above validation at 60 M tokens, about 0.2 bit at step 0, read as "no
overfitting"). The final two-level model of item 1 (d = 256, 2e7 tokens = 0.74 pass over the 26.9 M gradient
tokens) scored under ONE protocol on seen and unseen text (`results/v1_wt_protocol_check_v1_esc64_prior_d256.json`;
the training windows are replayed from the seed as in the TinyStories run, where the replay was verified against
the step log; 04g keeps no step log):

| Text, protocol | Tokens | all positions | positions 0-63 | positions 64-127 |
|---|---|---|---|---|
| validation, evaluation protocol (04g's number: 5.4198) | 281,271 | | | 5.420 ± 0.048 |
| validation, training protocol (4,000 random windows) | 512,000 | 5.481 ± 0.013 | 5.549 | 5.413 ± 0.015 |
| windows of the last 200 training batches | 1,638,400 | 5.432 ± 0.007 | 5.509 | 5.356 ± 0.008 |
| fresh random windows of the gradient data | 512,000 | 5.443 ± 0.013 | 5.523 | 5.363 ± 0.015 |
| of these, tokens no training window charged (47.2%) | 120,762 | | | 5.390 |
| charged once (35.5%) / twice (13.2%) / three times or more (4.1%) | 135,238 | | | 5.336 / 5.379 / 5.234 |

- The convention is worth 0.068 bit on validation and 0.076-0.080 on the gradient data here (0.127 on TinyStories):
  the running training loss (5.473) sits above validation (5.420) by 0.053 for that reason alone.
- Under one protocol the text the optimiser may have seen is EASIER than validation: fresh gradient windows are
  0.051 bit below validation at positions 64-127, tokens charged at least once are 0.051 below tokens never charged,
  and never-charged gradient tokens are 0.024 below validation (each of these differences is about 1.5-2.5
  standard errors; different tokens, not paired). So at 0.74 pass the generalisation gap is about 0.05 bit and
  is hidden by the convention: **the sign of "training loss above validation loss" says nothing about
  overfitting on WikiText either.** The same check on the 6e7-token run (2.2 passes) is in the extra section below when it has run.
