# Worker v1 notes: three replication / falsification checks (V-D256-MIX, AN3, AN5)

Branch `main-io9rgj-v1`. Container: cloud CPU child container, 4 vCPU (Intel Xeon 2.1 GHz), 15.7 GB RAM, no GPU.
**Every timing below is "cloud CPU child container, not target hardware".** Bits/token and token counts are
hardware-independent. All times UTC, 2026-12-22. Sections are added as items finish; a section that is not there
yet has not been run.

## Status

| Item | State |
|---|---|
| 1. V-D256-MIX (two-level against a plain mixture at d = 256) | **done (seed 0, 2e7 tokens): the statement breaks at d = 256.** Extra runs: see the end of item 1 |
| 2. AN3 (pass time against draft length) | script written (`experiments/v1_an3_pass_time.py`); runs when the machine is idle |
| 3. AN5 (training loss above evaluation loss, TinyStories) | clean data built, reference model training; analysis code written and tested end to end on a 24-step run |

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
