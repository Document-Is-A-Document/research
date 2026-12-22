# TinyStories reference table on CLEAN data (worker p0)

Generated 2026-12-22 10:38 UTC by `experiments/p0_table.py` from `results/exp06clean_*.json`; machine-readable: `results/exp06_summary_clean.json`. This table REPLACES the contaminated reference table of `experiments/tasks/COMMON.md` / `results/worker_w7_notes.md`.

## Data and conventions

- Data: TinyStories de-duplicated by `experiments/06a0_tinystories_dedup.py` (train: first copy of each story kept; validation: every story that occurs in train removed). Clean train stream 386,421,480 tokens of the 8,192-token BPE trained on the clean train file.
- **Evaluation set "all"**: the first 1,888 stories of the clean validation file, 1,500,161 UTF-8 bytes of story text (357,166 content tokens of our BPE). `data/tinystories/eval_stories.json`, `data/tok/ts_bpe8k_eval.npy`.
- **Evaluation set "strict"**: the 1,641 of those stories (1,305,076 bytes) whose flag in `data/tinystories/valid_clean_neardup_flags.json` is 0, i.e. that do NOT share their first 120 normalised characters with a train story (247 flagged stories removed).
- Bits/byte, same convention for every row (worker w7's, unchanged): bits of story tokens 2.. divided by the UTF-8 bytes of ALL text of the same stories; the first token of a story and the end-of-story marker are not charged. Published models: each story scored from its start with no leading token, context = the whole story so far. Ours and the count tier: the stream `SEP story SEP ...`; ours has 128 positions and every scored token has 64-127 tokens of context (windows of 128, stride 64).
- A group's number uses only the tokens and bytes of the stories of that group; "strict" is the same pass as "all", restricted to the unflagged stories.
- Top-1: share of story tokens 2.. whose greedy prediction is the true token, per token of each model's own tokenizer (only roughly comparable across tokenizers). For the two-level model it is the exact greedy token.
- Multiply-adds per token are analytic (attention over the cache ignored): published L(4d^2+8d^2)+50,257d; ours 24d^2 per layer-pair core + 65d head + (teacher-forced tail rate on the clean set) x 8,192d; full softmax 24d^2 + 8,192d. "long text" adds the second core step per token that the 128-position model needs to keep >= 64 tokens of context (the configuration that was scored); within one 128-token window (the 06e timing protocol) one step is enough.

## Quality (clean data, both evaluation variants)

| Model | core / total params | index | bits/byte, all | bits/byte, strict | top-1 all / strict | bytes/token | multiply-adds per byte (<=128 tokens / long text) |
|---|---|---|---|---|---|---|---|
| Count tier alone, Kneser-Ney order 4 on the first 200M tokens of the clean stream | 0 | 0.99 GB | **0.919** | **0.942** | - | 4.20 | - |
| Count tier alone, Kneser-Ney order 5 on the first 200M tokens of the clean stream | 0 | 2.78 GB | **0.886** | **0.912** | - | 4.20 | - |
| Published TinyStories-1M (GPT-Neo d=64, 8 layers, 50,257-token vocabulary) | 0.40M / 3.75M | 0 | **0.773** | **0.789** | 49.8% / 48.8% | 4.14 | 871k |
| Published TinyStories-3M (GPT-Neo d=128, 8 layers, 50,257-token vocabulary) | 1.58M / 8.28M | 0 | **0.617** | **0.633** | 56.9% / 55.9% | 4.14 | 1,933k |
| Published TinyStories-8M (GPT-Neo d=256, 8 layers, 50,257-token vocabulary) | 6.31M / 19.70M | 0 | **0.516** | **0.531** | 62.0% / 60.9% | 4.14 | 4,624k |
| Published TinyStories-28M (GPT-Neo d=512, 8 layers, 50,257-token vocabulary) | 25.21M / 51.99M | 0 | **0.459** | **0.474** | 65.0% / 63.9% | 4.14 | 12,286k |
| Published TinyStories-33M (GPT-Neo d=768, 4 layers, 50,257-token vocabulary) | 28.34M / 68.51M | 0 | **0.468** | **0.484** | 64.6% / 63.4% | 4.14 | 16,151k |
| Ours, two-level short-list model, d=128, 2 layers, 64 candidates, count prior, 20M gradient tokens, seed 0 | 0.40M / 1.46M | 0.85 GB | **0.761** | **0.783** | 49.0% / 47.9% | 4.20 | 120k / 214k |
| Same, seed 1 | 0.40M / 1.46M | 0.85 GB | **0.761** | **0.782** | 49.0% / 48.0% | 4.20 | 121k / 214k |
| Same, 40M gradient tokens, seed 0 | 0.40M / 1.46M | 0.85 GB | **0.723** | **0.744** | 50.5% / 49.4% | 4.20 | 120k / 214k |
| Ours, full softmax over 8,192 tokens, same core d=128, 2 layers, 20M gradient tokens, seed 0 | 0.40M / 1.46M | 0 | **0.818** | **0.837** | 46.8% / 45.9% | 4.20 | 343k / 437k |
| Same, 40M gradient tokens, seed 0 | 0.40M / 1.46M | 0 | **0.766** | **0.785** | 49.0% / 48.0% | 4.20 | 343k / 437k |

Two-level models, clean set (all / strict): true token among the 64 candidates, positions where exact greedy needs the tail, head-only top-1.

| Model | bits/token (tokens 2..) | true token in the head | exact greedy needs tail | head-only top-1 | everything charged, bits/byte | step 0: train batch / held-out, bits/token |
|---|---|---|---|---|---|---|
| Ours, two-level short-list model, d=128, 2 layers, 64 candidates, count prior, 20M gradient tokens, seed 0 | 3.214 / 3.304 | 92.2% / 91.7% | 9.8% / 10.4% | 48.7% / 47.6% | 0.765 / 0.787 | 5.20 / 4.66 |
| Same, seed 1 | 3.213 / 3.303 | 92.2% / 91.7% | 10.1% / 10.8% | 48.7% / 47.6% | 0.765 / 0.786 | 5.25 / 4.81 |
| Same, 40M gradient tokens, seed 0 | 3.054 / 3.140 | 92.2% / 91.7% | 9.8% / 10.5% | 50.1% / 49.0% | 0.727 / 0.748 | 5.20 / 4.70 |
| Ours, full softmax over 8,192 tokens, same core d=128, 2 layers, 20M gradient tokens, seed 0 | 3.454 / 3.535 | - | - | - | 0.822 / 0.841 | 13.04 / 13.03 |
| Same, 40M gradient tokens, seed 0 | 3.233 / 3.314 | - | - | - | 0.769 / 0.789 | 13.04 / 13.04 |

Step 0 as printed by `06d` (leak check M17: a count prior that had seen the training windows would make the train number much LOWER than the held-out one). The train number is the loss of the first batch before any update (8,192 tokens, windows starting anywhere, so 0-127 tokens of context); the held-out number is the first 40,000 evaluation tokens with >= 64 tokens of context, measured right after that first update (learning rate about 1e-5). The two are not measured alike; the like-for-like check is `experiments/p0_leak_check.py` (`results/exp06clean_leak_check.json`): before any update, same windowing, held-out stream 5.07 bits/token, gradient slice 4.82 / 5.20 / 5.02 in three chunks.

## Ours against the published 1M model (clean data)

Positive = ours is WORSE (more bits per byte).

| Ours | ours - published 1M, all | ours - published 1M, strict | ours - published 3M, all | strict |
|---|---|---|---|---|
| Ours, two-level short-list model, d=128, 2 layers, 64 candidates, count prior, 20M gradient tokens, seed 0 | -0.012 | -0.007 | +0.144 | +0.150 |
| Same, seed 1 | -0.012 | -0.007 | +0.144 | +0.149 |
| Same, 40M gradient tokens, seed 0 | -0.050 | -0.045 | +0.106 | +0.111 |
| Ours, full softmax over 8,192 tokens, same core d=128, 2 layers, 20M gradient tokens, seed 0 | +0.045 | +0.048 | +0.201 | +0.204 |
| Same, 40M gradient tokens, seed 0 | -0.007 | -0.004 | +0.149 | +0.152 |

## The contamination effect, measured (old evaluation set of worker w7, scored with the CLEAN pipeline's models)

Old evaluation set = first 1,891 stories of the RAW validation file (1,500,706 bytes). 602 of them occur verbatim in the train file ("in train", 458,507 bytes); 1,289 do not ("not in train"; these are also in the clean set). De-duplication keeps ONE copy of each train story, so an in-train story is still in the clean train stream: for 552 stories the copy lies in the indexed first 200M tokens, for 0 in the gradient slice (200M-260M), for 50 beyond 260M (seen by neither index nor gradient training of ours).

| Model | old set, all (w7's number) | in train | of which copy in the index | copy beyond 260M (unused) | not in train | in train - not in train | advantage over published 1M: in train / not in train | contamination effect vs 1M: on in-train stories / on the whole old set |
|---|---|---|---|---|---|---|---|---|
| Count tier alone, Kneser-Ney order 4 on the first 200M tokens of the clean stream | 0.879 (0.884) | 0.790 | 0.790 | 0.798 | 0.918 | -0.128 | +0.008 / -0.142 | +0.150 / +0.046 |
| Count tier alone, Kneser-Ney order 5 on the first 200M tokens of the clean stream | 0.809 (0.815) | 0.638 | 0.628 | 0.753 | 0.884 | -0.246 | +0.160 / -0.108 | +0.268 / +0.082 |
| Published TinyStories-1M (GPT-Neo d=64, 8 layers, 50,257-token vocabulary) | 0.783 (0.783) | 0.798 | 0.811 | 0.647 | 0.776 | +0.022 | +0.000 / +0.000 | +0.000 / +0.000 |
| Published TinyStories-3M (GPT-Neo d=128, 8 layers, 50,257-token vocabulary) | 0.627 (0.627) | 0.643 | 0.657 | 0.489 | 0.620 | +0.024 | +0.155 / +0.156 | -0.002 / -0.001 |
| Published TinyStories-8M (GPT-Neo d=256, 8 layers, 50,257-token vocabulary) | 0.524 (0.524) | 0.545 | 0.558 | 0.394 | 0.515 | +0.030 | +0.253 / +0.261 | -0.008 / -0.002 |
| Published TinyStories-28M (GPT-Neo d=512, 8 layers, 50,257-token vocabulary) | 0.461 (0.461) | 0.469 | 0.482 | 0.312 | 0.458 | +0.011 | +0.329 / +0.318 | +0.011 / +0.003 |
| Published TinyStories-33M (GPT-Neo d=768, 4 layers, 50,257-token vocabulary) | 0.467 (0.467) | 0.465 | 0.477 | 0.314 | 0.468 | -0.003 | +0.333 / +0.308 | +0.025 / +0.008 |
| Ours, two-level short-list model, d=128, 2 layers, 64 candidates, count prior, 20M gradient tokens, seed 0 | 0.732 (0.735) | 0.669 | 0.671 | 0.641 | 0.759 | -0.091 | +0.129 / +0.017 | +0.113 / +0.034 |
| Same, seed 1 | 0.731 (-) | 0.668 | 0.671 | 0.641 | 0.759 | -0.090 | +0.130 / +0.017 | +0.112 / +0.034 |
| Same, 40M gradient tokens, seed 0 | 0.698 (0.701) | 0.646 | 0.649 | 0.605 | 0.721 | -0.076 | +0.152 / +0.055 | +0.098 / +0.030 |
| Ours, full softmax over 8,192 tokens, same core d=128, 2 layers, 20M gradient tokens, seed 0 | 0.828 (0.831) | 0.854 | 0.868 | 0.698 | 0.816 | +0.039 | -0.056 / -0.040 | -0.016 / -0.005 |
| Same, 40M gradient tokens, seed 0 | 0.776 (-) | 0.805 | 0.819 | 0.643 | 0.763 | +0.042 | -0.007 / +0.013 | -0.020 / -0.006 |

Reading: "advantage over published 1M" = published 1M bits/byte minus the model's (positive = better than the 1M model). The contamination effect is the difference of that advantage between the two groups; the last number is how much the whole-set comparison against the 1M model was shifted by the in-train stories. In brackets: the number in worker w7's contaminated table (its models used the raw-file index and tokenizer; the published models are the same files, so their bracket must agree).

## The verbatim copies, removed: same weights, same stories, index with and without them

`experiments/p0_index_minus.py` removes from the indexed first 200M tokens exactly the 552 token spans (98,911 tokens, each verified token-identical to its evaluation story) that are copies of old-evaluation-set stories, and rebuilds the index / the count tables from the remaining 199,901,089 tokens. The network weights are the same checkpoint; only the index differs. Bits/byte, with copies -> without copies.

| Model | in train, copy in index (552 stories) | change | in train, copy beyond 260M (50) | not in train (1,289) | old set, all | clean set, all | published 1M minus model on the 552 stories: with -> without copies |
|---|---|---|---|---|---|---|---|
| Count tier alone, Kneser-Ney order 4 on the first 200M tokens of the clean stream | 0.790 -> 0.962 | +0.172 | 0.798 -> 0.798 | 0.918 -> 0.918 | 0.879 -> 0.928 | 0.919 -> 0.919 | +0.021 -> -0.151 |
| Count tier alone, Kneser-Ney order 5 on the first 200M tokens of the clean stream | 0.628 -> 0.939 | +0.310 | 0.753 -> 0.753 | 0.884 -> 0.884 | 0.809 -> 0.896 | 0.886 -> 0.886 | +0.182 -> -0.128 |
| Ours, two-level short-list model, d=128, 2 layers, 64 candidates, count prior, 20M gradient tokens, seed 0 | 0.671 -> 0.815 | +0.144 | 0.641 -> 0.641 | 0.759 -> 0.759 | 0.732 -> 0.772 | 0.761 -> 0.761 | +0.140 -> -0.004 |
| Same, seed 1 | 0.671 -> 0.814 | +0.144 | 0.641 -> 0.641 | 0.759 -> 0.759 | 0.731 -> 0.771 | 0.761 -> 0.761 | +0.140 -> -0.004 |
| Same, 40M gradient tokens, seed 0 | 0.649 -> 0.780 | +0.130 | 0.605 -> 0.605 | 0.721 -> 0.721 | 0.698 -> 0.735 | 0.723 -> 0.723 | +0.162 -> +0.031 |

## Decoding speed, one session, interleaved rounds (cloud CPU child container, NOT target hardware; one thread)

Run `run1` (cloud CPU child container (4 vCPU, 15 GB, no GPU), not target hardware; one thread; three training processes stopped (SIGSTOP) for the duration): 9 rounds, every configuration once per round in rotated order; 1.02 cores busy system-wide during the rounds (1.00 = this process alone). TF = teacher-forced over the same 69,655 evaluation bytes (first 100 clean stories; s64 = the scored configuration of ours, s128 = no re-reading, not scored). FR = free-running greedy, 100 new tokens after a 16-token prompt, 100 prompts (bytes of each model's own continuation).

| Configuration | workload | tokens/s best | tokens/s median | bytes/s best | bytes/s median | tail per token | core steps per token | multiply-adds per byte |
|---|---|---|---|---|---|---|---|---|
| dense_1M | TF | 454 | 369 | 1,877 | 1,525 | 1.000 | 1.00 | 874k |
| dense_1M | FR | 441 | 374 | 1,617 | 1,372 | 1.000 | 1.15 | 1,000k |
| dense_3M | TF | 184 | 174 | 760 | 719 | 1.000 | 1.00 | 1,938k |
| dense_3M | FR | 192 | 172 | 710 | 637 | 1.000 | 1.15 | 2,231k |
| clean_esc64_prior, exact, ref | TF_s64 | 2,961 | 2,547 | 12,299 | 10,581 | 0.069 | 2.00 | 209k |
| clean_esc64_prior, exact, ref | TF_s128 | 5,586 | 4,489 | 23,202 | 18,645 | 0.075 | 1.01 | 116k |
| clean_esc64_prior, exact, ref | FR | 5,181 | 4,204 | 19,880 | 16,131 | 0.045 | 1.15 | 132k |
| clean_esc64_prior, headonly, ref (APPROXIMATE) | TF_s64 | 3,748 | 2,998 | 15,569 | 12,453 | 0.000 | 2.00 | 191k |
| clean_esc64_prior, headonly, ref (APPROXIMATE) | FR | 5,677 | 4,904 | 21,683 | 18,728 | 0.000 | 1.15 | 121k |
| clean_esc64_prior, exact, fast_noscreen | TF_s64 | 4,592 | 4,045 | 19,076 | 16,803 | 0.069 | 2.00 | 209k |
| clean_esc64_prior, exact, fast_noscreen | FR | 8,657 | 6,718 | 33,218 | 25,776 | 0.045 | 1.15 | 132k |
| clean_esc64_prior, exact, fast_int8screen | TF_s64 | 5,684 | 4,157 | 23,609 | 17,269 | 0.069 | 2.00 | 209k |
| clean_esc64_prior, exact, fast_int8screen | TF_s128 | 9,702 | 6,940 | 40,299 | 28,827 | 0.075 | 1.01 | 116k |
| clean_esc64_prior, exact, fast_int8screen | FR | 8,576 | 7,066 | 32,909 | 27,115 | 0.045 | 1.15 | 132k |
| clean_esc64_prior, headonly, fast_int8screen (APPROXIMATE) | TF_s64 | 5,142 | 4,770 | 21,360 | 19,814 | 0.000 | 2.00 | 191k |
| clean_esc64_prior, headonly, fast_int8screen (APPROXIMATE) | FR | 10,822 | 7,698 | 41,330 | 29,400 | 0.000 | 1.15 | 121k |
| clean_full_d128L2, full, ref | TF_s64 | 1,848 | 1,755 | 7,676 | 7,290 | 1.000 | 2.00 | 442k |
| clean_full_d128L2, full, ref | TF_s128 | 2,669 | 2,389 | 11,088 | 9,925 | 1.000 | 1.01 | 348k |
| clean_full_d128L2, full, ref | FR | 3,163 | 2,120 | 12,036 | 8,065 | 1.000 | 1.15 | 394k |
| clean_full_d128L2, full, fast_noscreen | TF_s64 | 2,418 | 2,241 | 10,043 | 9,310 | 1.000 | 2.00 | 442k |
| clean_full_d128L2, full, fast_noscreen | FR | 3,663 | 3,233 | 13,939 | 12,301 | 1.000 | 1.15 | 394k |
| clean_full_d128L2, full, fast_int8screen | TF_s64 | 2,888 | 2,414 | 11,996 | 10,026 | 1.000 | 2.00 | 442k |
| clean_full_d128L2, full, fast_int8screen | TF_s128 | 3,764 | 3,134 | 15,633 | 13,019 | 1.000 | 1.01 | 348k |
| clean_full_d128L2, full, fast_int8screen | FR | 3,642 | 2,990 | 13,860 | 11,377 | 1.000 | 1.15 | 394k |

Run `run2` (cloud CPU child container (4 vCPU, 15 GB, no GPU), not target hardware; one thread; nothing else running): 7 rounds, every configuration once per round in rotated order; 1.02 cores busy system-wide during the rounds (1.00 = this process alone). TF = teacher-forced over the same 26,954 evaluation bytes (first 40 clean stories; s64 = the scored configuration of ours, s128 = no re-reading, not scored). FR = free-running greedy, 100 new tokens after a 16-token prompt, 40 prompts (bytes of each model's own continuation).

| Configuration | workload | tokens/s best | tokens/s median | bytes/s best | bytes/s median | tail per token | core steps per token | multiply-adds per byte |
|---|---|---|---|---|---|---|---|---|
| dense_1M | TF | 399 | 385 | 1,618 | 1,560 | 1.000 | 1.00 | 891k |
| dense_1M | FR | 478 | 386 | 1,733 | 1,398 | 1.000 | 1.15 | 1,012k |
| dense_3M | TF | 195 | 179 | 789 | 725 | 1.000 | 1.00 | 1,976k |
| dense_3M | FR | 178 | 162 | 668 | 608 | 1.000 | 1.15 | 2,201k |
| clean_esc64_prior, exact, ref | TF_s64 | 3,111 | 2,723 | 12,621 | 11,044 | 0.072 | 1.98 | 213k |
| clean_esc64_prior, exact, ref | TF_s128 | 5,718 | 4,516 | 23,194 | 18,320 | 0.079 | 1.00 | 120k |
| clean_esc64_prior, exact, ref | FR | 6,273 | 4,074 | 23,883 | 15,510 | 0.044 | 1.15 | 133k |
| clean_esc64_prior, headonly, ref (APPROXIMATE) | TF_s64 | 3,612 | 3,165 | 14,650 | 12,836 | 0.000 | 1.98 | 194k |
| clean_esc64_prior, headonly, ref (APPROXIMATE) | FR | 5,608 | 4,711 | 21,139 | 17,759 | 0.000 | 1.15 | 122k |
| clean_esc64_prior, exact, fast_noscreen | TF_s64 | 4,228 | 3,762 | 17,150 | 15,260 | 0.072 | 1.98 | 213k |
| clean_esc64_prior, exact, fast_noscreen | FR | 7,417 | 6,361 | 28,239 | 24,219 | 0.044 | 1.15 | 133k |
| clean_esc64_prior, exact, fast_int8screen | TF_s64 | 4,580 | 3,916 | 18,580 | 15,884 | 0.072 | 1.98 | 213k |
| clean_esc64_prior, exact, fast_int8screen | TF_s128 | 6,770 | 6,520 | 27,461 | 26,446 | 0.079 | 1.00 | 120k |
| clean_esc64_prior, exact, fast_int8screen | FR | 7,359 | 6,659 | 28,017 | 25,351 | 0.044 | 1.15 | 133k |
| clean_esc64_prior, headonly, fast_int8screen (APPROXIMATE) | TF_s64 | 5,710 | 4,682 | 23,162 | 18,992 | 0.000 | 1.98 | 194k |
| clean_esc64_prior, headonly, fast_int8screen (APPROXIMATE) | FR | 9,384 | 7,392 | 35,372 | 27,861 | 0.000 | 1.15 | 122k |
| clean_esc64_prior_40M, exact, ref | TF_s64 | 3,131 | 2,614 | 12,699 | 10,605 | 0.074 | 1.98 | 213k |
| clean_esc64_prior_40M, exact, ref | TF_s128 | 4,579 | 4,175 | 18,572 | 16,937 | 0.082 | 1.00 | 120k |
| clean_esc64_prior_40M, exact, ref | FR | 4,856 | 4,134 | 17,966 | 15,297 | 0.052 | 1.15 | 139k |
| clean_esc64_prior_40M, headonly, ref (APPROXIMATE) | TF_s64 | 3,315 | 2,850 | 13,447 | 11,561 | 0.000 | 1.98 | 194k |
| clean_esc64_prior_40M, headonly, ref (APPROXIMATE) | FR | 5,748 | 4,833 | 21,416 | 18,007 | 0.000 | 1.15 | 124k |
| clean_esc64_prior_40M, exact, fast_noscreen | TF_s64 | 4,275 | 4,094 | 17,339 | 16,607 | 0.074 | 1.98 | 213k |
| clean_esc64_prior_40M, exact, fast_noscreen | FR | 7,572 | 6,022 | 28,015 | 22,280 | 0.052 | 1.15 | 139k |
| clean_esc64_prior_40M, exact, fast_int8screen | TF_s64 | 3,951 | 3,884 | 16,028 | 15,756 | 0.074 | 1.98 | 213k |
| clean_esc64_prior_40M, exact, fast_int8screen | TF_s128 | 6,789 | 6,321 | 27,539 | 25,640 | 0.082 | 1.00 | 120k |
| clean_esc64_prior_40M, exact, fast_int8screen | FR | 7,673 | 6,222 | 28,389 | 23,020 | 0.052 | 1.15 | 139k |
| clean_esc64_prior_40M, headonly, fast_int8screen (APPROXIMATE) | TF_s64 | 5,595 | 4,498 | 22,696 | 18,245 | 0.000 | 1.98 | 194k |
| clean_esc64_prior_40M, headonly, fast_int8screen (APPROXIMATE) | FR | 9,204 | 7,834 | 34,291 | 29,188 | 0.000 | 1.15 | 124k |
| clean_full_d128L2, full, ref | TF_s64 | 2,041 | 1,598 | 8,278 | 6,480 | 1.000 | 1.98 | 451k |
| clean_full_d128L2, full, ref | TF_s128 | 2,595 | 2,308 | 10,525 | 9,362 | 1.000 | 1.00 | 356k |
| clean_full_d128L2, full, ref | FR | 2,184 | 2,057 | 8,319 | 7,836 | 1.000 | 1.15 | 394k |
| clean_full_d128L2, full, fast_noscreen | TF_s64 | 2,332 | 2,222 | 9,460 | 9,014 | 1.000 | 1.98 | 451k |
| clean_full_d128L2, full, fast_noscreen | FR | 3,487 | 2,904 | 13,283 | 11,062 | 1.000 | 1.15 | 394k |
| clean_full_d128L2, full, fast_int8screen | TF_s64 | 2,577 | 2,363 | 10,454 | 9,584 | 1.000 | 1.98 | 451k |
| clean_full_d128L2, full, fast_int8screen | TF_s128 | 3,543 | 3,066 | 14,372 | 12,436 | 1.000 | 1.00 | 356k |
| clean_full_d128L2, full, fast_int8screen | FR | 3,589 | 2,781 | 13,673 | 10,595 | 1.000 | 1.15 | 394k |

## Speed ratios within one session (bytes/s of the first configuration / bytes/s of the second)

TF pairs are over the same bytes. "per round" = the ratio formed inside each round, then the median and the range over the rounds; the last column is the analytic multiply-add ratio for the same workload. s64 = the scored configuration of ours; s128 and FR do not re-read context (ours then spends one core step per token).

Run `run1`:

| faster configuration | reference configuration | best / best | median / median | per round: median (min - max) | multiply-adds per byte, reference / faster |
|---|---|---|---|---|---|
| clean_esc64_prior, exact, ref, TF_s64 | dense_1M, TF | 6.55x | 6.94x | 7.19x (5.53 - 9.06) | 4.19x |
| clean_esc64_prior, exact, ref, TF_s64 | dense_3M, TF | 16.18x | 14.72x | 14.77x (13.86 - 17.90) | 9.28x |
| clean_esc64_prior, exact, ref, TF_s64 | clean_full_d128L2, full, ref, TF_s64 | 1.60x | 1.45x | 1.54x (1.37 - 1.91) | 2.12x |
| clean_esc64_prior, exact, fast_int8screen, TF_s64 | dense_1M, TF | 12.58x | 11.32x | 11.55x (8.50 - 16.19) | 4.19x |
| clean_esc64_prior, exact, fast_int8screen, TF_s64 | dense_3M, TF | 31.06x | 24.02x | 25.86x (22.15 - 32.21) | 9.28x |
| clean_esc64_prior, exact, fast_int8screen, TF_s64 | clean_full_d128L2, full, fast_int8screen, TF_s64 | 1.97x | 1.72x | 1.69x (1.41 - 2.41) | 2.12x |
| clean_esc64_prior, headonly, ref, TF_s64 (APPROXIMATE) | dense_1M, TF | 8.30x | 8.17x | 8.19x (5.75 - 10.02) | 4.57x |
| clean_esc64_prior, headonly, fast_int8screen, TF_s64 (APPROXIMATE) | dense_1M, TF | 11.38x | 12.99x | 13.21x (10.81 - 14.76) | 4.57x |
| clean_esc64_prior, exact, fast_int8screen, TF_s64 | clean_esc64_prior, exact, ref, TF_s64 | 1.92x | 1.63x | 1.60x (1.44 - 2.23) | 1.00x |
| clean_full_d128L2, full, ref, TF_s64 | dense_1M, TF | 4.09x | 4.78x | 4.73x (3.57 - 5.45) | 1.98x |
| clean_full_d128L2, full, fast_int8screen, TF_s64 | dense_1M, TF | 6.39x | 6.57x | 6.80x (5.07 - 8.20) | 1.98x |
| clean_esc64_prior, exact, ref, TF_s128 | dense_1M, TF | 12.36x | 12.23x | 12.07x (9.41 - 14.94) | 7.50x |
| clean_esc64_prior, exact, ref, TF_s128 | dense_3M, TF | 30.52x | 25.93x | 26.22x (22.83 - 30.62) | 16.64x |
| clean_esc64_prior, exact, ref, TF_s128 | clean_full_d128L2, full, ref, TF_s128 | 2.09x | 1.88x | 1.89x (1.41 - 2.37) | 2.99x |
| clean_esc64_prior, exact, fast_int8screen, TF_s128 | dense_1M, TF | 21.48x | 18.90x | 18.96x (13.56 - 24.16) | 7.50x |
| clean_esc64_prior, exact, fast_int8screen, TF_s128 | dense_3M, TF | 53.01x | 40.09x | 40.09x (35.35 - 54.99) | 16.64x |
| clean_esc64_prior, exact, fast_int8screen, TF_s128 | clean_full_d128L2, full, fast_int8screen, TF_s128 | 2.58x | 2.21x | 2.21x (1.77 - 3.22) | 2.99x |
| clean_esc64_prior, exact, fast_int8screen, TF_s128 | clean_esc64_prior, exact, ref, TF_s128 | 1.74x | 1.55x | 1.62x (1.33 - 2.41) | 1.00x |
| clean_full_d128L2, full, ref, TF_s128 | dense_1M, TF | 5.91x | 6.51x | 6.67x (4.30 - 7.39) | 2.51x |
| clean_full_d128L2, full, fast_int8screen, TF_s128 | dense_1M, TF | 8.33x | 8.54x | 8.65x (7.05 - 10.69) | 2.51x |
| clean_esc64_prior, exact, ref, FR | dense_1M, FR | 12.30x | 11.76x | 11.41x (10.57 - 14.62) | 7.55x |
| clean_esc64_prior, exact, ref, FR | dense_3M, FR | 27.99x | 25.33x | 26.25x (22.23 - 33.65) | 16.86x |
| clean_esc64_prior, exact, ref, FR | clean_full_d128L2, full, ref, FR | 1.65x | 2.00x | 1.88x (1.33 - 2.51) | 2.98x |
| clean_esc64_prior, exact, fast_int8screen, FR | dense_1M, FR | 20.35x | 19.77x | 19.78x (16.75 - 23.99) | 7.55x |
| clean_esc64_prior, exact, fast_int8screen, FR | dense_3M, FR | 46.34x | 42.58x | 43.35x (38.18 - 53.93) | 16.86x |
| clean_esc64_prior, exact, fast_int8screen, FR | clean_full_d128L2, full, fast_int8screen, FR | 2.37x | 2.38x | 2.50x (1.92 - 3.29) | 2.98x |
| clean_esc64_prior, headonly, ref, FR (APPROXIMATE) | dense_1M, FR | 13.41x | 13.65x | 13.51x (10.05 - 17.45) | 8.29x |
| clean_esc64_prior, headonly, fast_int8screen, FR (APPROXIMATE) | dense_1M, FR | 25.56x | 21.43x | 22.98x (18.77 - 25.56) | 8.29x |
| clean_esc64_prior, exact, fast_int8screen, FR | clean_esc64_prior, exact, ref, FR | 1.66x | 1.68x | 1.65x (1.32 - 2.05) | 1.00x |
| clean_full_d128L2, full, ref, FR | dense_1M, FR | 7.44x | 5.88x | 5.80x (5.15 - 8.77) | 2.54x |
| clean_full_d128L2, full, fast_int8screen, FR | dense_1M, FR | 8.57x | 8.29x | 8.08x (6.80 - 9.78) | 2.54x |

Run `run2`:

| faster configuration | reference configuration | best / best | median / median | per round: median (min - max) | multiply-adds per byte, reference / faster |
|---|---|---|---|---|---|
| clean_esc64_prior, exact, ref, TF_s64 | dense_1M, TF | 7.80x | 7.08x | 7.11x (6.31 - 8.09) | 4.18x |
| clean_esc64_prior, exact, ref, TF_s64 | dense_3M, TF | 15.99x | 15.24x | 15.58x (12.82 - 17.71) | 9.27x |
| clean_esc64_prior, exact, ref, TF_s64 | clean_full_d128L2, full, ref, TF_s64 | 1.52x | 1.70x | 1.56x (1.33 - 2.05) | 2.12x |
| clean_esc64_prior, exact, fast_int8screen, TF_s64 | dense_1M, TF | 11.48x | 10.18x | 10.09x (9.55 - 11.97) | 4.18x |
| clean_esc64_prior, exact, fast_int8screen, TF_s64 | dense_3M, TF | 23.54x | 21.92x | 22.10x (19.27 - 26.00) | 9.27x |
| clean_esc64_prior, exact, fast_int8screen, TF_s64 | clean_full_d128L2, full, fast_int8screen, TF_s64 | 1.78x | 1.66x | 1.64x (1.50 - 2.17) | 2.12x |
| clean_esc64_prior, headonly, ref, TF_s64 (APPROXIMATE) | dense_1M, TF | 9.05x | 8.23x | 8.06x (6.74 - 9.47) | 4.58x |
| clean_esc64_prior, headonly, fast_int8screen, TF_s64 (APPROXIMATE) | dense_1M, TF | 14.31x | 12.17x | 11.93x (10.89 - 14.97) | 4.58x |
| clean_esc64_prior, exact, fast_int8screen, TF_s64 | clean_esc64_prior, exact, ref, TF_s64 | 1.47x | 1.44x | 1.44x (1.25 - 1.68) | 1.00x |
| clean_esc64_prior_40M, exact, ref, TF_s64 | dense_1M, TF | 7.85x | 6.80x | 6.76x (5.45 - 8.14) | 4.17x |
| clean_esc64_prior_40M, exact, ref, TF_s64 | dense_3M, TF | 16.09x | 14.63x | 14.52x (12.07 - 17.82) | 9.26x |
| clean_esc64_prior_40M, exact, ref, TF_s64 | clean_full_d128L2, full, ref, TF_s64 | 1.53x | 1.64x | 1.53x (1.27 - 2.06) | 2.11x |
| clean_esc64_prior_40M, exact, fast_int8screen, TF_s64 | dense_1M, TF | 9.90x | 10.10x | 10.10x (9.07 - 10.36) | 4.17x |
| clean_esc64_prior_40M, exact, fast_int8screen, TF_s64 | dense_3M, TF | 20.31x | 21.74x | 21.41x (19.96 - 22.30) | 9.26x |
| clean_esc64_prior_40M, exact, fast_int8screen, TF_s64 | clean_full_d128L2, full, fast_int8screen, TF_s64 | 1.53x | 1.64x | 1.60x (1.53 - 1.87) | 2.11x |
| clean_esc64_prior_40M, headonly, ref, TF_s64 (APPROXIMATE) | dense_1M, TF | 8.31x | 7.41x | 7.32x (6.79 - 8.44) | 4.58x |
| clean_esc64_prior_40M, headonly, fast_int8screen, TF_s64 (APPROXIMATE) | dense_1M, TF | 14.02x | 11.70x | 11.42x (9.31 - 14.67) | 4.58x |
| clean_esc64_prior_40M, exact, fast_int8screen, TF_s64 | clean_esc64_prior_40M, exact, ref, TF_s64 | 1.26x | 1.49x | 1.49x (1.24 - 1.78) | 1.00x |
| clean_full_d128L2, full, ref, TF_s64 | dense_1M, TF | 5.11x | 4.15x | 4.19x (3.84 - 5.33) | 1.98x |
| clean_full_d128L2, full, fast_int8screen, TF_s64 | dense_1M, TF | 6.46x | 6.14x | 6.14x (5.50 - 6.75) | 1.98x |
| clean_esc64_prior, exact, ref, TF_s128 | dense_1M, TF | 14.33x | 11.74x | 11.32x (8.94 - 14.60) | 7.44x |
| clean_esc64_prior, exact, ref, TF_s128 | dense_3M, TF | 29.39x | 25.28x | 26.41x (18.17 - 32.00) | 16.51x |
| clean_esc64_prior, exact, ref, TF_s128 | clean_full_d128L2, full, ref, TF_s128 | 2.20x | 1.96x | 1.96x (1.30 - 2.72) | 2.97x |
| clean_esc64_prior, exact, fast_int8screen, TF_s128 | dense_1M, TF | 16.97x | 16.95x | 16.75x (15.40 - 17.74) | 7.44x |
| clean_esc64_prior, exact, fast_int8screen, TF_s128 | dense_3M, TF | 34.79x | 36.49x | 35.66x (32.75 - 39.07) | 16.51x |
| clean_esc64_prior, exact, fast_int8screen, TF_s128 | clean_full_d128L2, full, fast_int8screen, TF_s128 | 1.91x | 2.13x | 2.05x (1.91 - 2.21) | 2.97x |
| clean_esc64_prior, exact, fast_int8screen, TF_s128 | clean_esc64_prior, exact, ref, TF_s128 | 1.18x | 1.44x | 1.48x (1.05 - 1.93) | 1.00x |
| clean_esc64_prior_40M, exact, ref, TF_s128 | dense_1M, TF | 11.48x | 10.86x | 10.83x (8.77 - 11.48) | 7.40x |
| clean_esc64_prior_40M, exact, ref, TF_s128 | dense_3M, TF | 23.53x | 23.37x | 22.63x (19.42 - 26.77) | 16.40x |
| clean_esc64_prior_40M, exact, ref, TF_s128 | clean_full_d128L2, full, ref, TF_s128 | 1.76x | 1.81x | 1.68x (1.50 - 2.08) | 2.95x |
| clean_esc64_prior_40M, exact, fast_int8screen, TF_s128 | dense_1M, TF | 17.02x | 16.44x | 15.97x (12.68 - 17.79) | 7.40x |
| clean_esc64_prior_40M, exact, fast_int8screen, TF_s128 | dense_3M, TF | 34.89x | 35.38x | 32.56x (29.58 - 36.80) | 16.40x |
| clean_esc64_prior_40M, exact, fast_int8screen, TF_s128 | clean_full_d128L2, full, fast_int8screen, TF_s128 | 1.92x | 2.06x | 1.92x (1.55 - 2.20) | 2.95x |
| clean_esc64_prior_40M, exact, fast_int8screen, TF_s128 | clean_esc64_prior_40M, exact, ref, TF_s128 | 1.48x | 1.51x | 1.49x (1.10 - 1.82) | 1.00x |
| clean_full_d128L2, full, ref, TF_s128 | dense_1M, TF | 6.50x | 6.00x | 5.87x (5.26 - 6.88) | 2.51x |
| clean_full_d128L2, full, fast_int8screen, TF_s128 | dense_1M, TF | 8.88x | 7.97x | 7.97x (7.27 - 9.29) | 2.51x |
| clean_esc64_prior, exact, ref, FR | dense_1M, FR | 13.78x | 11.09x | 12.76x (9.05 - 15.90) | 7.61x |
| clean_esc64_prior, exact, ref, FR | dense_3M, FR | 35.75x | 25.51x | 25.65x (20.56 - 38.78) | 16.54x |
| clean_esc64_prior, exact, ref, FR | clean_full_d128L2, full, ref, FR | 2.87x | 1.98x | 2.06x (1.63 - 3.43) | 2.96x |
| clean_esc64_prior, exact, fast_int8screen, FR | dense_1M, FR | 16.17x | 18.13x | 18.17x (15.61 - 20.04) | 7.61x |
| clean_esc64_prior, exact, fast_int8screen, FR | dense_3M, FR | 41.94x | 41.69x | 40.91x (35.17 - 48.88) | 16.54x |
| clean_esc64_prior, exact, fast_int8screen, FR | clean_full_d128L2, full, fast_int8screen, FR | 2.05x | 2.39x | 2.28x (1.85 - 2.65) | 2.96x |
| clean_esc64_prior, headonly, ref, FR (APPROXIMATE) | dense_1M, FR | 12.20x | 12.70x | 13.30x (9.99 - 15.70) | 8.29x |
| clean_esc64_prior, headonly, fast_int8screen, FR (APPROXIMATE) | dense_1M, FR | 20.41x | 19.93x | 20.70x (18.18 - 25.30) | 8.29x |
| clean_esc64_prior, exact, fast_int8screen, FR | clean_esc64_prior, exact, ref, FR | 1.17x | 1.63x | 1.42x (1.13 - 1.99) | 1.00x |
| clean_esc64_prior_40M, exact, ref, FR | dense_1M, FR | 10.37x | 10.94x | 11.23x (10.14 - 12.57) | 7.27x |
| clean_esc64_prior_40M, exact, ref, FR | dense_3M, FR | 26.89x | 25.16x | 26.89x (22.40 - 29.09) | 15.81x |
| clean_esc64_prior_40M, exact, ref, FR | clean_full_d128L2, full, ref, FR | 2.16x | 1.95x | 1.96x (1.74 - 2.58) | 2.83x |
| clean_esc64_prior_40M, exact, fast_int8screen, FR | dense_1M, FR | 16.38x | 16.47x | 16.38x (14.10 - 21.78) | 7.27x |
| clean_esc64_prior_40M, exact, fast_int8screen, FR | dense_3M, FR | 42.50x | 37.86x | 39.08x (34.35 - 42.50) | 15.81x |
| clean_esc64_prior_40M, exact, fast_int8screen, FR | clean_full_d128L2, full, fast_int8screen, FR | 2.08x | 2.17x | 2.02x (1.87 - 2.75) | 2.83x |
| clean_esc64_prior_40M, headonly, ref, FR (APPROXIMATE) | dense_1M, FR | 12.36x | 12.88x | 12.79x (9.47 - 17.01) | 8.19x |
| clean_esc64_prior_40M, headonly, fast_int8screen, FR (APPROXIMATE) | dense_1M, FR | 19.79x | 20.88x | 21.21x (18.46 - 24.50) | 8.19x |
| clean_esc64_prior_40M, exact, fast_int8screen, FR | clean_esc64_prior_40M, exact, ref, FR | 1.58x | 1.50x | 1.48x (1.32 - 1.78) | 1.00x |
| clean_full_d128L2, full, ref, FR | dense_1M, FR | 4.80x | 5.60x | 5.84x (4.02 - 6.76) | 2.57x |
| clean_full_d128L2, full, fast_int8screen, FR | dense_1M, FR | 7.89x | 7.58x | 8.11x (5.96 - 9.71) | 2.57x |

## Where the multiply-adds go (analytic, per token)

| | core | output layer | total | published 1M / this |
|---|---|---|---|---|
| Published TinyStories-1M | 393,216 | 3,216,448 (50,257 x 64) | 3,609,664 | 1.00x |
| The same core with an 8,192-token output (hypothetical, not trained, quality unknown) | 393,216 | 524,288 | 917,504 | 3.93x |
| Ours two-level, one core step per token (generation within 128 tokens) | 393,216 | 8,320 + 0.098 x 1,048,576 | 503,960 | 7.16x |
| Ours two-level, long text in the scored configuration (two core steps per token) | 786,432 | same | 897,176 | 4.02x |
| Ours full softmax, one core step / long text | 393,216 / 786,432 | 1,048,576 | 1,441,792 / 1,835,008 | 2.50x / 1.97x |

The published 1M model's core costs exactly what ours costs per step (393,216); 89% of its arithmetic is the 50,257-token output product. Of the 7.16x per-token ratio, 3.93x is the vocabulary (50,257 against 8,192 at the same core) and 1.82x is the two-level head against a plain 8,192-token output; on long text in the scored configuration the second factor is 1.02x. (tail rate 0.098 = teacher-forced, whole clean set.)

