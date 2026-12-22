# TinyStories reference table on CLEAN data (worker p0)

Generated 2026-12-22 07:23 UTC by `experiments/p0_table.py` from `results/exp06clean_*.json`; machine-readable: `results/exp06_summary_clean.json`. This table REPLACES the contaminated reference table of `experiments/tasks/COMMON.md` / `results/worker_w7_notes.md`.

**Not finished yet (rows will be added; the rows below are final):** Same, seed 1 (clean_esc64_prior_seed1); Same, 40M gradient tokens, seed 0 (clean_esc64_prior_40M); Same, 40M gradient tokens, seed 0 (clean_full_d128L2_40M).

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
| Ours, full softmax over 8,192 tokens, same core d=128, 2 layers, 20M gradient tokens, seed 0 | 0.40M / 1.46M | 0 | **0.818** | **0.837** | 46.8% / 45.9% | 4.20 | 343k / 437k |

Two-level models, clean set (all / strict): true token among the 64 candidates, positions where exact greedy needs the tail, head-only top-1.

| Model | bits/token (tokens 2..) | true token in the head | exact greedy needs tail | head-only top-1 | everything charged, bits/byte | step 0: train batch / held-out, bits/token |
|---|---|---|---|---|---|---|
| Ours, two-level short-list model, d=128, 2 layers, 64 candidates, count prior, 20M gradient tokens, seed 0 | 3.214 / 3.304 | 92.2% / 91.7% | 9.8% / 10.4% | 48.7% / 47.6% | 0.765 / 0.787 | 5.20 / 4.66 |
| Ours, full softmax over 8,192 tokens, same core d=128, 2 layers, 20M gradient tokens, seed 0 | 3.454 / 3.535 | - | - | - | 0.822 / 0.841 | 13.04 / 13.03 |

Step 0 = before any gradient step (leak check M17: a count prior that had seen the training windows would make the train number much LOWER than the held-out one). The train number is one batch of 8,192 tokens whose windows start anywhere (positions with 0-127 tokens of context); the held-out number is the first 40,000 evaluation tokens with >= 64 tokens of context.

## Ours against the published 1M model (clean data)

Positive = ours is WORSE (more bits per byte).

| Ours | ours - published 1M, all | ours - published 1M, strict | ours - published 3M, all | strict |
|---|---|---|---|---|
| Ours, two-level short-list model, d=128, 2 layers, 64 candidates, count prior, 20M gradient tokens, seed 0 | -0.012 | -0.007 | +0.144 | +0.150 |
| Ours, full softmax over 8,192 tokens, same core d=128, 2 layers, 20M gradient tokens, seed 0 | +0.045 | +0.048 | +0.201 | +0.204 |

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
| Ours, full softmax over 8,192 tokens, same core d=128, 2 layers, 20M gradient tokens, seed 0 | 0.828 (0.831) | 0.854 | 0.868 | 0.698 | 0.816 | +0.039 | -0.056 / -0.040 | -0.016 / -0.005 |

Reading: "advantage over published 1M" = published 1M bits/byte minus the model's (positive = better than the 1M model). The contamination effect is the difference of that advantage between the two groups; the last number is how much the whole-set comparison against the 1M model was shifted by the in-train stories. In brackets: the number in worker w7's contaminated table (its models used the raw-file index and tokenizer; the published models are the same files, so their bracket must agree).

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

