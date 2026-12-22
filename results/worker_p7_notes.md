# Worker p7 — the tiny two-level model as a free draft model for lossless speed-up of a larger model

Branch `main-io9rgj-p7`. **INTERIM NOTES (03:40 UTC, 22 Dec): work in progress; this file is rewritten when the runs finish.**
All timings: cloud CPU child container (4 vCPU, 15 GB, no GPU), not target hardware.

## Status

| Step | State |
|---|---|
| Setup (`bash experiments/setup_tinystories.sh`) | done; it printed **"TinyStories data identical to the reference"** |
| `06h_tinystories_gpt2tok.py` | run (304 s), output checked (below), nothing had to be fixed |
| 1. Reference greedy outputs, 28M / 8M / 3M, 300 test + 300 dev prompts | done (`results/p7_ref_*.json.gz`) |
| 2d. Tiny two-level model on compact GPT-2 tokens (40M gradient tokens) | training (58% at 03:38) |
| 2b. Human-text suffix stores, 1e6 … whole train file (4.64e8 tokens) | built |
| 2c. Target's own outputs on train prompts (store + agreement-training material) | generating (28M first) |
| 2e. Tiny model trained for agreement | waits for 2c and 2d |
| 3. Replay | code done and tested; preliminary numbers below |
| 4. Real loop | code done and tested on the 3M target with a suffix drafter (smoke test) |

## Things the parent should know now

1. **Layout mismatch between the published models and the text files (affects w7's numbers, not only this task).**
   In their own greedy output the published models write a paragraph break as TWO newline tokens (`198 198`): in the
   3M test outputs 843 of 844 newline runs inside a story are double, and a single newline is used only before
   `<|endoftext|>`. `TinyStories-train.txt` / `-valid.txt` have ONE newline between paragraphs (the 300 human
   continuations of my test prompts: 1,354 single newlines, 0 double). So the models were trained on a version of
   the corpus with blank lines between paragraphs, and worker w7 scored them on text laid out differently
   (2.2% of the human tokens are newlines, each followed by a token the model expected to be a second newline).
   The published models' bits/byte in M18(i) are therefore pessimistic by an amount I am measuring
   (`experiments/p7x_layout_check.py`, results to follow). The claim "the tiny model beats the published 1M model"
   should be considered unconfirmed until that number is in.
   For this task the drafters learn from the files and a fixed, causal translation (`p7_replay.Layout`) maps
   drafter NL -> target NL NL and drafter SEP -> target NL EOT.
2. `06h` output is sane: 463,833,291 train tokens, 2,119,489 stories and 1,891,120,842 bytes (the same counts as
   06a), compact vocabulary 29,364, evaluation stream decodes back to w7's evaluation stories (sampled, 0 mismatches),
   7 unseen tokens in the evaluation stream. Coverage of the train stream by the most frequent ids: 8,192 ids leave
   0.22% of tokens out, 12,288 ids 0.06%, 16,384 ids 0.02%. I use an 8,192-id vocabulary for the tiny drafter (rarer
   ids are UNK): of ~38k greedy tokens per target only 8–18 fall outside it.

## Preliminary numbers (dev prompts, tiny model only HALF trained; final table will replace this)

Tokens per target weight pass, 28M target, draft length 16: prompt lookup 1.08; human-text suffix store 1e6 / 1e7 /
1e8 / 4.64e8 tokens: 1.64 / 1.82 / 2.00 / 2.11; tiny two-level model (18M of 40M gradient tokens): 2.56, with 61.4%
per-token agreement. Verifying the tiny draft and the human-store draft in parallel: 3.0; a rule that switches between
them by match order: 2.60.
