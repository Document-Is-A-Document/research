# Worker p6 — distilling TinyStories-28M into the tiny two-level model (IN PROGRESS, interim notes)

Branch `main-io9rgj-p6`. All timings: **cloud CPU child container (4 vCPU, 16 GB, no GPU), not target hardware**.
This file is rewritten at the end; until then it records what is finished. Status at 04:45 UTC, 22 Dec:

- Setup: `bash experiments/setup_tinystories.sh` printed **"TinyStories data identical to the reference"**.
- 06h (GPT-2 tokens, compact ids) run here and checked: compact vocabulary **29,364** (SEP, UNK, 29,362 GPT-2 tokens
  that occur in the train file), **7 UNK tokens** on the evaluation set (3 stories), 361,478 evaluation tokens incl.
  separators = 06b's 359,586 story tokens + 1,892 separators, texts round-trip exactly. Nothing had to be fixed.
- Teacher (TinyStories-28M) scorer verified on the evaluation set: 1.934318 bits/token and top-1 0.6450048 on story
  tokens 2.. (06b: 1.934314, 0.6450048); with the raw-file prefix on the first 300 stories 1.571666 (w7: 1.571664).
- Plain two-level model in the published models' tokens, 20M tokens (`base_20M`): **0.7407 bits/byte, 3.107 bits/token,
  top-1 50.3%** on the 06b positions (published 1M: 0.783 / 3.284 / 48.9%; 3M: 0.627 / 2.630 / 56.1%).
- Running: teacher scoring of the 20M-position gradient slice (about half done), `base_40M`; then four distillation runs.
- One container restart at 03:15 UTC killed every job; teacher blocks and (since then) training runs resume.
