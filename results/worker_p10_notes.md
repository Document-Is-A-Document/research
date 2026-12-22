# Worker p10 notes — draft head on the target's own hidden state + index drafts (SmolLM2-135M-Instruct)

Branch `main-io9rgj-p10`. Started 2026-12-22 02:27 UTC. **Work in progress: this file is rewritten as results arrive.**

Every timing is "cloud CPU child container, not target hardware" (4 vCPU Xeon 2.1 GHz, 15 GB RAM, no GPU). Token and pass counts are hardware-independent.

## Progress log

- 02:30 setup (`bash experiments/setup_cloud.sh`; the HuggingFace download hit a 429 rate limit on the shared IP once and succeeded on the retry; 94 existing tests pass).
- 02:35 step 1, test prompts: `experiments/10a_features.py SmolLM2-135M-Instruct test` → `results/exp10a_features_SmolLM2-135M-Instruct_test.json`. 29,757 answer positions, **0 argmax mismatches** against the stored greedy tokens in float32 (teacher-forced, one prompt at a time); 5 flips (0.017%) if the saved float16 state is used instead.
- 02:36 step 1, store prompts running.
- 02:50 the new replay code (`experiments/10c_replay.py` + `10d_policies.py`) reproduces M15 exactly for the index drafts: self+context k=16 → 14,470 passes, 2.0565 tokens/pass (same pass counts as `exp03b` for context / self / self+context at k = 4, 8, 16).
