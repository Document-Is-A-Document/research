# Worker p10 notes — draft head on the target's own hidden state + index drafts (SmolLM2-135M-Instruct)

Branch `main-io9rgj-p10`. Started 2026-12-22 02:27 UTC. **Work in progress: this file is rewritten as results arrive.**

Every timing is "cloud CPU child container, not target hardware" (4 vCPU Xeon 2.1 GHz, 15 GB RAM, no GPU). Token and pass counts are hardware-independent.

## Progress log

- 02:30 setup (`bash experiments/setup_cloud.sh`; the HuggingFace download hit a 429 rate limit on the shared IP once and succeeded on the retry; 94 existing tests pass).
- 02:35 step 1, test prompts: `experiments/10a_features.py SmolLM2-135M-Instruct test` → `results/exp10a_features_SmolLM2-135M-Instruct_test.json`. 29,757 answer positions, **0 argmax mismatches** against the stored greedy tokens in float32 (teacher-forced, one prompt at a time); 5 flips (0.017%) if the saved float16 state is used instead.
- 02:36 step 1, store prompts running.
- 02:50 the new replay code (`experiments/10c_replay.py` + `10d_policies.py`) reproduces M15 exactly for the index drafts: self+context k=16 → 14,470 passes, 2.0565 tokens/pass (same pass counts as `exp03b` for context / self / self+context at k = 4, 8, 16).
- 03:00 step 1, store prompts done: `results/exp10a_features_SmolLM2-135M-Instruct_store.json`: 923,533 saved positions (800,141 answer positions), 1 argmax mismatch in 800,141 (1.2e-6) in float32 against the stored (left-padded, batched) greedy tokens; 171 (0.021%) with the float16-rounded state. Batched vs one-at-a-time extraction of the test prompts: 0 argmax flips (`..._test_batched.json`).
- 03:05-03:35 trainer pilots (2,000 store prompts, 2 epochs). Findings so far: (a) a head trained from a random start stays near a "bigram" solution for hundreds of steps; a closed-form ridge warm start (linear map [state, next-token embedding] → next state) removes that; (b) the regression term has to be weighted ~10× the mean-squared error to matter next to the cross-entropy; (c) learning rate 1e-3 with cosine decay beats 1e-4, 3e-4, 2e-3, 3e-3 after the decay (but looks worse mid-run); (d) soft labels (KL to the target's distribution) vs hard labels: no clear difference.
- 04:15 `experiments/10i_layer_probe.py` → `results/exp10i_layer_probe_SmolLM2-135M-Instruct.json`: linear probes say the layer does not matter much: next-token embedding alone 18.6% agreement, + final state 25.7%, + block-25 output instead 26.2%, final + block-25 27.4% (held-out store prompts). The penultimate block's output is not better than the final state.
- 04:20 full pipeline debugged on a pilot head (2,000 prompts, 2 epochs; weak): head alone 1.50 tokens/pass at k=16, fused with index priors 2.33, fused 64-node tree 3.16 (index alone: 2.06). Main head still training.
