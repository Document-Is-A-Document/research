# NEXT ACTIONS (ordered by information gain per hour)

State after cloud session 2 (2026-12-21 UTC). Everything that needs the target laptop is in section 1; everything else can run anywhere.

## 1. On the laptop (i5-10300H, GTX 1650 Ti) — the measurements the cloud could not make

Get the results first: `git fetch origin main-io9rgj && git merge origin/main-io9rgj` in `Documents/Invention/research`. Run from the project root with `.venv/Scripts/python.exe`. Tests: `.venv/Scripts/python.exe -m pytest tests -q` (20 tests).

1. **EXP-03c on the GPU (decides whether D5 is a Level-1 result).** `experiments/03c_speculative_loop.py models/SmolLM2-135M-Instruct 100 16 "laptop GTX 1650 Ti"`, then k = 4 and 8. It uses the stored greedy outputs in `results/exp03_gen_SmolLM2-135M-Instruct.json.gz`, so nothing needs regenerating. Record: tokens/s greedy vs speculative, `alpha_by_k`, and that `prompts_differing_from_reference` is 0. Prediction from M15: tokens/pass 2.06; if GPU α ≤ 0.02 the wall-clock gain is ~1.75×, if α ≈ 0.1 it is ~1.4× with k = 2. Note: the reference outputs were produced on a cloud CPU; a few prompts may differ on the GPU through floating-point ties. If so, regenerate with `03a_generate.py` on the laptop and re-run `03b_replay.py`.
2. **EXP-05 on the laptop CPU.** Needs a checkpoint: `experiments/04e_core_memory.py d128L2_min18 d=128 L=2 mem_in=18 tokens=2e7` (about 30 minutes on CPU; it also needs `experiments/04d_bpe8k.py` first, a few minutes), then `experiments/05_cpu_inference.py d128L2_min18 "laptop i5-10300H 1 thread"`. Cloud result to compare with: 3,688 tok/s full softmax, 12,670 tok/s with a 64-candidate shortlist (one 2.1 GHz Xeon thread).
3. **Tuned baseline.** llama.cpp (prebuilt `llama-cpp-python` wheel) with GGUF builds of SmolLM2-135M/360M: the honest "strong baseline" tok/s on this machine.
4. **Energy.** `nvidia-smi --query-gpu=power.draw` during 03c, CPU package power as an estimate (labelled).

## 2. Most valuable open research direction (any machine)

**Train the shortlist into the model (node E3, in-domain form).** D9 shows that a 64-candidate output layer costs a tiny in-domain core nothing in top-1 accuracy while D8 shows it breaks a pretrained model. The open question is whether a core trained *with* the shortlist (loss computed over shortlist ∪ target, or residual to the count tier as in "N-gram Is Back", arXiv 2210.14431) keeps its quality as it grows. Experiment: 04e with a shortlist-restricted loss at d = 128/256, compare bits/token against the full-softmax model at equal training tokens; then re-time with EXP-05. Falsifier: > 0.1 bit/token worse than full softmax at d = 256.

## 3. Core + memory at a meaningful scale (needs the GPU)

EXP-04e was run only at 0.4–0.8 M core parameters and 20–60 M training tokens on a CPU. On the laptop GPU: d = 256–512, L = 4–8, one or more full epochs of WikiText-103, table sizes 2¹⁶…2²², with and without the count tier. Questions still open: does the memory gain survive longer training (F3), does it survive interpolation with the count tier at larger cores (at 20 M tokens it did not: D10), and what does a 2²⁴-row table on SSD cost per token (G1).

## 4. Smaller follow-ups

- EXP-03 on a repetitive workload (code edits or SQL), where prior art reports the largest speculation gains; our measured 3.2–3.7 tokens/pass on extraction/closed-QA prompts points the same way.
- KN order 6 on the full corpus and the bpe8k size sweep at full size were not completed (15 GB memory limit); the laptop's 24 GB is enough.
- Speed of `implementations/tiny_infer.py`: about 64 µs per position, of which ~34 µs is matrix arithmetic; the rest is allocation overhead that a buffer-reusing version would remove (estimate: ~40 µs, 25 k tok/s per thread).
- Re-verify the 2026 citations in PRIOR_ART.md from a machine that can reach arXiv; the cloud session could not.

## 5. Later, if section 2 succeeds

Disk-resident tables (G1), distillation of a large teacher into core + memory (F1), recurrent core ablation (C4), write-to-memory learning (G4).
