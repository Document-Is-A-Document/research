
### (a) code editing: CanItEdit

Replay (token and pass counts, hardware-independent): 44 test prompts, 14577 generated tokens; own-answer store 300 prompts, 62745 tokens; test prompts with a token-identical store prompt: 0 (store entries removed: 0).

Tokens per weight pass by draft source and draft length k:

| Draft source | k=4 | k=8 | k=16 | k=32 | k=64 | 95% interval at k=16 | at k=64 | mean accepted L (k=16 / 64) | passes that accept nothing (k=16 / 64) |
|---|---|---|---|---|---|---|---|---|---|
| context only (prompt + own output so far) | 3.63 | 5.07 | 6.60 | 7.90 | 8.80 | 5.00-8.49 | 6.08-12.85 | 5.60 / 7.81 | 54% / 72% |
| own-answer store only | 1.21 | 1.22 | 1.22 | 1.22 | 1.22 | 1.19-1.24 | 1.19-1.24 | 0.22 / 0.22 | 86% / 86% |
| own-answer store + context | 3.74 | 5.25 | 6.88 | 8.26 | 9.23 | 5.32-8.71 | 6.48-13.28 | 5.90 / 8.25 | 45% / 60% |
| reference-answer store + context | 3.72 | 5.24 | 6.89 | 8.32 | 9.33 | 5.26-8.77 | 6.46-13.57 | 5.90 / 8.34 | 48% / 64% |
| policy `sync+self_k64` (its k replaced) | 3.80 | 5.39 | 7.11 | 8.59 | 9.64 | 5.48-9.04 | 6.73-14.01 | 6.12 / 8.65 | 43% / 59% |
| policy `sync_k32_kweak4` (its k replaced) | 3.73 | 5.18 | 6.73 | 8.00 | 8.88 | 5.11-8.65 | 6.14-12.91 | 5.73 / 7.88 | 50% / 66% |
| policy `sync2+self_k64` (its k replaced) | 3.81 | 5.45 | 7.25 | 8.86 | 10.01 | 5.51-9.35 | 6.82-14.93 | 6.26 / 9.02 | 47% / 64% |
| policy `sync_k64_kweak1` (its k replaced) | 3.60 | 5.00 | 6.44 | 7.66 | 8.48 | 4.88-8.34 | 5.86-12.41 | 5.44 / 7.48 | 50% / 65% |
| oracle copy bound (NOT a policy: best context position chosen knowing the future) | 4.39 | 6.77 | 9.85 | 13.02 | 15.62 | 8.03-11.78 | 11.10-21.96 | 8.86 / 14.65 | 15% / 24% |

Acceptance-length distribution, own-answer store + context (share of passes / share of emitted tokens):

| accepted draft tokens L | 0 | 1 | 2 | 3-4 | 5-8 | 9-16 | 17-32 | 33-64 | >=65 | per-prompt tokens/pass: 5% / median / 95% | prompts at or below 2.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| k=16 | 45% / 7% | 10% / 3% | 4% / 2% | 5% / 3% | 2% / 2% | 34% / 84% | 0% / 0% | 0% / 0% | 0% / 0% | 2.2 / 7.5 / 15.2 | 9% |
| k=64 | 60% / 6% | 13% / 3% | 4% / 1% | 6% / 3% | 2% / 2% | 1% / 2% | 3% / 6% | 12% / 77% | 0% / 0% | 2.4 / 10.7 / 43.0 | 9% |
| `sync+self_k64`, k=64 | 59% / 6% | 12% / 2% | 5% / 2% | 6% / 3% | 2% / 2% | 1% / 2% | 2% / 6% | 12% / 78% | 0% / 0% | 2.4 / 11.6 / 43.0 | 7% |
| `sync_k32_kweak4`, k=64 | 66% / 7% | 6% / 1% | 4% / 1% | 9% / 5% | 1% / 1% | 1% / 2% | 2% / 5% | 11% / 77% | 0% / 0% | 2.2 / 10.9 / 42.7 | 9% |
| `sync2+self_k64`, k=64 | 64% / 6% | 9% / 2% | 4% / 1% | 3% / 1% | 2% / 2% | 1% / 2% | 2% / 5% | 13% / 80% | 0% / 0% | 2.4 / 12.4 / 56.9 | 7% |
| `sync_k64_kweak1`, k=64 | 65% / 8% | 17% / 4% | 2% / 1% | 1% / 1% | 2% / 1% | 1% / 2% | 2% / 5% | 11% / 79% | 0% / 0% | 2.2 / 10.3 / 42.7 | 14% |

By category (own-answer store + context, k=16 / k=64): descriptive 6.39 / 8.29 (7490 tokens); lazy 7.50 / 10.50 (7087 tokens).

The real loop (cloud CPU child container, NOT target hardware; 1 thread, pinned; first 44 test prompts, 14577 tokens; plain greedy in the same process: 5.05 tok/s end to end, 5.34 tok/s after the prompt pass):

| Arm | prompts token-identical to plain greedy | tokens/pass (95% interval) | drafted positions per pass | passes that accept nothing | wall-clock vs plain greedy, end to end (95% interval) | excluding the prompt pass (95% interval) | median per-prompt ratio | drafting share of time |
|---|---|---|---|---|---|---|---|---|
| `context_k16` | 44 / 44 | 6.60 (4.97-8.67) | 8.6 | 54% | 2.73x (2.30-3.18) | 3.04x (2.49-3.66) | 2.73x | 0.0% |
| `self+context_k16` | 44 / 44 | 6.88 (5.26-8.85) | 13.9 | 45% | 2.25x (1.82-2.74) | 2.45x (1.92-3.07) | 2.18x | 0.1% |
| `sync+self_k64` | 44 / 44 | 9.64 (6.62-14.19) | 49.4 | 59% | 2.06x (1.50-2.82) | 2.25x (1.57-3.27) | 2.31x | 0.1% |
| `sync_k32_kweak4` | 44 / 44 | 8.00 (5.67-11.22) | 10.3 | 59% | 3.23x (2.59-3.95) | 3.69x (2.83-4.74) | 3.38x | 0.0% |
| `sync2+self_k64` | 25 / 25 | 11.99 (7.24-20.21) | 51.1 | 60% | 2.51x (1.62-3.82) | 2.84x (1.71-4.82) | 3.48x | 0.1% |

What the tokens are (automatic checks over all test outputs, `results/x1_quality.json`; counts are numbers of prompts): prompts 44; tokens 331.30 (mean); ended with eos 29; hit max new 15; a 16 token block occurs 4 times 0; one fenced block 44; has fenced block 44; parses 34; text outside code chars 0.00 (mean); line similarity to reference 0.72 (mean); exact match with reference 0; identical to input 7; line similarity to input 0.84 (mean); copied share of output tokens 0.79 (mean).

### (a2) bug fixing: HumanEvalFix

Replay (token and pass counts, hardware-independent): 45 test prompts, 2832 generated tokens; own-answer store 300 prompts, 62745 tokens; test prompts with a token-identical store prompt: 0 (store entries removed: 0).

Tokens per weight pass by draft source and draft length k:

| Draft source | k=4 | k=8 | k=16 | k=32 | k=64 | 95% interval at k=16 | at k=64 | mean accepted L (k=16 / 64) | passes that accept nothing (k=16 / 64) |
|---|---|---|---|---|---|---|---|---|---|
| context only (prompt + own output so far) | 3.73 | 5.37 | 7.15 | 8.77 | 9.83 | 5.70-8.54 | 7.17-12.95 | 6.15 / 8.83 | 52% / 70% |
| own-answer store only | 1.22 | 1.22 | 1.22 | 1.22 | 1.22 | 1.20-1.26 | 1.20-1.26 | 0.24 / 0.24 | 84% / 84% |
| own-answer store + context | 3.74 | 5.19 | 6.74 | 8.02 | 8.80 | 5.51-7.98 | 6.60-11.32 | 5.80 / 7.87 | 38% / 49% |
| reference-answer store + context | 3.78 | 5.47 | 7.32 | 9.02 | 10.15 | 5.88-8.71 | 7.43-13.32 | 6.32 / 9.15 | 48% / 66% |
| policy `sync+self_k64` (its k replaced) | 3.76 | 5.25 | 6.86 | 8.18 | 8.99 | 5.70-8.07 | 6.87-11.48 | 5.92 / 8.07 | 38% / 49% |
| policy `sync_k32_kweak4` (its k replaced) | 3.90 | 5.43 | 7.03 | 8.40 | 9.22 | 5.80-8.25 | 6.95-11.76 | 6.03 / 8.22 | 41% / 52% |
| policy `sync2+self_k64` (its k replaced) | 4.09 | 6.22 | 8.85 | 11.65 | 13.55 | 7.12-10.47 | 9.72-18.03 | 7.90 / 12.62 | 33% / 50% |
| policy `sync_k64_kweak1` (its k replaced) | 3.70 | 5.19 | 6.78 | 8.18 | 8.99 | 5.48-7.99 | 6.78-11.49 | 5.78 / 7.99 | 40% / 53% |
| oracle copy bound (NOT a policy: best context position chosen knowing the future) | 4.42 | 6.92 | 10.37 | 14.23 | 17.27 | 8.86-11.60 | 13.27-21.73 | 9.52 / 16.51 | 5% / 9% |

Acceptance-length distribution, own-answer store + context (share of passes / share of emitted tokens):

| accepted draft tokens L | 0 | 1 | 2 | 3-4 | 5-8 | 9-16 | 17-32 | 33-64 | >=65 | per-prompt tokens/pass: 5% / median / 95% | prompts at or below 2.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| k=16 | 38% / 6% | 11% / 2% | 1% / 0% | 14% / 9% | 2% / 3% | 33% / 80% | 0% / 0% | 0% / 0% | 0% / 0% | 2.7 / 6.0 / 12.0 | 4% |
| k=64 | 49% / 6% | 13% / 2% | 1% / 0% | 15% / 7% | 2% / 1% | 5% / 8% | 5% / 15% | 10% / 61% | 0% / 0% | 2.7 / 7.5 / 24.0 | 4% |
| `sync+self_k64`, k=64 | 49% / 5% | 12% / 2% | 2% / 1% | 15% / 7% | 2% / 2% | 5% / 8% | 5% / 15% | 10% / 61% | 0% / 0% | 2.6 / 7.7 / 24.0 | 4% |
| `sync_k32_kweak4`, k=64 | 52% / 6% | 3% / 1% | 2% / 1% | 21% / 11% | 2% / 2% | 4% / 6% | 6% / 15% | 10% / 59% | 0% / 0% | 2.7 / 8.2 / 24.0 | 4% |
| `sync2+self_k64`, k=64 | 50% / 4% | 11% / 1% | 3% / 1% | 1% / 0% | 2% / 1% | 5% / 5% | 11% / 19% | 17% / 69% | 0% / 0% | 3.5 / 13.5 / 36.8 | 2% |
| `sync_k64_kweak1`, k=64 | 53% / 6% | 24% / 5% | 0% / 0% | 0% / 0% | 2% / 2% | 4% / 6% | 6% / 16% | 10% / 65% | 0% / 0% | 2.6 / 8.0 / 23.6 | 4% |

By category (own-answer store + context, k=16 / k=64): excess logic 5.72 / 6.87 (103 tokens); function misuse 4.29 / 4.62 (60 tokens); missing logic 7.10 / 9.23 (554 tokens); operator misuse 5.77 / 7.09 (716 tokens); value misuse 7.07 / 9.58 (757 tokens); variable misuse 8.13 / 11.89 (642 tokens).

The real loop (cloud CPU child container, NOT target hardware; 1 thread, pinned; first 45 test prompts, 2832 tokens; plain greedy in the same process: 5.05 tok/s end to end, 5.52 tok/s after the prompt pass):

| Arm | prompts token-identical to plain greedy | tokens/pass (95% interval) | drafted positions per pass | passes that accept nothing | wall-clock vs plain greedy, end to end (95% interval) | excluding the prompt pass (95% interval) | median per-prompt ratio | drafting share of time |
|---|---|---|---|---|---|---|---|---|
| `context_k16` | 45 / 45 | 7.15 (5.86-8.53) | 9.4 | 52% | 2.73x (2.41-3.02) | 3.40x (2.93-3.86) | 2.42x | 0.0% |
| `self+context_k16` | 45 / 45 | 6.74 (5.57-7.94) | 14.5 | 38% | 2.24x (1.92-2.56) | 2.67x (2.23-3.15) | 2.11x | 0.1% |
| `sync+self_k64` | 45 / 45 | 8.99 (6.96-11.48) | 51.4 | 49% | 1.95x (1.54-2.39) | 2.41x (1.80-3.21) | 1.84x | 0.1% |
| `sync_k32_kweak4` | 45 / 45 | 8.40 (6.67-10.30) | 11.5 | 48% | 2.97x (2.58-3.38) | 3.81x (3.19-4.45) | 2.68x | 0.0% |
| `sync2+self_k64` | 26 / 26 | 12.26 (7.72-19.54) | 49.3 | 53% | 2.64x (1.75-3.89) | 3.64x (2.12-6.78) | 3.01x | 0.1% |

What the tokens are (automatic checks over all test outputs, `results/x1_quality.json`; counts are numbers of prompts): prompts 45; tokens 62.93 (mean); ended with eos 45; hit max new 0; a 16 token block occurs 4 times 0; one fenced block 45; has fenced block 45; parses 45; text outside code chars 0.00 (mean); line similarity to reference 0.82 (mean); exact match with reference 12; identical to input 22; line similarity to input 0.89 (mean); copied share of output tokens 0.83 (mean).
