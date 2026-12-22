### Table 0. Stories that are verbatim in the raw train file (rule of 06a1 on main-io9rgj), and the prompt groups

| Set | stories / prompts | clean (not in train) | of which strict | in train ("memorised") | of which with a copy inside the index slice (train tokens 0-200M) |
|---|---|---|---|---|---|
| All validation stories | 21,990 | 15,389 (70.0%) | 13,689 | 6,601 (30.0%) | - |
| w7's evaluation set (first 1,891 stories) | 1,891 | 1,289 (68.2%) | 1,133 | 602 (31.8%) | 502 |
| Prompt candidates (the stories after the evaluation set) | 20,099 | 14,100 (70.2%) | 12,556 | 5,999 (29.8%) | - |
| The 200 prompts of the audit | 200 | 147 | 127 | 53 | 25 |
| The 60 blind-graded prompts | 60 | 45 | 41 | 15 | 4 |

Raw train file: 2,119,489 stories, of which 320,241 repeat an earlier train story; 458,320,100 tokens; the index slice holds 921,208 whole stories.

### Table 2. Bits/byte on w7's evaluation set, split by whether the story is in the raw train file

Convention unchanged (bits of story tokens 2.. / UTF-8 bytes of the story text), restricted to the stories of each group. Published models: scored in the layout of the .txt files (single newline; w7's and p0's convention) and, second line, with a blank line between paragraphs, the layout they write themselves (bytes always those of the .txt layout).

| Model | all 1,891 stories (CONTAMINATED) | **clean** (1,289) | **strict** (1,133) | in train (602) | in train, copy in the index slice (502) | in train, no copy in the index slice (100) |
|---|---|---|---|---|---|---|
| Ours, two-level | 0.7010 | **0.7248** | **0.7424** | 0.6470 | 0.6556 | 0.6004 |
| Ours, full softmax | 0.7799 | **0.7669** | **0.7826** | 0.8095 | 0.8397 | 0.6459 |
| TinyStories-1M (.txt layout) | 0.7827 | **0.7759** | **0.7888** | 0.7981 | 0.8264 | 0.6444 |
| TinyStories-1M (blank-line layout) | 0.7644 | 0.7565 | 0.7699 | 0.7825 | 0.8119 | 0.6235 |
| TinyStories-3M (.txt layout) | 0.6269 | **0.6197** | **0.6321** | 0.6435 | 0.6724 | 0.4866 |
| TinyStories-3M (blank-line layout) | 0.6050 | 0.5951 | 0.6078 | 0.6276 | 0.6585 | 0.4607 |
| TinyStories-8M (.txt layout) | 0.5243 | **0.5151** | **0.5273** | 0.5453 | 0.5736 | 0.3926 |
| TinyStories-8M (blank-line layout) | 0.5027 | 0.4916 | 0.5046 | 0.5281 | 0.5585 | 0.3631 |
| TinyStories-28M (.txt layout) | 0.4610 | **0.4576** | **0.4697** | 0.4688 | 0.4980 | 0.3106 |
| TinyStories-28M (blank-line layout) | 0.4394 | 0.4334 | 0.4465 | 0.4532 | 0.4844 | 0.2841 |
| TinyStories-33M (.txt layout) | 0.4670 | **0.4680** | **0.4800** | 0.4647 | 0.4930 | 0.3118 |
| TinyStories-33M (blank-line layout) | 0.4452 | 0.4438 | 0.4567 | 0.4482 | 0.4787 | 0.2832 |

Differences in bits/byte (first minus second; negative = the first needs fewer bits), 95% bootstrap interval over the stories of the group:

| Difference | clean | strict | in train, copy in the index slice | in train, no copy in the index slice |
|---|---|---|---|---|
| Ours, two-level - Ours, full softmax | -0.0421 [-0.0445, -0.0397] | -0.0402 [-0.0427, -0.0377] | -0.1841 [-0.1916, -0.1762] | -0.0454 [-0.0535, -0.0381] |
| Ours, two-level - TinyStories-1M | -0.0512 [-0.0606, -0.0428] | -0.0464 [-0.0549, -0.0389] | -0.1708 [-0.1773, -0.1645] | -0.0439 [-0.0524, -0.0356] |
| Ours, two-level - TinyStories-1M (blank-line layout) | -0.0317 [-0.0417, -0.0230] | -0.0275 [-0.0366, -0.0197] | -0.1562 [-0.1626, -0.1497] | -0.0230 [-0.0315, -0.0152] |
| Ours, two-level - TinyStories-3M | +0.1051 [+0.0960, +0.1130] | +0.1104 [+0.1020, +0.1176] | -0.0168 [-0.0223, -0.0110] | +0.1138 [+0.1049, +0.1223] |
| Ours, full softmax - TinyStories-1M | -0.0090 [-0.0185, -0.0006] | -0.0062 [-0.0146, +0.0009] | +0.0133 [+0.0097, +0.0168] | +0.0015 [-0.0064, +0.0095] |
| Ours, full softmax - TinyStories-1M (blank-line layout) | +0.0104 [+0.0011, +0.0186] | +0.0127 [+0.0036, +0.0204] | +0.0279 [+0.0244, +0.0315] | +0.0224 [+0.0150, +0.0304] |

### Table L. Paragraph layout and the published models' bits/byte (all 1,891 stories of w7's evaluation set, w7's convention)

| Model | w7's table | re-scored, .txt layout (single newline) | blank line between paragraphs | the dataset's parquet form | .txt minus blank-line | bits per newline token: .txt / blank-line | bits of the first token after a paragraph break: .txt / blank-line |
|---|---|---|---|---|---|---|---|
| TinyStories-1M | 0.7827 | 0.7827 | 0.7644 | 0.7745 | +0.0183 | 1.00 / 0.53 | 7.30 / 2.85 |
| TinyStories-3M | 0.6269 | 0.6269 | 0.6050 | 0.6139 | +0.0219 | 0.79 / 0.46 | 7.79 / 2.49 |
| TinyStories-8M | 0.5243 | 0.5243 | 0.5027 | 0.5137 | +0.0216 | 0.73 / 0.42 | 7.16 / 2.21 |
| TinyStories-28M | 0.4610 | 0.4610 | 0.4394 | 0.4515 | +0.0216 | 0.77 / 0.40 | 6.95 / 2.03 |
| TinyStories-33M | 0.4670 | 0.4670 | 0.4452 | 0.4610 | +0.0218 | 0.83 / 0.44 | 6.86 / 2.11 |

### Table 1. Bits/byte next to what the model generates (clean data only)

Bits/byte: clean / strict evaluation stories of Table 2 (.txt layout; in brackets the published models in their own blank-line layout, clean stories). Grades: blind overall grade (mean of grammar, prompt consistency, plot coherence; 1-5), 45 graded prompts from clean stories, grader 1 with 95% bootstrap interval, grader 2 after the slash. Plausibility: bits/byte that TinyStories-28M (the strongest published model on the clean stories, and not one of the sampled models) assigns to the continuations of the 147 clean prompts (pooled; lower = more plausible).

| Model | bits/byte, clean | bits/byte, strict | blind grade, T=1.0 | blind grade, T=0.7 | plausibility of samples, T=1.0 | plausibility, T=0.7 | non-words, T=1.0 | samples with a 4-gram loop, T=0.7 |
|---|---|---|---|---|---|---|---|---|
| Ours, two-level | 0.725 | 0.742 | 2.44 [2.27, 2.61] / 2.52 | 3.51 [3.38, 3.64] / 3.48 | 1.352 [1.320, 1.384] | 0.818 [0.797, 0.839] | 0.51% | 8% [4, 13] |
| Ours, full softmax | 0.767 | 0.783 | 2.55 [2.38, 2.72] / 2.63 | 3.59 [3.45, 3.73] / 3.57 | 1.324 [1.292, 1.358] | 0.829 [0.808, 0.850] | 0.54% | 11% [6, 16] |
| TinyStories-1M | 0.776 (0.756) | 0.789 | 2.82 [2.68, 2.96] / 2.87 | 3.75 [3.60, 3.89] / 3.76 | 1.253 [1.226, 1.279] | 0.787 [0.768, 0.806] | 0.28% | 7% [3, 11] |
| TinyStories-3M | 0.620 (0.595) | 0.632 | 3.57 [3.41, 3.73] / 3.50 | 4.17 [4.09, 4.26] / 4.11 | 0.909 [0.882, 0.935] | 0.557 [0.541, 0.574] | 0.15% | 9% [5, 14] |
| TinyStories-8M | 0.515 (0.492) | 0.527 | 4.02 [3.87, 4.16] / 3.93 | 4.59 [4.50, 4.68] / 4.57 | 0.710 [0.682, 0.741] | 0.401 [0.383, 0.421] | 0.13% | 7% [3, 11] |
| TinyStories-33M | 0.468 (0.444) | 0.480 | 4.34 [4.20, 4.47] / 4.26 | 4.70 [4.60, 4.79] / 4.66 | 0.576 [0.547, 0.609] | 0.349 [0.331, 0.370] | 0.15% | 3% [1, 7] |
| Reference continuation (the validation story) | - | - | 4.93 [4.90, 4.97] / 4.92 | (same text) | 0.456 [0.432, 0.481] | (same text) | 0.01% | 3% [1, 5] |

### Table 3 (clean, grader 1 (this session)). Blind grades, prompts from CLEAN stories (headline): 45 prompts, means with 95% bootstrap intervals over prompts

| Source | grammar | prompt consistency | plot coherence | overall | empty continuations |
|---|---|---|---|---|---|
| Ours, two-level, T=1.0 | 2.11 [1.91, 2.31] | 3.69 [3.38, 4.02] | 1.51 [1.36, 1.67] | 2.44 [2.27, 2.61] | 0 |
| Ours, full softmax, T=1.0 | 2.27 [2.09, 2.44] | 3.82 [3.51, 4.13] | 1.56 [1.42, 1.71] | 2.55 [2.38, 2.72] | 0 |
| TinyStories-1M, T=1.0 | 2.62 [2.44, 2.82] | 4.13 [3.87, 4.40] | 1.71 [1.58, 1.84] | 2.82 [2.68, 2.96] | 0 |
| TinyStories-3M, T=1.0 | 3.56 [3.31, 3.82] | 4.62 [4.40, 4.82] | 2.53 [2.36, 2.71] | 3.57 [3.41, 3.73] | 0 |
| TinyStories-8M, T=1.0 | 4.02 [3.82, 4.22] | 4.82 [4.64, 4.96] | 3.22 [3.00, 3.42] | 4.02 [3.87, 4.16] | 0 |
| TinyStories-33M, T=1.0 | 4.58 [4.40, 4.76] | 4.76 [4.56, 4.91] | 3.69 [3.49, 3.89] | 4.34 [4.20, 4.47] | 0 |
| Ours, two-level, T=0.7 | 3.87 [3.67, 4.07] | 4.29 [4.02, 4.56] | 2.38 [2.24, 2.51] | 3.51 [3.38, 3.64] | 0 |
| Ours, full softmax, T=0.7 | 4.02 [3.84, 4.20] | 4.33 [4.07, 4.58] | 2.42 [2.29, 2.58] | 3.59 [3.45, 3.73] | 0 |
| TinyStories-1M, T=0.7 | 4.20 [4.00, 4.40] | 4.53 [4.31, 4.73] | 2.51 [2.33, 2.69] | 3.75 [3.60, 3.89] | 0 |
| TinyStories-3M, T=0.7 | 4.53 [4.40, 4.67] | 4.80 [4.62, 4.93] | 3.18 [3.00, 3.36] | 4.17 [4.09, 4.26] | 0 |
| TinyStories-8M, T=0.7 | 4.91 [4.82, 4.98] | 4.91 [4.82, 4.98] | 3.96 [3.76, 4.16] | 4.59 [4.50, 4.68] | 0 |
| TinyStories-33M, T=0.7 | 4.93 [4.84, 5.00] | 4.93 [4.84, 5.00] | 4.22 [4.00, 4.44] | 4.70 [4.60, 4.79] | 0 |
| Reference continuation (the validation story) | 4.96 [4.89, 5.00] | 4.98 [4.93, 5.00] | 4.87 [4.76, 4.96] | 4.93 [4.90, 4.97] | 0 |

### Table 3 (clean, grader 2 (fresh instances)). Blind grades, prompts from CLEAN stories (headline): 45 prompts, means with 95% bootstrap intervals over prompts

| Source | grammar | prompt consistency | plot coherence | overall | empty continuations |
|---|---|---|---|---|---|
| Ours, two-level, T=1.0 | 2.38 [2.22, 2.56] | 3.40 [3.07, 3.73] | 1.78 [1.64, 1.89] | 2.52 [2.37, 2.67] | 0 |
| Ours, full softmax, T=1.0 | 2.53 [2.36, 2.71] | 3.56 [3.22, 3.89] | 1.80 [1.69, 1.91] | 2.63 [2.47, 2.79] | 0 |
| TinyStories-1M, T=1.0 | 2.84 [2.64, 3.07] | 3.89 [3.60, 4.20] | 1.89 [1.78, 2.00] | 2.87 [2.73, 3.02] | 0 |
| TinyStories-3M, T=1.0 | 3.56 [3.29, 3.82] | 4.38 [4.13, 4.62] | 2.56 [2.40, 2.71] | 3.50 [3.34, 3.65] | 0 |
| TinyStories-8M, T=1.0 | 3.98 [3.78, 4.18] | 4.71 [4.51, 4.89] | 3.11 [2.96, 3.27] | 3.93 [3.79, 4.07] | 0 |
| TinyStories-33M, T=1.0 | 4.49 [4.31, 4.64] | 4.73 [4.56, 4.91] | 3.56 [3.36, 3.78] | 4.26 [4.12, 4.39] | 0 |
| Ours, two-level, T=0.7 | 3.91 [3.69, 4.13] | 4.13 [3.80, 4.44] | 2.40 [2.27, 2.56] | 3.48 [3.35, 3.61] | 0 |
| Ours, full softmax, T=0.7 | 4.07 [3.87, 4.27] | 4.11 [3.82, 4.40] | 2.53 [2.40, 2.67] | 3.57 [3.43, 3.71] | 0 |
| TinyStories-1M, T=0.7 | 4.33 [4.13, 4.53] | 4.42 [4.20, 4.64] | 2.51 [2.33, 2.69] | 3.76 [3.61, 3.90] | 0 |
| TinyStories-3M, T=0.7 | 4.49 [4.33, 4.64] | 4.69 [4.47, 4.87] | 3.16 [3.04, 3.29] | 4.11 [4.01, 4.21] | 0 |
| TinyStories-8M, T=0.7 | 4.93 [4.84, 5.00] | 4.87 [4.71, 4.98] | 3.91 [3.69, 4.11] | 4.57 [4.47, 4.67] | 0 |
| TinyStories-33M, T=0.7 | 4.91 [4.80, 5.00] | 4.89 [4.78, 4.98] | 4.18 [3.93, 4.40] | 4.66 [4.56, 4.76] | 0 |
| Reference continuation (the validation story) | 4.96 [4.89, 5.00] | 4.98 [4.93, 5.00] | 4.82 [4.71, 4.93] | 4.92 [4.87, 4.96] | 0 |

### Table 3 (memorised, grader 1 (this session)). Blind grades, prompts from stories that are in the train file ("memorised"): 15 prompts, means with 95% bootstrap intervals over prompts

| Source | grammar | prompt consistency | plot coherence | overall | empty continuations |
|---|---|---|---|---|---|
| Ours, two-level, T=1.0 | 2.40 [2.13, 2.73] | 3.93 [3.27, 4.53] | 1.60 [1.33, 1.87] | 2.64 [2.31, 2.96] | 0 |
| Ours, full softmax, T=1.0 | 2.53 [2.20, 2.80] | 3.53 [2.93, 4.07] | 1.40 [1.13, 1.67] | 2.49 [2.16, 2.80] | 0 |
| TinyStories-1M, T=1.0 | 2.93 [2.50, 3.42] | 3.60 [2.80, 4.27] | 1.67 [1.40, 2.00] | 2.69 [2.24, 3.11] | 1 |
| TinyStories-3M, T=1.0 | 3.47 [3.00, 3.93] | 4.00 [3.47, 4.47] | 2.33 [2.13, 2.60] | 3.27 [2.96, 3.56] | 0 |
| TinyStories-8M, T=1.0 | 4.27 [3.93, 4.60] | 4.47 [4.00, 4.87] | 3.07 [2.73, 3.40] | 3.93 [3.67, 4.18] | 0 |
| TinyStories-33M, T=1.0 | 4.73 [4.53, 4.93] | 4.80 [4.47, 5.00] | 3.93 [3.67, 4.20] | 4.49 [4.33, 4.64] | 0 |
| Ours, two-level, T=0.7 | 3.93 [3.53, 4.27] | 4.27 [3.73, 4.73] | 2.40 [2.13, 2.67] | 3.53 [3.40, 3.69] | 0 |
| Ours, full softmax, T=0.7 | 3.87 [3.60, 4.13] | 4.13 [3.67, 4.53] | 2.13 [2.00, 2.33] | 3.38 [3.20, 3.56] | 0 |
| TinyStories-1M, T=0.7 | 4.00 [3.67, 4.33] | 4.40 [4.00, 4.73] | 2.27 [2.07, 2.53] | 3.56 [3.36, 3.76] | 0 |
| TinyStories-3M, T=0.7 | 4.47 [4.13, 4.73] | 4.67 [4.20, 5.00] | 3.33 [3.13, 3.60] | 4.16 [3.98, 4.33] | 0 |
| TinyStories-8M, T=0.7 | 4.67 [4.33, 4.93] | 4.67 [4.33, 4.93] | 3.73 [3.47, 4.00] | 4.36 [4.11, 4.53] | 0 |
| TinyStories-33M, T=0.7 | 4.93 [4.80, 5.00] | 4.87 [4.67, 5.00] | 4.07 [3.60, 4.47] | 4.62 [4.42, 4.80] | 0 |
| Reference continuation (the validation story) | 4.87 [4.67, 5.00] | 5.00 [5.00, 5.00] | 5.00 [5.00, 5.00] | 4.96 [4.89, 5.00] | 0 |

### Table 3 (memorised, grader 2 (fresh instances)). Blind grades, prompts from stories that are in the train file ("memorised"): 15 prompts, means with 95% bootstrap intervals over prompts

| Source | grammar | prompt consistency | plot coherence | overall | empty continuations |
|---|---|---|---|---|---|
| Ours, two-level, T=1.0 | 2.53 [2.27, 2.80] | 3.53 [2.87, 4.20] | 1.73 [1.47, 1.93] | 2.60 [2.31, 2.89] | 0 |
| Ours, full softmax, T=1.0 | 2.53 [2.27, 2.80] | 3.33 [2.73, 3.93] | 1.67 [1.40, 1.87] | 2.51 [2.22, 2.80] | 0 |
| TinyStories-1M, T=1.0 | 3.00 [2.58, 3.47] | 3.13 [2.40, 3.80] | 1.87 [1.53, 2.20] | 2.62 [2.20, 3.04] | 1 |
| TinyStories-3M, T=1.0 | 3.60 [3.13, 4.07] | 3.93 [3.40, 4.47] | 2.40 [2.13, 2.67] | 3.31 [3.00, 3.62] | 0 |
| TinyStories-8M, T=1.0 | 4.33 [4.00, 4.67] | 4.27 [3.73, 4.73] | 3.07 [2.87, 3.27] | 3.89 [3.64, 4.11] | 0 |
| TinyStories-33M, T=1.0 | 4.73 [4.53, 4.93] | 4.80 [4.47, 5.00] | 3.73 [3.40, 4.07] | 4.42 [4.27, 4.58] | 0 |
| Ours, two-level, T=0.7 | 3.73 [3.27, 4.13] | 4.00 [3.47, 4.47] | 2.53 [2.27, 2.80] | 3.42 [3.20, 3.64] | 0 |
| Ours, full softmax, T=0.7 | 4.20 [3.87, 4.53] | 3.87 [3.40, 4.33] | 2.20 [2.00, 2.40] | 3.42 [3.20, 3.64] | 0 |
| TinyStories-1M, T=0.7 | 4.13 [3.80, 4.47] | 4.07 [3.53, 4.53] | 2.40 [2.13, 2.67] | 3.53 [3.27, 3.80] | 0 |
| TinyStories-3M, T=0.7 | 4.47 [4.13, 4.73] | 4.53 [4.07, 4.87] | 3.33 [3.13, 3.60] | 4.11 [3.96, 4.29] | 0 |
| TinyStories-8M, T=0.7 | 4.73 [4.47, 4.93] | 4.53 [4.20, 4.80] | 3.60 [3.33, 3.80] | 4.29 [4.11, 4.44] | 0 |
| TinyStories-33M, T=0.7 | 4.93 [4.80, 5.00] | 4.87 [4.67, 5.00] | 4.00 [3.67, 4.33] | 4.60 [4.44, 4.76] | 0 |
| Reference continuation (the validation story) | 4.87 [4.67, 5.00] | 5.00 [5.00, 5.00] | 4.93 [4.80, 5.00] | 4.93 [4.82, 5.00] | 0 |

### Table 3 (compact). Overall blind grade by prompt group, grader 1 / grader 2

| Source | clean (45 prompts) | strict (41 prompts) | memorised (15 prompts) | all (60 prompts) |
|---|---|---|---|---|
| Ours, two-level, T=1.0 | 2.44 / 2.52 | 2.37 / 2.47 | 2.64 / 2.60 | 2.49 / 2.54 |
| Ours, full softmax, T=1.0 | 2.55 / 2.63 | 2.50 / 2.58 | 2.49 / 2.51 | 2.53 / 2.60 |
| TinyStories-1M, T=1.0 | 2.82 / 2.87 | 2.78 / 2.85 | 2.69 / 2.62 | 2.79 / 2.81 |
| TinyStories-3M, T=1.0 | 3.57 / 3.50 | 3.56 / 3.47 | 3.27 / 3.31 | 3.49 / 3.45 |
| TinyStories-8M, T=1.0 | 4.02 / 3.93 | 3.99 / 3.91 | 3.93 / 3.89 | 4.00 / 3.92 |
| TinyStories-33M, T=1.0 | 4.34 / 4.26 | 4.33 / 4.25 | 4.49 / 4.42 | 4.38 / 4.30 |
| Ours, two-level, T=0.7 | 3.51 / 3.48 | 3.50 / 3.46 | 3.53 / 3.42 | 3.52 / 3.47 |
| Ours, full softmax, T=0.7 | 3.59 / 3.57 | 3.54 / 3.53 | 3.38 / 3.42 | 3.54 / 3.53 |
| TinyStories-1M, T=0.7 | 3.75 / 3.76 | 3.71 / 3.73 | 3.56 / 3.53 | 3.70 / 3.70 |
| TinyStories-3M, T=0.7 | 4.17 / 4.11 | 4.17 / 4.11 | 4.16 / 4.11 | 4.17 / 4.11 |
| TinyStories-8M, T=0.7 | 4.59 / 4.57 | 4.59 / 4.55 | 4.36 / 4.29 | 4.53 / 4.50 |
| TinyStories-33M, T=0.7 | 4.70 / 4.66 | 4.68 / 4.63 | 4.62 / 4.60 | 4.68 / 4.64 |
| Reference continuation (the validation story) | 4.93 / 4.92 | 4.93 / 4.91 | 4.96 / 4.93 | 4.94 / 4.92 |

### Table 4 (clean, grader 1). Two-level model against each other source, same prompt and temperature, prompts from CLEAN stories (headline) (45 prompts)

Win = higher G + C + P; a tie counts half in the win rate. Difference = two-level minus the other, overall grade (1-5). "both" pools the two temperatures (bootstrap over prompts).

| Two-level vs | T | wins / ties / losses | win rate [95%] | sign test p | mean difference [95%] |
|---|---|---|---|---|---|
| Ours, full softmax | 1.0 | 15 / 9 / 21 | 0.43 [0.31, 0.57] | 0.405 | -0.11 [-0.30, +0.07] |
| TinyStories-1M | 1.0 | 6 / 7 / 32 | 0.21 [0.11, 0.32] | 0.000 | -0.39 [-0.53, -0.24] |
| TinyStories-3M | 1.0 | 0 / 3 / 42 | 0.03 [0.00, 0.08] | 0.000 | -1.13 [-1.33, -0.94] |
| TinyStories-8M | 1.0 | 0 / 0 / 45 | 0.00 [0.00, 0.00] | 0.000 | -1.59 [-1.77, -1.39] |
| TinyStories-33M | 1.0 | 0 / 0 / 45 | 0.00 [0.00, 0.00] | 0.000 | -1.90 [-2.08, -1.73] |
| Reference continuation (the validation story) | 1.0 | 0 / 0 / 45 | 0.00 [0.00, 0.00] | 0.000 | -2.50 [-2.67, -2.33] |
| Ours, full softmax | 0.7 | 15 / 8 / 22 | 0.42 [0.29, 0.56] | 0.324 | -0.08 [-0.24, +0.09] |
| TinyStories-1M | 0.7 | 11 / 6 / 28 | 0.31 [0.19, 0.44] | 0.009 | -0.24 [-0.41, -0.06] |
| TinyStories-3M | 0.7 | 2 / 6 / 37 | 0.11 [0.04, 0.19] | 0.000 | -0.66 [-0.81, -0.50] |
| TinyStories-8M | 0.7 | 0 / 1 / 44 | 0.01 [0.00, 0.03] | 0.000 | -1.08 [-1.25, -0.91] |
| TinyStories-33M | 0.7 | 0 / 2 / 43 | 0.02 [0.00, 0.06] | 0.000 | -1.19 [-1.33, -1.03] |
| Reference continuation (the validation story) | 0.7 | 0 / 0 / 45 | 0.00 [0.00, 0.00] | 0.000 | -1.42 [-1.56, -1.28] |
| Ours, full softmax | both | 30 / 17 / 43 | 0.43 [0.33, 0.53] | 0.160 | -0.10 [-0.23, +0.04] |
| TinyStories-1M | both | 17 / 13 / 60 | 0.26 [0.18, 0.35] | 0.000 | -0.31 [-0.44, -0.19] |
| TinyStories-3M | both | 2 / 9 / 79 | 0.07 [0.03, 0.11] | 0.000 | -0.90 [-1.03, -0.77] |
| TinyStories-8M | both | 0 / 1 / 89 | 0.01 [0.00, 0.02] | 0.000 | -1.33 [-1.48, -1.18] |
| TinyStories-33M | both | 0 / 2 / 88 | 0.01 [0.00, 0.03] | 0.000 | -1.54 [-1.68, -1.40] |

### Table 4 (clean, grader 2). Two-level model against each other source, same prompt and temperature, prompts from CLEAN stories (headline) (45 prompts)

Win = higher G + C + P; a tie counts half in the win rate. Difference = two-level minus the other, overall grade (1-5). "both" pools the two temperatures (bootstrap over prompts).

| Two-level vs | T | wins / ties / losses | win rate [95%] | sign test p | mean difference [95%] |
|---|---|---|---|---|---|
| Ours, full softmax | 1.0 | 13 / 13 / 19 | 0.43 [0.31, 0.56] | 0.377 | -0.11 [-0.28, +0.07] |
| TinyStories-1M | 1.0 | 7 / 13 / 25 | 0.30 [0.19, 0.41] | 0.002 | -0.36 [-0.50, -0.21] |
| TinyStories-3M | 1.0 | 1 / 1 / 43 | 0.03 [0.00, 0.09] | 0.000 | -0.98 [-1.16, -0.81] |
| TinyStories-8M | 1.0 | 0 / 0 / 45 | 0.00 [0.00, 0.00] | 0.000 | -1.41 [-1.59, -1.24] |
| TinyStories-33M | 1.0 | 0 / 0 / 45 | 0.00 [0.00, 0.00] | 0.000 | -1.74 [-1.91, -1.57] |
| Reference continuation (the validation story) | 1.0 | 0 / 0 / 45 | 0.00 [0.00, 0.00] | 0.000 | -2.40 [-2.56, -2.24] |
| Ours, full softmax | 0.7 | 13 / 11 / 21 | 0.41 [0.29, 0.53] | 0.229 | -0.09 [-0.24, +0.07] |
| TinyStories-1M | 0.7 | 7 / 9 / 29 | 0.26 [0.16, 0.37] | 0.000 | -0.27 [-0.46, -0.09] |
| TinyStories-3M | 0.7 | 2 / 7 / 36 | 0.12 [0.06, 0.20] | 0.000 | -0.63 [-0.79, -0.48] |
| TinyStories-8M | 0.7 | 0 / 3 / 42 | 0.03 [0.00, 0.08] | 0.000 | -1.09 [-1.26, -0.92] |
| TinyStories-33M | 0.7 | 2 / 0 / 43 | 0.04 [0.00, 0.11] | 0.000 | -1.18 [-1.33, -1.01] |
| Reference continuation (the validation story) | 0.7 | 0 / 0 / 45 | 0.00 [0.00, 0.00] | 0.000 | -1.44 [-1.57, -1.30] |
| Ours, full softmax | both | 26 / 24 / 40 | 0.42 [0.33, 0.52] | 0.109 | -0.10 [-0.22, +0.03] |
| TinyStories-1M | both | 14 / 22 / 54 | 0.28 [0.19, 0.36] | 0.000 | -0.31 [-0.44, -0.19] |
| TinyStories-3M | both | 3 / 8 / 79 | 0.08 [0.04, 0.12] | 0.000 | -0.80 [-0.93, -0.68] |
| TinyStories-8M | both | 0 / 3 / 87 | 0.02 [0.00, 0.04] | 0.000 | -1.25 [-1.38, -1.12] |
| TinyStories-33M | both | 2 / 0 / 88 | 0.02 [0.00, 0.06] | 0.000 | -1.46 [-1.59, -1.33] |

### Table 4 (memorised, grader 1). Two-level model against each other source, same prompt and temperature, prompts from stories that are in the train file ("memorised") (15 prompts)

Win = higher G + C + P; a tie counts half in the win rate. Difference = two-level minus the other, overall grade (1-5). "both" pools the two temperatures (bootstrap over prompts).

| Two-level vs | T | wins / ties / losses | win rate [95%] | sign test p | mean difference [95%] |
|---|---|---|---|---|---|
| Ours, full softmax | 1.0 | 8 / 2 / 5 | 0.60 [0.37, 0.83] | 0.581 | +0.16 [-0.04, +0.36] |
| TinyStories-1M | 1.0 | 3 / 5 / 7 | 0.37 [0.17, 0.57] | 0.344 | -0.04 [-0.47, +0.44] |
| TinyStories-3M | 1.0 | 2 / 2 / 11 | 0.20 [0.03, 0.40] | 0.022 | -0.62 [-0.98, -0.24] |
| TinyStories-8M | 1.0 | 0 / 0 / 15 | 0.00 [0.00, 0.00] | 0.000 | -1.29 [-1.56, -1.07] |
| TinyStories-33M | 1.0 | 0 / 0 / 15 | 0.00 [0.00, 0.00] | 0.000 | -1.84 [-2.18, -1.53] |
| Reference continuation (the validation story) | 1.0 | 0 / 0 / 15 | 0.00 [0.00, 0.00] | 0.000 | -2.31 [-2.62, -2.00] |
| Ours, full softmax | 0.7 | 7 / 5 / 3 | 0.63 [0.43, 0.83] | 0.344 | +0.16 [-0.02, +0.36] |
| TinyStories-1M | 0.7 | 2 / 8 / 5 | 0.40 [0.23, 0.57] | 0.453 | -0.02 [-0.20, +0.20] |
| TinyStories-3M | 0.7 | 0 / 2 / 13 | 0.07 [0.00, 0.17] | 0.000 | -0.62 [-0.87, -0.40] |
| TinyStories-8M | 0.7 | 1 / 0 / 14 | 0.07 [0.00, 0.20] | 0.001 | -0.82 [-1.02, -0.60] |
| TinyStories-33M | 0.7 | 0 / 0 / 15 | 0.00 [0.00, 0.00] | 0.000 | -1.09 [-1.31, -0.87] |
| Reference continuation (the validation story) | 0.7 | 0 / 0 / 15 | 0.00 [0.00, 0.00] | 0.000 | -1.42 [-1.56, -1.29] |
| Ours, full softmax | both | 15 / 7 / 8 | 0.62 [0.43, 0.78] | 0.210 | +0.16 [+0.00, +0.31] |
| TinyStories-1M | both | 5 / 13 / 12 | 0.38 [0.25, 0.52] | 0.143 | -0.03 [-0.26, +0.21] |
| TinyStories-3M | both | 2 / 4 / 24 | 0.13 [0.03, 0.25] | 0.000 | -0.62 [-0.83, -0.39] |
| TinyStories-8M | both | 1 / 0 / 29 | 0.03 [0.00, 0.10] | 0.000 | -1.06 [-1.16, -0.94] |
| TinyStories-33M | both | 0 / 0 / 30 | 0.00 [0.00, 0.00] | 0.000 | -1.47 [-1.67, -1.28] |

### Table 4 (memorised, grader 2). Two-level model against each other source, same prompt and temperature, prompts from stories that are in the train file ("memorised") (15 prompts)

Win = higher G + C + P; a tie counts half in the win rate. Difference = two-level minus the other, overall grade (1-5). "both" pools the two temperatures (bootstrap over prompts).

| Two-level vs | T | wins / ties / losses | win rate [95%] | sign test p | mean difference [95%] |
|---|---|---|---|---|---|
| Ours, full softmax | 1.0 | 6 / 5 / 4 | 0.57 [0.37, 0.77] | 0.754 | +0.09 [-0.11, +0.29] |
| TinyStories-1M | 1.0 | 4 / 5 / 6 | 0.43 [0.23, 0.63] | 0.754 | -0.02 [-0.40, +0.44] |
| TinyStories-3M | 1.0 | 2 / 1 / 12 | 0.17 [0.00, 0.37] | 0.013 | -0.71 [-1.09, -0.33] |
| TinyStories-8M | 1.0 | 0 / 0 / 15 | 0.00 [0.00, 0.00] | 0.000 | -1.29 [-1.53, -1.07] |
| TinyStories-33M | 1.0 | 0 / 0 / 15 | 0.00 [0.00, 0.00] | 0.000 | -1.82 [-2.09, -1.56] |
| Reference continuation (the validation story) | 1.0 | 0 / 0 / 15 | 0.00 [0.00, 0.00] | 0.000 | -2.33 [-2.62, -2.04] |
| Ours, full softmax | 0.7 | 6 / 3 / 6 | 0.50 [0.27, 0.73] | 1.000 | -0.00 [-0.27, +0.29] |
| TinyStories-1M | 0.7 | 6 / 1 / 8 | 0.43 [0.20, 0.67] | 0.791 | -0.11 [-0.38, +0.16] |
| TinyStories-3M | 0.7 | 0 / 3 / 12 | 0.10 [0.00, 0.20] | 0.000 | -0.69 [-0.98, -0.42] |
| TinyStories-8M | 0.7 | 1 / 1 / 13 | 0.10 [0.00, 0.27] | 0.002 | -0.87 [-1.16, -0.58] |
| TinyStories-33M | 0.7 | 0 / 0 / 15 | 0.00 [0.00, 0.00] | 0.000 | -1.18 [-1.44, -0.91] |
| Reference continuation (the validation story) | 0.7 | 0 / 0 / 15 | 0.00 [0.00, 0.00] | 0.000 | -1.51 [-1.69, -1.33] |
| Ours, full softmax | both | 12 / 8 / 10 | 0.53 [0.37, 0.70] | 0.832 | +0.04 [-0.13, +0.23] |
| TinyStories-1M | both | 10 / 6 / 14 | 0.43 [0.28, 0.58] | 0.541 | -0.07 [-0.29, +0.20] |
| TinyStories-3M | both | 2 / 4 / 24 | 0.13 [0.03, 0.25] | 0.000 | -0.70 [-0.94, -0.44] |
| TinyStories-8M | both | 1 / 1 / 28 | 0.05 [0.00, 0.13] | 0.000 | -1.08 [-1.26, -0.91] |
| TinyStories-33M | both | 0 / 0 / 30 | 0.00 [0.00, 0.00] | 0.000 | -1.50 [-1.67, -1.33] |

### Table 4 (compact). Win rate of the two-level model against TinyStories-1M and -3M by prompt group (ties half; 95% bootstrap interval), grader 1 / grader 2

| Against | T | clean (45) | strict (41) | memorised (15) | all (60) |
|---|---|---|---|---|---|
| TinyStories-1M | 1.0 | 0.21 [0.11, 0.32] / 0.30 [0.19, 0.41] | 0.18 [0.09, 0.29] / 0.29 [0.18, 0.40] | 0.37 [0.17, 0.57] / 0.43 [0.23, 0.63] | 0.25 [0.16, 0.34] / 0.33 [0.24, 0.43] |
| TinyStories-1M | 0.7 | 0.31 [0.19, 0.44] / 0.26 [0.16, 0.37] | 0.33 [0.21, 0.46] / 0.26 [0.15, 0.38] | 0.40 [0.23, 0.57] / 0.43 [0.20, 0.67] | 0.33 [0.23, 0.44] / 0.30 [0.20, 0.41] |
| TinyStories-1M | both | 0.26 [0.18, 0.35] / 0.28 [0.19, 0.36] | 0.26 [0.16, 0.35] / 0.27 [0.20, 0.36] | 0.38 [0.25, 0.52] / 0.43 [0.28, 0.58] | 0.29 [0.22, 0.37] / 0.32 [0.24, 0.40] |
| TinyStories-3M | 1.0 | 0.03 [0.00, 0.08] / 0.03 [0.00, 0.09] | 0.02 [0.00, 0.06] / 0.02 [0.00, 0.07] | 0.20 [0.03, 0.40] / 0.17 [0.00, 0.37] | 0.07 [0.03, 0.13] / 0.07 [0.02, 0.13] |
| TinyStories-3M | 0.7 | 0.11 [0.04, 0.19] / 0.12 [0.06, 0.20] | 0.11 [0.04, 0.20] / 0.12 [0.05, 0.21] | 0.07 [0.00, 0.17] / 0.10 [0.00, 0.20] | 0.10 [0.04, 0.17] / 0.12 [0.06, 0.18] |
| TinyStories-3M | both | 0.07 [0.03, 0.11] / 0.08 [0.04, 0.12] | 0.07 [0.03, 0.11] / 0.07 [0.03, 0.12] | 0.13 [0.03, 0.25] / 0.13 [0.03, 0.25] | 0.09 [0.05, 0.13] / 0.09 [0.05, 0.14] |
| Ours, full softmax | 1.0 | 0.43 [0.31, 0.57] / 0.43 [0.31, 0.56] | 0.43 [0.29, 0.56] / 0.44 [0.32, 0.56] | 0.60 [0.37, 0.83] / 0.57 [0.37, 0.77] | 0.47 [0.36, 0.59] / 0.47 [0.36, 0.57] |
| Ours, full softmax | 0.7 | 0.42 [0.29, 0.56] / 0.41 [0.29, 0.53] | 0.45 [0.32, 0.59] / 0.43 [0.29, 0.56] | 0.63 [0.43, 0.83] / 0.50 [0.27, 0.73] | 0.47 [0.37, 0.58] / 0.43 [0.33, 0.54] |
| Ours, full softmax | both | 0.43 [0.33, 0.53] / 0.42 [0.33, 0.52] | 0.44 [0.34, 0.54] / 0.43 [0.34, 0.53] | 0.62 [0.43, 0.78] / 0.53 [0.37, 0.70] | 0.47 [0.39, 0.56] / 0.45 [0.37, 0.53] |

### Table 5. Agreement between the two graders (780 items)

| Criterion | Pearson | Spearman | exact agreement | within one point | quadratic-weighted kappa | mean grader 1 | mean grader 2 |
|---|---|---|---|---|---|---|---|
| G | 0.93 | 0.92 | 84% | 99.9% | 0.93 | 3.90 | 3.96 |
| C | 0.92 | 0.90 | 83% | 99.5% | 0.90 | 4.47 | 4.31 |
| P | 0.93 | 0.93 | 82% | 100.0% | 0.93 | 2.89 | 2.92 |
| overall | 0.96 | 0.97 | - | - | - | 3.75 | 3.73 |

Correlation of the 13 per-source mean grades between the graders: Pearson 0.999, Spearman 1.000.
Batches 12-15 (208 items; neither grader could have seen the other's grades): exact agreement G 84%, C 83%, P 85%; kappa 0.93 / 0.88 / 0.93. Batches 1-11 (572 items): 84%, 83%, 81%; kappa 0.93 / 0.90 / 0.93.

### Table 6a (clean). Automatic measures, prompts from CLEAN stories (headline): plausibility under strong published models (bits/byte of the continuations; 147 prompts)

| Source | under 28M, pooled [95%] | under 28M, mean of per-sample ratios | first 75 tokens (28M) | after token 75 (28M) | under 33M, pooled | bits charged for the ending (28M; mean / median over ended samples) |
|---|---|---|---|---|---|---|
| Ours, two-level, T=1.0 | 1.352 [1.320, 1.384] | 1.353 [1.320, 1.387] | 1.246 | 1.463 | 1.378 [1.344, 1.414] | 4.5 / 3.9 |
| Ours, full softmax, T=1.0 | 1.324 [1.292, 1.358] | 1.325 [1.292, 1.360] | 1.252 | 1.401 | 1.344 [1.309, 1.380] | 4.7 / 2.7 |
| TinyStories-1M, T=1.0 | 1.253 [1.226, 1.279] | 1.255 [1.228, 1.282] | 1.225 | 1.284 | 1.281 [1.253, 1.309] | 2.7 / 1.9 |
| TinyStories-3M, T=1.0 | 0.909 [0.882, 0.935] | 0.911 [0.882, 0.941] | 0.875 | 0.948 | 0.932 [0.902, 0.962] | 3.1 / 1.3 |
| TinyStories-8M, T=1.0 | 0.710 [0.682, 0.741] | 0.712 [0.684, 0.743] | 0.673 | 0.752 | 0.728 [0.695, 0.764] | 1.1 / 0.5 |
| TinyStories-33M, T=1.0 | 0.576 [0.547, 0.609] | 0.575 [0.546, 0.607] | 0.553 | 0.601 | 0.468 [0.441, 0.499] | 1.6 / 0.6 |
| Ours, two-level, T=0.7 | 0.818 [0.797, 0.839] | 0.819 [0.798, 0.842] | 0.768 | 0.871 | 0.827 [0.803, 0.852] | 3.6 / 1.4 |
| Ours, full softmax, T=0.7 | 0.829 [0.808, 0.850] | 0.829 [0.809, 0.852] | 0.778 | 0.882 | 0.837 [0.815, 0.862] | 3.4 / 1.9 |
| TinyStories-1M, T=0.7 | 0.787 [0.768, 0.806] | 0.803 [0.780, 0.828] | 0.767 | 0.812 | 0.792 [0.772, 0.811] | 3.4 / 2.3 |
| TinyStories-3M, T=0.7 | 0.557 [0.541, 0.574] | 0.559 [0.543, 0.577] | 0.544 | 0.572 | 0.565 [0.547, 0.583] | 2.4 / 1.5 |
| TinyStories-8M, T=0.7 | 0.401 [0.383, 0.421] | 0.405 [0.386, 0.426] | 0.398 | 0.405 | 0.409 [0.388, 0.434] | 0.7 / 0.3 |
| TinyStories-33M, T=0.7 | 0.349 [0.331, 0.370] | 0.354 [0.334, 0.375] | 0.338 | 0.362 | 0.290 [0.268, 0.315] | 0.9 / 0.4 |
| Reference continuation (the validation story) | 0.456 [0.432, 0.481] | 0.454 [0.431, 0.480] | 0.454 | 0.457 | 0.464 [0.439, 0.491] | 0.4 / 0.2 |

### Table 6b (clean). Automatic measures, prompts from CLEAN stories (headline): diversity, loops, length (147 prompts)

| Source | distinct-2 (per sample) | distinct-3 (per sample) | distinct-2 / -3 pooled | repeated 4-gram share | samples with a 4-gram 3 times (loop) | samples with any repeated 4-gram | own tokens before the end marker | ended within 150 tokens | GPT-2 tokens | words |
|---|---|---|---|---|---|---|---|---|---|---|
| Ours, two-level, T=1.0 | 0.946 [0.941, 0.951] | 0.992 [0.990, 0.994] | 0.570 / 0.870 | 0.001 [0.001, 0.002] | 0% [0, 0] | 10% [5, 16] | 141.9 [138.9, 144.6] | 26% [19, 33] | 143.2 | 116.5 |
| Ours, full softmax, T=1.0 | 0.944 [0.938, 0.950] | 0.990 [0.987, 0.992] | 0.568 / 0.870 | 0.002 [0.002, 0.004] | 0% [0, 0] | 17% [11, 23] | 138.2 [134.9, 141.6] | 35% [27, 43] | 140.0 | 113.6 |
| TinyStories-1M, T=1.0 | 0.943 [0.937, 0.948] | 0.990 [0.988, 0.992] | 0.577 / 0.880 | 0.002 [0.001, 0.003] | 2% [0, 5] | 15% [10, 21] | 139.6 [135.6, 143.1] | 34% [27, 41] | 135.7 | 110.2 |
| TinyStories-3M, T=1.0 | 0.931 [0.925, 0.937] | 0.987 [0.985, 0.990] | 0.559 / 0.866 | 0.003 [0.002, 0.004] | 0% [0, 0] | 22% [16, 29] | 136.1 [131.0, 140.5] | 33% [25, 40] | 132.2 | 107.8 |
| TinyStories-8M, T=1.0 | 0.918 [0.912, 0.924] | 0.981 [0.978, 0.984] | 0.549 / 0.859 | 0.005 [0.003, 0.006] | 1% [0, 3] | 31% [24, 39] | 142.0 [138.6, 144.8] | 27% [20, 35] | 138.1 | 113.0 |
| TinyStories-33M, T=1.0 | 0.913 [0.905, 0.920] | 0.978 [0.974, 0.981] | 0.556 / 0.858 | 0.006 [0.004, 0.008] | 3% [1, 5] | 33% [25, 40] | 142.6 [139.7, 145.1] | 25% [18, 33] | 138.5 | 111.5 |
| Ours, two-level, T=0.7 | 0.864 [0.856, 0.872] | 0.954 [0.948, 0.959] | 0.394 / 0.696 | 0.016 [0.013, 0.019] | 8% [4, 13] | 64% [56, 71] | 142.5 [139.9, 144.9] | 27% [20, 34] | 143.9 | 116.0 |
| Ours, full softmax, T=0.7 | 0.857 [0.847, 0.866] | 0.953 [0.947, 0.959] | 0.378 / 0.684 | 0.018 [0.014, 0.021] | 11% [6, 16] | 63% [56, 71] | 141.6 [139.0, 144.1] | 35% [27, 42] | 143.0 | 115.0 |
| TinyStories-1M, T=0.7 | 0.869 [0.858, 0.879] | 0.958 [0.952, 0.963] | 0.393 / 0.702 | 0.015 [0.012, 0.018] | 7% [3, 11] | 64% [56, 71] | 132.8 [128.1, 137.2] | 44% [36, 52] | 129.1 | 103.1 |
| TinyStories-3M, T=0.7 | 0.875 [0.866, 0.883] | 0.962 [0.956, 0.967] | 0.421 / 0.734 | 0.014 [0.011, 0.018] | 9% [5, 14] | 49% [41, 57] | 139.6 [136.0, 142.8] | 35% [27, 43] | 135.6 | 109.8 |
| TinyStories-8M, T=0.7 | 0.876 [0.868, 0.885] | 0.961 [0.955, 0.966] | 0.442 / 0.755 | 0.015 [0.011, 0.018] | 7% [3, 11] | 60% [52, 67] | 144.9 [142.2, 147.1] | 25% [18, 32] | 140.6 | 113.3 |
| TinyStories-33M, T=0.7 | 0.885 [0.876, 0.893] | 0.967 [0.962, 0.971] | 0.462 / 0.778 | 0.011 [0.009, 0.013] | 3% [1, 7] | 58% [50, 66] | 144.8 [142.1, 147.1] | 22% [15, 29] | 141.0 | 114.6 |
| Reference continuation (the validation story) | 0.912 [0.905, 0.919] | 0.979 [0.975, 0.983] | 0.551 / 0.860 | 0.005 [0.004, 0.007] | 3% [1, 5] | 30% [22, 37] | 143.2 [141.1, 145.3] | 33% [25, 40] | 142.6 | 116.4 |

### Table 6c (clean). Automatic measures, prompts from CLEAN stories (headline): share of the continuation's n-grams (8,192-token BPE) found verbatim in the index slice (first 200M train tokens; mean over samples), and non-words (147 prompts)

| Source | n = 4 | n = 6 | n = 8 | n = 12 | n = 16 | non-word rate (pooled) | samples with a non-word |
|---|---|---|---|---|---|---|---|
| Ours, two-level, T=1.0 | 0.784 [0.770, 0.795] | 0.375 | 0.139 | 0.030 | 0.015 [0.011, 0.020] | 0.51% [0.39, 0.63] | 42% [35, 50] |
| Ours, full softmax, T=1.0 | 0.694 [0.679, 0.710] | 0.312 | 0.120 | 0.029 | 0.015 [0.011, 0.020] | 0.54% [0.39, 0.70] | 39% [31, 47] |
| TinyStories-1M, T=1.0 | 0.689 [0.673, 0.705] | 0.299 | 0.109 | 0.023 | 0.012 [0.009, 0.016] | 0.28% [0.19, 0.37] | 24% [17, 31] |
| TinyStories-3M, T=1.0 | 0.768 [0.751, 0.783] | 0.397 | 0.171 | 0.037 | 0.018 [0.013, 0.023] | 0.15% [0.09, 0.21] | 15% [10, 21] |
| TinyStories-8M, T=1.0 | 0.801 [0.785, 0.816] | 0.442 | 0.201 | 0.052 | 0.024 [0.018, 0.031] | 0.13% [0.06, 0.20] | 10% [5, 14] |
| TinyStories-33M, T=1.0 | 0.828 [0.811, 0.842] | 0.492 | 0.247 | 0.072 | 0.033 [0.025, 0.041] | 0.15% [0.05, 0.27] | 9% [4, 14] |
| Ours, two-level, T=0.7 | 0.968 [0.963, 0.972] | 0.705 | 0.383 | 0.088 | 0.033 [0.026, 0.040] | 0.02% [0.00, 0.04] | 2% [0, 4] |
| Ours, full softmax, T=0.7 | 0.921 [0.913, 0.928] | 0.634 | 0.329 | 0.084 | 0.034 [0.026, 0.042] | 0.02% [0.01, 0.05] | 3% [1, 5] |
| TinyStories-1M, T=0.7 | 0.915 [0.907, 0.924] | 0.618 | 0.321 | 0.072 | 0.027 [0.020, 0.034] | 0.01% [0.00, 0.02] | 1% [0, 2] |
| TinyStories-3M, T=0.7 | 0.919 [0.911, 0.927] | 0.652 | 0.369 | 0.108 | 0.043 [0.033, 0.053] | 0.03% [0.01, 0.06] | 3% [1, 5] |
| TinyStories-8M, T=0.7 | 0.930 [0.921, 0.938] | 0.683 | 0.415 | 0.136 | 0.057 [0.045, 0.070] | 0.00% [0.00, 0.00] | 0% [0, 0] |
| TinyStories-33M, T=0.7 | 0.929 [0.920, 0.937] | 0.674 | 0.409 | 0.141 | 0.066 [0.051, 0.082] | 0.00% [0.00, 0.00] | 0% [0, 0] |
| Reference continuation (the validation story) | 0.852 [0.838, 0.865] | 0.523 | 0.271 | 0.088 | 0.046 [0.035, 0.057] | 0.01% [0.00, 0.02] | 1% [0, 2] |

Two-level sampler, Ours, two-level, T=1.0: 76.9% of the sampled tokens were head candidates found under a 3-token context, 9.9% under 2 tokens, 3.3% under 1 token, 0.00% unigram fill, **9.9% from the tail** after ESCAPE (20903 tokens; tail products per token 0.099).

Two-level sampler, Ours, two-level, T=0.7: 95.7% of the sampled tokens were head candidates found under a 3-token context, 1.9% under 2 tokens, 0.2% under 1 token, 0.00% unigram fill, **2.1% from the tail** after ESCAPE (20989 tokens; tail products per token 1.000).

### Table 6a (memorised). Automatic measures, prompts from stories that are in the train file ("memorised"): plausibility under strong published models (bits/byte of the continuations; 53 prompts)

| Source | under 28M, pooled [95%] | under 28M, mean of per-sample ratios | first 75 tokens (28M) | after token 75 (28M) | under 33M, pooled | bits charged for the ending (28M; mean / median over ended samples) |
|---|---|---|---|---|---|---|
| Ours, two-level, T=1.0 | 1.388 [1.337, 1.440] | 1.390 [1.337, 1.444] | 1.333 | 1.446 | 1.405 [1.350, 1.461] | 4.2 / 3.6 |
| Ours, full softmax, T=1.0 | 1.358 [1.307, 1.416] | 1.355 [1.304, 1.412] | 1.300 | 1.418 | 1.389 [1.333, 1.449] | 4.2 / 2.2 |
| TinyStories-1M, T=1.0 | 1.302 [1.258, 1.347] | 1.300 [1.256, 1.347] | 1.254 | 1.358 | 1.326 [1.278, 1.376] | 4.9 / 2.8 |
| TinyStories-3M, T=1.0 | 0.889 [0.849, 0.930] | 0.887 [0.846, 0.929] | 0.847 | 0.935 | 0.910 [0.865, 0.954] | 1.1 / 0.2 |
| TinyStories-8M, T=1.0 | 0.714 [0.669, 0.762] | 0.714 [0.667, 0.764] | 0.680 | 0.752 | 0.723 [0.674, 0.776] | 2.1 / 0.9 |
| TinyStories-33M, T=1.0 | 0.536 [0.489, 0.586] | 0.538 [0.490, 0.588] | 0.492 | 0.583 | 0.437 [0.387, 0.492] | 0.3 / 0.2 |
| Ours, two-level, T=0.7 | 0.822 [0.794, 0.850] | 0.825 [0.797, 0.852] | 0.812 | 0.833 | 0.835 [0.799, 0.870] | 3.0 / 1.3 |
| Ours, full softmax, T=0.7 | 0.851 [0.818, 0.884] | 0.851 [0.818, 0.883] | 0.784 | 0.926 | 0.861 [0.827, 0.895] | 3.8 / 2.5 |
| TinyStories-1M, T=0.7 | 0.825 [0.791, 0.859] | 0.825 [0.792, 0.859] | 0.823 | 0.827 | 0.833 [0.800, 0.867] | 2.8 / 1.7 |
| TinyStories-3M, T=0.7 | 0.571 [0.546, 0.598] | 0.573 [0.548, 0.598] | 0.553 | 0.593 | 0.578 [0.552, 0.606] | 2.1 / 1.4 |
| TinyStories-8M, T=0.7 | 0.389 [0.364, 0.416] | 0.390 [0.363, 0.420] | 0.367 | 0.412 | 0.402 [0.373, 0.436] | 1.3 / 0.5 |
| TinyStories-33M, T=0.7 | 0.338 [0.307, 0.371] | 0.340 [0.308, 0.373] | 0.329 | 0.349 | 0.281 [0.244, 0.325] | 1.2 / 0.1 |
| Reference continuation (the validation story) | 0.446 [0.390, 0.509] | 0.445 [0.388, 0.510] | 0.428 | 0.464 | 0.456 [0.390, 0.532] | 0.9 / 0.2 |

### Table 6b (memorised). Automatic measures, prompts from stories that are in the train file ("memorised"): diversity, loops, length (53 prompts)

| Source | distinct-2 (per sample) | distinct-3 (per sample) | distinct-2 / -3 pooled | repeated 4-gram share | samples with a 4-gram 3 times (loop) | samples with any repeated 4-gram | own tokens before the end marker | ended within 150 tokens | GPT-2 tokens | words |
|---|---|---|---|---|---|---|---|---|---|---|
| Ours, two-level, T=1.0 | 0.942 [0.934, 0.950] | 0.990 [0.986, 0.993] | 0.700 / 0.932 | 0.002 [0.001, 0.004] | 2% [0, 6] | 13% [6, 23] | 141.8 [137.4, 145.8] | 30% [19, 42] | 143.1 | 116.8 |
| Ours, full softmax, T=1.0 | 0.942 [0.932, 0.951] | 0.988 [0.984, 0.992] | 0.687 / 0.925 | 0.003 [0.001, 0.005] | 0% [0, 0] | 19% [9, 30] | 142.8 [138.5, 146.6] | 25% [13, 36] | 144.6 | 116.5 |
| TinyStories-1M, T=1.0 | 0.937 [0.924, 0.948] | 0.986 [0.980, 0.991] | 0.694 / 0.931 | 0.003 [0.001, 0.006] | 2% [0, 6] | 19% [9, 30] | 132.8 [122.5, 141.5] | 34% [21, 47] | 129.2 | 104.4 |
| TinyStories-3M, T=1.0 | 0.915 [0.904, 0.926] | 0.982 [0.976, 0.986] | 0.680 / 0.921 | 0.004 [0.002, 0.006] | 0% [0, 0] | 26% [15, 40] | 140.8 [135.6, 145.2] | 32% [21, 45] | 136.7 | 111.2 |
| TinyStories-8M, T=1.0 | 0.915 [0.903, 0.927] | 0.979 [0.973, 0.985] | 0.674 / 0.914 | 0.006 [0.003, 0.009] | 2% [0, 6] | 30% [19, 42] | 141.5 [135.6, 146.4] | 26% [15, 38] | 137.7 | 112.6 |
| TinyStories-33M, T=1.0 | 0.919 [0.907, 0.929] | 0.983 [0.978, 0.988] | 0.660 / 0.914 | 0.002 [0.001, 0.004] | 0% [0, 0] | 17% [8, 28] | 145.4 [142.3, 147.9] | 26% [15, 38] | 141.6 | 115.5 |
| Ours, two-level, T=0.7 | 0.859 [0.844, 0.874] | 0.950 [0.940, 0.960] | 0.528 / 0.800 | 0.021 [0.015, 0.028] | 11% [4, 21] | 66% [53, 79] | 143.1 [139.6, 146.3] | 32% [21, 45] | 144.2 | 115.1 |
| Ours, full softmax, T=0.7 | 0.869 [0.853, 0.883] | 0.960 [0.951, 0.969] | 0.529 / 0.805 | 0.013 [0.008, 0.018] | 8% [2, 15] | 53% [40, 66] | 138.5 [133.0, 143.8] | 36% [23, 47] | 139.4 | 110.9 |
| TinyStories-1M, T=0.7 | 0.852 [0.833, 0.870] | 0.949 [0.934, 0.961] | 0.528 / 0.814 | 0.023 [0.014, 0.034] | 17% [8, 28] | 60% [47, 74] | 136.2 [128.9, 142.3] | 45% [32, 58] | 132.5 | 107.5 |
| TinyStories-3M, T=0.7 | 0.862 [0.845, 0.877] | 0.952 [0.939, 0.963] | 0.562 / 0.834 | 0.019 [0.012, 0.027] | 8% [2, 15] | 68% [55, 81] | 139.0 [132.9, 143.7] | 34% [21, 49] | 135.1 | 109.0 |
| TinyStories-8M, T=0.7 | 0.877 [0.864, 0.890] | 0.961 [0.953, 0.969] | 0.585 / 0.854 | 0.012 [0.008, 0.016] | 2% [0, 6] | 57% [43, 70] | 144.8 [140.0, 148.5] | 19% [9, 30] | 141.1 | 113.9 |
| TinyStories-33M, T=0.7 | 0.878 [0.863, 0.893] | 0.963 [0.952, 0.972] | 0.582 / 0.847 | 0.015 [0.009, 0.021] | 11% [4, 21] | 43% [30, 57] | 143.6 [136.6, 148.4] | 13% [6, 23] | 139.7 | 112.6 |
| Reference continuation (the validation story) | 0.912 [0.902, 0.924] | 0.981 [0.977, 0.986] | 0.673 / 0.924 | 0.004 [0.002, 0.006] | 4% [0, 9] | 32% [21, 45] | 146.1 [143.3, 148.2] | 26% [15, 38] | 145.5 | 116.7 |

### Table 6c (memorised). Automatic measures, prompts from stories that are in the train file ("memorised"): share of the continuation's n-grams (8,192-token BPE) found verbatim in the index slice (first 200M train tokens; mean over samples), and non-words (53 prompts)

| Source | n = 4 | n = 6 | n = 8 | n = 12 | n = 16 | non-word rate (pooled) | samples with a non-word |
|---|---|---|---|---|---|---|---|
| Ours, two-level, T=1.0 | 0.783 [0.762, 0.803] | 0.345 | 0.122 | 0.027 | 0.016 [0.010, 0.022] | 0.55% [0.35, 0.77] | 40% [26, 53] |
| Ours, full softmax, T=1.0 | 0.703 [0.676, 0.726] | 0.323 | 0.115 | 0.025 | 0.013 [0.007, 0.020] | 0.49% [0.29, 0.72] | 36% [23, 49] |
| TinyStories-1M, T=1.0 | 0.698 [0.671, 0.723] | 0.304 | 0.111 | 0.024 | 0.013 [0.005, 0.023] | 0.42% [0.24, 0.59] | 32% [19, 45] |
| TinyStories-3M, T=1.0 | 0.782 [0.757, 0.806] | 0.410 | 0.183 | 0.047 | 0.020 [0.010, 0.032] | 0.14% [0.05, 0.22] | 15% [6, 25] |
| TinyStories-8M, T=1.0 | 0.808 [0.783, 0.832] | 0.463 | 0.234 | 0.069 | 0.027 [0.016, 0.038] | 0.15% [0.03, 0.30] | 11% [4, 21] |
| TinyStories-33M, T=1.0 | 0.852 [0.833, 0.871] | 0.514 | 0.260 | 0.083 | 0.042 [0.027, 0.059] | 0.02% [0.00, 0.05] | 2% [0, 6] |
| Ours, two-level, T=0.7 | 0.961 [0.955, 0.968] | 0.695 | 0.361 | 0.086 | 0.030 [0.021, 0.040] | 0.00% [0.00, 0.00] | 0% [0, 0] |
| Ours, full softmax, T=0.7 | 0.922 [0.910, 0.933] | 0.617 | 0.329 | 0.088 | 0.035 [0.022, 0.048] | 0.02% [0.00, 0.05] | 2% [0, 6] |
| TinyStories-1M, T=0.7 | 0.902 [0.886, 0.916] | 0.592 | 0.299 | 0.058 | 0.020 [0.012, 0.029] | 0.00% [0.00, 0.00] | 0% [0, 0] |
| TinyStories-3M, T=0.7 | 0.925 [0.910, 0.938] | 0.656 | 0.363 | 0.098 | 0.039 [0.027, 0.051] | 0.02% [0.00, 0.05] | 2% [0, 6] |
| TinyStories-8M, T=0.7 | 0.934 [0.921, 0.946] | 0.696 | 0.432 | 0.152 | 0.072 [0.047, 0.098] | 0.00% [0.00, 0.00] | 0% [0, 0] |
| TinyStories-33M, T=0.7 | 0.941 [0.925, 0.955] | 0.718 | 0.448 | 0.160 | 0.078 [0.054, 0.104] | 0.02% [0.00, 0.05] | 2% [0, 6] |
| Reference continuation (the validation story) | 0.930 [0.905, 0.952] | 0.754 | 0.608 | 0.499 | 0.466 [0.341, 0.589] | 0.02% [0.00, 0.05] | 2% [0, 6] |

Two-level sampler, Ours, two-level, T=1.0: 76.5% of the sampled tokens were head candidates found under a 3-token context, 10.0% under 2 tokens, 3.3% under 1 token, 0.00% unigram fill, **10.2% from the tail** after ESCAPE (7534 tokens; tail products per token 0.102).

Two-level sampler, Ours, two-level, T=0.7: 94.9% of the sampled tokens were head candidates found under a 3-token context, 2.3% under 2 tokens, 0.3% under 1 token, 0.00% unigram fill, **2.4% from the tail** after ESCAPE (7601 tokens; tail products per token 1.000).

### Table 6d. Paired differences in plausibility: bits/byte under TinyStories-28M, first source minus second, same prompts (pooled over the group; 95% bootstrap interval over prompts; negative = the first is more plausible)

| Difference | T | clean prompts | memorised prompts | clean, first 75 tokens | clean, after token 75 |
|---|---|---|---|---|---|
| Ours, two-level - Ours, full softmax | 1.0 | +0.028 [-0.013, +0.067] | +0.030 [-0.036, +0.093] | -0.006 [-0.047, +0.037] | +0.062 [+0.001, +0.120] |
| Ours, two-level - Ours, full softmax | 0.7 | -0.011 [-0.037, +0.015] | -0.029 [-0.063, +0.004] | -0.010 [-0.043, +0.021] | -0.012 [-0.044, +0.022] |
| Ours, two-level - TinyStories-1M | 1.0 | +0.099 [+0.062, +0.134] | +0.086 [+0.021, +0.152] | +0.022 [-0.024, +0.066] | +0.179 [+0.129, +0.229] |
| Ours, two-level - TinyStories-1M | 0.7 | +0.031 [+0.008, +0.053] | -0.002 [-0.037, +0.033] | +0.001 [-0.026, +0.028] | +0.059 [+0.025, +0.093] |
| Ours, full softmax - TinyStories-1M | 1.0 | +0.071 [+0.036, +0.107] | +0.057 [-0.010, +0.121] | +0.027 [-0.014, +0.069] | +0.117 [+0.067, +0.169] |
| Ours, full softmax - TinyStories-1M | 0.7 | +0.042 [+0.017, +0.066] | +0.026 [-0.014, +0.066] | +0.011 [-0.021, +0.044] | +0.071 [+0.035, +0.108] |
| Ours, two-level - TinyStories-3M | 1.0 | +0.443 [+0.409, +0.479] | +0.499 [+0.433, +0.565] | +0.371 [+0.328, +0.414] | +0.515 [+0.463, +0.565] |
| Ours, two-level - TinyStories-3M | 0.7 | +0.261 [+0.239, +0.283] | +0.251 [+0.217, +0.287] | +0.224 [+0.196, +0.255] | +0.299 [+0.270, +0.329] |

### Table 7 (sampled continuations; overlap_train). longest run of continuation tokens that occurs verbatim anywhere in the raw train stream

Tokens of the 8,192-token BPE. Cell: mean [95% bootstrap interval over prompts]; median / 90th percentile / maximum; share of samples with at least 32 tokens.

| Source | clean (147 prompts) | memorised (53 prompts) | memorised_copy_in_index (25 prompts) | memorised_only_outside_index (28 prompts) |
|---|---|---|---|---|
| Ours, two-level, T=1.0 | 11.4 [11.0, 11.8]; 11 / 15 / 25; 0% | 11.2 [10.6, 11.7]; 11 / 13 / 16; 0% | 11.2 [10.6, 11.9]; 11 / 13 / 14; 0% | 11.1 [10.4, 12.0]; 11 / 14 / 16; 0% |
| Ours, full softmax, T=1.0 | 11.1 [10.8, 11.5]; 10 / 15 / 23; 0% | 11.2 [10.7, 11.7]; 11 / 14 / 17; 0% | 10.8 [10.1, 11.4]; 11 / 13 / 14; 0% | 11.6 [10.8, 12.4]; 11 / 14 / 17; 0% |
| TinyStories-1M, T=1.0 | 10.7 [10.3, 11.0]; 11 / 13 / 18; 0% | 10.7 [9.9, 11.5]; 11 / 13 / 19; 0% | 10.6 [9.7, 11.5]; 11 / 13 / 15; 0% | 10.9 [9.7, 12.0]; 11 / 13 / 19; 0% |
| TinyStories-3M, T=1.0 | 12.1 [11.7, 12.6]; 12 / 16 / 27; 0% | 13.0 [12.2, 13.9]; 12 / 17 / 24; 0% | 12.5 [11.2, 14.0]; 11 / 17 / 24; 0% | 13.4 [12.4, 14.6]; 13 / 17 / 20; 0% |
| TinyStories-8M, T=1.0 | 13.4 [12.9, 14.0]; 13 / 17 / 24; 0% | 13.8 [12.9, 14.8]; 13 / 18 / 26; 0% | 13.1 [11.7, 14.6]; 12 / 19 / 21; 0% | 14.4 [13.3, 15.8]; 14 / 18 / 26; 0% |
| TinyStories-33M, T=1.0 | 14.3 [13.6, 15.0]; 13 / 20 / 32; 1% | 14.7 [13.6, 16.0]; 14 / 20 / 32; 2% | 14.7 [13.0, 16.7]; 14 / 19 / 32; 4% | 14.8 [13.3, 16.4]; 14 / 21 / 24; 0% |
| Ours, two-level, T=0.7 | 15.1 [14.6, 15.6]; 15 / 20 / 24; 0% | 15.1 [14.4, 15.7]; 15 / 19 / 21; 0% | 15.0 [14.0, 15.9]; 15 / 18 / 20; 0% | 15.1 [14.2, 16.1]; 14 / 19 / 21; 0% |
| Ours, full softmax, T=0.7 | 14.9 [14.3, 15.4]; 14 / 19 / 25; 0% | 14.7 [13.9, 15.5]; 14 / 19 / 27; 0% | 14.3 [13.4, 15.2]; 14 / 17 / 19; 0% | 15.0 [13.8, 16.4]; 14 / 19 / 27; 0% |
| TinyStories-1M, T=0.7 | 14.2 [13.8, 14.7]; 14 / 18 / 24; 0% | 13.6 [12.9, 14.3]; 13 / 17 / 21; 0% | 12.5 [11.7, 13.3]; 12 / 15 / 16; 0% | 14.6 [13.6, 15.6]; 14 / 18 / 21; 0% |
| TinyStories-3M, T=0.7 | 15.6 [15.0, 16.2]; 15 / 20 / 27; 0% | 15.6 [14.7, 16.6]; 15 / 19 / 29; 0% | 15.2 [14.0, 16.5]; 14 / 18 / 26; 0% | 16.0 [14.8, 17.5]; 16 / 19 / 29; 0% |
| TinyStories-8M, T=0.7 | 17.4 [16.6, 18.2]; 16 / 25 / 35; 1% | 18.1 [16.6, 19.8]; 17 / 23 / 45; 4% | 19.3 [17.4, 21.6]; 17 / 27 / 36; 4% | 16.9 [14.9, 19.5]; 16 / 21 / 45; 4% |
| TinyStories-33M, T=0.7 | 17.9 [17.0, 18.8]; 16 / 25 / 43; 4% | 18.7 [16.8, 21.0]; 17 / 31 / 51; 11% | 18.4 [16.0, 21.2]; 17 / 28 / 34; 8% | 18.9 [15.9, 22.5]; 17 / 33 / 51; 14% |
| Reference continuation (the validation story) | 15.3 [14.5, 16.1]; 14 / 21 / 35; 3% | 123.5 [113.4, 132.7]; 145 / 151 / 159; 100% | 124.3 [109.5, 137.8]; 146 / 151 / 159; 100% | 122.7 [108.1, 135.5]; 144 / 151 / 155; 100% |

### Table 7 (sampled continuations; follow_train). number of leading continuation tokens for which prompt + continuation is verbatim in the train stream

Tokens of the 8,192-token BPE. Cell: mean [95% bootstrap interval over prompts]; median / 90th percentile / maximum; share of samples with at least 32 tokens.

| Source | clean (147 prompts) | memorised (53 prompts) | memorised_copy_in_index (25 prompts) | memorised_only_outside_index (28 prompts) |
|---|---|---|---|---|
| Ours, two-level, T=1.0 | 2.8 [2.2, 3.4]; 2 / 9 / 17; 0% | 3.3 [2.5, 4.3]; 2 / 8 / 16; 0% | 3.6 [2.6, 4.7]; 3 / 7 / 9; 0% | 3.1 [1.8, 4.7]; 1 / 8 / 16; 0% |
| Ours, full softmax, T=1.0 | 2.7 [2.1, 3.3]; 1 / 8 / 21; 0% | 2.7 [2.0, 3.7]; 2 / 6 / 17; 0% | 2.9 [1.9, 3.9]; 3 / 7 / 10; 0% | 2.6 [1.5, 4.1]; 2 / 5 / 17; 0% |
| TinyStories-1M, T=1.0 | 2.2 [1.7, 2.8]; 1 / 6 / 16; 0% | 2.2 [1.5, 3.0]; 1 / 7 / 11; 0% | 1.6 [0.9, 2.6]; 1 / 4 / 9; 0% | 2.7 [1.6, 3.9]; 1 / 8 / 11; 0% |
| TinyStories-3M, T=1.0 | 3.1 [2.3, 3.8]; 1 / 9 / 23; 0% | 2.7 [2.0, 3.5]; 2 / 8 / 11; 0% | 2.7 [1.7, 3.8]; 2 / 6 / 11; 0% | 2.8 [1.7, 3.9]; 2 / 8 / 9; 0% |
| TinyStories-8M, T=1.0 | 3.4 [2.6, 4.1]; 1 / 12 / 24; 0% | 3.7 [2.6, 5.0]; 2 / 9 / 17; 0% | 3.2 [2.1, 4.4]; 3 / 6 / 14; 0% | 4.1 [2.3, 6.2]; 2 / 13 / 17; 0% |
| TinyStories-33M, T=1.0 | 4.3 [3.3, 5.2]; 2 / 14 / 25; 0% | 5.0 [3.7, 6.4]; 3 / 12 / 18; 0% | 5.4 [3.7, 7.2]; 3 / 12 / 14; 0% | 4.6 [2.8, 6.6]; 3 / 13 / 18; 0% |
| Ours, two-level, T=0.7 | 4.0 [3.1, 4.9]; 2 / 12 / 22; 0% | 4.3 [3.1, 5.7]; 3 / 9 / 21; 0% | 4.6 [3.2, 6.2]; 4 / 9 / 15; 0% | 4.1 [2.4, 5.9]; 2 / 9 / 21; 0% |
| Ours, full softmax, T=0.7 | 4.6 [3.6, 5.6]; 2 / 16 / 24; 0% | 4.8 [3.5, 6.3]; 4 / 10 / 27; 0% | 5.0 [3.5, 6.6]; 4 / 9 / 17; 0% | 4.6 [2.6, 7.1]; 2 / 10 / 27; 0% |
| TinyStories-1M, T=0.7 | 3.6 [2.8, 4.5]; 2 / 10 / 24; 0% | 3.2 [2.4, 4.1]; 3 / 7 / 12; 0% | 3.0 [2.3, 3.7]; 3 / 5 / 7; 0% | 3.4 [2.1, 4.9]; 2 / 10 / 12; 0% |
| TinyStories-3M, T=0.7 | 5.1 [4.0, 6.2]; 2 / 18 / 27; 0% | 4.7 [3.6, 6.0]; 4 / 12 / 18; 0% | 4.6 [3.3, 6.1]; 4 / 9 / 17; 0% | 4.8 [2.9, 6.8]; 3 / 14 / 18; 0% |
| TinyStories-8M, T=0.7 | 6.0 [4.8, 7.3]; 3 / 19 / 33; 1% | 5.8 [4.3, 7.6]; 4 / 15 / 26; 0% | 6.3 [4.3, 8.7]; 4 / 15 / 21; 0% | 5.4 [3.3, 7.8]; 4 / 13 / 26; 0% |
| TinyStories-33M, T=0.7 | 6.8 [5.3, 8.3]; 3 / 22 / 36; 3% | 8.0 [5.6, 10.8]; 4 / 22 / 37; 8% | 7.9 [5.0, 11.3]; 4 / 19 / 32; 4% | 8.0 [4.5, 12.1]; 4 / 25 / 37; 11% |
| Reference continuation (the validation story) | 5.5 [4.4, 6.6]; 3 / 17 / 28; 0% | 120.6 [108.8, 131.3]; 145 / 151 / 159; 92% | 122.7 [106.3, 137.4]; 146 / 151 / 159; 96% | 118.8 [101.1, 134.1]; 144 / 151 / 155; 89% |

### Table 7 (sampled continuations; source_prefix). number of leading continuation tokens equal to the prompt's own validation story

Tokens of the 8,192-token BPE. Cell: mean [95% bootstrap interval over prompts]; median / 90th percentile / maximum; share of samples with at least 32 tokens.

| Source | clean (147 prompts) | memorised (53 prompts) | memorised_copy_in_index (25 prompts) | memorised_only_outside_index (28 prompts) |
|---|---|---|---|---|
| Ours, two-level, T=1.0 | 1.0 [0.8, 1.2]; 1 / 3 / 7; 0% | 1.2 [0.8, 1.6]; 1 / 3 / 8; 0% | 1.0 [0.6, 1.6]; 1 / 3 / 4; 0% | 1.3 [0.7, 2.0]; 1 / 3 / 8; 0% |
| Ours, full softmax, T=1.0 | 1.0 [0.8, 1.2]; 1 / 3 / 8; 0% | 1.0 [0.7, 1.4]; 1 / 3 / 6; 0% | 1.2 [0.6, 1.8]; 1 / 4 / 6; 0% | 0.9 [0.6, 1.2]; 1 / 2 / 3; 0% |
| TinyStories-1M, T=1.0 | 0.8 [0.7, 1.0]; 0 / 3 / 7; 0% | 0.9 [0.6, 1.2]; 1 / 3 / 4; 0% | 0.5 [0.2, 0.8]; 0 / 2 / 2; 0% | 1.2 [0.8, 1.8]; 1 / 3 / 4; 0% |
| TinyStories-3M, T=1.0 | 1.1 [0.9, 1.3]; 1 / 3 / 7; 0% | 1.2 [0.8, 1.6]; 1 / 3 / 6; 0% | 1.2 [0.7, 1.8]; 1 / 3 / 6; 0% | 1.1 [0.6, 1.6]; 1 / 3 / 4; 0% |
| TinyStories-8M, T=1.0 | 1.2 [1.0, 1.4]; 1 / 3 / 7; 0% | 1.2 [0.8, 1.6]; 1 / 4 / 4; 0% | 1.1 [0.6, 1.6]; 1 / 3 / 4; 0% | 1.3 [0.8, 1.8]; 1 / 4 / 4; 0% |
| TinyStories-33M, T=1.0 | 1.3 [1.0, 1.5]; 1 / 3 / 11; 0% | 1.5 [1.1, 2.0]; 1 / 4 / 10; 0% | 1.6 [0.9, 2.5]; 1 / 4 / 10; 0% | 1.4 [0.9, 1.9]; 1 / 4 / 4; 0% |
| Ours, two-level, T=0.7 | 1.2 [1.0, 1.5]; 1 / 4 / 7; 0% | 1.3 [0.9, 1.8]; 1 / 4 / 6; 0% | 1.5 [0.8, 2.2]; 1 / 4 / 6; 0% | 1.2 [0.8, 1.8]; 1 / 3 / 4; 0% |
| Ours, full softmax, T=0.7 | 1.3 [1.0, 1.6]; 1 / 4 / 9; 0% | 1.3 [0.9, 1.8]; 1 / 4 / 8; 0% | 1.3 [0.7, 2.1]; 1 / 3 / 8; 0% | 1.4 [0.9, 2.0]; 1 / 4 / 4; 0% |
| TinyStories-1M, T=0.7 | 1.0 [0.8, 1.3]; 0 / 4 / 6; 0% | 1.1 [0.8, 1.5]; 1 / 3 / 4; 0% | 0.8 [0.4, 1.3]; 1 / 2 / 4; 0% | 1.4 [0.8, 1.9]; 1 / 3 / 4; 0% |
| TinyStories-3M, T=0.7 | 1.3 [1.0, 1.6]; 1 / 4 / 9; 0% | 1.2 [0.9, 1.6]; 1 / 3 / 4; 0% | 1.2 [0.7, 1.6]; 1 / 3 / 4; 0% | 1.3 [0.8, 1.9]; 1 / 3 / 4; 0% |
| TinyStories-8M, T=0.7 | 1.3 [1.1, 1.6]; 1 / 4 / 13; 0% | 1.6 [1.1, 2.1]; 1 / 4 / 9; 0% | 1.7 [0.9, 2.7]; 1 / 4 / 9; 0% | 1.5 [0.9, 2.0]; 1 / 4 / 4; 0% |
| TinyStories-33M, T=0.7 | 1.7 [1.4, 2.2]; 1 / 4 / 20; 0% | 1.8 [1.3, 2.4]; 1 / 4 / 9; 0% | 1.9 [1.1, 2.9]; 1 / 4 / 9; 0% | 1.8 [1.1, 2.4]; 1 / 4 / 7; 0% |
| Reference continuation (the validation story) | 140.9 [138.7, 143.1]; 146 / 150 / 174; 100% | 142.9 [140.1, 145.5]; 146 / 151 / 159; 100% | 144.3 [139.5, 147.9]; 147 / 151 / 159; 100% | 141.7 [137.9, 145.2]; 146 / 151 / 155; 100% |

### Table 7 (sampled continuations; index slice). The same inside the index slice only (train tokens 0-200M): mean longest overlap / mean follow length

| Source | clean | memorised | memorised_copy_in_index | memorised_only_outside_index |
|---|---|---|---|---|
| Ours, two-level, T=1.0 | 11.0 / 2.6 | 10.8 / 3.0 | 11.0 / 3.5 | 10.7 / 2.5 |
| Ours, full softmax, T=1.0 | 10.8 / 2.6 | 10.9 / 2.4 | 10.4 / 2.6 | 11.2 / 2.2 |
| TinyStories-1M, T=1.0 | 10.3 / 2.2 | 10.5 / 1.8 | 10.4 / 1.4 | 10.5 / 2.2 |
| TinyStories-3M, T=1.0 | 11.7 / 2.9 | 12.6 / 2.5 | 12.2 / 2.6 | 12.9 / 2.4 |
| TinyStories-8M, T=1.0 | 12.9 / 3.2 | 13.4 / 3.3 | 12.9 / 3.0 | 13.9 / 3.6 |
| TinyStories-33M, T=1.0 | 13.7 / 3.9 | 14.3 / 4.1 | 14.2 / 4.7 | 14.3 / 3.6 |
| Ours, two-level, T=0.7 | 14.7 / 3.8 | 14.5 / 3.8 | 14.4 / 4.2 | 14.6 / 3.4 |
| Ours, full softmax, T=0.7 | 14.4 / 4.3 | 14.3 / 4.2 | 14.0 / 4.4 | 14.6 / 4.1 |
| TinyStories-1M, T=0.7 | 13.7 / 3.4 | 13.0 / 2.7 | 11.9 / 2.4 | 13.9 / 3.0 |
| TinyStories-3M, T=0.7 | 15.0 / 4.7 | 15.0 / 4.4 | 15.0 / 4.5 | 14.9 / 4.2 |
| TinyStories-8M, T=0.7 | 16.4 / 5.5 | 16.8 / 5.4 | 18.3 / 6.0 | 15.5 / 4.8 |
| TinyStories-33M, T=0.7 | 17.0 / 5.9 | 17.6 / 7.0 | 17.6 / 7.8 | 17.6 / 6.3 |
| Reference continuation (the validation story) | 14.4 / 5.1 | 66.6 / 60.1 | 124.3 / 122.7 | 15.1 / 4.2 |

### Table 7 (greedy continuations, temperature 0; overlap_train). longest run of continuation tokens that occurs verbatim anywhere in the raw train stream

Tokens of the 8,192-token BPE. Cell: mean [95% bootstrap interval over prompts]; median / 90th percentile / maximum; share of samples with at least 32 tokens.

| Source | clean (147 prompts) | memorised (53 prompts) | memorised_copy_in_index (25 prompts) | memorised_only_outside_index (28 prompts) |
|---|---|---|---|---|
| Ours, two-level, T=0.0 | 18.9 [18.3, 19.6]; 18 / 23 / 29; 0% | 18.6 [17.7, 19.6]; 18 / 23 / 29; 0% | 19.4 [18.1, 20.8]; 19 / 23 / 29; 0% | 17.9 [16.7, 19.1]; 18 / 23 / 24; 0% |
| Ours, full softmax, T=0.0 | 17.9 [17.4, 18.4]; 18 / 22 / 30; 0% | 18.0 [17.1, 19.0]; 18 / 23 / 27; 0% | 17.5 [16.2, 19.0]; 17 / 23 / 27; 0% | 18.5 [17.4, 19.7]; 18 / 23 / 25; 0% |
| TinyStories-1M, T=0.0 | 17.0 [16.4, 17.5]; 17 / 21 / 27; 0% | 16.5 [15.2, 18.0]; 16 / 22 / 40; 2% | 15.5 [13.4, 17.4]; 16 / 21 / 23; 0% | 17.4 [15.6, 19.7]; 17 / 22 / 40; 4% |
| TinyStories-3M, T=0.0 | 18.3 [17.6, 18.9]; 18 / 24 / 31; 0% | 20.7 [19.3, 22.5]; 19 / 29 / 43; 4% | 21.4 [19.0, 24.2]; 20 / 30 / 43; 8% | 20.1 [18.5, 22.0]; 18 / 28 / 31; 0% |
| TinyStories-8M, T=0.0 | 21.6 [20.5, 22.6]; 20 / 28 / 45; 8% | 23.3 [21.5, 25.4]; 22 / 34 / 38; 17% | 23.0 [20.2, 26.1]; 22 / 36 / 38; 16% | 23.6 [21.2, 26.1]; 22 / 33 / 34; 18% |
| TinyStories-33M, T=0.0 | 21.0 [20.1, 22.0]; 20 / 26 / 45; 7% | 23.8 [21.4, 26.6]; 22 / 36 / 56; 15% | 25.6 [21.1, 30.8]; 22 / 46 / 56; 24% | 22.2 [20.0, 24.6]; 22 / 31 / 36; 7% |
| Reference continuation (the validation story) | 15.3 [14.5, 16.1]; 14 / 21 / 35; 3% | 123.5 [113.4, 132.7]; 145 / 151 / 159; 100% | 124.3 [109.5, 137.8]; 146 / 151 / 159; 100% | 122.7 [108.1, 135.5]; 144 / 151 / 155; 100% |

### Table 7 (greedy continuations, temperature 0; follow_train). number of leading continuation tokens for which prompt + continuation is verbatim in the train stream

Tokens of the 8,192-token BPE. Cell: mean [95% bootstrap interval over prompts]; median / 90th percentile / maximum; share of samples with at least 32 tokens.

| Source | clean (147 prompts) | memorised (53 prompts) | memorised_copy_in_index (25 prompts) | memorised_only_outside_index (28 prompts) |
|---|---|---|---|---|
| Ours, two-level, T=0.0 | 6.0 [4.9, 7.2]; 3 / 18 / 21; 0% | 7.0 [5.3, 9.0]; 5 / 18 / 22; 0% | 7.8 [5.3, 10.5]; 6 / 18 / 22; 0% | 6.3 [3.9, 8.8]; 2 / 18 / 18; 0% |
| Ours, full softmax, T=0.0 | 6.0 [4.8, 7.1]; 3 / 17 / 26; 0% | 6.4 [4.7, 8.2]; 4 / 17 / 24; 0% | 5.8 [3.9, 8.1]; 5 / 11 / 22; 0% | 6.9 [4.4, 9.8]; 4 / 17 / 24; 0% |
| TinyStories-1M, T=0.0 | 5.2 [4.2, 6.3]; 3 / 17 / 20; 0% | 4.5 [3.3, 6.0]; 3 / 10 / 20; 0% | 3.5 [2.5, 4.5]; 3 / 8 / 9; 0% | 5.4 [3.3, 7.8]; 2 / 17 / 20; 0% |
| TinyStories-3M, T=0.0 | 6.4 [5.1, 7.6]; 3 / 18 / 30; 0% | 7.8 [5.7, 10.3]; 5 / 18 / 43; 2% | 8.1 [5.0, 12.0]; 7 / 19 / 43; 4% | 7.5 [4.7, 10.7]; 4 / 18 / 30; 0% |
| TinyStories-8M, T=0.0 | 9.3 [7.5, 11.1]; 4 / 28 / 34; 3% | 9.6 [7.1, 12.5]; 7 / 28 / 36; 8% | 9.4 [6.4, 12.8]; 7 / 18 / 36; 4% | 9.9 [5.9, 14.4]; 4 / 30 / 34; 11% |
| TinyStories-33M, T=0.0 | 8.0 [6.6, 9.5]; 4 / 20 / 36; 1% | 10.0 [7.5, 12.8]; 7 / 20 / 43; 6% | 10.7 [7.1, 14.8]; 8 / 21 / 43; 8% | 9.4 [6.1, 13.1]; 4 / 20 / 36; 4% |
| Reference continuation (the validation story) | 5.5 [4.4, 6.6]; 3 / 17 / 28; 0% | 120.6 [108.8, 131.3]; 145 / 151 / 159; 92% | 122.7 [106.3, 137.4]; 146 / 151 / 159; 96% | 118.8 [101.1, 134.1]; 144 / 151 / 155; 89% |

### Table 7 (greedy continuations, temperature 0; source_prefix). number of leading continuation tokens equal to the prompt's own validation story

Tokens of the 8,192-token BPE. Cell: mean [95% bootstrap interval over prompts]; median / 90th percentile / maximum; share of samples with at least 32 tokens.

| Source | clean (147 prompts) | memorised (53 prompts) | memorised_copy_in_index (25 prompts) | memorised_only_outside_index (28 prompts) |
|---|---|---|---|---|
| Ours, two-level, T=0.0 | 1.7 [1.4, 2.0]; 1 / 4 / 13; 0% | 1.6 [1.1, 2.1]; 1 / 4 / 8; 0% | 1.5 [0.8, 2.4]; 1 / 4 / 8; 0% | 1.6 [1.1, 2.1]; 1 / 4 / 4; 0% |
| Ours, full softmax, T=0.0 | 1.6 [1.3, 1.9]; 1 / 4 / 9; 0% | 1.8 [1.3, 2.4]; 1 / 4 / 9; 0% | 1.6 [0.9, 2.5]; 1 / 4 / 8; 0% | 2.0 [1.3, 2.8]; 1 / 4 / 9; 0% |
| TinyStories-1M, T=0.0 | 1.5 [1.2, 1.8]; 1 / 4 / 8; 0% | 1.2 [0.9, 1.6]; 1 / 4 / 4; 0% | 0.8 [0.4, 1.1]; 1 / 2 / 4; 0% | 1.6 [1.1, 2.2]; 1 / 4 / 4; 0% |
| TinyStories-3M, T=0.0 | 1.7 [1.4, 2.1]; 1 / 4 / 13; 0% | 1.8 [1.3, 2.3]; 1 / 4 / 8; 0% | 1.5 [0.8, 2.2]; 1 / 4 / 7; 0% | 2.0 [1.3, 2.8]; 1 / 4 / 8; 0% |
| TinyStories-8M, T=0.0 | 1.9 [1.5, 2.2]; 1 / 4 / 13; 0% | 2.0 [1.4, 2.6]; 1 / 4 / 11; 0% | 1.8 [1.0, 2.9]; 1 / 4 / 11; 0% | 2.1 [1.5, 2.9]; 2 / 4 / 8; 0% |
| TinyStories-33M, T=0.0 | 2.1 [1.7, 2.7]; 1 / 4 / 28; 0% | 2.4 [1.8, 3.1]; 1 / 5 / 11; 0% | 2.3 [1.3, 3.4]; 1 / 5 / 11; 0% | 2.5 [1.7, 3.5]; 2 / 4 / 10; 0% |
| Reference continuation (the validation story) | 140.9 [138.7, 143.1]; 146 / 150 / 174; 100% | 142.9 [140.1, 145.5]; 146 / 151 / 159; 100% | 144.3 [139.5, 147.9]; 147 / 151 / 159; 100% | 141.7 [137.9, 145.2]; 146 / 151 / 155; 100% |

### Table 7 (greedy continuations, temperature 0; index slice). The same inside the index slice only (train tokens 0-200M): mean longest overlap / mean follow length

| Source | clean | memorised | memorised_copy_in_index | memorised_only_outside_index |
|---|---|---|---|---|
| Ours, two-level, T=0.0 | 18.1 / 5.8 | 18.0 / 6.3 | 18.9 / 6.8 | 17.2 / 5.9 |
| Ours, full softmax, T=0.0 | 17.1 / 5.6 | 17.3 / 5.5 | 16.7 / 5.2 | 17.9 / 5.7 |
| TinyStories-1M, T=0.0 | 16.5 / 5.0 | 16.1 / 4.0 | 15.2 / 3.2 | 16.9 / 4.7 |
| TinyStories-3M, T=0.0 | 17.8 / 6.2 | 20.0 / 7.1 | 20.6 / 7.9 | 19.5 / 6.5 |
| TinyStories-8M, T=0.0 | 20.1 / 8.3 | 21.9 / 8.4 | 21.2 / 8.4 | 22.5 / 8.3 |
| TinyStories-33M, T=0.0 | 19.2 / 7.2 | 22.0 / 8.6 | 23.6 / 9.8 | 20.6 / 7.5 |
| Reference continuation (the validation story) | 14.4 / 5.1 | 66.6 / 60.1 | 124.3 / 122.7 | 15.1 / 4.2 |

### Table 8a (clean). Appendix, truncated samplers (NOT the models' own distributions), prompts from clean stories: plausibility under strong published models (bits/byte of the continuations; 147 prompts)

| Source | under 28M, pooled [95%] | under 28M, mean of per-sample ratios | first 75 tokens (28M) | after token 75 (28M) | under 33M, pooled | bits charged for the ending (28M; mean / median over ended samples) |
|---|---|---|---|---|---|---|
| Ours, two-level, head-only sampler, T=1.0 | 1.073 [1.050, 1.097] | 1.074 [1.050, 1.098] | 1.038 | 1.108 | 1.087 [1.061, 1.114] | 3.4 / 1.9 |
| Ours, two-level, head-only sampler, T=0.7 | 0.793 [0.775, 0.811] | 0.794 [0.776, 0.812] | 0.738 | 0.850 | 0.796 [0.777, 0.815] | 2.3 / 0.8 |
| TinyStories-1M, top-64, T=1.0 | 1.108 [1.083, 1.134] | 1.110 [1.084, 1.138] | 1.076 | 1.146 | 1.131 [1.103, 1.160] | 3.4 / 2.9 |
| TinyStories-1M, top-64, T=0.7 | 0.770 [0.750, 0.789] | 0.788 [0.762, 0.816] | 0.749 | 0.794 | 0.775 [0.755, 0.795] | 2.3 / 1.6 |
| TinyStories-3M, top-64, T=1.0 | 0.832 [0.811, 0.853] | 0.835 [0.814, 0.856] | 0.815 | 0.852 | 0.848 [0.825, 0.872] | 2.4 / 0.8 |
| TinyStories-3M, top-64, T=0.7 | 0.551 [0.534, 0.570] | 0.557 [0.539, 0.576] | 0.543 | 0.561 | 0.555 [0.536, 0.576] | 1.5 / 0.5 |

### Table 8b (clean). Appendix, truncated samplers (NOT the models' own distributions), prompts from clean stories: diversity, loops, length (147 prompts)

| Source | distinct-2 (per sample) | distinct-3 (per sample) | distinct-2 / -3 pooled | repeated 4-gram share | samples with a 4-gram 3 times (loop) | samples with any repeated 4-gram | own tokens before the end marker | ended within 150 tokens | GPT-2 tokens | words |
|---|---|---|---|---|---|---|---|---|---|---|
| Ours, two-level, head-only sampler, T=1.0 | 0.930 [0.924, 0.937] | 0.985 [0.981, 0.988] | 0.479 / 0.810 | 0.003 [0.002, 0.005] | 2% [0, 5] | 18% [12, 24] | 141.7 [138.5, 144.5] | 27% [20, 34] | 142.7 | 117.5 |
| Ours, two-level, head-only sampler, T=0.7 | 0.872 [0.863, 0.880] | 0.959 [0.954, 0.964] | 0.367 / 0.671 | 0.014 [0.012, 0.017] | 7% [3, 12] | 59% [50, 67] | 142.6 [139.7, 145.1] | 27% [20, 35] | 144.0 | 116.8 |
| TinyStories-1M, top-64, T=1.0 | 0.933 [0.927, 0.939] | 0.988 [0.986, 0.990] | 0.523 / 0.847 | 0.001 [0.001, 0.002] | 1% [0, 3] | 12% [7, 18] | 132.8 [127.9, 137.4] | 41% [33, 49] | 129.4 | 106.1 |
| TinyStories-1M, top-64, T=0.7 | 0.870 [0.859, 0.880] | 0.960 [0.954, 0.966] | 0.391 / 0.702 | 0.013 [0.010, 0.017] | 5% [2, 10] | 50% [42, 59] | 135.4 [130.0, 140.0] | 36% [29, 44] | 131.6 | 105.4 |
| TinyStories-3M, top-64, T=1.0 | 0.917 [0.910, 0.924] | 0.982 [0.979, 0.985] | 0.528 / 0.842 | 0.005 [0.003, 0.006] | 3% [1, 5] | 24% [18, 31] | 141.1 [137.7, 144.1] | 29% [22, 37] | 137.3 | 112.6 |
| TinyStories-3M, top-64, T=0.7 | 0.871 [0.862, 0.880] | 0.962 [0.957, 0.967] | 0.425 / 0.741 | 0.013 [0.010, 0.016] | 6% [3, 10] | 51% [43, 59] | 139.3 [135.7, 142.6] | 38% [31, 46] | 135.1 | 109.3 |

### Table 8c (clean). Appendix, truncated samplers (NOT the models' own distributions), prompts from clean stories: share of the continuation's n-grams (8,192-token BPE) found verbatim in the index slice (first 200M train tokens; mean over samples), and non-words (147 prompts)

| Source | n = 4 | n = 6 | n = 8 | n = 12 | n = 16 | non-word rate (pooled) | samples with a non-word |
|---|---|---|---|---|---|---|---|
| Ours, two-level, head-only sampler, T=1.0 | 0.941 [0.935, 0.946] | 0.535 | 0.204 | 0.035 | 0.017 [0.012, 0.021] | 0.03% [0.01, 0.06] | 4% [1, 7] |
| Ours, two-level, head-only sampler, T=0.7 | 0.987 [0.985, 0.989] | 0.756 | 0.417 | 0.096 | 0.034 [0.027, 0.042] | 0.01% [0.00, 0.02] | 1% [0, 2] |
| TinyStories-1M, top-64, T=1.0 | 0.780 [0.768, 0.792] | 0.376 | 0.140 | 0.025 | 0.013 [0.010, 0.017] | 0.14% [0.08, 0.21] | 13% [8, 18] |
| TinyStories-1M, top-64, T=0.7 | 0.925 [0.917, 0.932] | 0.633 | 0.323 | 0.072 | 0.026 [0.019, 0.034] | 0.01% [0.00, 0.03] | 1% [0, 3] |
| TinyStories-3M, top-64, T=1.0 | 0.808 [0.796, 0.821] | 0.431 | 0.183 | 0.041 | 0.019 [0.014, 0.024] | 0.06% [0.02, 0.11] | 5% [2, 10] |
| TinyStories-3M, top-64, T=0.7 | 0.918 [0.909, 0.928] | 0.647 | 0.360 | 0.103 | 0.042 [0.032, 0.052] | 0.03% [0.00, 0.08] | 1% [0, 3] |

Two-level sampler, Ours, two-level, head-only sampler, T=1.0: 94.3% of the sampled tokens were head candidates found under a 3-token context, 5.0% under 2 tokens, 0.7% under 1 token, 0.00% unigram fill, **0.0% from the tail** after ESCAPE (20873 tokens; tail products per token 0.000).

Two-level sampler, Ours, two-level, head-only sampler, T=0.7: 98.7% of the sampled tokens were head candidates found under a 3-token context, 1.2% under 2 tokens, 0.1% under 1 token, 0.00% unigram fill, **0.0% from the tail** after ESCAPE (20995 tokens; tail products per token 0.000).

### Table 8d. Appendix, truncated samplers, paired differences in plausibility: bits/byte under TinyStories-28M, first source minus second, same prompts (pooled over the group; 95% bootstrap interval over prompts; negative = the first is more plausible)

| Difference | T | clean prompts | memorised prompts | clean, first 75 tokens | clean, after token 75 |
|---|---|---|---|---|---|
| Ours, two-level, head-only sampler - TinyStories-1M, top-64 | 1.0 | -0.035 [-0.066, -0.005] | -0.069 [-0.122, -0.018] | -0.038 [-0.075, -0.000] | -0.038 [-0.081, +0.006] |
| Ours, two-level, head-only sampler - TinyStories-1M, top-64 | 0.7 | +0.023 [+0.003, +0.044] | +0.023 [-0.011, +0.058] | -0.011 [-0.039, +0.020] | +0.057 [+0.025, +0.090] |
| Ours, two-level, head-only sampler - TinyStories-3M, top-64 | 1.0 | +0.240 [+0.212, +0.270] | +0.250 [+0.205, +0.293] | +0.223 [+0.187, +0.259] | +0.256 [+0.215, +0.298] |
| Ours, two-level, head-only sampler - TinyStories-3M, top-64 | 0.7 | +0.242 [+0.218, +0.264] | +0.251 [+0.217, +0.288] | +0.195 [+0.167, +0.225] | +0.290 [+0.256, +0.324] |

### Table 8e (clean). Appendix, truncated samplers: blind grades by fresh model instances only (same rubric and procedure; separate batches from the audit proper), 45 prompts

| Source | grammar | prompt consistency | plot coherence | overall | empty continuations |
|---|---|---|---|---|---|
| Ours, two-level, head-only sampler, T=1.0 | 3.42 [3.20, 3.64] | 3.84 [3.49, 4.18] | 2.09 [2.00, 2.20] | 3.12 [2.97, 3.27] | 0 |
| TinyStories-1M, top-64, T=1.0 | 3.31 [3.09, 3.53] | 4.07 [3.78, 4.33] | 2.16 [2.04, 2.29] | 3.18 [3.04, 3.31] | 0 |
| TinyStories-3M, top-64, T=1.0 | 3.84 [3.60, 4.09] | 4.47 [4.22, 4.69] | 2.84 [2.67, 3.04] | 3.72 [3.57, 3.86] | 0 |
| Ours, two-level, head-only sampler, T=0.7 | 4.36 [4.16, 4.56] | 4.11 [3.80, 4.40] | 2.60 [2.44, 2.76] | 3.69 [3.53, 3.84] | 0 |
| TinyStories-1M, top-64, T=0.7 | 4.44 [4.24, 4.62] | 4.47 [4.24, 4.69] | 2.64 [2.49, 2.80] | 3.85 [3.73, 3.97] | 0 |
| TinyStories-3M, top-64, T=0.7 | 4.42 [4.24, 4.58] | 4.64 [4.40, 4.84] | 3.31 [3.16, 3.49] | 4.13 [4.01, 4.24] | 0 |

| Head-only two-level sampler vs | T | wins / ties / losses | win rate [95%] | sign test p | mean difference [95%] |
|---|---|---|---|---|---|
| TinyStories-1M, top-64 | 1.0 | 13 / 11 / 21 | 0.41 [0.29, 0.53] | 0.229 | -0.06 [-0.22, +0.10] |
| TinyStories-1M, top-64 | 0.7 | 9 / 15 / 21 | 0.37 [0.26, 0.48] | 0.043 | -0.16 [-0.30, -0.02] |
| TinyStories-1M, top-64 | both | 22 / 26 / 42 | 0.39 [0.29, 0.48] | 0.017 | -0.11 [-0.23, +0.01] |
| TinyStories-3M, top-64 | 1.0 | 3 / 6 / 36 | 0.13 [0.06, 0.22] | 0.000 | -0.60 [-0.78, -0.44] |
| TinyStories-3M, top-64 | 0.7 | 7 / 6 / 32 | 0.22 [0.12, 0.33] | 0.000 | -0.44 [-0.60, -0.28] |
| TinyStories-3M, top-64 | both | 10 / 12 / 68 | 0.18 [0.11, 0.24] | 0.000 | -0.52 [-0.66, -0.39] |

### Table 8e (memorised). Appendix, truncated samplers: blind grades by fresh model instances only (same rubric and procedure; separate batches from the audit proper), 15 prompts

| Source | grammar | prompt consistency | plot coherence | overall | empty continuations |
|---|---|---|---|---|---|
| Ours, two-level, head-only sampler, T=1.0 | 3.33 [3.00, 3.60] | 4.07 [3.73, 4.40] | 2.00 [2.00, 2.00] | 3.13 [3.02, 3.24] | 0 |
| TinyStories-1M, top-64, T=1.0 | 3.21 [2.93, 3.50] | 3.53 [2.93, 4.13] | 2.00 [1.80, 2.20] | 2.87 [2.53, 3.13] | 1 |
| TinyStories-3M, top-64, T=1.0 | 4.20 [3.80, 4.60] | 4.40 [4.07, 4.67] | 3.00 [2.73, 3.27] | 3.87 [3.62, 4.09] | 0 |
| Ours, two-level, head-only sampler, T=0.7 | 4.27 [3.93, 4.60] | 4.07 [3.60, 4.53] | 2.47 [2.20, 2.73] | 3.60 [3.36, 3.84] | 0 |
| TinyStories-1M, top-64, T=0.7 | 4.47 [4.07, 4.80] | 4.33 [3.93, 4.73] | 2.73 [2.47, 2.93] | 3.84 [3.62, 4.07] | 0 |
| TinyStories-3M, top-64, T=0.7 | 4.53 [4.27, 4.80] | 4.40 [3.87, 4.80] | 3.40 [3.13, 3.67] | 4.11 [3.91, 4.31] | 0 |

| Head-only two-level sampler vs | T | wins / ties / losses | win rate [95%] | sign test p | mean difference [95%] |
|---|---|---|---|---|---|
| TinyStories-1M, top-64 | 1.0 | 8 / 2 / 5 | 0.60 [0.37, 0.83] | 0.581 | +0.27 [-0.00, +0.56] |
| TinyStories-1M, top-64 | 0.7 | 2 / 6 / 7 | 0.33 [0.17, 0.50] | 0.180 | -0.24 [-0.56, +0.04] |
| TinyStories-1M, top-64 | both | 10 / 8 / 12 | 0.47 [0.30, 0.63] | 0.832 | +0.01 [-0.21, +0.24] |
| TinyStories-3M, top-64 | 1.0 | 1 / 2 / 12 | 0.13 [0.00, 0.30] | 0.003 | -0.73 [-1.00, -0.44] |
| TinyStories-3M, top-64 | 0.7 | 0 / 3 / 12 | 0.10 [0.00, 0.20] | 0.000 | -0.51 [-0.73, -0.29] |
| TinyStories-3M, top-64 | both | 1 / 5 / 24 | 0.12 [0.03, 0.22] | 0.000 | -0.62 [-0.78, -0.47] |

### Table 9 (clean). Where the samples lose plausibility: bits per GPT-2 token under TinyStories-28M by position in the continuation (147 prompts)

Last three columns: the 20 tokens before and after the text position at which our models' 128-token window drops the prompt (about 114 new tokens; our models: where it happened; the other sources: the same text position, as control), samples long enough only.

| Source | tokens 0-24 | tokens 25-49 | tokens 50-74 | tokens 75-99 | tokens 100-124 | tokens 125-149 | 20 before the slide | 20 after | after minus before [95%] (samples) |
|---|---|---|---|---|---|---|---|---|---|
| Ours, two-level, T=1.0 | 4.73 | 4.97 | 5.53 | 5.88 | 5.79 | 6.07 | 5.49 | 6.07 | +0.58 [+0.14, +1.05] (116) |
| Ours, full softmax, T=1.0 | 4.56 | 5.35 | 5.23 | 5.64 | 5.62 | 5.92 | 5.63 | 5.83 | +0.20 [-0.17, +0.58] (107) |
| TinyStories-1M, T=1.0 | 4.60 | 5.00 | 5.16 | 5.24 | 5.28 | 5.36 | 5.23 | 5.42 | +0.19 [-0.17, +0.58] (107) |
| TinyStories-3M, T=1.0 | 3.39 | 3.57 | 3.63 | 3.68 | 3.85 | 4.19 | 3.90 | 4.15 | +0.26 [-0.06, +0.57] (106) |
| TinyStories-8M, T=1.0 | 2.60 | 2.74 | 2.84 | 3.02 | 3.10 | 3.07 | 3.01 | 3.07 | +0.06 [-0.23, +0.35] (117) |
| TinyStories-33M, T=1.0 | 2.11 | 2.15 | 2.36 | 2.34 | 2.40 | 2.48 | 2.30 | 2.47 | +0.16 [-0.09, +0.41] (113) |
| Ours, two-level, T=0.7 | 2.62 | 3.04 | 3.29 | 3.30 | 3.32 | 3.26 | 3.24 | 3.27 | +0.02 [-0.22, +0.27] (117) |
| Ours, full softmax, T=0.7 | 2.55 | 3.10 | 3.32 | 3.29 | 3.42 | 3.42 | 3.43 | 3.35 | -0.09 [-0.33, +0.14] (116) |
| TinyStories-1M, T=0.7 | 2.73 | 3.00 | 3.05 | 3.22 | 3.09 | 3.04 | 3.10 | 3.21 | +0.11 [-0.18, +0.41] (90) |
| TinyStories-3M, T=0.7 | 2.06 | 2.11 | 2.17 | 2.17 | 2.25 | 2.28 | 2.22 | 2.28 | +0.06 [-0.12, +0.26] (106) |
| TinyStories-8M, T=0.7 | 1.57 | 1.57 | 1.53 | 1.54 | 1.59 | 1.60 | 1.56 | 1.57 | +0.01 [-0.15, +0.17] (123) |
| TinyStories-33M, T=0.7 | 1.37 | 1.27 | 1.37 | 1.40 | 1.43 | 1.49 | 1.35 | 1.51 | +0.15 [+0.02, +0.28] (123) |
| Reference continuation (the validation story) | 1.88 | 1.77 | 1.88 | 1.91 | 1.82 | 1.87 | 1.82 | 1.96 | +0.14 [-0.04, +0.32] (120) |

### Table 9 (memorised). Where the samples lose plausibility: bits per GPT-2 token under TinyStories-28M by position in the continuation (53 prompts)

Last three columns: the 20 tokens before and after the text position at which our models' 128-token window drops the prompt (about 114 new tokens; our models: where it happened; the other sources: the same text position, as control), samples long enough only.

| Source | tokens 0-24 | tokens 25-49 | tokens 50-74 | tokens 75-99 | tokens 100-124 | tokens 125-149 | 20 before the slide | 20 after | after minus before [95%] (samples) |
|---|---|---|---|---|---|---|---|---|---|
| Ours, two-level, T=1.0 | 4.98 | 5.33 | 5.92 | 5.71 | 5.96 | 5.76 | 6.12 | 5.77 | -0.34 [-1.01, +0.31] (43) |
| Ours, full softmax, T=1.0 | 4.88 | 5.19 | 5.46 | 5.67 | 5.83 | 5.57 | 5.69 | 5.94 | +0.25 [-0.32, +0.86] (43) |
| TinyStories-1M, T=1.0 | 4.83 | 5.03 | 5.18 | 5.49 | 5.60 | 5.06 | 5.68 | 5.25 | -0.43 [-1.11, +0.24] (38) |
| TinyStories-3M, T=1.0 | 3.30 | 3.39 | 3.48 | 3.58 | 3.94 | 3.82 | 3.94 | 3.69 | -0.25 [-0.90, +0.36] (40) |
| TinyStories-8M, T=1.0 | 2.66 | 2.59 | 2.94 | 3.11 | 3.04 | 3.18 | 3.07 | 2.74 | -0.33 [-0.85, +0.21] (43) |
| TinyStories-33M, T=1.0 | 2.01 | 1.94 | 2.04 | 2.36 | 2.21 | 2.45 | 2.16 | 2.44 | +0.28 [-0.07, +0.62] (44) |
| Ours, two-level, T=0.7 | 2.81 | 3.25 | 3.21 | 3.23 | 3.05 | 3.20 | 3.17 | 3.06 | -0.11 [-0.46, +0.26] (44) |
| Ours, full softmax, T=0.7 | 2.73 | 3.00 | 3.30 | 3.57 | 3.23 | 3.60 | 3.23 | 3.55 | +0.32 [-0.15, +0.77] (39) |
| TinyStories-1M, T=0.7 | 3.08 | 3.17 | 3.30 | 2.96 | 3.34 | 3.47 | 3.24 | 3.73 | +0.49 [-0.04, +0.99] (34) |
| TinyStories-3M, T=0.7 | 2.05 | 2.14 | 2.23 | 2.21 | 2.29 | 2.33 | 2.31 | 2.18 | -0.13 [-0.48, +0.22] (37) |
| TinyStories-8M, T=0.7 | 1.47 | 1.31 | 1.51 | 1.59 | 1.65 | 1.56 | 1.72 | 1.63 | -0.10 [-0.37, +0.19] (46) |
| TinyStories-33M, T=0.7 | 1.28 | 1.21 | 1.35 | 1.31 | 1.40 | 1.33 | 1.32 | 1.27 | -0.05 [-0.27, +0.16] (45) |
| Reference continuation (the validation story) | 1.72 | 1.71 | 1.66 | 1.78 | 1.83 | 1.88 | 1.83 | 1.96 | +0.13 [-0.13, +0.45] (45) |

### Table 10. Do the automatic plausibility measure and the blind grades agree? Spearman correlation between a sample's bits/byte under TinyStories-28M and its overall blind grade (graded model samples, 60 prompts)

| Samples | n | grader 1 | grader 2 |
|---|---|---|---|
| all models, T=1.0 | 359 | -0.88 | -0.87 |
| Ours, two-level, T=1.0 | 60 | -0.56 | -0.49 |
| Ours, full softmax, T=1.0 | 60 | -0.55 | -0.58 |
| TinyStories-1M, T=1.0 | 59 | -0.67 | -0.64 |
| TinyStories-3M, T=1.0 | 60 | -0.78 | -0.74 |
| TinyStories-8M, T=1.0 | 60 | -0.69 | -0.69 |
| TinyStories-33M, T=1.0 | 60 | -0.58 | -0.55 |
| all models, T=0.7 | 360 | -0.84 | -0.83 |
| Ours, two-level, T=0.7 | 60 | -0.49 | -0.49 |
| Ours, full softmax, T=0.7 | 60 | -0.47 | -0.55 |
| TinyStories-1M, T=0.7 | 60 | -0.57 | -0.59 |
| TinyStories-3M, T=0.7 | 60 | -0.42 | -0.32 |
| TinyStories-8M, T=0.7 | 60 | -0.61 | -0.62 |
| TinyStories-33M, T=0.7 | 60 | -0.42 | -0.53 |

Two-level model, T=1.0 (60 graded samples): mean share of tokens drawn from the tail 10.1%; Spearman of that share with the overall grade -0.46 (grader 2: -0.45), with the grammar grade -0.53 (-0.47).

Two-level model, T=0.7 (60 graded samples): mean share of tokens drawn from the tail 2.2%; Spearman of that share with the overall grade -0.28 (grader 2: -0.29), with the grammar grade -0.23 (-0.22).

