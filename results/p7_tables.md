Prompt subsets, target 28M: clean 300 prompts / 37,679 tokens, memorised 200 prompts / 25,067 tokens, strict 140 prompts / 17,256 tokens, all 500 prompts / 62,746 tokens; own-output documents: 51,456
Prompt subsets, target 8M: clean 300 prompts / 37,653 tokens, memorised 200 prompts / 25,239 tokens, strict 153 prompts / 19,125 tokens, all 500 prompts / 62,892 tokens; own-output documents: 16,384
Prompt subsets, target 3M: clean 300 prompts / 37,692 tokens, memorised 200 prompts / 25,311 tokens, strict 153 prompts / 18,909 tokens, all 500 prompts / 63,003 tokens; own-output documents: 16,384

### Tokens per target weight pass, draft length k = 16, CLEAN prompts (headline)

| Drafter | target 28M | 95% CI | target 8M | 95% CI | target 3M | 95% CI | 28M: mean accepted L | 28M: passes accepting nothing |
|---|---|---|---|---|---|---|---|---|
| none (plain greedy) | 1.00 | 1.00–1.00 | 1.00 | 1.00–1.00 | 1.00 | 1.00–1.00 | 0.00 | 100% |
| (a) prompt lookup (context) | 1.06 | 1.06–1.07 | 1.09 | 1.09–1.10 | 1.12 | 1.11–1.13 | 0.06 | 96% |
| (b) human text, 1e6 tokens | 1.73 | 1.71–1.76 | 1.77 | 1.75–1.79 | 1.86 | 1.83–1.88 | 0.73 | 57% |
| (b) human text, 1e7 tokens | 1.93 | 1.90–1.96 | 1.97 | 1.94–2.00 | 2.01 | 1.97–2.04 | 0.93 | 51% |
| (b) human text, 1e8 tokens | 2.22 | 2.17–2.27 | 2.14 | 2.10–2.18 | 2.14 | 2.10–2.18 | 1.22 | 46% |
| (b) human text, whole train file (4.64e8 tokens) | 2.35 | 2.29–2.41 | 2.26 | 2.22–2.31 | 2.20 | 2.16–2.23 | 1.35 | 44% |
| (a+b) human text (whole file) + context | 2.35 | 2.29–2.41 | 2.27 | 2.22–2.31 | 2.22 | 2.18–2.25 | 1.36 | 44% |
| (c) target's own outputs, first 16,384 prompts (when more exist) | 3.67 | 3.36–4.03 | — | — | — | — | 2.67 | 47% |
| (c) target's own outputs, all prompts generated (28M: 51,456; 8M, 3M: 16,384) | 4.31 | 3.93–4.75 | 4.15 | 3.80–4.53 | 4.75 | 4.37–5.19 | 3.31 | 42% |
| (a+c) own outputs + context | 4.34 | 3.96–4.78 | 4.17 | 3.82–4.56 | 4.89 | 4.50–5.35 | 3.34 | 42% |
| (a+b+c) own outputs + human text + context | 4.30 | 3.93–4.73 | 4.10 | 3.76–4.49 | 4.55 | 4.19–4.97 | 3.30 | 41% |
| (d) tiny two-level model | 2.85 | 2.80–2.90 | 3.07 | 3.03–3.12 | 3.76 | 3.66–3.87 | 1.85 | 36% |
| (d) tiny model, head-only drafts | 2.84 | 2.79–2.89 | 3.05 | 3.00–3.09 | 3.73 | 3.62–3.83 | 1.84 | 36% |
| (e) tiny model trained for agreement (16,384 documents) | 4.67 | 4.36–5.03 | 5.44 | 5.09–5.81 | 6.47 | 6.09–6.91 | 3.67 | 30% |
| (e+) the same, trained on 51,456 documents (28M only) | 4.99 | 4.65–5.35 | — | — | — | — | 3.99 | 29% |
| (f) own outputs + context if match order >= n0, else (d) (n0 = 10/10/10) | 5.13 | 4.72–5.60 | 5.22 | 4.84–5.66 | 5.89 | 5.48–6.39 | 4.13 | 31% |
| (f) context if match order >= n0, else (e) (n0 = 5/8/10) | 4.68 | 4.37–5.04 | 5.44 | 5.09–5.82 | 6.48 | 6.11–6.93 | 3.68 | 30% |
| (f) own outputs + context if >= n0, else (e) (n0 = 12/16/16) | 5.51 | 5.10–6.00 | 5.93 | 5.52–6.42 | 6.91 | 6.47–7.43 | 4.52 | 28% |
| (f) own + human + context if >= n0, else (e) (n0 = 16/16/16) | 5.45 | 5.04–5.93 | 5.85 | 5.45–6.33 | 6.80 | 6.36–7.29 | 4.46 | 28% |
| (f) own outputs + context if >= n0, else (e+) (n0 = 16/-/-) | 5.66 | 5.23–6.13 | — | — | — | — | 4.66 | 28% |
| 2 drafts per pass: (d) and its second choice | 3.28 | 3.23–3.34 | 3.53 | 3.48–3.57 | 4.26 | 4.16–4.37 | 2.29 | 22% |
| 2 drafts per pass: (e) and its second choice | 5.21 | 4.88–5.56 | 6.04 | 5.68–6.43 | 7.14 | 6.75–7.59 | 4.21 | 18% |
| 2 drafts per pass: own outputs + context, (e) | 6.15 | 5.68–6.68 | 6.51 | 6.07–7.03 | 7.66 | 7.17–8.18 | 5.15 | 22% |
| 3 drafts per pass: own outputs + context, (e) x2 | 6.62 | 6.14–7.16 | 7.01 | 6.57–7.52 | 8.21 | 7.72–8.74 | 5.62 | 14% |
| 3 drafts per pass: own + human + context, (e) x2 | 6.61 | 6.14–7.15 | 7.01 | 6.57–7.51 | 8.12 | 7.64–8.66 | 5.62 | 13% |
| 2 drafts per pass: (e+) and its second choice | 5.57 | 5.21–5.95 | — | — | — | — | 4.57 | 17% |
| 3 drafts per pass: own outputs + context, (e+) x2 | 6.75 | 6.26–7.28 | — | — | — | — | 5.75 | 14% |
| 3 drafts per pass: own + human + context, (e+) x2 | 6.77 | 6.29–7.31 | — | — | — | — | 5.78 | 14% |

### Tokens per target weight pass, draft length k = 16, STRICT prompts (clean, no near-duplicate story, prompt not among the own-output prompts)

| Drafter | target 28M | 95% CI | target 8M | 95% CI | target 3M | 95% CI | 28M: mean accepted L | 28M: passes accepting nothing |
|---|---|---|---|---|---|---|---|---|
| none (plain greedy) | 1.00 | 1.00–1.00 | 1.00 | 1.00–1.00 | 1.00 | 1.00–1.00 | 0.00 | 100% |
| (a) prompt lookup (context) | 1.08 | 1.07–1.09 | 1.09 | 1.08–1.10 | 1.15 | 1.13–1.17 | 0.08 | 96% |
| (b) human text, 1e6 tokens | 1.62 | 1.59–1.64 | 1.70 | 1.67–1.72 | 1.74 | 1.71–1.76 | 0.62 | 61% |
| (b) human text, 1e7 tokens | 1.77 | 1.73–1.80 | 1.84 | 1.80–1.87 | 1.84 | 1.81–1.88 | 0.77 | 56% |
| (b) human text, 1e8 tokens | 1.93 | 1.88–1.97 | 1.97 | 1.93–2.01 | 1.94 | 1.90–1.97 | 0.93 | 50% |
| (b) human text, whole train file (4.64e8 tokens) | 2.02 | 1.97–2.07 | 2.05 | 2.01–2.09 | 1.99 | 1.95–2.03 | 1.02 | 48% |
| (a+b) human text (whole file) + context | 2.03 | 1.98–2.08 | 2.06 | 2.02–2.10 | 2.02 | 1.98–2.06 | 1.03 | 48% |
| (c) target's own outputs, first 16,384 prompts (when more exist) | 2.12 | 2.04–2.21 | — | — | — | — | 1.12 | 53% |
| (c) target's own outputs, all prompts generated (28M: 51,456; 8M, 3M: 16,384) | 2.34 | 2.24–2.46 | 2.47 | 2.36–2.59 | 2.88 | 2.72–3.05 | 1.34 | 49% |
| (a+c) own outputs + context | 2.36 | 2.26–2.47 | 2.49 | 2.37–2.61 | 2.97 | 2.82–3.13 | 1.36 | 49% |
| (a+b+c) own outputs + human text + context | 2.34 | 2.24–2.44 | 2.43 | 2.33–2.54 | 2.73 | 2.60–2.86 | 1.34 | 48% |
| (d) tiny two-level model | 2.66 | 2.59–2.73 | 2.96 | 2.89–3.03 | 3.30 | 3.20–3.40 | 1.66 | 38% |
| (d) tiny model, head-only drafts | 2.64 | 2.57–2.71 | 2.94 | 2.87–3.00 | 3.26 | 3.16–3.36 | 1.64 | 39% |
| (e) tiny model trained for agreement (16,384 documents) | 3.06 | 2.94–3.18 | 3.68 | 3.55–3.83 | 4.47 | 4.28–4.68 | 2.06 | 35% |
| (e+) the same, trained on 51,456 documents (28M only) | 3.20 | 3.08–3.33 | — | — | — | — | 2.21 | 35% |
| (f) own outputs + context if match order >= n0, else (d) (n0 = 10/10/10) | 2.88 | 2.78–3.00 | 3.23 | 3.12–3.36 | 3.72 | 3.57–3.88 | 1.89 | 38% |
| (f) context if match order >= n0, else (e) (n0 = 5/8/10) | 3.07 | 2.95–3.18 | 3.68 | 3.55–3.83 | 4.49 | 4.29–4.68 | 2.07 | 35% |
| (f) own outputs + context if >= n0, else (e) (n0 = 12/16/16) | 3.15 | 3.02–3.29 | 3.77 | 3.63–3.94 | 4.56 | 4.34–4.78 | 2.15 | 35% |
| (f) own + human + context if >= n0, else (e) (n0 = 16/16/16) | 3.11 | 2.98–3.25 | 3.71 | 3.57–3.88 | 4.46 | 4.27–4.67 | 2.12 | 35% |
| (f) own outputs + context if >= n0, else (e+) (n0 = 16/-/-) | 3.25 | 3.12–3.41 | — | — | — | — | 2.26 | 35% |
| 2 drafts per pass: (d) and its second choice | 3.04 | 2.97–3.11 | 3.39 | 3.32–3.46 | 3.79 | 3.69–3.90 | 2.04 | 24% |
| 2 drafts per pass: (e) and its second choice | 3.48 | 3.35–3.61 | 4.18 | 4.04–4.34 | 5.05 | 4.84–5.26 | 2.48 | 22% |
| 2 drafts per pass: own outputs + context, (e) | 3.59 | 3.43–3.76 | 4.21 | 4.03–4.43 | 5.14 | 4.89–5.40 | 2.59 | 28% |
| 3 drafts per pass: own outputs + context, (e) x2 | 3.94 | 3.78–4.13 | 4.64 | 4.44–4.85 | 5.62 | 5.36–5.91 | 2.95 | 19% |
| 3 drafts per pass: own + human + context, (e) x2 | 3.94 | 3.77–4.12 | 4.63 | 4.44–4.84 | 5.55 | 5.30–5.83 | 2.95 | 17% |
| 2 drafts per pass: (e+) and its second choice | 3.65 | 3.51–3.80 | — | — | — | — | 2.65 | 21% |
| 3 drafts per pass: own outputs + context, (e+) x2 | 4.04 | 3.87–4.23 | — | — | — | — | 3.05 | 19% |
| 3 drafts per pass: own + human + context, (e+) x2 | 4.06 | 3.88–4.26 | — | — | — | — | 3.07 | 18% |

### Tokens per target weight pass, draft length k = 16, MEMORISED prompts (source story verbatim in the train file)

| Drafter | target 28M | 95% CI | target 8M | 95% CI | target 3M | 95% CI | 28M: mean accepted L | 28M: passes accepting nothing |
|---|---|---|---|---|---|---|---|---|
| none (plain greedy) | 1.00 | 1.00–1.00 | 1.00 | 1.00–1.00 | 1.00 | 1.00–1.00 | 0.00 | 100% |
| (a) prompt lookup (context) | 1.08 | 1.07–1.09 | 1.11 | 1.10–1.12 | 1.15 | 1.13–1.17 | 0.08 | 95% |
| (b) human text, 1e6 tokens | 1.63 | 1.60–1.65 | 1.63 | 1.61–1.65 | 1.70 | 1.67–1.72 | 0.63 | 60% |
| (b) human text, 1e7 tokens | 1.81 | 1.78–1.84 | 1.80 | 1.77–1.83 | 1.85 | 1.82–1.88 | 0.81 | 54% |
| (b) human text, 1e8 tokens | 1.98 | 1.94–2.03 | 1.95 | 1.91–1.99 | 1.93 | 1.90–1.97 | 0.98 | 49% |
| (b) human text, whole train file (4.64e8 tokens) | 2.07 | 2.02–2.12 | 2.03 | 1.98–2.07 | 1.98 | 1.95–2.02 | 1.07 | 48% |
| (a+b) human text (whole file) + context | 2.07 | 2.03–2.13 | 2.05 | 2.00–2.09 | 2.01 | 1.98–2.05 | 1.07 | 48% |
| (c) target's own outputs, first 16,384 prompts (when more exist) | 2.21 | 2.12–2.31 | — | — | — | — | 1.21 | 51% |
| (c) target's own outputs, all prompts generated (28M: 51,456; 8M, 3M: 16,384) | 2.47 | 2.35–2.60 | 2.34 | 2.25–2.45 | 2.78 | 2.64–2.92 | 1.47 | 48% |
| (a+c) own outputs + context | 2.48 | 2.36–2.61 | 2.38 | 2.29–2.49 | 2.83 | 2.69–2.97 | 1.48 | 47% |
| (a+b+c) own outputs + human text + context | 2.52 | 2.40–2.64 | 2.40 | 2.31–2.51 | 2.65 | 2.52–2.76 | 1.52 | 46% |
| (d) tiny two-level model | 2.73 | 2.68–2.80 | 2.85 | 2.78–2.91 | 3.24 | 3.17–3.32 | 1.74 | 37% |
| (d) tiny model, head-only drafts | 2.71 | 2.65–2.77 | 2.82 | 2.76–2.89 | 3.21 | 3.13–3.29 | 1.71 | 38% |
| (e) tiny model trained for agreement (16,384 documents) | 3.15 | 3.05–3.26 | 3.45 | 3.33–3.58 | 4.46 | 4.28–4.64 | 2.15 | 34% |
| (e+) the same, trained on 51,456 documents (28M only) | 3.33 | 3.21–3.45 | — | — | — | — | 2.34 | 34% |
| (f) own outputs + context if match order >= n0, else (d) (n0 = 10/10/10) | 3.10 | 2.96–3.24 | 3.09 | 2.98–3.21 | 3.66 | 3.51–3.80 | 2.10 | 36% |
| (f) context if match order >= n0, else (e) (n0 = 5/8/10) | 3.15 | 3.05–3.25 | 3.47 | 3.34–3.60 | 4.48 | 4.30–4.66 | 2.15 | 34% |
| (f) own outputs + context if >= n0, else (e) (n0 = 12/16/16) | 3.35 | 3.20–3.50 | 3.54 | 3.40–3.70 | 4.50 | 4.30–4.69 | 2.35 | 34% |
| (f) own + human + context if >= n0, else (e) (n0 = 16/16/16) | 3.32 | 3.18–3.48 | 3.49 | 3.36–3.65 | 4.40 | 4.21–4.58 | 2.33 | 34% |
| (f) own outputs + context if >= n0, else (e+) (n0 = 16/-/-) | 3.48 | 3.33–3.65 | — | — | — | — | 2.49 | 34% |
| 2 drafts per pass: (d) and its second choice | 3.13 | 3.06–3.19 | 3.26 | 3.19–3.34 | 3.70 | 3.62–3.78 | 2.13 | 23% |
| 2 drafts per pass: (e) and its second choice | 3.57 | 3.46–3.69 | 3.93 | 3.79–4.07 | 5.03 | 4.85–5.22 | 2.57 | 21% |
| 2 drafts per pass: own outputs + context, (e) | 3.80 | 3.62–4.00 | 3.96 | 3.79–4.14 | 5.08 | 4.84–5.32 | 2.80 | 27% |
| 3 drafts per pass: own outputs + context, (e) x2 | 4.15 | 3.96–4.36 | 4.37 | 4.19–4.56 | 5.58 | 5.33–5.82 | 3.15 | 18% |
| 3 drafts per pass: own + human + context, (e) x2 | 4.23 | 4.04–4.43 | 4.40 | 4.23–4.60 | 5.48 | 5.24–5.72 | 3.23 | 17% |
| 2 drafts per pass: (e+) and its second choice | 3.80 | 3.66–3.94 | — | — | — | — | 2.80 | 20% |
| 3 drafts per pass: own outputs + context, (e+) x2 | 4.35 | 4.15–4.57 | — | — | — | — | 3.36 | 17% |
| 3 drafts per pass: own + human + context, (e+) x2 | 4.42 | 4.22–4.63 | — | — | — | — | 3.42 | 16% |

### Target 28M: tokens per pass by draft length, clean prompts

| Drafter | k = 4 | k = 8 | k = 16 | k = 32 | drafted positions per pass (k = 16) |
|---|---|---|---|---|---|
| (a) prompt lookup (context) | 1.061 | 1.062 | 1.062 | 1.062 | 1.6 |
| (b) human text, 1e6 tokens | 1.695 | 1.728 | 1.730 | 1.731 | 14.6 |
| (b) human text, 1e7 tokens | 1.867 | 1.916 | 1.928 | 1.928 | 14.7 |
| (b) human text, 1e8 tokens | 2.089 | 2.183 | 2.218 | 2.220 | 14.7 |
| (b) human text, whole train file (4.64e8 tokens) | 2.187 | 2.310 | 2.349 | 2.352 | 14.6 |
| (a+b) human text (whole file) + context | 2.191 | 2.315 | 2.354 | 2.358 | 14.7 |
| (c) target's own outputs, first 16,384 prompts (when more exist) | 2.803 | 3.313 | 3.667 | 3.915 | 14.2 |
| (c) target's own outputs, all prompts generated (28M: 51,456; 8M, 3M: 16,384) | 3.066 | 3.766 | 4.309 | 4.689 | 14.2 |
| (a+c) own outputs + context | 3.077 | 3.785 | 4.335 | 4.720 | 14.2 |
| (a+b+c) own outputs + human text + context | 3.073 | 3.766 | 4.295 | 4.665 | 14.6 |
| (d) tiny two-level model | 2.514 | 2.770 | 2.852 | 2.858 | 14.7 |
| (d) tiny model, head-only drafts | 2.501 | 2.756 | 2.836 | 2.841 | 14.7 |
| (e) tiny model trained for agreement (16,384 documents) | 3.273 | 4.100 | 4.671 | 4.978 | 14.8 |
| (e+) the same, trained on 51,456 documents (28M only) | 3.374 | 4.313 | 4.990 | 5.377 | 14.7 |
| (f) own outputs + context if match order >= n0, else (d) | 3.408 | 4.373 | 5.128 | 5.663 | 14.8 |
| (f) context if match order >= n0, else (e) | 3.276 | 4.105 | 4.679 | 4.990 | 14.8 |
| (f) own outputs + context if >= n0, else (e) | 3.526 | 4.624 | 5.513 | 6.141 | 14.8 |
| (f) own + human + context if >= n0, else (e) | 3.514 | 4.587 | 5.453 | 6.062 | 14.8 |
| (f) own outputs + context if >= n0, else (e+) | 3.568 | 4.714 | 5.656 | 6.329 | 14.7 |
| 2 drafts per pass: (d) and its second choice | 2.854 | 3.178 | 3.284 | 3.290 | 29.3 |
| 2 drafts per pass: (e) and its second choice | 3.555 | 4.514 | 5.206 | 5.584 | 29.6 |
| 2 drafts per pass: own outputs + context, (e) | 3.766 | 5.043 | 6.146 | 6.915 | 29.1 |
| 3 drafts per pass: own outputs + context, (e) x2 | 3.939 | 5.360 | 6.617 | 7.515 | 43.9 |
| 3 drafts per pass: own + human + context, (e) x2 | 3.952 | 5.367 | 6.614 | 7.500 | 44.3 |
| 2 drafts per pass: (e+) and its second choice | 3.657 | 4.753 | 5.570 | 6.047 | 29.5 |
| 3 drafts per pass: own outputs + context, (e+) x2 | 3.970 | 5.429 | 6.749 | 7.691 | 43.8 |
| 3 drafts per pass: own + human + context, (e+) x2 | 3.983 | 5.450 | 6.771 | 7.708 | 44.2 |

### Target 8M: tokens per pass by draft length, clean prompts

| Drafter | k = 4 | k = 8 | k = 16 | k = 32 | drafted positions per pass (k = 16) |
|---|---|---|---|---|---|
| (a) prompt lookup (context) | 1.087 | 1.091 | 1.092 | 1.092 | 1.8 |
| (b) human text, 1e6 tokens | 1.743 | 1.772 | 1.774 | 1.775 | 14.7 |
| (b) human text, 1e7 tokens | 1.896 | 1.956 | 1.972 | 1.972 | 14.8 |
| (b) human text, 1e8 tokens | 2.049 | 2.126 | 2.144 | 2.145 | 14.8 |
| (b) human text, whole train file (4.64e8 tokens) | 2.134 | 2.241 | 2.265 | 2.267 | 14.8 |
| (a+b) human text (whole file) + context | 2.136 | 2.243 | 2.267 | 2.270 | 14.8 |
| (c) target's own outputs, all prompts generated (28M: 51,456; 8M, 3M: 16,384) | 3.011 | 3.671 | 4.146 | 4.451 | 14.1 |
| (a+c) own outputs + context | 3.020 | 3.685 | 4.165 | 4.473 | 14.1 |
| (a+b+c) own outputs + human text + context | 3.000 | 3.640 | 4.095 | 4.390 | 14.6 |
| (d) tiny two-level model | 2.644 | 2.977 | 3.075 | 3.100 | 14.9 |
| (d) tiny model, head-only drafts | 2.630 | 2.959 | 3.054 | 3.078 | 14.9 |
| (e) tiny model trained for agreement (16,384 documents) | 3.521 | 4.621 | 5.439 | 5.906 | 14.8 |
| (f) own outputs + context if match order >= n0, else (d) | 3.439 | 4.462 | 5.221 | 5.709 | 14.8 |
| (f) context if match order >= n0, else (e) | 3.522 | 4.620 | 5.440 | 5.912 | 14.8 |
| (f) own outputs + context if >= n0, else (e) | 3.636 | 4.909 | 5.934 | 6.613 | 14.8 |
| (f) own + human + context if >= n0, else (e) | 3.610 | 4.862 | 5.852 | 6.509 | 14.8 |
| 2 drafts per pass: (d) and its second choice | 3.003 | 3.408 | 3.526 | 3.558 | 29.8 |
| 2 drafts per pass: (e) and its second choice | 3.799 | 5.069 | 6.041 | 6.616 | 29.5 |
| 2 drafts per pass: own outputs + context, (e) | 3.861 | 5.302 | 6.511 | 7.345 | 28.9 |
| 3 drafts per pass: own outputs + context, (e) x2 | 4.043 | 5.644 | 7.014 | 7.993 | 43.6 |
| 3 drafts per pass: own + human + context, (e) x2 | 4.053 | 5.646 | 7.005 | 7.981 | 44.1 |

### Target 3M: tokens per pass by draft length, clean prompts

| Drafter | k = 4 | k = 8 | k = 16 | k = 32 | drafted positions per pass (k = 16) |
|---|---|---|---|---|---|
| (a) prompt lookup (context) | 1.112 | 1.117 | 1.119 | 1.119 | 1.9 |
| (b) human text, 1e6 tokens | 1.806 | 1.848 | 1.856 | 1.856 | 14.7 |
| (b) human text, 1e7 tokens | 1.942 | 2.000 | 2.006 | 2.006 | 14.8 |
| (b) human text, 1e8 tokens | 2.054 | 2.127 | 2.140 | 2.140 | 14.8 |
| (b) human text, whole train file (4.64e8 tokens) | 2.082 | 2.180 | 2.197 | 2.197 | 14.8 |
| (a+b) human text (whole file) + context | 2.095 | 2.198 | 2.216 | 2.217 | 14.8 |
| (c) target's own outputs, all prompts generated (28M: 51,456; 8M, 3M: 16,384) | 3.242 | 4.089 | 4.754 | 5.206 | 14.0 |
| (a+c) own outputs + context | 3.297 | 4.184 | 4.891 | 5.372 | 14.1 |
| (a+b+c) own outputs + human text + context | 3.170 | 3.947 | 4.545 | 4.949 | 14.5 |
| (d) tiny two-level model | 2.973 | 3.534 | 3.759 | 3.789 | 14.9 |
| (d) tiny model, head-only drafts | 2.959 | 3.508 | 3.727 | 3.756 | 14.9 |
| (e) tiny model trained for agreement (16,384 documents) | 3.770 | 5.205 | 6.466 | 7.261 | 14.8 |
| (f) own outputs + context if match order >= n0, else (d) | 3.611 | 4.835 | 5.889 | 6.572 | 14.7 |
| (f) context if match order >= n0, else (e) | 3.775 | 5.213 | 6.479 | 7.279 | 14.8 |
| (f) own outputs + context if >= n0, else (e) | 3.858 | 5.432 | 6.915 | 7.991 | 14.8 |
| (f) own + human + context if >= n0, else (e) | 3.827 | 5.362 | 6.804 | 7.835 | 14.8 |
| 2 drafts per pass: (d) and its second choice | 3.306 | 3.965 | 4.260 | 4.278 | 29.9 |
| 2 drafts per pass: (e) and its second choice | 4.033 | 5.660 | 7.137 | 8.094 | 29.6 |
| 2 drafts per pass: own outputs + context, (e) | 4.091 | 5.889 | 7.664 | 8.944 | 29.0 |
| 3 drafts per pass: own outputs + context, (e) x2 | 4.251 | 6.213 | 8.206 | 9.670 | 43.8 |
| 3 drafts per pass: own + human + context, (e) x2 | 4.244 | 6.164 | 8.122 | 9.542 | 44.2 |

### Per-token agreement of the tiny model's greedy token with the target's greedy token (teacher-forced along the target's output)

| Target | drafter | clean | strict | memorised | clean, ordinary tokens only | 1/(1-p), clean | measured tokens/pass k = 32, clean | second choice right when first is wrong (clean) | first or second right (clean) |
|---|---|---|---|---|---|---|---|---|---|
| 28M | tiny | 65.3% | 62.8% | 63.9% | 64.8% | 2.88 | 2.86 | 40.5% | 79.4% |
| 28M | tinyho | 65.1% | 62.5% | 63.6% | 64.5% | 2.87 | 2.84 | — | — |
| 28M | tinyA | 81.3% | 67.8% | 69.0% | 81.1% | 5.36 | 4.98 | 41.7% | 89.1% |
| 28M | tinyA_65k | 82.9% | 69.4% | 70.9% | 82.7% | 5.85 | 5.38 | 42.8% | 90.2% |
| 28M | published 1M (NOT free: 3.6M multiply-adds per token) | 65.4% | — | 64.2% | 64.8% | 2.89 | not replayed | — | — |
| 28M | published 3M (NOT free: 8.0M multiply-adds per token) | 76.0% | — | 74.5% | 75.6% | 4.17 | not replayed | — | — |
| 28M | published 8M (NOT free: 19.2M multiply-adds per token) | 83.0% | — | 82.1% | 82.7% | 5.88 | not replayed | — | — |
| 8M | tiny | 68.2% | 66.7% | 65.4% | 67.7% | 3.14 | 3.10 | 43.6% | 82.0% |
| 8M | tinyho | 67.9% | 66.5% | 65.1% | 67.5% | 3.12 | 3.08 | — | — |
| 8M | tinyA | 84.5% | 73.7% | 72.0% | 84.3% | 6.44 | 5.91 | 48.0% | 91.9% |
| 8M | published 1M (NOT free: 3.6M multiply-adds per token) | 69.5% | — | 66.3% | 68.9% | 3.28 | not replayed | — | — |
| 8M | published 3M (NOT free: 8.0M multiply-adds per token) | 80.1% | — | 77.9% | 79.7% | 5.03 | not replayed | — | — |
| 3M | tiny | 74.2% | 70.2% | 69.8% | 73.7% | 3.87 | 3.79 | 48.9% | 86.8% |
| 3M | tinyho | 73.9% | 69.8% | 69.4% | 73.4% | 3.84 | 3.76 | — | — |
| 3M | tinyA | 87.8% | 78.9% | 78.9% | 87.6% | 8.20 | 7.26 | 55.1% | 94.5% |
| 3M | published 1M (NOT free: 3.6M multiply-adds per token) | 76.2% | — | 72.8% | 75.7% | 4.20 | not replayed | — | — |

### Predicted lossless wall-clock ratio, tokens / (passes + alpha * drafted positions), free drafts, clean prompts; policy (n0, confidence cut tau, k) chosen on the clean dev prompts

| Target | drafter family | alpha = 0.02 | alpha = 0.05 | alpha = 0.1 | alpha = 0.2 |
|---|---|---|---|---|---|
| 28M | tiny | 2.49 (tau=0.02, k=12; 4.8 drafted/pass) | 2.20 (tau=0.02, k=12; 4.8 drafted/pass) | 1.91 (tau=0.1, k=12; 2.8 drafted/pass) | 1.59 (tau=0.2, k=12; 2.0 drafted/pass) |
| 28M | tinyA | 4.08 (tau=0.05, k=32; 7.8 drafted/pass) | 3.45 (tau=0.1, k=32; 6.4 drafted/pass) | 2.85 (tau=0.2, k=32; 4.9 drafted/pass) | 2.19 (tau=0.3, k=32; 4.0 drafted/pass) |
| 28M | self+context>=n0|tinyA | 4.99 (n0=16, tau=0.05, k=32; 9.6 drafted/pass) | 4.00 (n0=16, tau=0.1, k=24; 7.7 drafted/pass) | 3.10 (n0=16, tau=0.2, k=12; 5.4 drafted/pass) | 2.27 (n0=16, tau=0.3, k=8; 4.1 drafted/pass) |
| 28M | tinyA_65k | 4.34 (tau=0.05, k=32; 8.3 drafted/pass) | 3.65 (tau=0.1, k=32; 6.8 drafted/pass) | 2.99 (tau=0.2, k=32; 5.3 drafted/pass) | 2.28 (tau=0.3, k=32; 4.3 drafted/pass) |
| 28M | self+context>=n0|tinyA_65k | 5.14 (n0=16, tau=0.05, k=32; 10.0 drafted/pass) | 4.10 (n0=16, tau=0.1, k=24; 8.0 drafted/pass) | 3.16 (n0=16, tau=0.2, k=12; 5.6 drafted/pass) | 2.37 (n0=16, tau=0.3, k=12; 4.9 drafted/pass) |
| 28M | context | 1.05 (k=3; 0.3 drafted/pass) | 1.04 (k=2; 0.2 drafted/pass) | 1.03 (k=2; 0.2 drafted/pass) | 1.02 (k=1; 0.1 drafted/pass) |
| 28M | human_all+context | 2.03 (k=4; 3.9 drafted/pass) | 1.81 (k=3; 2.9 drafted/pass) | 1.60 (k=2; 2.0 drafted/pass) | 1.37 (k=2; 2.0 drafted/pass) |
| 28M | self+context | 3.29 (k=8; 7.5 drafted/pass) | 2.58 (k=4; 3.9 drafted/pass) | 2.14 (k=3; 2.9 drafted/pass) | 1.68 (k=2; 2.0 drafted/pass) |
| 8M | tiny | 2.63 (tau=0.02, k=12; 4.9 drafted/pass) | 2.32 (tau=0.02, k=12; 4.9 drafted/pass) | 2.00 (tau=0.05, k=12; 3.8 drafted/pass) | 1.63 (tau=0.1, k=12; 2.9 drafted/pass) |
| 8M | tinyA | 4.70 (tau=0.05, k=32; 9.5 drafted/pass) | 3.86 (tau=0.1, k=32; 7.8 drafted/pass) | 3.09 (tau=0.3, k=32; 4.9 drafted/pass) | 2.32 (tau=0.3, k=32; 4.9 drafted/pass) |
| 8M | self+context>=n0|tinyA | 5.26 (n0=16, tau=0.05, k=32; 11.0 drafted/pass) | 4.05 (n0=16, tau=0.1, k=16; 8.0 drafted/pass) | 3.17 (n0=16, tau=0.3, k=12; 5.3 drafted/pass) | 2.30 (n0=16, tau=0.3, k=8; 4.6 drafted/pass) |
| 8M | context | 1.08 (k=4; 0.5 drafted/pass) | 1.06 (k=3; 0.4 drafted/pass) | 1.05 (k=2; 0.3 drafted/pass) | 1.03 (k=1; 0.2 drafted/pass) |
| 8M | human_all+context | 1.98 (k=4; 3.9 drafted/pass) | 1.78 (k=3; 3.0 drafted/pass) | 1.57 (k=2; 2.0 drafted/pass) | 1.33 (k=1; 1.0 drafted/pass) |
| 8M | self+context | 3.20 (k=8; 7.5 drafted/pass) | 2.53 (k=4; 3.9 drafted/pass) | 2.10 (k=3; 2.9 drafted/pass) | 1.67 (k=2; 2.0 drafted/pass) |
| 3M | tiny | 3.06 (k=8; 7.7 drafted/pass) | 2.69 (tau=0.02, k=16; 5.2 drafted/pass) | 2.27 (tau=0.05, k=16; 4.0 drafted/pass) | 1.80 (tau=0.1, k=12; 3.1 drafted/pass) |
| 3M | tinyA | 5.58 (tau=0.05, k=32; 12.2 drafted/pass) | 4.47 (tau=0.2, k=32; 7.9 drafted/pass) | 3.50 (tau=0.3, k=32; 6.4 drafted/pass) | 2.53 (tau=0.5, k=32; 4.4 drafted/pass) |
| 3M | self+context>=n0|tinyA | 6.07 (n0=16, tau=0.05, k=32; 14.0 drafted/pass) | 4.63 (n0=16, tau=0.2, k=24; 9.4 drafted/pass) | 3.46 (n0=16, tau=0.3, k=12; 6.6 drafted/pass) | 2.43 (n0=16, tau=0.5, k=8; 4.4 drafted/pass) |
| 3M | context | 1.10 (k=4; 0.6 drafted/pass) | 1.09 (k=3; 0.4 drafted/pass) | 1.07 (k=2; 0.3 drafted/pass) | 1.04 (k=1; 0.2 drafted/pass) |
| 3M | human_all+context | 1.94 (k=4; 3.9 drafted/pass) | 1.76 (k=3; 3.0 drafted/pass) | 1.57 (k=2; 2.0 drafted/pass) | 1.34 (k=2; 2.0 drafted/pass) |
| 3M | self+context | 3.64 (k=8; 7.5 drafted/pass) | 2.97 (k=6; 5.7 drafted/pass) | 2.37 (k=4; 3.9 drafted/pass) | 1.75 (k=2; 2.0 drafted/pass) |

### Store-size scaling (k = 16): tokens per pass, store alone

- 28M, human store, clean prompts — 1e+06: 1.730; 1e+07: 1.928; 1e+08: 2.218; 4.64e+08: 2.349. Slope 0.239 tokens/pass per decade of store tokens.
- 28M, human store, strict prompts — 1e+06: 1.618; 1e+07: 1.765; 1e+08: 1.930; 4.64e+08: 2.019. Slope 0.152 tokens/pass per decade of store tokens.
- 28M, human store, memorised prompts — 1e+06: 1.626; 1e+07: 1.811; 1e+08: 1.981; 4.64e+08: 2.070. Slope 0.168 tokens/pass per decade of store tokens.
- 28M, self store, clean prompts — 3.63e+04: 1.768; 1.46e+05: 2.692; 5.82e+05: 3.111; 2.33e+06: 3.667; 7.3e+06: 4.309. Slope 1.042 tokens/pass per decade of store tokens.
- 28M, self store, strict prompts — 3.63e+04: 1.562; 1.46e+05: 1.711; 5.82e+05: 1.896; 2.33e+06: 2.118; 7.3e+06: 2.341. Slope 0.337 tokens/pass per decade of store tokens.
- 28M, self store, memorised prompts — 3.63e+04: 1.565; 1.46e+05: 1.713; 5.82e+05: 1.962; 2.33e+06: 2.213; 7.3e+06: 2.473. Slope 0.397 tokens/pass per decade of store tokens.
- 8M, human store, clean prompts — 1e+06: 1.774; 1e+07: 1.972; 1e+08: 2.144; 4.64e+08: 2.265. Slope 0.183 tokens/pass per decade of store tokens.
- 8M, human store, strict prompts — 1e+06: 1.697; 1e+07: 1.836; 1e+08: 1.969; 4.64e+08: 2.054. Slope 0.134 tokens/pass per decade of store tokens.
- 8M, human store, memorised prompts — 1e+06: 1.629; 1e+07: 1.798; 1e+08: 1.952; 4.64e+08: 2.027. Slope 0.151 tokens/pass per decade of store tokens.
- 8M, self store, clean prompts — 3.64e+04: 1.832; 1.46e+05: 2.945; 5.83e+05: 3.470; 2.33e+06: 4.146. Slope 1.240 tokens/pass per decade of store tokens.
- 8M, self store, strict prompts — 3.64e+04: 1.688; 1.46e+05: 1.907; 5.83e+05: 2.149; 2.33e+06: 2.472. Slope 0.431 tokens/pass per decade of store tokens.
- 8M, self store, memorised prompts — 3.64e+04: 1.621; 1.46e+05: 1.829; 5.83e+05: 2.076; 2.33e+06: 2.343. Slope 0.401 tokens/pass per decade of store tokens.
- 3M, human store, clean prompts — 1e+06: 1.856; 1e+07: 2.006; 1e+08: 2.140; 4.64e+08: 2.197. Slope 0.130 tokens/pass per decade of store tokens.
- 3M, human store, strict prompts — 1e+06: 1.737; 1e+07: 1.844; 1e+08: 1.938; 4.64e+08: 1.989. Slope 0.095 tokens/pass per decade of store tokens.
- 3M, human store, memorised prompts — 1e+06: 1.696; 1e+07: 1.850; 1e+08: 1.933; 4.64e+08: 1.981. Slope 0.105 tokens/pass per decade of store tokens.
- 3M, self store, clean prompts — 3.67e+04: 2.154; 1.47e+05: 3.304; 5.86e+05: 3.979; 2.34e+06: 4.754. Slope 1.409 tokens/pass per decade of store tokens.
- 3M, self store, strict prompts — 3.67e+04: 1.871; 1.47e+05: 2.129; 5.86e+05: 2.479; 2.34e+06: 2.875. Slope 0.559 tokens/pass per decade of store tokens.
- 3M, self store, memorised prompts — 3.67e+04: 1.807; 1.47e+05: 2.077; 5.86e+05: 2.399; 2.34e+06: 2.777. Slope 0.537 tokens/pass per decade of store tokens.

### Tree speculation (offline replay from rank sequences): tokens per target pass, clean prompts

**Target 28M** (clean prompts: 300; fitted trees: 252 clean dev prompts ('fitted on strict dev': 204 strict dev prompts); chain check against the single-chain replay all equal: True)

Drafter `tiny`: target's token is rank 1 / in top 2 / 4 / 8 / 16: 64.8% / 79.0% / 88.7% / 94.0% / 96.4%

| nodes N | chain | 2 chains | 4 chains | comb2 | binary | fitted on dev | fitted: 95% CI | STRICT prompts: chain | STRICT: tree fitted on strict dev | MEMORISED: chain | MEMORISED: tree fitted on strict dev | fitted, clean: predicted ratio at alpha = 0.02 / 0.05 / 0.1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 2.51 | 2.32 | — | 2.31 | 2.31 | 2.53 | 2.50–2.56 | 2.40 | 2.42 | 2.44 | 2.46 | 2.34 / 2.11 / 1.81 |
| 8 | 2.77 | 2.87 | 2.48 | 2.85 | 2.76 | 2.98 | 2.94–3.01 | 2.61 | 2.84 | 2.68 | 2.91 | 2.57 / 2.13 / 1.65 |
| 16 | 2.85 | 3.19 | 3.09 | 3.15 | 3.14 | 3.44 | 3.40–3.49 | 2.66 | 3.24 | 2.73 | 3.32 | 2.61 / 1.91 / 1.32 |
| 32 | 2.86 | 3.29 | 3.45 | 3.25 | 3.43 | 3.89 | 3.83–3.94 | 2.66 | 3.65 | 2.74 | 3.74 | 2.37 / 1.49 / 0.93 |
| 64 | 2.86 | 3.29 | 3.56 | 3.25 | 3.66 | 4.39 | 4.32–4.46 | 2.66 | 4.08 | 2.74 | 4.19 | 1.93 / 1.05 / 0.59 |
| 128 | 2.86 | 3.29 | 3.56 | 3.25 | 3.91 | 4.81 | 4.74–4.88 | 2.66 | 4.50 | 2.74 | 4.61 | 1.35 / 0.65 / 0.35 |

Drafter `tinyA`: target's token is rank 1 / in top 2 / 4 / 8 / 16: 81.1% / 89.0% / 93.9% / 96.5% / 97.7%

| nodes N | chain | 2 chains | 4 chains | comb2 | binary | fitted on dev | fitted: 95% CI | STRICT prompts: chain | STRICT: tree fitted on strict dev | MEMORISED: chain | MEMORISED: tree fitted on strict dev | fitted, clean: predicted ratio at alpha = 0.02 / 0.05 / 0.1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 3.27 | 2.62 | — | 2.62 | 2.62 | 3.29 | 3.18–3.41 | 2.62 | 2.63 | 2.66 | 2.69 | 3.05 / 2.74 / 2.35 |
| 8 | 4.10 | 3.58 | 2.72 | 3.58 | 3.25 | 4.15 | 3.93–4.39 | 2.95 | 3.06 | 3.02 | 3.13 | 3.58 / 2.97 / 2.31 |
| 16 | 4.67 | 4.58 | 3.75 | 4.58 | 3.80 | 4.84 | 4.53–5.20 | 3.06 | 3.55 | 3.15 | 3.63 | 3.67 / 2.69 / 1.86 |
| 32 | 4.98 | 5.21 | 4.84 | 5.21 | 4.34 | 5.18 | 4.79–5.63 | 3.07 | 4.01 | 3.18 | 4.13 | 3.16 / 1.99 / 1.23 |
| 64 | 5.13 | 5.58 | 5.54 | 5.59 | 4.78 | 5.75 | 5.31–6.27 | 3.07 | 4.46 | 3.18 | 4.59 | 2.52 / 1.37 / 0.78 |
| 128 | 5.21 | 5.78 | 5.97 | 5.79 | 5.13 | 6.83 | 6.30–7.46 | 3.07 | 4.92 | 3.18 | 5.11 | 1.92 / 0.92 / 0.50 |

Drafter `tinyA_65k`: target's token is rank 1 / in top 2 / 4 / 8 / 16: 82.7% / 90.1% / 94.6% / 96.9% / 98.0%

| nodes N | chain | 2 chains | 4 chains | comb2 | binary | fitted on dev | fitted: 95% CI | STRICT prompts: chain | STRICT: tree fitted on strict dev | MEMORISED: chain | MEMORISED: tree fitted on strict dev | fitted, clean: predicted ratio at alpha = 0.02 / 0.05 / 0.1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 3.37 | 2.65 | — | 2.66 | 2.66 | 3.40 | 3.28–3.51 | 2.68 | 2.70 | 2.74 | 2.77 | 3.14 / 2.83 / 2.43 |
| 8 | 4.31 | 3.68 | 2.75 | 3.69 | 3.31 | 4.38 | 4.15–4.62 | 3.07 | 3.18 | 3.15 | 3.26 | 3.78 / 3.13 / 2.43 |
| 16 | 4.99 | 4.83 | 3.85 | 4.84 | 3.89 | 4.99 | 4.65–5.35 | 3.20 | 3.61 | 3.33 | 3.77 | 3.78 / 2.77 / 1.92 |
| 32 | 5.38 | 5.57 | 5.09 | 5.58 | 4.47 | 5.60 | 5.16–6.09 | 3.22 | 4.11 | 3.37 | 4.30 | 3.42 / 2.16 / 1.33 |
| 64 | 5.57 | 6.05 | 5.91 | 6.06 | 4.95 | 6.12 | 5.62–6.68 | 3.23 | 4.60 | 3.38 | 4.82 | 2.68 / 1.46 / 0.83 |
| 128 | 5.67 | 6.29 | 6.44 | 6.31 | 5.35 | 7.37 | 6.77–8.06 | 3.23 | 5.09 | 3.38 | 5.33 | 2.07 / 1.00 / 0.53 |

Drafter `ngram index order`: target's token is rank 1 / in top 2 / 4 / 8 / 16: 51.3% / 66.6% / 77.9% / 86.2% / 92.2%

| nodes N | chain | 2 chains | 4 chains | comb2 | binary | fitted on dev | fitted: 95% CI | STRICT prompts: chain | STRICT: tree fitted on strict dev | MEMORISED: chain | MEMORISED: tree fitted on strict dev | fitted, clean: predicted ratio at alpha = 0.02 / 0.05 / 0.1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 2.00 | 2.04 | — | 2.05 | 2.05 | 2.09 | 2.07–2.10 | 1.89 | 2.00 | 1.91 | 2.01 | 1.93 / 1.74 / 1.49 |
| 8 | 2.07 | 2.29 | 2.21 | 2.30 | 2.31 | 2.38 | 2.35–2.41 | 1.94 | 2.25 | 1.95 | 2.30 | 2.05 / 1.70 / 1.32 |
| 16 | 2.07 | 2.38 | 2.51 | 2.39 | 2.51 | 2.68 | 2.64–2.71 | 1.94 | 2.53 | 1.95 | 2.58 | 2.03 / 1.49 / 1.03 |
| 32 | 2.07 | 2.38 | 2.61 | 2.39 | 2.66 | 3.01 | 2.97–3.05 | 1.94 | 2.82 | 1.95 | 2.89 | 1.84 / 1.16 / 0.72 |
| 64 | 2.07 | 2.38 | 2.62 | 2.39 | 2.73 | 3.32 | 3.28–3.36 | 1.94 | 3.11 | 1.95 | 3.16 | 1.45 / 0.79 / 0.45 |
| 128 | 2.07 | 2.38 | 2.62 | 2.39 | 2.85 | 3.63 | 3.57–3.67 | 1.94 | 3.40 | 1.95 | 3.45 | 1.02 / 0.49 / 0.26 |

**Target 8M** (clean prompts: 300; fitted trees: 252 clean dev prompts ('fitted on strict dev': 216 strict dev prompts); chain check against the single-chain replay all equal: True)

Drafter `tiny`: target's token is rank 1 / in top 2 / 4 / 8 / 16: 67.7% / 81.8% / 90.8% / 95.3% / 97.3%

| nodes N | chain | 2 chains | 4 chains | comb2 | binary | fitted on dev | fitted: 95% CI | STRICT prompts: chain | STRICT: tree fitted on strict dev | MEMORISED: chain | MEMORISED: tree fitted on strict dev | fitted, clean: predicted ratio at alpha = 0.02 / 0.05 / 0.1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 2.64 | 2.41 | — | 2.40 | 2.40 | 2.67 | 2.64–2.70 | 2.58 | 2.61 | 2.52 | 2.54 | 2.47 / 2.23 / 1.91 |
| 8 | 2.98 | 3.04 | 2.54 | 3.01 | 2.88 | 3.14 | 3.11–3.16 | 2.88 | 3.06 | 2.79 | 3.00 | 2.70 / 2.24 / 1.74 |
| 16 | 3.07 | 3.42 | 3.25 | 3.40 | 3.31 | 3.65 | 3.60–3.69 | 2.96 | 3.54 | 2.85 | 3.44 | 2.76 / 2.03 / 1.40 |
| 32 | 3.10 | 3.53 | 3.65 | 3.51 | 3.68 | 4.15 | 4.10–4.19 | 2.97 | 4.03 | 2.85 | 3.91 | 2.53 / 1.60 / 0.99 |
| 64 | 3.10 | 3.56 | 3.76 | 3.54 | 3.97 | 4.63 | 4.57–4.69 | 2.97 | 4.51 | 2.85 | 4.37 | 2.03 / 1.10 / 0.63 |
| 128 | 3.10 | 3.56 | 3.80 | 3.54 | 4.21 | 5.14 | 5.07–5.21 | 2.97 | 5.00 | 2.85 | 4.81 | 1.44 / 0.69 / 0.37 |

Drafter `tinyA`: target's token is rank 1 / in top 2 / 4 / 8 / 16: 84.3% / 91.9% / 96.1% / 97.8% / 98.6%

| nodes N | chain | 2 chains | 4 chains | comb2 | binary | fitted on dev | fitted: 95% CI | STRICT prompts: chain | STRICT: tree fitted on strict dev | MEMORISED: chain | MEMORISED: tree fitted on strict dev | fitted, clean: predicted ratio at alpha = 0.02 / 0.05 / 0.1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 3.52 | 2.71 | — | 2.70 | 2.70 | 3.55 | 3.45–3.66 | 2.91 | 2.94 | 2.80 | 2.83 | 3.29 / 2.96 / 2.54 |
| 8 | 4.62 | 3.83 | 2.79 | 3.82 | 3.40 | 4.67 | 4.45–4.91 | 3.45 | 3.47 | 3.27 | 3.29 | 4.03 / 3.34 / 2.60 |
| 16 | 5.44 | 5.13 | 3.98 | 5.11 | 4.06 | 5.45 | 5.10–5.82 | 3.68 | 4.09 | 3.45 | 3.89 | 4.13 / 3.03 / 2.09 |
| 32 | 5.91 | 6.05 | 5.37 | 6.03 | 4.66 | 6.11 | 5.64–6.61 | 3.73 | 4.68 | 3.50 | 4.43 | 3.73 / 2.35 / 1.45 |
| 64 | 6.13 | 6.62 | 6.36 | 6.59 | 5.21 | 6.74 | 6.21–7.33 | 3.73 | 5.30 | 3.51 | 4.96 | 2.96 / 1.61 / 0.91 |
| 128 | 6.25 | 6.90 | 7.00 | 6.87 | 5.68 | 8.15 | 7.47–8.87 | 3.74 | 5.87 | 3.51 | 5.47 | 2.29 / 1.10 / 0.59 |

Drafter `ngram index order`: target's token is rank 1 / in top 2 / 4 / 8 / 16: 52.8% / 67.1% / 78.9% / 88.0% / 93.4%

| nodes N | chain | 2 chains | 4 chains | comb2 | binary | fitted on dev | fitted: 95% CI | STRICT prompts: chain | STRICT: tree fitted on strict dev | MEMORISED: chain | MEMORISED: tree fitted on strict dev | fitted, clean: predicted ratio at alpha = 0.02 / 0.05 / 0.1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 2.05 | 2.06 | — | 2.06 | 2.06 | 2.14 | 2.12–2.16 | 1.97 | 2.06 | 1.93 | 2.04 | 1.98 / 1.79 / 1.53 |
| 8 | 2.13 | 2.35 | 2.23 | 2.35 | 2.36 | 2.45 | 2.43–2.47 | 2.03 | 2.35 | 1.98 | 2.32 | 2.11 / 1.75 / 1.36 |
| 16 | 2.14 | 2.46 | 2.58 | 2.46 | 2.55 | 2.74 | 2.71–2.76 | 2.03 | 2.63 | 1.99 | 2.61 | 2.07 / 1.52 / 1.05 |
| 32 | 2.14 | 2.46 | 2.69 | 2.46 | 2.72 | 3.07 | 3.04–3.11 | 2.03 | 2.94 | 1.99 | 2.91 | 1.87 / 1.18 / 0.73 |
| 64 | 2.14 | 2.46 | 2.70 | 2.46 | 2.81 | 3.37 | 3.33–3.40 | 2.03 | 3.25 | 1.99 | 3.20 | 1.48 / 0.80 / 0.46 |
| 128 | 2.14 | 2.46 | 2.70 | 2.46 | 2.88 | 3.72 | 3.68–3.76 | 2.03 | 3.58 | 1.99 | 3.49 | 1.04 / 0.50 / 0.27 |

**Target 3M** (clean prompts: 300; fitted trees: 252 clean dev prompts ('fitted on strict dev': 216 strict dev prompts); chain check against the single-chain replay all equal: True)

Drafter `tiny`: target's token is rank 1 / in top 2 / 4 / 8 / 16: 73.6% / 86.5% / 94.2% / 97.3% / 98.4%

| nodes N | chain | 2 chains | 4 chains | comb2 | binary | fitted on dev | fitted: 95% CI | STRICT prompts: chain | STRICT: tree fitted on strict dev | MEMORISED: chain | MEMORISED: tree fitted on strict dev | fitted, clean: predicted ratio at alpha = 0.02 / 0.05 / 0.1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 2.97 | 2.54 | — | 2.53 | 2.53 | 3.00 | 2.95–3.05 | 2.74 | 2.76 | 2.72 | 2.75 | 2.78 / 2.50 / 2.14 |
| 8 | 3.53 | 3.34 | 2.67 | 3.35 | 3.15 | 3.60 | 3.53–3.66 | 3.16 | 3.29 | 3.12 | 3.27 | 3.10 / 2.57 / 2.00 |
| 16 | 3.76 | 3.98 | 3.55 | 3.97 | 3.66 | 4.18 | 4.10–4.26 | 3.30 | 3.85 | 3.24 | 3.81 | 3.17 / 2.32 / 1.61 |
| 32 | 3.79 | 4.26 | 4.24 | 4.22 | 4.08 | 4.81 | 4.72–4.91 | 3.30 | 4.41 | 3.26 | 4.39 | 2.93 / 1.85 / 1.15 |
| 64 | 3.79 | 4.28 | 4.53 | 4.26 | 4.46 | 5.48 | 5.36–5.60 | 3.30 | 4.98 | 3.26 | 4.91 | 2.40 / 1.30 / 0.74 |
| 128 | 3.79 | 4.28 | 4.55 | 4.26 | 4.87 | 6.09 | 5.96–6.24 | 3.30 | 5.52 | 3.26 | 5.43 | 1.71 / 0.82 / 0.44 |

Drafter `tinyA`: target's token is rank 1 / in top 2 / 4 / 8 / 16: 87.6% / 94.5% / 97.5% / 98.5% / 98.9%

| nodes N | chain | 2 chains | 4 chains | comb2 | binary | fitted on dev | fitted: 95% CI | STRICT prompts: chain | STRICT: tree fitted on strict dev | MEMORISED: chain | MEMORISED: tree fitted on strict dev | fitted, clean: predicted ratio at alpha = 0.02 / 0.05 / 0.1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 3.77 | 2.80 | — | 2.80 | 2.80 | 3.83 | 3.73–3.93 | 3.21 | 3.24 | 3.21 | 3.25 | 3.54 / 3.19 / 2.73 |
| 8 | 5.20 | 4.10 | 2.86 | 4.10 | 3.59 | 5.30 | 5.09–5.56 | 4.02 | 4.04 | 4.00 | 4.03 | 4.57 / 3.79 / 2.95 |
| 16 | 6.47 | 5.77 | 4.21 | 5.77 | 4.31 | 6.48 | 6.11–6.93 | 4.47 | 4.76 | 4.46 | 4.75 | 4.91 / 3.60 / 2.49 |
| 32 | 7.26 | 7.15 | 5.97 | 7.15 | 5.02 | 7.49 | 6.96–8.14 | 4.61 | 5.49 | 4.59 | 5.46 | 4.56 / 2.88 / 1.78 |
| 64 | 7.63 | 8.10 | 7.43 | 8.09 | 5.67 | 8.38 | 7.77–9.16 | 4.63 | 6.24 | 4.61 | 6.15 | 3.68 / 2.00 / 1.13 |
| 128 | 7.81 | 8.56 | 8.45 | 8.55 | 6.27 | 9.89 | 9.13–10.81 | 4.63 | 6.99 | 4.61 | 6.85 | 2.78 / 1.34 / 0.72 |

Drafter `ngram index order`: target's token is rank 1 / in top 2 / 4 / 8 / 16: 55.1% / 69.7% / 82.3% / 89.9% / 94.4%

| nodes N | chain | 2 chains | 4 chains | comb2 | binary | fitted on dev | fitted: 95% CI | STRICT prompts: chain | STRICT: tree fitted on strict dev | MEMORISED: chain | MEMORISED: tree fitted on strict dev | fitted, clean: predicted ratio at alpha = 0.02 / 0.05 / 0.1 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 2.15 | 2.14 | — | 2.13 | 2.13 | 2.21 | 2.19–2.23 | 2.04 | 2.12 | 2.00 | 2.11 | 2.05 / 1.84 / 1.58 |
| 8 | 2.24 | 2.45 | 2.32 | 2.42 | 2.43 | 2.52 | 2.50–2.55 | 2.12 | 2.42 | 2.06 | 2.41 | 2.17 / 1.80 / 1.40 |
| 16 | 2.25 | 2.57 | 2.68 | 2.53 | 2.67 | 2.88 | 2.85–2.92 | 2.12 | 2.73 | 2.07 | 2.70 | 2.18 / 1.60 / 1.11 |
| 32 | 2.25 | 2.58 | 2.82 | 2.54 | 2.85 | 3.23 | 3.19–3.27 | 2.12 | 3.05 | 2.07 | 3.03 | 1.97 / 1.24 / 0.77 |
| 64 | 2.25 | 2.58 | 2.83 | 2.54 | 3.00 | 3.62 | 3.57–3.67 | 2.12 | 3.40 | 2.07 | 3.34 | 1.59 / 0.86 / 0.49 |
| 128 | 2.25 | 2.58 | 2.83 | 2.54 | 3.09 | 3.94 | 3.89–3.99 | 2.12 | 3.72 | 2.07 | 3.66 | 1.11 / 0.53 / 0.29 |


### The real loop (PyTorch, one thread; cloud CPU child container, not target hardware)

**28M_check** — drafter `self+context>=16|tinyA`; prompts {'clean': 300, 'memorised': 200, 'all': 500}
- baseline loop (k = 0) vs reference: 500 of 500 prompts identical
- k = 4: 500 of 500 prompts identical to the reference; clean: passes 11,060 (replay 11,060), tokens/pass 3.407, pass counts equal the replay on identical prompts: True; memorised: passes 9,286 (replay 9,286), tokens/pass 2.699, pass counts equal the replay on identical prompts: True; all: passes 20,346 (replay 20,346), tokens/pass 3.084, pass counts equal the replay on identical prompts: True
- k = 8: 500 of 500 prompts identical to the reference; clean: passes 8,628 (replay 8,628), tokens/pass 4.367, pass counts equal the replay on identical prompts: True; memorised: passes 8,148 (replay 8,148), tokens/pass 3.076, pass counts equal the replay on identical prompts: True; all: passes 16,776 (replay 16,776), tokens/pass 3.740, pass counts equal the replay on identical prompts: True
- k = 16: 500 of 500 prompts identical to the reference; clean: passes 7,417 (replay 7,417), tokens/pass 5.080, pass counts equal the replay on identical prompts: True; memorised: passes 7,742 (replay 7,742), tokens/pass 3.238, pass counts equal the replay on identical prompts: True; all: passes 15,159 (replay 15,159), tokens/pass 4.139, pass counts equal the replay on identical prompts: True

**28M_time** — drafter `self+context>=16|tinyA_65k`; prompts {'clean': 300, 'memorised': 200, 'all': 500}

clean prompts (60):

| config | tok/s (best round) | all rounds | speed-up vs plain greedy | if drafting were free | tokens/pass | drafted/pass | draft ms/pass | target ms/pass |
|---|---|---|---|---|---|---|---|---|
| greedy | 43.0 | 42.9, 39.0, 43.0 | 1 | 1 | 1.00 | 0.0 | 0.00 | 23.27 |
| k=4 | 84.1 | 80.5, 78.7, 84.1 | 1.96x | 1.98x | 4.03 | 3.9 | 0.53 | 47.39 |
| k=8 | 85.2 | 80.4, 85.2, 82.2 | 1.98x | 2.01x | 5.82 | 7.6 | 0.81 | 67.45 |
| k=16 | 126.2 | 106.1, 114.2, 126.2 | 2.94x | 2.99x | 7.73 | 14.5 | 1.20 | 60.06 |

memorised prompts (40):

| config | tok/s (best round) | all rounds | speed-up vs plain greedy | if drafting were free | tokens/pass | drafted/pass | draft ms/pass | target ms/pass |
|---|---|---|---|---|---|---|---|---|
| greedy | 44.7 | 42.6, 40.6, 44.7 | 1 | 1 | 1.00 | 0.0 | 0.00 | 22.38 |
| k=4 | 55.4 | 52.8, 53.4, 55.4 | 1.24x | 1.26x | 2.70 | 3.9 | 0.92 | 47.87 |
| k=8 | 44.9 | 40.2, 44.9, 44.6 | 1.00x | 1.02x | 3.14 | 7.7 | 1.32 | 68.57 |
| k=16 | 58.9 | 46.2, 49.0, 58.9 | 1.32x | 1.35x | 3.33 | 14.8 | 1.46 | 55.05 |

all prompts (100):

| config | tok/s (best round) | all rounds | speed-up vs plain greedy | if drafting were free | tokens/pass | drafted/pass | draft ms/pass | target ms/pass |
|---|---|---|---|---|---|---|---|---|
| greedy | 43.6 | 42.8, 39.6, 43.6 | 1 | 1 | 1.00 | 0.0 | 0.00 | 22.92 |
| k=4 | 69.9 | 66.7, 66.3, 69.9 | 1.60x | 1.63x | 3.38 | 3.9 | 0.72 | 47.63 |
| k=8 | 62.9 | 57.7, 62.9, 61.7 | 1.44x | 1.47x | 4.35 | 7.6 | 1.09 | 68.06 |
| k=16 | 87.0 | 70.2, 74.9, 87.0 | 1.99x | 2.04x | 5.08 | 14.7 | 1.36 | 57.04 |

alpha (marginal cost of a verified position relative to a one-position pass): k=1: 0.126, k=2: 0.082, k=4: 0.186, k=8: 0.167, k=16: 0.098, k=32: 0.074; pass seconds: 0: 21.01 ms, 1: 23.66 ms, 2: 24.43 ms, 4: 36.66 ms, 8: 49.12 ms, 16: 53.85 ms, 32: 70.46 ms

**8M_check** — drafter `self+context>=16|tinyA`; prompts {'clean': 300, 'memorised': 200, 'all': 500}
- baseline loop (k = 0) vs reference: 500 of 500 prompts identical
- k = 4: 500 of 500 prompts identical to the reference; clean: passes 10,355 (replay 10,355), tokens/pass 3.636, pass counts equal the replay on identical prompts: True; memorised: passes 8,896 (replay 8,896), tokens/pass 2.837, pass counts equal the replay on identical prompts: True; all: passes 19,251 (replay 19,251), tokens/pass 3.267, pass counts equal the replay on identical prompts: True
- k = 8: 500 of 500 prompts identical to the reference; clean: passes 7,670 (replay 7,670), tokens/pass 4.909, pass counts equal the replay on identical prompts: True; memorised: passes 7,565 (replay 7,565), tokens/pass 3.336, pass counts equal the replay on identical prompts: True; all: passes 15,235 (replay 15,235), tokens/pass 4.128, pass counts equal the replay on identical prompts: True
- k = 16: 500 of 500 prompts identical to the reference; clean: passes 6,345 (replay 6,345), tokens/pass 5.934, pass counts equal the replay on identical prompts: True; memorised: passes 7,131 (replay 7,131), tokens/pass 3.539, pass counts equal the replay on identical prompts: True; all: passes 13,476 (replay 13,476), tokens/pass 4.667, pass counts equal the replay on identical prompts: True

**8M_time** — drafter `self+context>=16|tinyA`; prompts {'clean': 300, 'memorised': 200, 'all': 500}

clean prompts (60):

| config | tok/s (best round) | all rounds | speed-up vs plain greedy | if drafting were free | tokens/pass | drafted/pass | draft ms/pass | target ms/pass |
|---|---|---|---|---|---|---|---|---|
| greedy | 142.8 | 142.8, 134.1, 95.4 | 1 | 1 | 1.00 | 0.0 | 0.00 | 7.00 |
| k=4 | 294.3 | 294.3, 224.5, 194.9 | 2.06x | 2.12x | 3.96 | 3.9 | 0.35 | 13.10 |
| k=8 | 254.9 | 254.9, 246.7, 200.8 | 1.79x | 1.84x | 5.69 | 7.7 | 0.65 | 21.65 |
| k=16 | 310.2 | 310.2, 300.1, 267.5 | 2.17x | 2.27x | 7.45 | 14.8 | 1.02 | 23.00 |

memorised prompts (40):

| config | tok/s (best round) | all rounds | speed-up vs plain greedy | if drafting were free | tokens/pass | drafted/pass | draft ms/pass | target ms/pass |
|---|---|---|---|---|---|---|---|---|
| greedy | 142.0 | 142.0, 139.0, 87.8 | 1 | 1 | 1.00 | 0.0 | 0.00 | 7.04 |
| k=4 | 193.4 | 193.4, 164.5, 131.9 | 1.36x | 1.42x | 2.82 | 3.9 | 0.57 | 14.02 |
| k=8 | 163.6 | 163.6, 141.3, 110.2 | 1.15x | 1.21x | 3.30 | 7.7 | 0.89 | 19.29 |
| k=16 | 140.2 | 140.2, 133.9, 125.2 | 0.99x | 1.04x | 3.49 | 14.8 | 1.38 | 23.55 |

all prompts (100):

| config | tok/s (best round) | all rounds | speed-up vs plain greedy | if drafting were free | tokens/pass | drafted/pass | draft ms/pass | target ms/pass |
|---|---|---|---|---|---|---|---|---|
| greedy | 142.5 | 142.5, 136.0, 92.2 | 1 | 1 | 1.00 | 0.0 | 0.00 | 7.02 |
| k=4 | 243.8 | 243.8, 196.1, 163.9 | 1.71x | 1.77x | 3.41 | 3.9 | 0.46 | 13.54 |
| k=8 | 208.7 | 208.7, 190.3, 151.4 | 1.46x | 1.52x | 4.42 | 7.7 | 0.78 | 20.40 |
| k=16 | 209.4 | 209.4, 201.0, 184.3 | 1.47x | 1.55x | 5.14 | 14.8 | 1.23 | 23.32 |

alpha (marginal cost of a verified position relative to a one-position pass): k=1: 0.374, k=2: 0.257, k=4: 0.305, k=8: 0.293, k=16: 0.110, k=32: 0.095; pass seconds: 0: 9.23 ms, 1: 12.68 ms, 2: 13.96 ms, 4: 20.49 ms, 8: 30.89 ms, 16: 25.53 ms, 32: 37.19 ms


### Verbatim reproduction of train text (runs of >= 32 tokens found in the raw train file), test + extra prompts

| Continuation | subset | prompts | prompts with a verbatim run >= 32 | continuation tokens inside such runs | prompt + whole continuation verbatim | mean longest run |
|---|---|---|---|---|---|---|
| human continuation (first 128 tokens) | clean | 300 | 1.0% | 0.3% | 0.0% | 16.1 |
| human continuation (first 128 tokens) | memorised | 200 | 100.0% | 100.0% | 100.0% | 126.2 |
| human continuation (first 128 tokens) | strict | 153 | 0.0% | 0.0% | 0.0% | 13.1 |
| TinyStories-28M greedy continuation | clean | 300 | 11.0% | 3.8% | 0.0% | 22.7 |
| TinyStories-28M greedy continuation | memorised | 200 | 4.0% | 1.5% | 0.0% | 19.6 |
| TinyStories-28M greedy continuation | strict | 153 | 2.6% | 1.0% | 0.0% | 18.4 |
| TinyStories-8M greedy continuation | clean | 300 | 16.0% | 5.4% | 0.0% | 22.0 |
| TinyStories-8M greedy continuation | memorised | 200 | 2.0% | 0.7% | 0.0% | 18.7 |
| TinyStories-8M greedy continuation | strict | 153 | 2.6% | 0.8% | 0.0% | 18.8 |
| TinyStories-3M greedy continuation | clean | 300 | 2.7% | 0.8% | 0.0% | 21.0 |
| TinyStories-3M greedy continuation | memorised | 200 | 0.0% | 0.0% | 0.0% | 18.6 |
| TinyStories-3M greedy continuation | strict | 153 | 0.0% | 0.0% | 0.0% | 18.1 |

### Layout check: published models on w7's 1,891 evaluation stories (all stories, contaminated set) in the file layout (one NL between paragraphs) and in their own layout (NL NL)

| Model | bits/byte, file layout (as w7) | bits/byte, model's layout | difference | mean bits of the token after a single NL | after NL NL | top-1 file / own |
|---|---|---|---|---|---|---|
| 1M | 0.783 | 0.764 | 0.018 | 7.30 | 2.84 | 48.9% / 50.5% |
| 3M | 0.627 | 0.605 | 0.022 | 7.79 | 2.48 | 56.1% / 57.5% |
| 8M | 0.524 | 0.503 | 0.022 | 7.16 | 2.20 | 61.1% / 62.6% |
| 28M | 0.461 | 0.439 | 0.022 | 6.95 | 2.02 | 64.5% / 65.9% |
| 33M | 0.467 | 0.445 | 0.022 | 6.86 | 2.10 | 64.2% / 65.6% |
