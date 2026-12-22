
### D1 TinyStoriesV2-GPT4 (same genre, GPT-4 only)

Base two-level model (a): **0.674** bits/byte on this domain, 0.701 on the original evaluation set; true token in the 64-candidate list 93.2%.
Base full-softmax model, same core: **0.706** on this domain, 0.780 on the original set.

Fine-tuning budgets (gradient tokens): 1e5 added -> 1e5 (1 epoch) / 1e6 (10 epochs); 1e6 -> 1e6 / 4e6; 1e7 -> 1e7 (1 epoch). e: 1e5, 1e6, 1e6 gradient tokens on the last 20% of the text.

| added tokens | b write | c replace | d two-level FT, small budget | d two-level FT, large budget | d full-softmax FT, small | d full-softmax FT, large | d then write (small / large budget) | e write + FT | e write + 6 scalars |
|---|---|---|---|---|---|---|---|---|---|
| 1e5 | 0.673 (0.701) | 0.892 (1.117) | - | - | - | - | - / - | - | - |
| 1e6 | 0.672 (0.701) | 0.760 (0.998) | - | - | - | - | - / - | - | - |
| 1e7 | 0.663 (0.701) | 0.678 (0.912) | - | - | - | - | - / - | - | - |
| 5e7 | 0.646 (0.702) | 0.646 (0.871) | - | - | - | - | - / - | - | - |

CPU-seconds (all threads summed; fine-tuning on 4 threads, writing on 1):

| added tokens | b write | c build | d two-level small / large | d full small / large | e fine-tune part | e 6 scalars |
|---|---|---|---|---|---|---|
| 1e5 | 0.9 | 0.1 | - / - | - / - | - | - |
| 1e6 | 2.9 | 0.6 | - / - | - / - | - | - |
| 1e7 | 8.7 | 5.0 | - / - | - / - | - | - |
| 5e7 | 20.1 | 23.6 | - / - | - / - | - | - |

Count-tail ("memory-ready") model, same core: base **0.741** on this domain, 0.755 on the original set.

| added tokens | b' write (index + tail) | c' replace (index + tail) | write CPU-s incl. tail |
|---|---|---|---|
| 1e5 | 0.740 (0.755) | 1.087 (1.432) | 2.4 |
| 1e6 | 0.738 (0.755) | 0.866 (1.218) | 3.7 |
| 1e7 | 0.726 (0.755) | 0.747 (1.086) | 9.4 |

### D2 WikiText-103 (far out of domain)

Base two-level model (a): **3.468** bits/byte on this domain, 0.701 on the original evaluation set; true token in the 64-candidate list 48.1%.
Base full-softmax model, same core: **3.944** on this domain, 0.780 on the original set.

Fine-tuning budgets (gradient tokens): 1e5 added -> 1e5 (1 epoch) / 1e6 (10 epochs); 1e6 -> 1e6 / 4e6; 1e7 -> 1e7 (1 epoch). e: 1e5, 1e6, 1e6 gradient tokens on the last 20% of the text.

| added tokens | b write | c replace | d two-level FT, small budget | d two-level FT, large budget | d full-softmax FT, small | d full-softmax FT, large | d then write (small / large budget) | e write + FT | e write + 6 scalars |
|---|---|---|---|---|---|---|---|---|---|
| 1e5 | 2.922 (0.701) | 2.851 (1.555) | 2.731 (1.677) | 2.567 (1.924) | 3.512 (2.948) | 2.722 (2.395) | 2.635 (1.679) / 2.723 (1.929) | 2.565 (0.769) | 2.883 (0.725) |
| 1e6 | 2.529 (0.701) | 2.390 (1.504) | 2.173 (1.475) | 1.990 (1.738) | 2.164 (2.050) | 1.993 (2.299) | 2.187 (1.489) / 2.090 (1.763) | 2.085 (0.888) | 2.511 (0.713) |
| 1e7 | 2.199 (0.702) | 2.125 (1.452) | - | 1.768 (1.796) | - | 1.742 (2.303) | - / 1.817 (1.860) | 1.839 (0.876) | 2.175 (0.710) |
| 5e7 | 2.032 (0.704) | 1.996 (1.416) | - | - | - | - | - / - | - | - |

CPU-seconds (all threads summed; fine-tuning on 4 threads, writing on 1):

| added tokens | b write | c build | d two-level small / large | d full small / large | e fine-tune part | e 6 scalars |
|---|---|---|---|---|---|---|
| 1e5 | 0.5 | 0.1 | 39 / 914 | 75 / 248 | 30 | 32 |
| 1e6 | 2.5 | 0.8 | 329 / 1282 | 258 / 999 | 347 | 34 |
| 1e7 | 13.0 | 8.7 | - / 3415 | - / 2613 | 326 | 29 |
| 5e7 | 40.4 | 42.2 | - / - | - / - | - | - |

Count-tail ("memory-ready") model, same core: base **3.695** on this domain, 0.755 on the original set.

| added tokens | b' write (index + tail) | c' replace (index + tail) | write CPU-s incl. tail |
|---|---|---|---|
| 1e5 | 3.002 (0.755) | 2.667 (2.720) | 1.8 |
| 1e6 | 2.508 (0.755) | 2.185 (2.632) | 4.3 |
| 1e7 | 2.081 (0.757) | 1.911 (2.533) | 15.4 |
| 5e7 | 1.872 (0.761) | 1.786 (2.496) | 41.3 |

### D3 TinyStories with invented character names

Base two-level model (a): **1.076** bits/byte on this domain, 0.701 on the original evaluation set; true token in the 64-candidate list 83.8%.
Base full-softmax model, same core: **1.078** on this domain, 0.780 on the original set.

Fine-tuning budgets (gradient tokens): 1e5 added -> 1e5 (1 epoch) / 1e6 (10 epochs); 1e6 -> 1e6 / 4e6; 1e7 -> 1e7 (1 epoch). e: 1e5, 1e6, 1e6 gradient tokens on the last 20% of the text.

| added tokens | b write | c replace | d two-level FT, small budget | d two-level FT, large budget | d full-softmax FT, small | d full-softmax FT, large | d then write (small / large budget) | e write + FT | e write + 6 scalars |
|---|---|---|---|---|---|---|---|---|---|
| 1e5 | 0.854 (0.701) | 1.178 (1.101) | 0.934 (0.782) | 0.924 (0.898) | 0.958 (0.831) | 0.944 (0.916) | 0.862 (0.783) / 0.925 (0.899) | 0.839 (0.711) | 0.853 (0.704) |
| 1e6 | 0.799 (0.701) | 0.981 (0.946) | 0.774 (0.778) | 0.760 (0.828) | 0.840 (0.832) | 0.816 (0.869) | 0.763 (0.780) / 0.764 (0.831) | 0.757 (0.719) | 0.797 (0.701) |
| 1e7 | 0.779 (0.701) | 0.874 (0.846) | - | 0.709 (0.828) | - | 0.778 (0.898) | - / 0.718 (0.834) | 0.737 (0.717) | 0.774 (0.702) |
| 5e7 | 0.772 (0.701) | 0.829 (0.805) | - | - | - | - | - / - | - | - |

CPU-seconds (all threads summed; fine-tuning on 4 threads, writing on 1):

| added tokens | b write | c build | d two-level small / large | d full small / large | e fine-tune part | e 6 scalars |
|---|---|---|---|---|---|---|
| 1e5 | 0.7 | 0.1 | 34 / 341 | 26 / 263 | 33 | 37 |
| 1e6 | 3.2 | 0.7 | 340 / 1326 | 270 / 1065 | 321 | 31 |
| 1e7 | 12.3 | 6.5 | - / 3248 | - / 2545 | 318 | 31 |
| 5e7 | 28.7 | 31.4 | - / - | - / - | - | - |

Count-tail ("memory-ready") model, same core: base **1.184** on this domain, 0.755 on the original set.

| added tokens | b' write (index + tail) | c' replace (index + tail) | write CPU-s incl. tail |
|---|---|---|---|
| 1e5 | 0.919 (0.755) | 1.402 (1.440) | 2.4 |
| 1e6 | 0.853 (0.755) | 1.084 (1.187) | 5.3 |
| 1e7 | 0.823 (0.755) | 0.930 (1.055) | 13.5 |
| 5e7 | 0.810 (0.756) | 0.871 (1.013) | 26.8 |

Bits per occurrence of a character name (sum over the name's tokens); original names on the original evaluation set for reference:

| added tokens | a base | b write | c replace | d two-level FT large | d full FT large | e write + FT | familiar names, base model, original set |
|---|---|---|---|---|---|---|---|
| 1e5 | 57.2 | 23.5 | 17.2 | 14.0 | 13.5 | 20.5 | 2.9 |
| 1e6 | 57.2 | 15.6 | 11.1 | 5.2 | 5.7 | 8.9 | 2.9 |
| 1e7 | 57.2 | 12.7 | 10.1 | 3.6 | 4.1 | 7.1 | 2.9 |
| 5e7 | 57.2 | 11.2 | 9.8 | - | - | - | 2.9 |

### Writing against fine-tuning: gain and cost

Gain = bits/byte below the unchanged base two-level model (a) on the domain's evaluation set. Fine-tuning = the two-level model fine-tuned on the same text, larger budget (condition d). Cost = CPU-seconds (all threads; write = clean single-thread timing).

| domain | added tokens | gain of writing (b) | gain of fine-tuning (d) | gain of both (e) | b as share of d | write CPU-s | fine-tune CPU-s | cost share | full-softmax FT reaches | b reaches |
|---|---|---|---|---|---|---|---|---|---|---|
| d2 | 1e5 | 0.546 | 0.901 | 0.903 | 61% | 0.5 | 914 | 0.05% | 2.722 | 2.922 |
| d2 | 1e6 | 0.939 | 1.478 | 1.384 | 64% | 2.2 | 1282 | 0.17% | 1.993 | 2.529 |
| d2 | 1e7 | 1.269 | 1.701 | 1.630 | 75% | 11.8 | 3415 | 0.34% | 1.742 | 2.199 |
| d3 | 1e5 | 0.222 | 0.152 | 0.237 | 146% | 0.6 | 341 | 0.18% | 0.944 | 0.854 |
| d3 | 1e6 | 0.277 | 0.317 | 0.319 | 88% | 2.6 | 1326 | 0.20% | 0.816 | 0.799 |
| d3 | 1e7 | 0.297 | 0.367 | 0.339 | 81% | 9.0 | 3248 | 0.28% | 0.778 | 0.779 |

### Cost of the write and of the lookup (one thread, idle machine; cloud CPU, not target hardware)

Rebuilding the main index alone from scratch (2e8 tokens): 100 s, ~8.8 GB peak. Main index 812 MB + 203 MB of counts kept for merging.

| domain | added tokens | write s | tokens/s | delta state MB | overlay MB | lookup ns/position: main index | main + overlay (domain text) | ratio | main + overlay (original text) | ratio | context lookups answered by the overlay (domain / original) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| d1 | 1e5 | 0.65 | 153k | 1 | 29 | 1860 | 2131 | 1.15 | 2435 | 1.21 | 30% / 23% |
| d1 | 1e6 | 2.40 | 417k | 8 | 110 | 1963 | 2065 | 1.05 | 2538 | 1.28 | 44% / 37% |
| d1 | 1e7 | 7.15 | 1398k | 47 | 267 | 2132 | 2243 | 1.05 | 2567 | 1.26 | 52% / 47% |
| d1 | 5e7 | 17.24 | 2900k | 148 | 434 | 1919 | 2058 | 1.07 | 2491 | 1.23 | 53% / 51% |
| d2 | 1e5 | 0.46 | 219k | 1 | 14 | 2050 | 2374 | 1.16 | 2867 | 1.30 | 56% / 10% |
| d2 | 1e6 | 2.21 | 452k | 10 | 53 | 2184 | 2635 | 1.21 | 2645 | 1.39 | 69% / 18% |
| d2 | 1e7 | 11.80 | 848k | 78 | 199 | 1997 | 2414 | 1.21 | 2838 | 1.41 | 71% / 26% |
| d2 | 5e7 | 33.21 | 1506k | 297 | 512 | 2119 | 2494 | 1.18 | 2795 | 1.29 | 68% / 31% |
| d3 | 1e5 | 0.61 | 165k | 1 | 28 | 1944 | 2369 | 1.22 | 2404 | 1.20 | 31% / 23% |
| d3 | 1e6 | 2.62 | 382k | 9 | 129 | 2002 | 2508 | 1.25 | 2631 | 1.26 | 47% / 39% |
| d3 | 1e7 | 9.11 | 1098k | 60 | 334 | 2033 | 2359 | 1.16 | 2514 | 1.23 | 56% / 50% |
| d3 | 5e7 | 23.20 | 2155k | 203 | 538 | 2330 | 2426 | 1.04 | 3018 | 1.29 | 58% / 52% |
