
### D1 TinyStoriesV2-GPT4 (same genre, GPT-4 only)

Base two-level model (a): **0.674** bits/byte on this domain, 0.701 on the original evaluation set; true token in the 64-candidate list 93.2%.

| added tokens | b write | c replace | d two-level FT, small budget | d two-level FT, large budget | d full-softmax FT, small | d full-softmax FT, large | d then write (large) | e write + FT | e write + 6 scalars |
|---|---|---|---|---|---|---|---|---|---|
| 1e5 | 0.673 (0.701) | 0.892 (1.117) | - | - | - | - | - | - | - |
| 1e6 | 0.672 (0.701) | 0.760 (0.998) | - | - | - | - | - | - | - |
| 1e7 | 0.663 (0.701) | 0.678 (0.912) | - | - | - | - | - | - | - |
| 5e7 | 0.646 (0.702) | 0.646 (0.871) | - | - | - | - | - | - | - |

CPU-seconds (all threads summed; fine-tuning on 4 threads, writing on 1):

| added tokens | b write | c build | d two-level small / large | d full small / large | e fine-tune part | e 6 scalars |
|---|---|---|---|---|---|---|
| 1e5 | 0.9 | 0.1 | - / - | - / - | - | - |
| 1e6 | 2.9 | 0.6 | - / - | - / - | - | - |
| 1e7 | 8.7 | 5.0 | - / - | - / - | - | - |
| 5e7 | 20.1 | 23.6 | - / - | - / - | - | - |

### D2 WikiText-103 (far out of domain)

Base two-level model (a): **3.468** bits/byte on this domain, 0.701 on the original evaluation set; true token in the 64-candidate list 48.1%.

| added tokens | b write | c replace | d two-level FT, small budget | d two-level FT, large budget | d full-softmax FT, small | d full-softmax FT, large | d then write (large) | e write + FT | e write + 6 scalars |
|---|---|---|---|---|---|---|---|---|---|
| 1e5 | 2.922 (0.701) | 2.851 (1.555) | - | - | - | - | - | - | - |
| 1e6 | 2.529 (0.701) | 2.390 (1.504) | - | - | - | - | - | - | - |
| 1e7 | 2.199 (0.702) | 2.125 (1.452) | - | - | - | - | - | - | - |
| 5e7 | 2.032 (0.704) | 1.996 (1.416) | - | - | - | - | - | - | - |

CPU-seconds (all threads summed; fine-tuning on 4 threads, writing on 1):

| added tokens | b write | c build | d two-level small / large | d full small / large | e fine-tune part | e 6 scalars |
|---|---|---|---|---|---|---|
| 1e5 | 0.5 | 0.1 | - / - | - / - | - | - |
| 1e6 | 2.5 | 0.8 | - / - | - / - | - | - |
| 1e7 | 13.0 | 8.7 | - / - | - / - | - | - |
| 5e7 | 40.4 | 42.2 | - / - | - / - | - | - |

### D3 TinyStories with invented character names

Base two-level model (a): **1.076** bits/byte on this domain, 0.701 on the original evaluation set; true token in the 64-candidate list 83.8%.

| added tokens | b write | c replace | d two-level FT, small budget | d two-level FT, large budget | d full-softmax FT, small | d full-softmax FT, large | d then write (large) | e write + FT | e write + 6 scalars |
|---|---|---|---|---|---|---|---|---|---|
| 1e5 | 0.854 (0.701) | 1.178 (1.101) | - | - | - | - | - | - | - |
| 1e6 | 0.800 (0.701) | 0.984 (0.948) | - | - | - | - | - | - | - |
| 1e7 | 0.779 (0.701) | 0.874 (0.845) | - | - | - | - | - | - | - |

CPU-seconds (all threads summed; fine-tuning on 4 threads, writing on 1):

| added tokens | b write | c build | d two-level small / large | d full small / large | e fine-tune part | e 6 scalars |
|---|---|---|---|---|---|---|
| 1e5 | 0.7 | 0.1 | - / - | - / - | - | - |
| 1e6 | 3.3 | 0.7 | - / - | - / - | - | - |
| 1e7 | 10.4 | 6.4 | - / - | - / - | - | - |

Bits per occurrence of a character name (sum over the name's tokens); original names on the original evaluation set for reference:

| added tokens | a base | b write | c replace | d two-level FT large | d full FT large | e write + FT | familiar names, base model, original set |
|---|---|---|---|---|---|---|---|
| 1e5 | 57.2 | 23.5 | 17.2 | - | - | - | 2.9 |
| 1e6 | 57.2 | 15.7 | 11.1 | - | - | - | 2.9 |
| 1e7 | 57.2 | 12.7 | 10.2 | - | - | - | 2.9 |
