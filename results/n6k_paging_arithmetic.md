ESTIMATE. Mean test article: 5359 tokens. Per-shard table bytes per index token: successor index (two-level head) 26.1, Kneser-Ney order-5 tables 79.5.

| run (f, policy) | bits vs full index | format | RAM held | mean shard | read one shard | index tokens read per text token (article start / later) | bytes read per text token | text tokens between shard loads | tokens/s ceiling (whole stream / inside an article) | cold start | working-set turnovers per article |
|---|---|---|---|---|---|---|---|---|---|---|---|
| t_sel_f005 (0.5%, every 64 tokens, keep 2, W 1024) | +0.534 | successor index (two-level head) | 14 MB | 1.85 MB | 1.51 ms | 476 (1618 / 338) | 12.4 kB | 109 | 96074 / 129660 | 10 ms | 4.78 |
| t_sel_f005 (0.5%, every 64 tokens, keep 2, W 1024) | +0.534 | Kneser-Ney order-5 tables | 42 MB | 5.64 MB | 4.36 ms | 476 (1618 / 338) | 37.8 kB | 109 | 33902 / 46965 | 32 ms | 4.78 |
| t_sel_f01 (1%, every 64 tokens, keep 2, W 1024) | +0.224 | successor index (two-level head) | 28 MB | 2.25 MB | 1.81 ms | 709 (2885 / 448) | 18.5 kB | 98 | 66203 / 100324 | 21 ms | 3.56 |
| t_sel_f01 (1%, every 64 tokens, keep 2, W 1024) | +0.224 | Kneser-Ney order-5 tables | 85 MB | 6.84 MB | 5.26 ms | 709 (2885 / 448) | 56.4 kB | 98 | 22958 / 35810 | 64 ms | 3.56 |
| t_sel_f02 (2%, every 64 tokens, keep 2, W 1024) | +0.008 | successor index (two-level head) | 56 MB | 2.47 MB | 1.98 ms | 1055 (5269 / 548) | 27.5 kB | 80 | 45136 / 81929 | 42 ms | 2.65 |
| t_sel_f02 (2%, every 64 tokens, keep 2, W 1024) | +0.008 | Kneser-Ney order-5 tables | 170 MB | 7.52 MB | 5.77 ms | 1055 (5269 / 548) | 83.8 kB | 80 | 15512 / 29249 | 128 ms | 2.65 |
| t_sel_f05 (5%, every 64 tokens, keep 2, W 1024) | -0.136 | successor index (two-level head) | 139 MB | 2.74 MB | 2.17 ms | 2059 (12093 / 853) | 53.8 kB | 48 | 23341 / 52198 | 105 ms | 2.07 |
| t_sel_f05 (5%, every 64 tokens, keep 2, W 1024) | -0.136 | Kneser-Ney order-5 tables | 424 MB | 8.32 MB | 6.38 ms | 2059 (12093 / 853) | 163.7 kB | 48 | 7970 / 18730 | 319 ms | 2.07 |
| t_sel_f10 (10%, every 64 tokens, keep 2, W 1024) | -0.168 | successor index (two-level head) | 278 MB | 2.83 MB | 2.24 ms | 3329 (20735 / 1237) | 87.0 kB | 30 | 14451 / 35571 | 209 ms | 1.68 |
| t_sel_f10 (10%, every 64 tokens, keep 2, W 1024) | -0.168 | Kneser-Ney order-5 tables | 845 MB | 8.61 MB | 6.59 ms | 3329 (20735 / 1237) | 264.6 kB | 30 | 4932 / 12863 | 636 ms | 1.68 |
| t_sel_f20 (20%, every 64 tokens, keep 2, W 1024) | -0.156 | successor index (two-level head) | 554 MB | 2.86 MB | 2.27 ms | 4263 (28229 / 1382) | 111.3 kB | 23 | 11275 / 31134 | 416 ms | 1.08 |
| t_sel_f20 (20%, every 64 tokens, keep 2, W 1024) | -0.156 | Kneser-Ney order-5 tables | 1685 MB | 8.70 MB | 6.66 ms | 4263 (28229 / 1382) | 338.8 kB | 23 | 3850 / 11421 | 1267 ms | 1.08 |
| t_sel_f05_keep4 (5%, every 64 tokens, keep 4, W 1024) | -0.125 | successor index (two-level head) | 139 MB | 2.65 MB | 2.11 ms | 1406 (9918 / 382) | 36.7 kB | 68 | 34122 / 108549 | 105 ms | 1.41 |
| t_sel_f05_keep4 (5%, every 64 tokens, keep 4, W 1024) | -0.125 | Kneser-Ney order-5 tables | 424 MB | 8.07 MB | 6.18 ms | 1406 (9918 / 382) | 111.7 kB | 68 | 11668 / 40720 | 319 ms | 1.41 |
| t_sel_f05_keep1 (5%, every 64 tokens, keep 1, W 1024) | -0.146 | successor index (two-level head) | 139 MB | 2.79 MB | 2.22 ms | 5440 (18141 / 3914) | 142.1 kB | 19 | 8861 / 12066 | 105 ms | 5.47 |
| t_sel_f05_keep1 (5%, every 64 tokens, keep 1, W 1024) | -0.146 | Kneser-Ney order-5 tables | 424 MB | 8.50 MB | 6.51 ms | 5440 (18141 / 3914) | 432.4 kB | 19 | 3020 / 4169 | 319 ms | 5.47 |
| t_sel_f05_b256 (5%, every 256 tokens, keep 2, W 1024) | -0.075 | successor index (two-level head) | 139 MB | 2.75 MB | 2.18 ms | 1701 (7409 / 758) | 44.4 kB | 59 | 28268 / 59338 | 105 ms | 1.71 |
| t_sel_f05_b256 (5%, every 256 tokens, keep 2, W 1024) | -0.075 | Kneser-Ney order-5 tables | 424 MB | 8.37 MB | 6.41 ms | 1701 (7409 / 758) | 135.2 kB | 59 | 9650 / 21158 | 319 ms | 1.71 |
| t_sel_f05_b1024 (5%, every 1024 tokens, keep 2, W 1024) | +0.136 | successor index (two-level head) | 139 MB | 2.78 MB | 2.21 ms | 1322 (1183 / 1354) | 34.5 kB | 78 | 36433 / 35626 | 105 ms | 1.33 |
| t_sel_f05_b1024 (5%, every 1024 tokens, keep 2, W 1024) | +0.136 | Kneser-Ney order-5 tables | 423 MB | 8.47 MB | 6.49 ms | 1322 (1183 / 1354) | 105.1 kB | 78 | 12423 / 12138 | 318 ms | 1.33 |
| t_sel_f05_noreset_W256 (5%, every 64 tokens, keep 2, W 256, no heading reset) | -0.115 | successor index (two-level head) | 139 MB | 2.74 MB | 2.18 ms | 5030 (11273 / 4279) | 131.4 kB | 20 | 9564 / 11133 | 105 ms | 5.06 |
| t_sel_f05_noreset_W256 (5%, every 64 tokens, keep 2, W 256, no heading reset) | -0.115 | Kneser-Ney order-5 tables | 423 MB | 8.34 MB | 6.39 ms | 5030 (11273 / 4279) | 399.8 kB | 20 | 3264 / 3824 | 318 ms | 5.06 |

Scaled to larger indexes (same RAM fraction, same traffic as a fraction of the working set):

| run | index on disk | working set in RAM | bytes read per text token | tokens/s ceiling | cold start | tokens a topic must last to amortise one working set at 10,000 tok/s |
|---|---|---|---|---|---|---|
| t_sel_f02 (2%) | 2.8 GB | 0.06 GB | 27 kB | 48539 | 0.0 s | 417 |
| t_sel_f02 (2%) | 30 GB | 0.59 GB | 294 kB | 4530 | 0.4 s | 4469 |
| t_sel_f02 (2%) | 300 GB | 5.94 GB | 2936 kB | 453 | 4.5 s | 44693 |
| t_sel_f02 (2%) | 1000 GB | 19.81 GB | 9786 kB | 136 | 14.9 s | 148975 |
| t_sel_f05 (5%) | 2.8 GB | 0.14 GB | 54 kB | 24857 | 0.1 s | 1041 |
| t_sel_f05 (5%) | 30 GB | 1.48 GB | 573 kB | 2320 | 1.1 s | 11156 |
| t_sel_f05 (5%) | 300 GB | 14.84 GB | 5733 kB | 232 | 11.2 s | 111562 |
| t_sel_f05 (5%) | 1000 GB | 49.46 GB | 19109 kB | 70 | 37.2 s | 371874 |
