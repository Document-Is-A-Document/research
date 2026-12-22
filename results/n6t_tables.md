TinyStories (clean), index = first 200M train tokens, evaluation stream 359050 tokens, 1888 stories (247 flagged as near-duplicates and excluded from 'strict').
Full index: 3.7279 bits/token on all, 3.8365 on the strict subset.

| run | selection | f | loaded | eval tokens | bits all | full on same | diff | bits strict | full strict | diff | unpaged prefix of the same size, same positions | main policy, same positions | index tokens loaded per text token |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ts_sel_f002 | topic, every 64, W=1024, keep=2, hold | 0.2% | 0.20% | 359050 | 4.8549 | 3.7279 | +1.1270 | 4.9816 | 3.8365 | +1.1451 | 5.3447 | 4.8549 | 3395 |
| ts_sel_f01 | topic, every 64, W=1024, keep=2, hold | 1% | 0.99% | 359050 | 4.2635 | 3.7279 | +0.5356 | 4.3832 | 3.8365 | +0.5467 | 4.7134 | 4.2635 | 13688 |
| ts_sel_f01_b16_100k | topic, every 16, W=1024, keep=2, hold | 1% | 0.99% | 99995 | 3.9439 | 3.5913 | +0.3526 | 4.0553 | 3.6794 | +0.3759 | 4.6181 | 4.1267 | 20044 |
| ts_sel_f01_noreset_W256_100k | topic, every 64, W=256, keep=2, no reset | 1% | 0.99% | 99995 | 4.4371 | 3.5913 | +0.8457 | 4.5383 | 3.6794 | +0.8589 | 4.6181 | 4.1267 | 8769 |
| ts_sel_f05_60k | topic, every 64, W=1024, keep=2, hold | 5% | 4.95% | 59995 | 3.4059 | 3.3027 | +0.1032 | 3.4727 | 3.3548 | +0.1180 | 3.8875 | nan | 45328 |
| ts_prefix_f002 | prefix of the index (unpaged) | 0.2% | 0.20% | 359050 | 5.3447 | 3.7279 | +1.6169 | 5.4389 | 3.8365 | +1.6025 | 5.3447 | 4.8549 | 0 |
| ts_rand_f002_s0 | random shards | 0.2% | 0.20% | 359050 | 5.9319 | 3.7279 | +2.2040 | 6.0787 | 3.8365 | +2.2422 | 5.3447 | 4.8549 | 0 |
| ts_prefix_f01 | prefix of the index (unpaged) | 1% | 1.00% | 359050 | 4.7134 | 3.7279 | +0.9855 | 4.8227 | 3.8365 | +0.9863 | 4.7134 | 4.2635 | 0 |
| ts_rand_f01_s0 | random shards | 1% | 0.99% | 359050 | 5.0489 | 3.7279 | +1.3210 | 5.1472 | 3.8365 | +1.3108 | 4.7134 | 4.2635 | 0 |
| ts_rand_f01_s1 | random shards | 1% | 0.98% | 359050 | 5.0123 | 3.7279 | +1.2844 | 5.1083 | 3.8365 | +1.2718 | 4.7134 | 4.2635 | 0 |
| ts_prefix_f05 | prefix of the index (unpaged) | 5% | 5.00% | 359050 | 4.2824 | 3.7279 | +0.5545 | 4.3962 | 3.8365 | +0.5598 | 4.2824 | nan | 0 |
| ts_rand_f05_s0 | random shards | 5% | 4.96% | 359050 | 4.4031 | 3.7279 | +0.6753 | 4.5168 | 3.8365 | +0.6804 | 4.2824 | nan | 0 |
| ts_prefix_f20 | prefix of the index (unpaged) | 20% | 20.00% | 359050 | 3.9894 | 3.7279 | +0.2615 | 4.0999 | 3.8365 | +0.2634 | 3.9894 | nan | 0 |
