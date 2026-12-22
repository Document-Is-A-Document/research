Test positions scored: 321472 (301006 outside the overlap spans). d=128, 2 layers, m=64, 20M gradient tokens from the last 20% of train, index = first 80%.

| model | index in RAM (tokens) | index tables in RAM | vs one table | test bits/token | outside overlap | bits/byte | top-1 | true token in list | tail needed | table rows read per token | train s (lookup s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| two-level, whole index (one table) | 100.00% | 1304 MB | 100.0% | 5.4907 | 5.6338 | 1.3710 | 34.14% | 76.57% | 37.9% | 948 | 5101 (348) |
| two-level, paged working set f=20% | 19.67% | 574 MB | 44.0% | 5.4111 | 5.5688 | 1.3511 | 35.18% | 77.81% | 36.4% | 8733 | 6681 (3137) |
| two-level, paged working set f=5% | 4.95% | 141 MB | 10.8% | 5.3994 | 5.5740 | 1.3482 | 35.56% | 77.75% | 36.3% | 3722 | 5267 (1165) |
| two-level, paged working set f=1% | 0.99% | 28 MB | 2.1% | 5.5341 | 5.7027 | 1.3818 | 34.79% | 75.31% | 39.6% | 1105 | 3859 (407) |
| two-level, fixed random shards f=20% | 19.60% | 340 MB | 26.0% | 5.8797 | 5.9521 | 1.4681 | 30.40% | 71.35% | 48.7% | 987 | 4802 (326) |
| two-level, fixed random shards f=5% | 4.93% | 135 MB | 10.4% | 6.1860 | 6.2050 | 1.5446 | 27.23% | 65.40% | 57.9% | 3916 | 5254 (1043) |
| full softmax, same core, no index (n6_dense_d128L2) | 0 | 0 | 0 | 6.5158 | 6.5382 | 1.6269 | - | - | - | 0 | 2495 |
| count tier only, Kneser-Ney 5, full index | | | | 5.6063 | 5.8130 | | | | | | |
| count tier only, Kneser-Ney 5, selected 5% | | | | 5.4704 | 5.6882 | | | | | | |
| count tier only, Kneser-Ney 5, selected 20% | | | | 5.4502 | 5.6558 | | | | | | |
| count tier only, Kneser-Ney 5, selected 1% | | | | 5.8304 | 6.0441 | | | | | | |
| count tier only, Kneser-Ney 5, random shards 5% | | | | 7.3034 | 7.3036 | | | | | | |
| count tier only, Kneser-Ney 5, random shards 20% | | | | 6.4154 | 6.5195 | | | | | | |

| ensemble (probabilities mixed, weight from validation) | weight of the first | test bits/token | outside overlap |
|---|---|---|---|
| paged_f05 + full | 0.600 | 5.2425 | 5.4002 |
| paged_f01 + full | 0.525 | 5.1986 | 5.3547 |
| paged_f20 + full | 0.650 | 5.3390 | 5.4889 |
| paged_f05 + dense | 0.800 | 5.3321 | 5.4901 |
| full + dense | 0.825 | 5.4237 | 5.5538 |
| rand_f05 + dense | 0.675 | 6.0973 | 6.1163 |
