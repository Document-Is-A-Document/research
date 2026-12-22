Single thread, greedy, 112 new tokens after a 16-token prompt, 200 prompts, best of 3; first pass / repeat pass. Cloud CPU child container, not target hardware. Ratios are to the whole-index model in the unpaged engine in the same pass.

| model | index tables in RAM | test bits/token | exact greedy: µs/token | tokens/s | time ratio | head-only: µs/token | tokens/s | time ratio | tail evaluations per token (exact) | head-only continuations identical to exact | tables consulted | table rows read per token |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| whole index, unpaged engine (tiny_infer.generate_escape) | 1304 MB | 5.491 | 239 / 242 | 4178 / 4130 | 1.00 / 1.00 | 113 / 125 | 8836 / 8003 | 1.00 / 1.00 | 0.453 | 75.0% | 1.0 | 0 |
| whole index, paged engine with 1 table | 1304 MB | 5.491 | 245 / 280 | 4080 / 3566 | 1.02 / 1.16 | 121 / 169 | 8265 / 5904 | 1.07 / 1.36 | 0.453 | 75.0% | 1.0 | 929 |
| paged 1% | 28 MB | 5.534 | 233 / 267 | 4294 / 3739 | 0.97 / 1.10 | 141 / 176 | 7069 / 5694 | 1.25 / 1.41 | 0.324 | 98.5% | 12.4 | 1141 |
| paged 5% | 141 MB | 5.399 | 279 / 297 | 3587 / 3370 | 1.16 / 1.23 | 205 / 239 | 4887 / 4175 | 1.81 / 1.92 | 0.321 | 98.5% | 50.9 | 3478 |
| paged 20% | 574 MB | 5.411 | 459 / 533 | 2176 / 1874 | 1.92 / 2.20 | 383 / 389 | 2612 / 2571 | 3.38 / 3.11 | 0.496 | 95.0% | 193.6 | 7389 |
| fixed random shards 5%, one merged table | 102 MB | 6.186 | 279 / 317 | 3582 / 3158 | 1.17 / 1.31 | 132 / 153 | 7570 / 6541 | 1.17 / 1.22 | 0.551 | 35.5% | 1.0 | 980 |
| fixed random shards 20%, one merged table | 340 MB | 5.880 | 283 / 253 | 3530 / 3953 | 1.18 / 1.04 | 140 / 160 | 7165 / 6265 | 1.23 / 1.28 | 0.494 | 47.0% | 1.0 | 977 |
| full softmax, same core, no index | 0 | | 308 / 348 | 3249 / 2872 | 1.29 / 1.44 | | | | | | | |

Checks: full: exact == always_tail: True; full: paged engine (1 group) == unpaged engine: True; paged_f01: exact == always_tail: True; paged_f05: exact == always_tail: True; paged_f20: exact == always_tail: True; rand_f05: exact == always_tail: True; rand_f20: exact == always_tail: True.

The candidate-list lookup alone (µs per list, 8,192 teacher-forced test positions, one thread, best of 3, first / repeat):

| lookup | µs per list | table rows read per list |
|---|---|---|
| whole index through the paged code (1 table) | 25.1 / 26.7 | 979 |
| paged 1% | 32.6 / 33.0 | 1168 |
| paged 5% | 94.1 / 96.6 | 3841 |
| paged 20% | 287.0 / 281.6 | 9093 |
| fixed random 5%, one merged table through the paged code | 18.6 / 21.5 | 838 |
| fixed random 20%, one merged table through the paged code | 22.6 / 25.5 | 1001 |
| one table, unpaged lookup (escape_lm.batch_shortlists) | 4.0 / 3.4 | 0 |

Lookup cost by shard size (n6l_lookup_timing.json; same protocol, its own session):

| configuration | shard tables consulted | table bytes loaded | µs per list (first / repeat) | table rows read per list | true token in 64 on these 8,192 positions |
|---|---|---|---|---|---|
| one table, unpaged (escape_lm.batch_shortlists) | 1.0 | 1304 MB | 4.1 / 3.8 | 0 | 74.1% |
| one table through the paged code (1 group) | 1.0 | 1304 MB | 21.0 / 24.8 | 979 | 74.1% |
| K=256 (268 shards), f=2% | 5.4 | 52 MB | 25.8 / 28.8 | 1202 | 71.3% |
| K=256 (268 shards), f=5% | 10.7 | 129 MB | 41.7 / 42.3 | 2268 | 73.6% |
| K=256 (268 shards), f=20% | 40.8 | 513 MB | 98.6 / 107.4 | 5619 | 74.4% |
| K=1024 (1135 shards), f=2% | 22.1 | 59 MB | 44.9 / 60.7 | 1996 | 72.4% |
| K=1024 (1135 shards), f=5% | 50.9 | 148 MB | 84.1 / 89.4 | 3841 | 73.6% |
| K=1024 (1135 shards), f=20% | 191.6 | 583 MB | 264.6 / 273.3 | 9093 | 74.7% |

Lookup cost by shard size (n6l_lookup_timing_K4096.json; same protocol, its own session):

| configuration | shard tables consulted | table bytes loaded | µs per list (first / repeat) | table rows read per list | true token in 64 on these 8,192 positions |
|---|---|---|---|---|---|
| one table, unpaged (escape_lm.batch_shortlists) | 1.0 | 1304 MB | 3.9 / 3.3 | 0 | 74.1% |
| one table through the paged code (1 group) | 1.0 | 1304 MB | 25.3 / 20.6 | 979 | 74.1% |
| K=4096 (4923 shards), f=2% | 79.4 | 65 MB | 86.6 / 97.8 | 2768 | 72.3% |
| K=4096 (4923 shards), f=5% | 192.4 | 162 MB | 216.1 / 216.8 | 5376 | 73.7% |
| K=4096 (4923 shards), f=20% | 779.3 | 646 MB | 763.9 / 710.0 | 12827 | 74.5% |
