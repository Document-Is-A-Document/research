### Training curves (full evaluation set at every point)

**B3 dense d=128 L=8** (`p4_full_d128L8`; core 1,582,336 / total 2,647,296 parameters; budget 220M tokens; NOT finished; train wall-clock nan s on 4 threads incl. evaluations)

| gradient tokens | lr at that point | bits/byte (tokens 2.., w7 convention) | bits/byte (all story tokens) | bits/byte (incl. end marker) | top-1 | held-out train slice, bits/token |
|---|---|---|---|---|---|---|
| 10.0M | 2.99e-03 | 0.886 | 0.888 | 0.891 | 43.8% | 3.573 |
| 20.0M | 2.96e-03 | 0.789 | 0.791 | 0.792 | 47.8% | 3.161 |
| 30.0M | 2.90e-03 | 0.750 | 0.752 | 0.753 | 49.4% | 2.988 |
| 40.0M | 2.81e-03 | 0.730 | 0.732 | 0.734 | 50.3% | 2.912 |
| 50.0M | 2.69e-03 | 0.714 | 0.716 | 0.717 | 51.1% | 2.841 |
| 60.0M | 2.55e-03 | 0.701 | 0.703 | 0.705 | 51.7% | 2.785 |
| 70.0M | 2.39e-03 | 0.692 | 0.694 | 0.695 | 52.1% | 2.743 |
| 80.0M | 2.22e-03 | 0.683 | 0.685 | 0.687 | 52.5% | 2.713 |
| 90.0M | 2.02e-03 | 0.676 | 0.678 | 0.679 | 52.9% | 2.674 |
| 100.0M | 1.82e-03 | 0.670 | 0.672 | 0.673 | 53.2% | 2.649 |

### Final models: quality, speed (1 thread, this container), multiply-adds

| Model | core / total params | gradient tokens | bits/byte | top-1 | tok/s reference engine | bytes/s reference engine | tok/s fast engine (int8 screen) | bytes/s fast engine (int8 screen) | tok/s fast engine (no screen) | bytes/s fast (no screen) | madds/token | madds/byte | engines emit identical tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| two-level 20M (w7's run, w7's container), exact greedy | 0.40M / 1.46M + 0.81 GB index | 20M | 0.735 | 49.8% | see w7 | see w7 | see w7 | see w7 | see w7 | see w7 | 0.50M | 118k | — |
| two-level 40M (w7's run, w7's container), exact greedy | 0.40M / 1.46M + 0.81 GB index | 40M | 0.701 | 51.2% | see w7 | see w7 | see w7 | see w7 | see w7 | see w7 | 0.50M | 119k | — |

Ranges = first timing run and its repeat (each best of 3, 50 prompts). 06e (reference engine only) repeats, tok/s: .

### Matched quality: where each dense curve crosses the two-level model's quality

| two-level model | its bits/byte | dense model | first measured point at or below it | interpolated crossing (log-linear between the bracketing points) | dense final bits/byte |
|---|---|---|---|---|---|
| two-level 20M (w7's run, w7's container) | 0.735 | B3 dense d=128 L=8 | 40M tokens (0.730) | 37.3M tokens | 0.670 (run not finished) |
| two-level 40M (w7's run, w7's container) | 0.701 | B3 dense d=128 L=8 | 70M tokens (0.692) | 60.1M tokens | 0.670 (run not finished) |

### Speed and multiply-add ratios, two-level (exact greedy) ÷ dense

| two-level timing source | dense model | bytes/s ratio, reference engine both | bytes/s ratio, fast engine both (int8 screen both) | bytes/s ratio, fast engine both (no screen both) | bytes/s ratio, best engine each | madds/byte ratio (dense ÷ two-level) |
|---|---|---|---|---|---|---|

