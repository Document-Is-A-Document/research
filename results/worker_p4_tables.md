### Training curves (every saved evaluation point; bits/byte, story tokens 2.. charged)

**B3 dense d=128 L=8** (`p4_full_d128L8`; core 1,582,336 / total 2,647,296 parameters; budget 220M tokens; finished; train wall-clock 27,657 s on 4 threads incl. periodic evaluations)

| gradient tokens | lr at that point | **clean** | strict | all stories (contaminated) | the 602 duplicated stories | top-1 clean | clean, all story tokens charged | clean, incl. end marker | held-out train slice, bits/token |
|---|---|---|---|---|---|---|---|---|---|
| 10.0M | 2.99e-03 | **0.875** | 0.890 | 0.886 | 0.913 | 44.6% | 0.877 | 0.879 | 3.573 |
| 20.0M | 2.96e-03 | **0.776** | 0.791 | 0.789 | 0.818 | 48.7% | 0.777 | 0.779 | 3.161 |
| 30.0M | 2.90e-03 | **0.736** | 0.751 | 0.750 | 0.780 | 50.3% | 0.738 | 0.739 | 2.988 |
| 40.0M | 2.81e-03 | **0.717** | 0.731 | 0.730 | 0.761 | 51.2% | 0.719 | 0.720 | 2.912 |
| 50.0M | 2.69e-03 | **0.699** | 0.714 | 0.714 | 0.747 | 52.0% | 0.701 | 0.703 | 2.841 |
| 60.0M | 2.55e-03 | **0.687** | 0.702 | 0.701 | 0.733 | 52.7% | 0.689 | 0.690 | 2.785 |
| 70.0M | 2.39e-03 | **0.678** | 0.692 | 0.692 | 0.724 | 53.0% | 0.679 | 0.681 | 2.743 |
| 80.0M | 2.22e-03 | **0.669** | 0.683 | 0.683 | 0.717 | 53.5% | 0.671 | 0.672 | 2.713 |
| 90.0M | 2.02e-03 | **0.661** | 0.675 | 0.676 | 0.709 | 53.9% | 0.663 | 0.664 | 2.674 |
| 100.0M | 1.82e-03 | **0.655** | 0.669 | 0.670 | 0.704 | 54.2% | 0.657 | 0.658 | 2.649 |
| 110.0M | 1.62e-03 | **not re-scored yet** | not re-scored yet | 0.665 | not re-scored yet | — | not re-scored yet | not re-scored yet | 2.624 |
| 120.0M | 1.41e-03 | **not re-scored yet** | not re-scored yet | 0.657 | not re-scored yet | — | not re-scored yet | not re-scored yet | 2.596 |
| 130.0M | 1.21e-03 | **not re-scored yet** | not re-scored yet | 0.651 | not re-scored yet | — | not re-scored yet | not re-scored yet | 2.571 |
| 140.0M | 1.01e-03 | **not re-scored yet** | not re-scored yet | 0.647 | not re-scored yet | — | not re-scored yet | not re-scored yet | 2.548 |
| 150.0M | 8.27e-04 | **not re-scored yet** | not re-scored yet | 0.642 | not re-scored yet | — | not re-scored yet | not re-scored yet | 2.527 |
| 160.0M | 6.59e-04 | **not re-scored yet** | not re-scored yet | 0.637 | not re-scored yet | — | not re-scored yet | not re-scored yet | 2.507 |
| 170.0M | 5.11e-04 | **not re-scored yet** | not re-scored yet | 0.633 | not re-scored yet | — | not re-scored yet | not re-scored yet | 2.489 |
| 180.0M | 3.85e-04 | **not re-scored yet** | not re-scored yet | 0.630 | not re-scored yet | — | not re-scored yet | not re-scored yet | 2.475 |
| 190.0M | 2.84e-04 | **not re-scored yet** | not re-scored yet | 0.627 | not re-scored yet | — | not re-scored yet | not re-scored yet | 2.463 |
| 200.0M | 2.10e-04 | **not re-scored yet** | not re-scored yet | 0.625 | not re-scored yet | — | not re-scored yet | not re-scored yet | 2.453 |
| 210.0M | 1.65e-04 | **not re-scored yet** | not re-scored yet | 0.624 | not re-scored yet | — | not re-scored yet | not re-scored yet | 2.446 |
| 220.0M (final) | 1.50e-04 | **0.607** | 0.622 | 0.623 | 0.658 | 56.6% | 0.609 | 0.610 | 2.442 |

### Final models: quality, speed (1 thread, this container, prompts from non-duplicated stories), multiply-adds

| Model | core / total params | gradient tokens | **bits/byte clean** | strict | all (contaminated) | duplicated stories only | top-1 clean | tok/s reference engine | bytes/s reference engine | tok/s fast engine (int8 screen) | bytes/s fast engine (int8 screen) | tok/s fast engine (no screen) | bytes/s fast engine (no screen) | madds/token | madds/byte | engines emit identical tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B3 dense d=128 L=8 | 1.58M / 2.65M | 220M | **0.607** | 0.622 | 0.623 | 0.658 | 56.6% | not run | not run | not run | not run | not run | not run | 2.62M | 625k | not run |
| two-level 20M (w7's run, w7's container), exact greedy | 0.40M / 1.46M + 0.81 GB index | 20M | **—** | — | 0.735 | — | — | see w7 notes | see w7 notes | see w7 notes | see w7 notes | see w7 notes | see w7 notes | 0.50M | 118k | — |
| two-level 40M (w7's run, w7's container), exact greedy | 0.40M / 1.46M + 0.81 GB index | 40M | **—** | — | 0.701 | — | — | see w7 notes | see w7 notes | see w7 notes | see w7 notes | see w7 notes | see w7 notes | 0.50M | 119k | — |

Ranges = first timing run and its repeat (each best of 3, 50 prompts). Multiply-adds per byte use the clean stories' bytes per token (and, for the two-level model, the clean stories' teacher-forced tail rate) where the re-score exists. 06e protocol (reference engine, prompts from ALL stories incl. duplicated ones, one run), tok/s / bytes/s: two-level 20M (w7's run, w7's container): 9,787–10,727 / 36,799–40,335; two-level 40M (w7's run, w7's container): 12,493 / 48,201.

### Matched quality: where each dense training curve crosses the two-level model's quality (same stories, same convention)

| two-level model | subset | its bits/byte | dense model | first measured point at or below it | interpolated crossing (log-linear in tokens between the bracketing points) | dense last point |
|---|---|---|---|---|---|---|
| two-level 20M (w7's run, w7's container) | all contaminated | 0.735 | B3 dense d=128 L=8 | 40M tokens (0.730) | 37.3M tokens | 0.623 at 220M |
| two-level 40M (w7's run, w7's container) | all contaminated | 0.701 | B3 dense d=128 L=8 | 70M tokens (0.692) | 60.1M tokens | 0.623 at 220M |

### Speed and multiply-add ratios, two-level (exact greedy) ÷ dense (dense FINAL model; see the matched-quality table for which dense model matches)

| two-level timing source | dense model | bytes/s ratio, reference engine both | bytes/s ratio, fast engine both (int8 screen both) | bytes/s ratio, fast engine both (no screen both) | bytes/s ratio, best engine each | madds/byte ratio (dense ÷ two-level) |
|---|---|---|---|---|---|---|

