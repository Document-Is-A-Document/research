# Worker q2 — EXP-q2: is a very large vocabulary free when the output layer is a short list?

Branch `main-io9rgj-q2`. Cloud child container (4 vCPU, ~15 GB, no GPU), 2026-12-22 from 02:19 UTC.
**Every timing in this file is "cloud CPU child container, not target hardware".** One seed per model unless said.
Nothing was tuned on the evaluation stories. STATUS: IN PROGRESS (rewritten as runs finish; "pending" = not measured).

Setup check: `bash experiments/setup_tinystories.sh` printed **"TinyStories data identical to the reference"**;
`pytest tests`: 94 passed before my changes, 131 now (37 new, all in `tests/test_bigvocab.py`).

## Results so far (interim; full tables at the end of the run)

bits/byte = bits of ALL story tokens (first token included) / 1,500,706 UTF-8 bytes of the 1,891 evaluation stories;
end-of-story markers not charged (reported separately in the result files). d=128, 2 layers, m=64, order-4 index,
4e7 gradient tokens, count tail (Kneser-Ney bigram), unless said.

| model | vocabulary | bytes/token | count-only KN4 / KN5 | two-level bits/byte | true token in list | index | madds/byte | bytes/s exact greedy (two sessions) |
|---|---|---|---|---|---|---|---|---|
| reference BPE | 8,192 | 4.22 | 0.886 / 0.817 | 0.757 (neural tail, w7: 0.703) | 93.2% | 0.81 GB | 95.1k | 37.7k / 46.8k |
| reference BPE, ONE layer | 8,192 | 4.22 | | 0.767 | 93.2% | 0.81 GB | 48.5k | 78.9k / 90.0k |
| word-level BPE | 32,768 | 4.26 | 0.884 / pending | pending | 93.1% | 0.83 GB | | |
| word-level BPE, trainer exhausted | 48,344 | 4.26 | pending | pending | 93.1% | 0.83 GB | | |
| phrase BPE | 16,384 | 7.61 | 0.767 / 0.730 | pending | 78.6% | 2.23 GB | | |
| phrase BPE | 32,768 | 8.74 | 0.761 / 0.739 | **0.717** | 71.4% | 2.48 GB | 45.9k | 70.2k / 95.0k |
| phrase BPE | 65,536 | 9.77 | 0.768 / 0.755 | pending | 65.1% | 2.57 GB | | |
| phrase BPE | 131,072 | 10.76 | 0.783 / 0.775 | 0.750 | 59.4% | 2.60 GB | 37.3k | 121.8k / 117.3k |
| phrase BPE | 524,288 | 12.74 | 0.822 / 0.819 | pending | 48.8% | 2.52 GB | | |

**IMPORTANT (found 05:50 UTC, supersedes the reading of the table above): 502 of the 1,891 evaluation stories (26.5%;
25.8% of the bytes) are VERBATIM COPIES of stories in the index text** (`results/expq2_eval_duplicates.json`; 602 are
copies of some train story; the train file itself has 15% duplicate stories). A longer-span index retrieves them, and
that is where the whole aggregate gain of the phrase vocabularies comes from:

| run | all stories | NOT copies (74.2% of bytes) | copies (25.8%) |
|---|---|---|---|
| 8k, 2 layers (`ct_w8k`) | 0.757 | **0.780** | 0.692 |
| 8k, 1 layer (`ct_w8k_L1`) | 0.767 | 0.790 | 0.699 |
| 8k, class-factored neural tail (`cls_w8k`) | 0.709 | 0.725 | 0.662 |
| phrase-16k (`ct_p16k`) | 0.706 | 0.832 | 0.343 |
| phrase-32k (`ct_p32k`) | 0.717 | 0.879 | 0.250 |
| phrase-32k, m=256 (`ct_p32k_m256`) | 0.678 | 0.829 | 0.244 |
| phrase-128k (`ct_p128k`) | 0.750 | 0.966 | 0.129 |

On stories that are not copies the larger vocabularies are WORSE at the same core (by 0.05 at 16k, 0.10 at 32k, 0.19 at
128k), and worse than the 8k model with half the core at the same arithmetic per byte. Controls with a longer index at
8k (orders 5 and 6), which should retrieve the copies too, are queued; every table from here on is split this way.

## Incidents (none changes a reported number)

- 03:00 UTC: a first version of `q2f_coverage.py` held `[n, 1024]` arrays (about 5 GB) while two index builds were
  running; the kernel killed the two builds (memory limit of the container). Both were re-run; the script now works in
  chunks of 4,096 positions.
- 03:47 UTC: the container was restarted by the platform (fresh boot). Two training runs died (`ct_p128k` at step
  ~3000 of 4882, `ct_w8k` at step ~1500) and were started again from scratch. `q2c_train.py` now saves its full state
  every 250 steps and resumes (an interrupted-and-resumed test run agreed with the uninterrupted one to 9 significant
  digits of the evaluation loss; two uninterrupted runs of one configuration agree to 8 digits of the running training
  loss at step 1250, so multi-threaded summation is not bit-reproducible here); `logs/runq.sh` restarts the
  interrupted job first.
- `experiments/setup_tinystories.sh` overwrites the committed `results/exp06_index_200000000.json` (timing fields);
  restored with `git checkout`.
- Disk allowance reached 93%: the saved Kneser-Ney tables of five vocabularies and the setup's cached reference index
  were deleted (all regenerable; the reference index had already been compared, see below).
- Training jobs are paused (SIGSTOP) during decoding benchmarks; `logs/pauses.txt` has the times. The `train s`
  of a run that was paused includes the pause.
