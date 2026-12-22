# Worker q2 — EXP-q2: is a very large vocabulary free when the output layer is a short list?

Branch `main-io9rgj-q2`. Cloud child container (4 vCPU, ~15 GB, no GPU), 2026-12-22 from 02:19 UTC.
**Every timing in this file is "cloud CPU child container, not target hardware".** One seed per model unless said.
Nothing was tuned on the evaluation stories. STATUS: IN PROGRESS (this file is rewritten as runs finish; anything
marked "pending" has not been measured).

Setup check: `bash experiments/setup_tinystories.sh` printed **"TinyStories data identical to the reference"**;
`pytest tests`: 94 passed before my changes, 121 now (27 new).

## Results so far (partial; the full table follows when the queue is done)

| | vocabulary | bytes/token | count-only KN4 / KN5 bits/byte | two-level, count tail, m=64 bits/byte | true token in list | index |
|---|---|---|---|---|---|---|
| reference BPE (w7's tokenizer) | 8,192 | 4.22 | 0.886 / 0.817 | pending (w7's neural-tail run: 0.703) | 93.2% | 0.81 GB |
| word-level BPE | 32,768 | 4.26 | 0.884 / pending | pending | 93.1% | 0.83 GB |
| word-level BPE, trainer exhausted | 48,344 | 4.26 | pending | pending | 93.1% | 0.83 GB |
| phrase BPE | 16,384 | 7.61 | 0.767 / 0.730 | pending | 78.6% | 2.23 GB |
| phrase BPE | 32,768 | 8.74 | 0.761 / 0.739 | **0.717** | 71.4% | 2.48 GB |
| phrase BPE | 65,536 | 9.77 | 0.768 / 0.755 | pending | 65.1% | 2.57 GB |
| phrase BPE | 131,072 | 10.76 | 0.783 / 0.775 | pending | 59.4% | 2.60 GB |
| phrase BPE | 524,288 | 12.74 | 0.822 / 0.819 | pending | 48.8% | 2.52 GB |

bits/byte: every story token charged (first token included), end-of-story markers not; all divided by the 1,500,706
UTF-8 bytes of the 1,891 evaluation stories.

## Incidents (none changes a reported number)

- 03:00 UTC: a first version of `q2f_coverage.py` held `[n, 1024]` arrays (about 5 GB) while two index builds were
  running; the kernel killed the two builds (memory limit of the container). Both were re-run; the script now works in
  chunks of 4,096 positions.
- 03:47 UTC: the container was restarted by the platform (fresh boot). Two training runs died (`ct_p128k` at step
  ~3000 of 4882, `ct_w8k` at step ~1500) and were started again from scratch. `q2c_train.py` now saves its full state
  every 250 steps and resumes (an interrupted-and-resumed test run agreed with the uninterrupted one to 9 significant
  digits of the evaluation loss); `logs/runq.sh` restarts the interrupted job first.
- `experiments/setup_tinystories.sh` overwrites the committed `results/exp06_index_200000000.json` (timing fields);
  restored with `git checkout`.
- Disk allowance reached 93%: the saved Kneser-Ney tables of five vocabularies and the setup's cached reference index
  were deleted (all regenerable; the reference index had already been compared, see below).
