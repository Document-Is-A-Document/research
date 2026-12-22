# Worker q2 — EXP-q2: is a very large vocabulary free when the output layer is a short list?

Branch `main-io9rgj-q2`. Cloud child container (4 vCPU, ~15 GB, no GPU), 2026-12-22 from 02:19 UTC.
**Every timing in this file is "cloud CPU child container, not target hardware".** One seed per model unless said.
Nothing was tuned on the evaluation stories. STATUS: IN PROGRESS at 08:10 UTC — runs still in the queue are marked
"pending"; the answer below is provisional until they are in.

Setup check: `bash experiments/setup_tinystories.sh` printed **"TinyStories data identical to the reference"**;
`pytest tests`: 94 passed before my changes, 132 now (38 new, all in `tests/test_bigvocab.py`).

## Answer so far (provisional)

1. **Word-level BPE cannot be made large here.** The trainer runs out of merges at 48,344 tokens, and 8,192 -> 48,344
   changes bytes/token by 1% (4.22 -> 4.26). Large tokens need merges across spaces: a phrase-level BPE (BPE continued
   over the reference tokens, word-aligned, lossless) gives 7.6 / 8.7 / 9.8 / 10.8 / 12.7 bytes per token at
   16k / 32k / 64k / 128k / 512k.
2. **The evaluation stories contain 26.5% verbatim copies of index-text stories, and on the metric as the task
   defines it (all stories) that decides the outcome.** An index whose contexts span more bytes retrieves the copies.
   With the same order-4 index a phrase vocabulary spans 2-3x more bytes, so on all stories phrase-16k/32k look better
   than 8k (0.706 / 0.717 vs 0.757 bits/byte) at 1.8-2.1x the bytes per token, and 128k looks equal (0.750) at 2.55x.
   An 8k model with an order-6 index gets the same effect (0.678).
3. **On the stories that are not copies, a larger vocabulary costs bits/byte with the count tail, steadily:**
   0.780 (8k) -> 0.832 (16k) -> 0.879 (32k) -> 0.922 (64k) -> 0.966 (128k), same core, same budget. The loss is in the
   tail: the true token is outside the 64-candidate list at 8% of the positions at 8k and 29-56% at 16k-128k, and a
   token outside the list costs 12-14 bits with a count tail. At equal arithmetic the 8k vocabulary wins clearly: one
   layer at 8k gives 0.790 at 48.5k multiply-adds per byte, and even d=64 with one layer gives 0.820 at 12.6k, against
   0.832-0.966 at 37-53k for the phrase vocabularies.
4. **With a tail that is not a count model the gap mostly closes, and the two families end up about even on the
   stories that are not copies.** A class-factored neural tail (C*d + S*d instead of V*d; an extension I added) gives,
   at about equal arithmetic and about equal measured speed: 8k with ONE layer 0.742 (49.6k multiply-adds per byte,
   88-93k bytes/s), phrase-16k with two layers 0.734 (54k, 76-78k bytes/s), phrase-32k with two layers 0.760 (48.5k,
   82-85k bytes/s); 8k with two layers 0.725 (96k, 45-49k bytes/s). So on text the index has not seen, the large
   vocabulary buys nothing measurable (16k: 0.007 better and ~15% slower than the 8k one-layer model; 32k: 0.018
   worse), while on the copied stories it retrieves far better (0.26-0.35 against 0.66-0.67 bits/byte).
5. Speed (session `s2` and its repeat, 100 prompts, 5 interleaved rounds, 1 thread, engine tokens = PyTorch exact
   greedy for all 15 models): tokens/s is 13.5k at 8k and 10-11k at the phrase vocabularies in the reference engine
   (+25% time per token: bigger tables, and the tail is consulted at 39-48% of the tokens instead of 4%), so bytes/s
   is 50k (8k) against 80-87k (16k), 84-92k (32k), 109-114k (128k): 1.6-2.3x, less than the 1.8-2.55x in bytes per
   token. Halving the core at 8k gives 95-98k bytes/s.

## The evaluation stories contain verbatim copies of training stories (found here; affects EXP-06 as well)

`results/expq2_eval_duplicates.json`, `experiments/q2k_seen.py`, `experiments/q2i_per_story.py`.

- **502 of the 1,891 evaluation stories (26.5%; 25.8% of the bytes) are token-for-token copies of a story in the
  index text** (reference tokens [0, 2e8) of the train stream). 602 (31.8%) are copies of some story of the train file.
  The train file itself has 2,119,489 stories of which 1,799,248 are distinct.
- These copies are not easy stories in themselves: the published dense models find them HARDER than the rest
  (same convention as 06b, tokens 2.. charged; `experiments/q2m_dense_per_story.py` reproduces w7's totals exactly):

  | published model | all stories | not copies | copies |
  |---|---|---|---|
  | TinyStories-1M | 0.7827 | 0.7675 | 0.8264 |
  | TinyStories-3M | 0.6269 | 0.6111 | 0.6724 |
  | TinyStories-33M | 0.4670 | 0.4579 | 0.4930 |

- A model that reads an index of the training text can retrieve them, the more so the longer the span of text its
  index contexts cover. The count tier alone already shows it (Kneser-Ney, bits/byte):

  | count-only | context span of the longest level | all | not copies | copies |
  |---|---|---|---|---|
  | 8k, order 4 | 12.7 bytes | 0.886 | 0.918 | 0.796 |
  | 8k, order 5 | 16.9 bytes | 0.817 | 0.886 | 0.619 |
  | phrase-16k, order 4 | 22.8 bytes | 0.767 | 0.893 | 0.402 |
  | phrase-32k, order 4 | 26.2 bytes | 0.761 | 0.914 | 0.319 |
  | phrase-64k, order 4 | 29.3 bytes | 0.768 | 0.940 | 0.271 |
  | phrase-128k, order 4 | 32.3 bytes | 0.783 | 0.971 | 0.242 |

- Consequence for this task: on "all stories" a larger vocabulary looks better simply because the same index order
  spans more bytes and retrieves the copies; an 8k model with a longer index does the same (order 5: 0.539 on the
  copies and 0.712 on all stories; order 6: 0.410 and 0.678). **Every result is therefore given three ways: all
  stories (the metric the task defines), stories that are not copies (74.2% of the bytes), and the copies.** The
  question "does the large vocabulary pay" is answered on the stories that are not copies.
- Consequence for EXP-06 (M18 i), stated only as far as I measured: the published 1M model is at 0.768 on the stories
  that are not copies; the 8k count-tail model of this file is at 0.780 there (worse), the 8k class-factored-tail model
  at 0.725 (better). w7's neural-tail checkpoints do not exist in this container, so their split was not measured;
  the count-tail and class-tail 8k models here lose 0.016-0.023 bits/byte when the copies are removed.

## Results so far (bits/byte; all story tokens charged, end markers not; d=128, T=128, 4e7 gradient tokens)

| run | vocabulary | tail | layers | list m | index order | bytes/token | all stories | NOT copies | copies | true token in list | index | madds/byte |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `ct_w8k` | 8,192 | count | 2 | 64 | 4 | 4.22 | 0.757 | **0.780** | 0.692 | 93.2% | 0.81 GB | 95.1k |
| `ct_w8k_L1` | 8,192 | count | 1 | 64 | 4 | 4.22 | 0.767 | **0.790** | 0.699 | 93.2% | 0.81 GB | 48.5k |
| `ct_w8k_d64L1` (d=64) | 8,192 | count | 1 | 64 | 4 | 4.22 | 0.794 | **0.820** | 0.720 | 93.2% | 0.81 GB | 12.6k |
| `ct_w8k_m256` | 8,192 | count | 2 | 256 | 4 | 4.22 | 0.713 | **0.737** | 0.644 | 97.7% | 0.81 GB | 100.9k |
| `ct_w8k_o5` | 8,192 | count | 2 | 64 | 5 | 4.22 | 0.712 | **0.772** | 0.539 | 93.9% | 1.91 GB | 95.1k |
| `ct_w8k_o6` | 8,192 | count | 2 | 64 | 6 | 4.22 | 0.678 | **0.771** | 0.410 | 94.2% | 3.50 GB | 95.1k |
| `cls_w8k` | 8,192 | class | 2 | 64 | 4 | 4.22 | 0.709 | **0.725** | 0.662 | 93.2% | 0.81 GB | ~97k |
| `ct_p16k` | 16,384 | count | 2 | 64 | 4 | 7.61 | 0.706 | **0.832** | 0.343 | 78.6% | 2.23 GB | 52.8k |
| `ct_p32k` | 32,768 | count | 2 | 64 | 4 | 8.74 | 0.717 | **0.879** | 0.250 | 71.4% | 2.48 GB | 45.9k |
| `ct_p32k_m256` | 32,768 | count | 2 | 256 | 4 | 8.74 | 0.678 | **0.829** | 0.244 | 83.1% | 2.48 GB | 48.8k |
| `cls_p32k` | 32,768 | class | 2 | 64 | 4 | 8.74 | 0.631 | **0.760** | 0.260 | 71.4% | 2.48 GB | ~49k |
| `ct_p64k` | 65,536 | count | 2 | 64 | 4 | 9.77 | 0.734 | **0.922** | 0.193 | 65.1% | 2.57 GB | 41.1k |
| `ct_p128k` | 131,072 | count | 2 | 64 | 4 | 10.76 | 0.750 | **0.966** | 0.129 | 59.4% | 2.60 GB | 37.3k |

Reference (w7, same stories, all tokens charged): neural-tail 8k model 0.703 (4e7 tokens), 0.737 (2e7).
Pending: phrase-512k, word-level 32k / 48k, class tail at phrase-16k and with one layer at 8k, larger lists with the
class tail, order-5 index and T=64 at phrase-32k, neural-tail reference at phrase-32k (2e7 tokens), decoding session
with all models. Machine-readable: `results/expq2_summary.json`.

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
- The first version of the class-tail greedy engine had a bound bug (0.35% of generated tokens differed from the
  brute-force argmax); it was found by the check of the engine against PyTorch on the trained model, fixed, and a
  regression test fails on the old code.
- `experiments/setup_tinystories.sh` overwrites the committed `results/exp06_index_200000000.json` (timing fields);
  restored with `git checkout`.
- Disk allowance reached 93%: saved Kneser-Ney tables and the setup's cached reference index were deleted (all
  regenerable; the reference index had already been compared with mine: equal).
- Training jobs are paused (SIGSTOP) during decoding benchmarks; `results/expq2_pauses.txt` has the times. The
  `train s` of a run that was paused includes the pause; analysis scripts also ran beside the training jobs, so
  training wall-clock figures are upper bounds.

(Design, tests and commands: `results/worker_q2_notes_design.md` until this file is final.)
