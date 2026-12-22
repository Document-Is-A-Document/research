# Worker q2 — EXP-q2: is a very large vocabulary free when the output layer is a short list?

Branch `main-io9rgj-q2`. Cloud child container (4 vCPU, ~15 GB, no GPU), 2026-12-22, 02:19 to 10:35 UTC.
**Every timing in this file is "cloud CPU child container, not target hardware".** One seed per model.
Nothing was tuned on the evaluation stories.

## State at stop (10:35 UTC, wrap-up requested by the parent session)

**Stopped on request.** The parent's wrap-up message reached this session at 10:31 UTC; all jobs were stopped by
10:34. The parent's two earlier messages about data contamination (queued 02:40 and 05:02 UTC) were delivered only
then, together with the wrap-up message, because this session's turn never ended; so **nothing here was redone on
the de-duplicated files: every model, index and tokenizer in this file was built on the RAW TinyStories files
("contaminated data" in the parent's terms)**. The contamination was found independently here at 05:50 UTC (same
602 stories: my flags equal the parent's `dup` flags exactly), and from then on every number was split by copied /
not copied stories. At the stop, all finished runs were additionally re-tabulated, without retraining, on the
parent's flags file (`results/tinystories_eval_v1_flags.json` of branch `main-io9rgj`): `clean` = 1,289 stories not
in the train file, `strict` = 1,133 of them without near-duplicates (`experiments/q2n_clean_subsets.py`,
`results/expq2_clean_subsets.json`; table below). The parent branch was NOT merged into this branch.

Finished and checked (results files complete, per-story splits computed, pushed):
- tokenizers and streams (8k reference; word-level 32k / 48k; phrase 12k / 16k / 24k / 32k / 64k / 128k / 512k),
  indexes, tail tables, count-only Kneser-Ney baselines, coverage curves;
- count-tail models, d=128, 2 layers, m=64, order 4, 4e7 tokens: 8k, phrase 16k / 32k / 64k / 128k / 512k;
- 8k controls with the count tail: one layer, d=64 one layer, m=256, order-5 and order-6 index;
  phrase-32k controls: m=256, one layer;
- class-factored-tail models (extension): 8k (2 layers; 1 layer; 1 layer m=256; d=96 1 layer; d=64 1 layer),
  phrase-16k (2 layers; 1 layer), phrase-32k (2 layers; 1 layer; m=256);
- decoding sessions `s1`, `s2`, `s3` and their repeats (engine tokens = PyTorch exact greedy for every model timed);
- 132 tests pass (94 existing + 38 new).

Finished but less complete:
- `ct_p512k` and `cls_p32k_L1`: trained and evaluated, per-story splits computed; NOT in a decoding session and no
  matched-bytes analysis (`q2h`); `cls_p32k_L1`'s results file was written a minute before the stop.
- `ct_w8k_o5`, `ct_w8k_o6`: timed in `s2` only (their indexes were deleted afterwards for disk space).

Partial / not done (label `PARTIAL` in the results file, or no file):
- `cls_p12k_L1`: stopped at about step 750 of 4,882 (results file has the curve only, labelled PARTIAL);
  `cls_p16k_d64L1`: stopped seconds after starting (no results file).
- Never started: word-level 32k / 48k two-level models (`ct_w32k`, `ct_w48k`; their count-only numbers and coverage
  ARE measured and equal the 8k ones to three digits), the neural-tail reference at 32k (`nt_p32k_10M`) with its
  matched count / class runs, phrase-24k, T=64, order-5 index and longer budget at phrase-16k (indexes and the larger
  gradient text were prepared), seed replicates, a final decoding session with all models in one process.
- The step-5 "push" of the task (order-5 index, T=64, longer budget) was therefore NOT done for a phrase vocabulary;
  only the larger list (m=256) was.

## Answer (as far as the finished runs go)

1. **Word-level BPE cannot be made large here.** The trainer runs out of merges at 48,344 tokens, and 8,192 -> 48,344
   changes bytes/token by 1% (4.22 -> 4.26). Large tokens need merges across spaces: a phrase-level BPE (BPE continued
   over the reference tokens, word-aligned, lossless; the idea of SuperBPE) gives 7.0 / 7.6 / 8.3 / 8.7 / 9.8 / 10.8 /
   12.7 bytes per token at 12k / 16k / 24k / 32k / 64k / 128k / 512k.
2. **On the metric as the task defines it (all 1,891 stories) a larger vocabulary looks like a clear win, and that
   is contamination.** 26.5% of the evaluation stories are verbatim in the index text. With the same order-4 index a
   phrase vocabulary spans 2-3x more bytes and retrieves them: 0.757 (8k) -> 0.706 (16k) -> 0.717 (32k) -> 0.734 (64k)
   -> 0.750 (128k) -> 0.794 (512k) bits/byte, so "equal bits/byte at 2.5x the bytes per token" at 128k. An 8k model
   with an order-6 index gets the same effect (0.678). None of this is about the vocabulary.
3. **On stories that are not in the train file, with the count tail (the experiment as specified) a larger
   vocabulary never pays.** Same core, same budget, clean / strict subsets: 0.789 / 0.810 (8k) -> 0.843 / 0.868 (16k)
   -> 0.890 / 0.915 (32k) -> 0.933 / 0.959 (64k) -> 0.977 / 1.004 (128k) -> 1.051 / 1.078 (512k). The loss is in the
   tail: the true token is outside the 64-candidate list at 8% of the positions at 8k and at 29-56% at 16k-128k, and
   such a token costs 12-14 bits with a count tail (a higher-order count tail does not help). Shrinking the core at 8k
   is far cheaper: one layer costs 0.010 bits/byte and halves the arithmetic; even d=64 with one layer (0.829 / 0.850
   at 12.6k multiply-adds per byte, 183-192k bytes/s) beats every phrase vocabulary with the full core (37-53k
   multiply-adds per byte, 80-114k bytes/s).
4. **With a class-factored neural tail (my extension; C*d + S*d per use instead of V*d, exact greedy decoding with
   bounds) the tail stops being the problem, and phrase-16k comes out slightly ahead at the cheap end, even at the
   two-layer end; larger vocabularies stay behind.** Clean / strict bits/byte at equal arithmetic:

   | multiply-adds per byte | 8k vocabulary | phrase-16k | phrase-32k |
   |---|---|---|---|
   | ~13k | 0.794 / 0.812 (d=64, 1 layer; 191-198k bytes/s) | not run | |
   | ~25-29k | 0.767 / 0.786 (d=96, 1 layer; 134-143k bytes/s) | **0.757 / 0.778** (d=128, 1 layer; 151-160k bytes/s) | 0.781 / 0.803 (1 layer; not timed) |
   | ~50-55k | 0.750 / 0.769 (1 layer; 98-102k bytes/s); 0.741 / 0.759 (1 layer, m=256; 70-73k) | 0.744 / 0.765 (2 layers; 82-84k) | 0.770 / 0.791 (2 layers; 84-89k); 0.753 / 0.774 (m=256; 70-74k) |
   | ~96k | 0.733 / 0.751 (2 layers; 46-49k bytes/s) | | |

   At ~28k multiply-adds per byte phrase-16k is 0.010 / 0.008 better than the 8k model of the same cost and 12%
   faster in the engine; interpolating the 8k points to the same bits/byte gives roughly 113k bytes/s against 151-160k,
   i.e. **about 1.4x in bytes/s at equal bits/byte at that operating point** (one seed each; the seed replicates were
   not run, so 0.01 differences are not secured). At 50-55k the two vocabularies are equal within 0.006. Phrase-32k is
   behind the 8k family at every cost. So for this model family the large vocabulary stops paying between 16k and 32k,
   and only pays at all with a tail that is not a count model.
5. Speed: a token costs 20-25% more time at the phrase vocabularies in the reference engine (indexes with 3x the
   entries, candidate rows out of cache, the tail consulted at 35-48% of the tokens instead of 4%), so with the count
   tail bytes/s grows by 1.6-2.3x where bytes per token grow by 1.8-2.55x (50k bytes/s at 8k; 80-87k at 16k; 84-92k
   at 32k; 109-114k at 128k). The index is 2.2-2.6 GB against 0.81 GB.

### Finished runs re-scored on the parent's clean subsets (no retraining; models and indexes from the raw files)

| run | all 1,891 stories | clean (1,289) | strict (1,133) | the 602 stories that are in train |
|---|---|---|---|---|
| cls_p16k | 0.6356 | 0.7436 | 0.7646 | 0.3900 |
| cls_p16k_L1 | 0.6461 | 0.7571 | 0.7780 | 0.3939 |
| cls_p32k | 0.6314 | 0.7695 | 0.7905 | 0.3174 |
| cls_p32k_L1 | 0.6410 | 0.7814 | 0.8025 | 0.3219 |
| cls_p32k_m256 | 0.6165 | 0.7533 | 0.7743 | 0.3056 |
| cls_w8k | 0.7087 | 0.7332 | 0.7511 | 0.6530 |
| cls_w8k_L1 | 0.7241 | 0.7503 | 0.7685 | 0.6647 |
| cls_w8k_L1_m256 | 0.7106 | 0.7407 | 0.7587 | 0.6422 |
| cls_w8k_d64L1 | 0.7632 | 0.7935 | 0.8124 | 0.6942 |
| cls_w8k_d96L1 | 0.7392 | 0.7672 | 0.7857 | 0.6755 |
| ct_p128k | 0.7501 | 0.9771 | 1.0039 | 0.2340 |
| ct_p16k | 0.7059 | 0.8427 | 0.8678 | 0.3947 |
| ct_p32k | 0.7167 | 0.8897 | 0.9151 | 0.3235 |
| ct_p32k_L1 | 0.7169 | 0.8899 | 0.9154 | 0.3239 |
| ct_p32k_m256 | 0.6779 | 0.8393 | 0.8632 | 0.3111 |
| ct_p512k | 0.7940 | 1.0511 | 1.0783 | 0.2095 |
| ct_p64k | 0.7337 | 0.9327 | 0.9589 | 0.2815 |
| ct_w8k | 0.7572 | 0.7892 | 0.8099 | 0.6846 |
| ct_w8k_L1 | 0.7669 | 0.7996 | 0.8205 | 0.6924 |
| ct_w8k_d64L1 | 0.7939 | 0.8290 | 0.8497 | 0.7142 |
| ct_w8k_m256 | 0.7133 | 0.7460 | 0.7647 | 0.6390 |
| ct_w8k_o5 | 0.7123 | 0.7820 | 0.8038 | 0.5539 |
| ct_w8k_o6 | 0.6780 | 0.7811 | 0.8036 | 0.4435 |
| dense1M | 0.7827 | 0.7759 | 0.7888 | 0.7981 |
| dense33M | 0.4670 | 0.4680 | 0.4800 | 0.4647 |
| dense3M | 0.6269 | 0.6197 | 0.6321 | 0.6435 |
| kn4_p128k | 0.7826 | 0.9814 | 1.0082 | 0.3308 |
| kn4_p16k | 0.7666 | 0.9040 | 0.9299 | 0.4541 |
| kn4_p32k | 0.7608 | 0.9249 | 0.9510 | 0.3877 |
| kn4_p512k | 0.8216 | 1.0445 | 1.0718 | 0.3148 |
| kn4_p64k | 0.7676 | 0.9509 | 0.9773 | 0.3511 |
| kn4_w32k | 0.8844 | 0.9267 | 0.9471 | 0.7882 |
| kn4_w8k | 0.8863 | 0.9266 | 0.9469 | 0.7946 |
| kn5_w8k | 0.8169 | 0.8954 | 0.9182 | 0.6383 |

(`dense*`: the published TinyStories models, 06b convention; `kn4_` / `kn5_`: count-only Kneser-Ney on the index text of
that vocabulary. bits/byte, all story tokens charged. The "602 stories that are in train" column is the retrieval
effect: it falls from 0.68 to 0.21 as the index span grows, while the dense models find those stories harder.)

## The evaluation stories contain verbatim copies of training stories (affects EXP-06 as well)

Found independently in this session at 05:50 UTC; the parent's audit had found the same 602 stories earlier, but its
messages reached this session only at the stop. The split used in the sections below is by copies of the INDEX TEXT
(502 stories, the ones the index can retrieve); the table at the top uses the parent's flags (602 stories in the whole
train file, and the strict subset). The two splits give the same picture.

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
  spans more bytes and retrieves the copies; an 8k model with a longer index does the same (order 6: 0.410 on the
  copies, 0.678 on all stories). **Every result below is therefore given three ways: all stories (the metric the task
  defines), stories that are not copies (74.2% of the bytes), and the copies.** The question "does the large
  vocabulary pay" is answered on the stories that are not copies.
- Consequence for EXP-06 (M18 i), stated only as far as I measured: the published 1M model is at 0.768 on the stories
  that are not copies; the 8k count-tail model of this file is at 0.780 there (worse), the 8k class-factored-tail model
  at 0.725 (better). w7's neural-tail checkpoints do not exist in this container, so their split was not measured;
  the count-tail and class-tail 8k models here lose 0.016-0.023 bits/byte when the copies are removed.

## Main table

bits/byte = bits of ALL story tokens (first token included) / UTF-8 bytes of the stories; end-of-story markers are not
charged (they cost 0.8-1.3 bits each; `bits_per_byte_incl_end_of_story` in the result files adds 0.001-0.002).
"not copies" = the 1,389 evaluation stories (74.2% of the bytes) that are not verbatim copies of an index-text
story. Run names: `ct_` count tail (Kneser-Ney bigram), `cls_` class-factored neural tail, `nt_` neural tail of
`escape_lm.Head`; `w8k` reference vocabulary, `w32k`/`w48k` word-level BPE, `pNNk` phrase BPE; `_L1` one layer,
`_d64L1` d=64 and one layer, `_mNNN` list size, `_oN` index order, `_T64` 64-token window; otherwise d=128, 2 layers,
m=64, order-4 index, T=128, 4e7 gradient tokens. "escape test fires": share of positions where P(ESC) exceeds the best
candidate (count tail: the tail table is consulted; class tail: the class probabilities are computed).
multiply-adds per byte = (core + head [+ class-tail costs counted by the engine]) / bytes per token of the
evaluation stories. bytes/s: exact greedy, reference core, 1 thread, best round.

| run | vocabulary | bytes/token | count-only KN4 / KN5 (all stories) | count-only KN4, not copies | two-level bits/byte: all | not copies | copies | top-1 per token (not copies) | bytes matched per greedy step (not copies) | true token in list | escape test fires | index GB | madds/byte | bytes/s exact (s2) | bytes/s exact (s2_repeat) | bytes/s exact (s3) | bytes/s exact (s3_repeat) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cls_w8k | 8,192 | 4.22 | 0.886 / 0.817 | 0.918 | 0.709 | **0.725** | 0.662 | 51.1% | 2.26 | 93.2% | 28.5% | 0.81 | 96.0k | 45,163 | 48,667 | 46,136 | 47,241 |
| cls_w8k_L1 | 8,192 | 4.22 | 0.886 / 0.817 | 0.918 | 0.724 | **0.742** | 0.673 | 50.2% | 2.23 | 93.2% | 28.0% | 0.81 | 49.4k | 88,414 | 92,808 | 97,921 | 101,603 |
| cls_w8k_L1_m256 | 8,192 | 4.22 | 0.886 / 0.817 | 0.918 | 0.711 | **0.732** | 0.648 | 50.3% | 2.24 | 97.7% | 13.6% | 0.81 | 54.6k | - | - | 70,373 | 72,675 |
| cls_w8k_d64L1 | 8,192 | 4.22 | 0.886 / 0.817 | 0.918 | 0.763 | **0.785** | 0.700 | 48.4% | 2.16 | 93.2% | 25.8% | 0.81 | 13.0k | - | - | 190,605 | 197,977 |
| cls_w8k_d96L1 | 8,192 | 4.22 | 0.886 / 0.817 | 0.918 | 0.739 | **0.759** | 0.683 | 49.4% | 2.20 | 93.2% | 27.2% | 0.81 | 28.3k | - | - | 133,922 | 143,128 |
| ct_w8k | 8,192 | 4.22 | 0.886 / 0.817 | 0.918 | 0.757 | **0.780** | 0.692 | 50.8% | 2.24 | 93.2% | 9.9% | 0.81 | 95.1k | 50,134 | 49,861 | 47,552 | 51,302 |
| ct_w8k_L1 | 8,192 | 4.22 | 0.886 / 0.817 | 0.918 | 0.767 | **0.790** | 0.699 | 50.2% | 2.22 | 93.2% | 9.7% | 0.81 | 48.5k | 95,233 | 98,021 | - | - |
| ct_w8k_d64L1 | 8,192 | 4.22 | 0.886 / 0.817 | 0.918 | 0.794 | **0.820** | 0.720 | 48.5% | 2.15 | 93.2% | 9.5% | 0.81 | 12.6k | 191,581 | 183,037 | - | - |
| ct_w8k_m256 | 8,192 | 4.22 | 0.886 / 0.817 | 0.918 | 0.713 | **0.737** | 0.644 | 51.1% | 2.26 | 97.7% | 2.9% | 0.81 | 100.9k | 39,606 | 39,951 | - | - |
| ct_w8k_o5 | 8,192 | 4.22 | 0.886 / 0.817 | 0.918 | 0.712 | **0.772** | 0.539 | 51.3% | 2.26 | 93.9% | 8.5% | 1.91 | 95.1k | 48,526 | 48,864 | - | - |
| ct_w8k_o6 | 8,192 | 4.22 | 0.886 / 0.817 | 0.918 | 0.678 | **0.771** | 0.410 | 51.4% | 2.27 | 94.2% | 7.7% | 3.50 | 95.1k | 48,154 | 47,321 | - | - |
| cls_p16k | 16,384 | 7.61 | 0.767 / 0.730 | 0.893 | 0.636 | **0.734** | 0.351 | 26.7% | 3.09 | 78.6% | 63.1% | 2.23 | 54.8k | 78,073 | 76,133 | 82,252 | 83,524 |
| cls_p16k_L1 | 16,384 | 7.61 | 0.767 / 0.730 | 0.893 | 0.646 | **0.748** | 0.353 | 26.1% | 3.05 | 78.6% | 63.0% | 2.23 | 29.0k | - | - | 150,852 | 160,376 |
| ct_p16k | 16,384 | 7.61 | 0.767 / 0.730 | 0.893 | 0.706 | **0.832** | 0.343 | 25.1% | 2.96 | 78.6% | 45.2% | 2.23 | 52.8k | 80,517 | 87,117 | - | - |
| cls_p32k | 32,768 | 8.74 | 0.761 / 0.739 | 0.914 | 0.631 | **0.760** | 0.260 | 21.2% | 3.15 | 71.4% | 68.7% | 2.48 | 49.0k | 82,084 | 84,774 | 84,001 | 89,305 |
| cls_p32k_L1 | 32,768 | 8.74 | 0.761 / 0.739 | 0.914 | 0.641 | **0.772** | 0.264 | -% | - | 71.4% | 69.3% | 2.48 | 26.0k | - | - | - | - |
| cls_p32k_m256 | 32,768 | 8.74 | 0.761 / 0.739 | 0.914 | 0.616 | **0.744** | 0.250 | 21.7% | 3.18 | 83.1% | 58.7% | 2.48 | 51.0k | - | - | 69,657 | 74,370 |
| ct_p32k | 32,768 | 8.74 | 0.761 / 0.739 | 0.914 | 0.717 | **0.879** | 0.250 | 19.1% | 2.94 | 71.4% | 57.6% | 2.48 | 45.9k | 91,914 | 84,420 | - | - |
| ct_p32k_L1 | 32,768 | 8.74 | 0.761 / 0.739 | 0.914 | 0.717 | **0.879** | 0.251 | 19.1% | 2.94 | 71.4% | 57.5% | 2.48 | 23.4k | - | - | - | - |
| ct_p32k_m256 | 32,768 | 8.74 | 0.761 / 0.739 | 0.914 | 0.678 | **0.829** | 0.244 | 20.8% | 3.10 | 83.1% | 39.9% | 2.48 | 48.8k | 75,293 | 73,967 | - | - |
| ct_p64k | 65,536 | 9.77 | 0.768 / 0.755 | 0.940 | 0.734 | **0.922** | 0.193 | 14.8% | 2.83 | 65.1% | 66.7% | 2.57 | 41.1k | 106,344 | 102,975 | - | - |
| ct_p128k | 131,072 | 10.76 | 0.783 / 0.775 | 0.971 | 0.750 | **0.966** | 0.129 | 11.5% | 2.71 | 59.4% | 67.8% | 2.60 | 37.3k | 113,631 | 108,573 | - | - |
| ct_p512k | 524,288 | 12.74 | 0.822 / 0.819 | 1.034 | 0.794 | **1.040** | 0.087 | -% | - | 48.8% | 74.3% | 2.52 | 31.5k | - | - | - | - |

### Runs ordered by multiply-adds per byte

| run | vocabulary | tail | core | m | index | madds/byte | bits/byte NOT copies | all stories | copies | bytes/s exact (s2) | bytes/s exact (s2_repeat) | bytes/s exact (s3) | bytes/s exact (s3_repeat) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ct_w8k_d64L1 | 8,192 | count | d=64, 1 layer | 64 | order 4, 0.81 GB | 12.6k | **0.820** | 0.794 | 0.720 | 191,581 | 183,037 | - | - |
| cls_w8k_d64L1 | 8,192 | class | d=64, 1 layer | 64 | order 4, 0.81 GB | 13.0k | **0.785** | 0.763 | 0.700 | - | - | 190,605 | 197,977 |
| ct_p32k_L1 | 32,768 | count | d=128, 1 layer | 64 | order 4, 2.48 GB | 23.4k | **0.879** | 0.717 | 0.251 | - | - | - | - |
| cls_p32k_L1 | 32,768 | class | d=128, 1 layer | 64 | order 4, 2.48 GB | 26.0k | **0.772** | 0.641 | 0.264 | - | - | - | - |
| cls_w8k_d96L1 | 8,192 | class | d=96, 1 layer | 64 | order 4, 0.81 GB | 28.3k | **0.759** | 0.739 | 0.683 | - | - | 133,922 | 143,128 |
| cls_p16k_L1 | 16,384 | class | d=128, 1 layer | 64 | order 4, 2.23 GB | 29.0k | **0.748** | 0.646 | 0.353 | - | - | 150,852 | 160,376 |
| ct_p512k | 524,288 | count | d=128, 2 layers | 64 | order 4, 2.52 GB | 31.5k | **1.040** | 0.794 | 0.087 | - | - | - | - |
| ct_p128k | 131,072 | count | d=128, 2 layers | 64 | order 4, 2.60 GB | 37.3k | **0.966** | 0.750 | 0.129 | 113,631 | 108,573 | - | - |
| ct_p64k | 65,536 | count | d=128, 2 layers | 64 | order 4, 2.57 GB | 41.1k | **0.922** | 0.734 | 0.193 | 106,344 | 102,975 | - | - |
| ct_p32k | 32,768 | count | d=128, 2 layers | 64 | order 4, 2.48 GB | 45.9k | **0.879** | 0.717 | 0.250 | 91,914 | 84,420 | - | - |
| ct_w8k_L1 | 8,192 | count | d=128, 1 layer | 64 | order 4, 0.81 GB | 48.5k | **0.790** | 0.767 | 0.699 | 95,233 | 98,021 | - | - |
| ct_p32k_m256 | 32,768 | count | d=128, 2 layers | 256 | order 4, 2.48 GB | 48.8k | **0.829** | 0.678 | 0.244 | 75,293 | 73,967 | - | - |
| cls_p32k | 32,768 | class | d=128, 2 layers | 64 | order 4, 2.48 GB | 49.0k | **0.760** | 0.631 | 0.260 | 82,084 | 84,774 | 84,001 | 89,305 |
| cls_w8k_L1 | 8,192 | class | d=128, 1 layer | 64 | order 4, 0.81 GB | 49.4k | **0.742** | 0.724 | 0.673 | 88,414 | 92,808 | 97,921 | 101,603 |
| cls_p32k_m256 | 32,768 | class | d=128, 2 layers | 256 | order 4, 2.48 GB | 51.0k | **0.744** | 0.616 | 0.250 | - | - | 69,657 | 74,370 |
| ct_p16k | 16,384 | count | d=128, 2 layers | 64 | order 4, 2.23 GB | 52.8k | **0.832** | 0.706 | 0.343 | 80,517 | 87,117 | - | - |
| cls_w8k_L1_m256 | 8,192 | class | d=128, 1 layer | 256 | order 4, 0.81 GB | 54.6k | **0.732** | 0.711 | 0.648 | - | - | 70,373 | 72,675 |
| cls_p16k | 16,384 | class | d=128, 2 layers | 64 | order 4, 2.23 GB | 54.8k | **0.734** | 0.636 | 0.351 | 78,073 | 76,133 | 82,252 | 83,524 |
| ct_w8k | 8,192 | count | d=128, 2 layers | 64 | order 4, 0.81 GB | 95.1k | **0.780** | 0.757 | 0.692 | 50,134 | 49,861 | 47,552 | 51,302 |
| ct_w8k_o5 | 8,192 | count | d=128, 2 layers | 64 | order 5, 1.91 GB | 95.1k | **0.772** | 0.712 | 0.539 | 48,526 | 48,864 | - | - |
| ct_w8k_o6 | 8,192 | count | d=128, 2 layers | 64 | order 6, 3.50 GB | 95.1k | **0.771** | 0.678 | 0.410 | 48,154 | 47,321 | - | - |
| cls_w8k | 8,192 | class | d=128, 2 layers | 64 | order 4, 0.81 GB | 96.0k | **0.725** | 0.709 | 0.662 | 45,163 | 48,667 | 46,136 | 47,241 |
| ct_w8k_m256 | 8,192 | count | d=128, 2 layers | 256 | order 4, 0.81 GB | 100.9k | **0.737** | 0.713 | 0.644 | 39,606 | 39,951 | - | - |

## What the numbers say, step by step

All bits/byte are for d=128, T=128 tokens, 4e7 gradient tokens, seed 0, unless said; "not copies" = the 1,389
evaluation stories (74.2% of the bytes) that are not verbatim copies of an index-text story. Differences on that
subset are consistent story by story: paired bootstrap over stories, 95% intervals of +-0.001 to +-0.003 bits/byte
(`experiments/q2i_per_story.py compare:not_copies`, `results/expq2_compare_not_copies_*.json`).

### 1. Tokenizers: word-level BPE saturates at once; multi-word tokens need merges across spaces

| tokenizer | vocabulary | bytes/token on the evaluation stories | tokens for the index text | tokens that span several words (share of index tokens / of bytes) |
|---|---|---|---|---|
| reference word-level BPE (`w8k`) | 8,192 | 4.223 | 200.0M | 0% |
| word-level BPE (`w32k`) | 32,768 | 4.263 | 198.1M | 0% |
| word-level BPE, trainer exhausted (`w48k`) | 48,344 | 4.264 | 198.1M | 0% |
| phrase BPE (`p16k`) | 16,384 | 7.609 | 112.0M | 39% / 58% |
| phrase BPE (`p32k`) | 32,768 | 8.740 | 97.2M | 48% / 67% |
| phrase BPE (`p64k`) | 65,536 | 9.767 | 87.0M | - |
| phrase BPE (`p128k`) | 131,072 | 10.759 | 78.8M | 61% / 78% |
| phrase BPE (`p512k`) | 524,288 | 12.735 | 66.0M | 70% / 85% |
| plain cross-space byte-level BPE, 64 MB sample (`c32k_s64`) | 32,768 | 7.793 | not built | - |

- Word-level BPE with the GPT-2 pre-tokenizer stops at 48,344 tokens on the 300 MB sample: every word is then one
  token. 8,192 tokens already cover the corpus: +1.0% bytes/token for 6x the vocabulary. "128k" and "512k" word-level
  vocabularies do not exist for this corpus.
- Doubling the vocabulary with merges across spaces (8,192 -> 16,384) gives +80% bytes/token; each further doubling
  gives about +12%.
- The ratio of bytes/token to the reference is the same on index, gradient and evaluation text up to 128k (e.g. 32k:
  2.069 / 2.067 / 2.070), so the phrase tokens are not fitted to their training sample; at 512k a small gap appears
  (3.057 / 3.029 / 3.016), and its last merges occur only 7-28 times in the index text.
- The plain cross-space BPE (not word-aligned: tokens like ` Spot ` or `found a s`) reaches 7.8 bytes/token at 32k
  against 8.7 for the phrase BPE (different samples: 64 MB against 300 MB, so only a rough comparison); it was not
  taken further.

### 2. What a larger vocabulary does to the index and to the short list

| vocabulary | order-4 index (entries at context length 1 / 2 / 3) | index size | true token among the first 64 / 256 / 1024 candidates | bigram tail table |
|---|---|---|---|---|
| 8,192 | 1.7M / 12.3M / 36.7M | 0.81 GB | 93.2% / 97.7% / 99.5% | 1.7M bigrams, 25 MB |
| word 32,768 | 2.0M / 12.8M / 36.8M | 0.83 GB | 93.1% / 97.5% / 99.3% | 2.0M, 42 MB |
| word 48,344 | 2.1M / 12.8M / 36.8M | 0.83 GB | 93.1% / 97.5% / 99.3% | 2.1M, 51 MB |
| phrase 16,384 | 8.3M / 49.0M / 82.0M | 2.23 GB | 78.6% / 89.3% / 96.2% | 8.3M, 109 MB |
| phrase 32,768 | 15.0M / 59.4M / 80.7M | 2.48 GB | 71.4% / 83.1% / 91.4% | 15.0M, 198 MB |
| phrase 65,536 | 21.6M / 63.0M / 76.2M | 2.57 GB | 65.1% / 76.7% / 85.5% | 21.6M, 295 MB |
| phrase 131,072 | 28.0M / 63.2M / 71.0M | 2.60 GB | 59.4% / 70.1% / 78.7% | 28.0M, 407 MB |
| phrase 524,288 | 38.1M / 58.4M / 60.9M | 2.52 GB | 48.8% / 56.6% / 64.0% | 38.1M, 740 MB |

(`experiments/q2f_coverage.py`, all evaluation stories; hardware-independent.) The risks named in the task are all
there: the index of the SAME text is 3x larger with half the tokens (sparser counts: nearly every 3-token context is
new), and the short list covers much less. Each token carries more bits (KN5: 3.45 bits per token at 8k, 6.5 at
phrase-32k, 10.4 at phrase-512k), so 64 candidates are a smaller part of the distribution. A list of 1,024 at
phrase-32k covers less than a list of 64 at 8k.

### 3. Count tail, same core, vocabulary sweep (the experiment as specified)

See the main table. On all stories the phrase vocabularies look good: 0.757 (8k) -> 0.706 (16k) -> 0.717 (32k) ->
0.734 (64k) -> 0.750 (128k); on the stories that are not copies they are worse at every step: 0.780 -> 0.832 -> 0.879
-> 0.922 -> 0.966. The split of the loss on the stories that are not copies (bits/byte from positions whose token
is in the list + from positions whose token is outside it):

| run | in-list positions | tail positions | share of tokens outside the list | bits per token outside the list |
|---|---|---|---|---|
| 8k (`ct_w8k`) | 0.538 | 0.242 | 7.7% | 13.2 |
| phrase-16k | 0.371 | 0.461 | 29.0% | 12.2 |
| phrase-32k | 0.311 | 0.567 | 39.2% | 12.8 |
| phrase-32k, m=256 | 0.447 | 0.382 | 23.3% | 14.5 |
| phrase-128k | 0.222 | 0.744 | 56.0% | 14.5 |

Inside the list the larger tokens are cheap per byte (0.31-0.37 against 0.54); the cost is the tail: 29-56% of the
tokens fall outside the list and each costs 12-14 bits with the Kneser-Ney bigram tail. A higher-order count tail does
not repair that (`experiments/q2e_tail_orders.py`, scoring only, all stories): with the order-4 Kneser-Ney model as
the tail the 8k model goes from 0.757 to 0.736 and the phrase-32k model from 0.717 to 0.712; the count model alone
also pays 12.3-12.7 bits at those positions. Tokens outside the list are events the counts have not seen.

### 4. List size, core size, index order: what else moves the 8k baseline

| change at 8k (count tail) | all | not copies | copies | multiply-adds per byte | bytes/s (s2 / repeat) |
|---|---|---|---|---|---|
| reference: 2 layers, m=64, order 4 | 0.757 | 0.780 | 0.692 | 95.1k | 50.1k / 49.9k |
| one layer | 0.767 | 0.790 | 0.699 | 48.5k | 95.2k / 98.0k |
| d=64, one layer | 0.794 | 0.820 | 0.720 | 12.6k | 191.6k / 183.0k |
| m=256 | 0.713 | 0.737 | 0.644 | 100.9k | 39.6k / 40.0k |
| order-5 index (1.91 GB) | 0.712 | 0.772 | 0.539 | 95.1k | 48.5k / 48.9k |
| order-6 index (3.50 GB) | 0.678 | 0.771 | 0.410 | 95.1k | 48.2k / 47.3k |

- **Halving the core at 8k costs 0.010 bits/byte; going to phrase-16k costs 0.052 on the stories that are not
  copies and saves less arithmetic.** With the count tail every phrase vocabulary is dominated at equal arithmetic:
  8k with one layer has 0.790 at 48.5k multiply-adds per byte, and even 8k with d=64 and one layer has 0.820 at
  12.6k, against 0.832 / 0.879 / 0.922 / 0.966 at 52.8k / 45.9k / 41.1k / 37.3k for phrase-16k / 32k / 64k / 128k.
- A longer index at 8k retrieves the copies as the phrase vocabularies do (0.692 -> 0.539 -> 0.410) and changes the
  other stories little (0.780 -> 0.772 -> 0.771). So the "all stories" gain of the phrase vocabularies is an index
  span effect, available at 8k for index memory: order 6 at 8k (3.50 GB) and m=256 at phrase-32k (2.48 GB) both give
  0.678 on all stories.
- A larger list helps at every vocabulary (8k: 0.780 -> 0.737; phrase-32k: 0.879 -> 0.829 on the stories that are
  not copies) and costs more wall-clock than its multiply-adds suggest: index lookups plus 256 candidate rows take
  20-25 microseconds per token in the reference engine (5-8 for 64 rows at 8k), a quarter of a two-layer step.

### 5. Class-factored neural tail (extension): the tail was the problem

`implementations/class_tail.py`: the head is unchanged; the tail is a class-factored softmax (frequency-rank classes,
C = 128 / 128 / 256 classes of S = 64 / 128 / 128 tokens at 8k / 16k / 32k) mixed with the head; cost C*d + S*d per
use instead of V*d; exact greedy decoding with bounds, engine checked against the brute-force argmax.

| run | all | not copies | copies | bits per token outside the list (not copies) | multiply-adds per byte (class costs as counted by the engine) | bytes/s (s2 / repeat) |
|---|---|---|---|---|---|---|
| 8k, 2 layers, count tail | 0.757 | 0.780 | 0.692 | 13.2 | 95.1k | 50.1k / 49.9k |
| 8k, 2 layers, class tail (`cls_w8k`) | 0.709 | 0.725 | 0.662 | 10.3 | 96.0k | 45.2k / 48.7k |
| 8k, 1 layer, class tail (`cls_w8k_L1`) | 0.724 | 0.742 | 0.673 | 10.5 | 49.4k | 88.4k / 92.8k |
| phrase-16k, 2 layers, class tail (`cls_p16k`) | 0.636 | 0.734 | 0.351 | 9.9 | 54.8k | 78.1k / 76.1k |
| phrase-32k, 2 layers, class tail (`cls_p32k`) | 0.631 | 0.760 | 0.260 | 10.5 | 49.0k | 82.1k / 84.8k |
| reference: w7's neural tail at 8k (V x d product) | 0.703 | not measured | not measured | | 119k (w7) | |

- At 8k the class tail recovers nine tenths of what the full neural tail gives over the count tail (0.757 -> 0.709,
  full neural tail 0.703) for C*d = 16k multiply-adds at 21% of the tokens and 0.07 opened classes per token.
- At the phrase vocabularies it is worth twice as much (16k: 0.832 -> 0.734; 32k: 0.879 -> 0.760 on the stories that
  are not copies), because 29-39% of the tokens are tail tokens there.
- **With this tail the two families are about even at equal arithmetic on the stories that are not copies**:
  8k with one layer 0.742 (49.4k multiply-adds per byte, 88-93k bytes/s); phrase-16k with two layers 0.734
  (54.8k, 76-78k bytes/s); phrase-32k 0.760 (49.0k, 82-85k bytes/s). Phrase-16k is 0.007 better and 15% slower than the 8k
  one-layer model; phrase-32k is 0.018 worse at the same speed. On the copies the phrase models are far ahead (0.26-0.35
  against 0.66-0.67) because of the index span, which is why they look 0.09 better on all stories.

### 6. Decoding speed (one session with all models, and a repeat)

Protocol of 06e: greedy, KV cache, batch 1, 1 thread, 100 new tokens after a 16-token prompt (the separator and the
first 15 tokens of an evaluation story in each model's own tokenisation), the same stories for every model; all
configurations interleaved round by round in one process; best round; training jobs paused. bytes/s = UTF-8 bytes of
the generated tokens / seconds. For every model the engine's tokens equal the PyTorch model's exact greedy tokens along
all generated sequences (count tail: `TailHeadN.logp`; class tail: brute-force argmax of the full mixture).

What the larger tables cost per token (probe in `q2d_decode.py`, microseconds per token, two sessions):

| | index lookups | + the candidate rows | + bigram mass of the list at every token | whole step, reference core | whole step, fast core (w8) | tail consulted (share of tokens) |
|---|---|---|---|---|---|---|
| 8k, m=64 | 1.5-1.7 | 6.1-7.5 | 11.8-12.3 | 74 | 39-40 | 4% |
| phrase-16k | 3.0-3.7 | 7.8 | 15.6-15.9 | 87-94 | 46-50 | 39% |
| phrase-32k | 3.3-3.5 | 8.4-9.7 | 16.5-17.1 | 93-102 | 48 | 46% |
| phrase-128k | 3.5-4.8 | 9.8-12.2 | 18.3-22.2 | 93-97 | 49-50 | 35% |
| 8k, m=256 | 3.9-5.0 | 20-23 | 45-48 | 96 | 51-57 | 0.6% |
| phrase-32k, m=256 | 5.7-7.1 | 25-26 | 53-54 | 117-119 | 64-69 | 29% |

So "the embedding table is only RAM" is nearly true but not free: a token costs 20-25% more time at the phrase
vocabularies (lookups in indexes with 3x the entries, candidate rows that no longer sit in the cache, and the tail
consulted at 35-48% of the tokens instead of 4%). Bytes/s therefore grows by 1.6-2.3x where bytes per token grow by
1.8-2.55x.

### 7. Things that looked suspicious, and limits

- **Copies in the evaluation set** (above): the single most important caveat for every bits/byte in this project
  that involves an index of the training text.
- Timing noise: the first session (`s1`, 50 prompts, 3 rounds) and its repeat differed by up to 35% for single
  configurations; with 100 prompts and 5 interleaved rounds (`s2`) the two sessions agree within 10%. Ratios between
  models are from one session.
- The count-tail runs with the same core are not exactly comparable in training text: 4e7 tokens are 0.67 passes over
  the gradient text at 8k and 1.4-2.0 passes at the phrase vocabularies (same steps, same arithmetic).
- One seed per configuration (the seed replicates that were queued did not run before the stop).
- Token-level top-1 is not comparable across tokenizers (it falls from 51% to 12-25% on the stories that are not
  copies); the comparable figure is the bytes of true text matched by one greedy step (teacher-forced): 2.2 at 8k,
  2.7-3.1 at the phrase vocabularies on the stories that are not copies, i.e. 1.2-1.4x, not 1.8-2.5x.
- Greedy continuations were not quality-checked (as in w7). The share of distinct word 4-grams in the generated
  text is 0.87-0.96 at 8k and 0.94-0.98 at the phrase vocabularies (the 8k models repeat themselves more).
- The class-factored tail is evaluated exactly, but its "exact greedy" token in the PyTorch evaluation is a
  brute-force argmax (a V x d product per position, evaluation only); the decoding engine does not use it.
- The Kneser-Ney discount can be exactly 0 at the unigram level on tiny data (found in a test), which gives unseen
  tokens probability 0; not the case on the real data, and `q2b` asserts it.

## Prior art (to mention, not to claim)

- Multi-word tokens by lifting the whitespace restriction after a normal BPE stage: **SuperBPE** (arXiv:2503.13423),
  which is what the phrase BPE here does in a slightly different form (BPE continued over the tokens of a trained
  word-level BPE, inside sentences); also BoundlessBPE (arXiv:2504.00178) and a multilingual multi-word tokenizer
  (arXiv:2611.13059). [search-result snippets only, papers not read]
- Vocabulary-size studies for BPE language models: the Languini Kitchen (arXiv:2309.11197; 2k-131k vocabularies,
  16k-32k recommended), "Scaling Embedding Layers in Language Models" (arXiv:2502.01637). [snippets only]
- Large vocabularies made affordable at the output: adaptive softmax (arXiv:1609.04309), class-based and
  hierarchical softmax (Goodman 2001; Morin & Bengio 2005; Mikolov et al. 2011), the short list of Bengio, Ducharme &
  Vincent (2000) with a count model outside it (research/PRIOR_ART.md section 10). The class-factored tail used here
  is that family; mixing it with a context-dependent shortlist head is a combination of known parts.
- Train/test duplication in TinyStories is a property of the dataset (15% of the train stories are duplicates); I did
  not search for a published count of validation stories that are copies of train stories.

## The design as built

### Tokenizers (`experiments/q2a_tokenizers.py`, `implementations/phrase_tok.py`)

All tokenizers are trained on the same sample as the reference (the first 367,744 train stories, "300 MB") and
are lossless byte-level tokenizations of the same text (checked: the token byte lengths of the evaluation stream
add up to 1,500,706 bytes for every tokenizer; decode(encode(story)) == story on word-level ones; the expansion of
the phrase stream equals the reference stream).

| name | what it is | vocabulary |
|---|---|---|
| `w8k` | the reference tokenizer of 06a (word-level byte-level BPE), taken as it is | 8,192 |
| `w32k`, `w48k` | the same trainer run on (`wmax`); **it runs out of merges at 48,344 tokens** (every word of the sample is one token). `w32k` = its first merges. Check: its first 8,192 tokens ARE the reference tokenizer (`expq2_tok_w8k_check.json`). So "128k" and "512k" do not exist for word-level BPE on this corpus. | 32,768 / 48,344 |
| `p16k` ... `p512k` | **phrase-level BPE**: every reference token is one symbol and BPE simply continues on the reference-token stream, inside sentence-sized pieces (a piece ends after a reference token containing `.`, `!`, `?` or a newline; 28 such tokens). New tokens are sequences of whole reference tokens: words and frequent multi-word chunks. ids < 8,192 are the reference tokens. Trained once to 524,288 (315 s, 9.8 GB peak; the last merges occur 7-28 times in the index text); smaller vocabularies are its first merges (BPE is greedy; truncation == training with a smaller size, tested). | 16,384 / 32,768 / 65,536 / 131,072 / 524,288 |
| `c32k_s64` | the plainest "merges across spaces" tokenizer: byte-level BPE with a pre-tokenizer that only cuts after clause punctuation. Trained on a 64 MB sample only (the Hugging Face trainer needs ~5 GB per 64 MB with such long pre-tokens). Its tokens are not word-aligned (` Spot `, `found a s` + `mall `). Only its bytes/token was measured. | 32,768 |

First merges of the phrase BPE: `.\n`, `, "`, ` was a`, ` in the`, ` day,`, ` to the`, ` said, "`, ` there was a`,
` upon a`, `Once upon a`, `Once upon a time`, ..., `Once upon a time, there was a`, ` little girl`.

Token streams: the reference split of w7 is index = reference tokens [0, 2e8), gradient = [2e8, 2.6e8). The phrase
tokenisations are coarsenings of the reference stream, so they use EXACTLY that text (computed from the reference
stream). The word-level tokenizers re-tokenise the text file cut at story boundaries (the story straddling a cut goes
to the later part: less than one story of difference). Arrays are uint16 up to 65,536 tokens, uint32 above.

### Large-vocabulary copies of the model code (`implementations/bigvocab.py`)

`ngram.py` itself is dtype-agnostic (it hashes uint64), which is now tested with ids up to 2^20 against a dictionary
reference, including ids that collide modulo 65,536. What assumed uint16 or a small V, and what replaces it:

| existing code | assumption | copy |
|---|---|---|
| `06a`, `tinystories_common` | uint16 arrays, fixed file names, V = 8,192 | `q2a_tokenizers.py`, `q2_common.py` |
| `escape_lm.build_index` | order 4 only, 11 separate arrays | `build_index_n` / `index_from_kn`: one flat index for any order; for order 4 its slices equal `build_index` array for array (tested, and on the real data: equal to the index cached by `setup_tinystories.sh`). `build_index_lean`: the same arrays without building the Kneser-Ney tables (about half the peak memory; tested equal for orders 2-5). |
| `escape_lm.batch_shortlists`, `tiny_infer._cands`, `escape_tail_lm.batch_tail` | a V-sized stamp array per batch row (268 MB per batch at V = 524,288) | a 256-slot open-addressing set per row (`cands_n`, `batch_shortlists_n`, `batch_tail_n`); same candidates in the same order (tested against the reference functions and, for ids above 65,535, against brute-force counts) |
| `escape_tail_lm.build_tail_table` | a dense V x V bigram count matrix (8.6 GB at V = 32,768) | `build_tail_table_sparse`: sorted pair keys; the per-context top list is found among the context's own successors and the K most probable unigrams, which is exact (proof in the docstring). Same table as the dense one (tested), equal to `ngram.KneserNey` order 2 (tested at V = 300,000; on the real data max difference 1.8e-15 on 20,000 positions for every vocabulary). |
| `escape_tail_lm.TailHead` | `[B, T, m, d]` gather of candidate embeddings | `TailHeadN`: same parameters, same function (same initial state_dict and same log-probabilities as `TailHead`, tested); candidate logits through a custom autograd function with numba kernels (`CandDot`, gradients tested); the training loss uses the head only, because the tail term is a parameter-free constant (w9's observation, tested: identical gradients with and without it) |
| `tiny_infer_tail.generate_tail` | reference layout, V-sized stamp | `generate_tail_n` (reference core `tiny_infer.step`) and `generate_tail_fast_n` (core of `tiny_infer_fast`, w8); same tokens as each other on all benchmark sequences |

Nothing but the embedding table and the tail-table columns is sized by V in training, scoring or decoding of the
count-tail model. The optimiser is the dense AdamW of 06d for every vocabulary (so the embedding table of the 524,288
vocabulary, 67M parameters, is updated densely: slower training, same rule).

### Class-factored neural tail (`implementations/class_tail.py`) — an extension beyond the brief

Reason: the count tail turned out to be the expensive part on this corpus (below). `ClassTailHead` mixes the
shortlist head with a class-factored softmax over the whole vocabulary:
`P(w) = [w in list] P_head(w) + P_head(ESC) * P(class(w) | h) * P(w | class(w), h)`, classes = frequency-rank bins
(C = the power of two >= sqrt(V), S = V / C tokens each), within-class logits = tied embeddings. Cost C*d + S*d
instead of V*d. Exact greedy decoding uses the bound `P(w) <= P_head(w) + P(ESC) P(class(w))`: classes are opened in
decreasing order of the bound until the leader cannot be beaten (`generate_class_tail`, tested against the brute-force
argmax of the full mixture). Prior art: class-based / hierarchical softmax (Goodman 2001, Morin & Bengio 2005,
Mikolov et al. 2011), adaptive softmax (1609.04309); nothing here is claimed as new.

### Training and scoring (`experiments/q2c_train.py`)

Exactly 06d's recipe for every vocabulary: d=128, 2 layers, T=128, batch 64 windows, AdamW 3e-3 (betas 0.9/0.98,
weight decay 0.01), 500 warm-up steps, cosine to 5%, gradient clipping 1.0, 4e7 gradient tokens = 4,882 steps, seed 0.
Index and tail statistics from the index text, gradient windows from the gradient text of the same tokenisation
(disjoint), nothing chosen on the evaluation stories. Evaluation: windows of T with stride T/2, every evaluation token
after the leading separator scored once.

Note on the budget: "4e7 gradient tokens" is the same number of optimiser steps and the same training arithmetic for
every vocabulary, but more text for larger tokens: 0.67 passes over the gradient text at 8k, 1.37 at phrase-32k,
2.0 at phrase-512k. The run `ct_p32k_20M` (2e7 tokens) sees the same amount of text as the 8k model at 4e7.

### Tests (`tests/test_bigvocab.py`, 38 tests; `pytest tests`: 132 passed)

- flat index == `escape_lm.build_index` (order 4, any token dtype); lean builder == Kneser-Ney based builder (orders 2-5)
- shortlists == `escape_lm.batch_shortlists`; candidates distinct; with ids above 65,535: every candidate, its
  context length and its log-share against dictionary counts (orders 4 and 5)
- `ngram.KneserNey` with uint32 ids above 65,535 against the dictionary reference (orders 2, 4, 5), and different
  from what wrapped uint16 ids give
- sparse tail table == dense tail table; == Kneser-Ney order 2 at V = 300,000; rows sum to 1; top list is the true top
- `batch_tail_n` == `escape_tail_lm.batch_tail`
- `CandDot` values and gradients == gather formula; `TailHeadN` == `TailHead` (state, log-probabilities, greedy tokens)
- training gradients do not depend on the tail
- **probabilities sum to 1 over the vocabulary**, exact token == argmax of the full distribution (orders 4, 5)
- **causality**: changing tokens after position t changes no output at positions <= t (orders 4, 5)
- **the compiled decoding path reproduces the PyTorch model's exact greedy tokens** (reference core, fast core,
  and == `tiny_infer_tail.generate_tail` for order 4), both branches exercised
- index / tail / Kneser-Ney tables round-trip through files (memory-mapped or not)
- phrase BPE: lossless coarsening, truncation == training, no merge across a sentence end, partial stories
- class-factored tail: classes partition the vocabulary; sums to 1; `logp` == full distribution; causality;
  gradients reach every parameter; engine == brute-force greedy with both branches and with pruning; a regression
  test for the bound bug of the first engine version (a configuration on which the old code emits wrong tokens)

Found while writing the tests: if no token has exactly one distinct left neighbour, the Kneser-Ney discount estimate
n1/(n1+2 n2) is 0 at the unigram level and unseen tokens get probability exactly 0 (in `ngram.KneserNey` and in both
tail tables alike). Real data has such tokens (255 at phrase-32k), so nothing here is affected; `q2b` asserts that no
evaluation token has probability 0.

## Commands (exact) and wall-clock

```
bash experiments/setup_tinystories.sh                                              # ~13 min here; "TinyStories data identical to the reference"
# --- tokenizers and token streams (q2a) ---
.venv/bin/python experiments/q2a_tokenizers.py w8k   kind=ref                      # 4 s
.venv/bin/python experiments/q2a_tokenizers.py wmax  kind=word   vocab=1048576 streams=0     # 36 s; stops at 48,344 tokens
.venv/bin/python experiments/q2a_tokenizers.py pmax  kind=phrase vocab=524288  streams=0     # 315 s, 9.8 GB peak
.venv/bin/python experiments/q2a_tokenizers.py w8k_check kind=trunc src=wmax vocab=8192 streams=0   # == reference tokenizer
for (NAME SRC V) in (w32k wmax 32768) (w48k wmax 48344) (p16k pmax 16384) (p32k pmax 32768) (p64k pmax 65536) (p128k pmax 131072) (p512k pmax 524288):
    .venv/bin/python experiments/q2a_tokenizers.py NAME kind=trunc src=SRC vocab=V                  # 80-170 s each
.venv/bin/python experiments/q2a_tokenizers.py c32k_s64 kind=chunk vocab=32768 sample_mb=64 streams=2   # 151 s
.venv/bin/python experiments/q2a2_gradext.py NAME                                   # w8k, p16k, p32k: larger gradient text
# --- per tokenizer: tail table, Kneser-Ney 4/5, order-4 index (ONE job at a time: 9-11.6 GB peak) ---
.venv/bin/python experiments/q2b_index_kn.py NAME                                   # 243-393 s each
.venv/bin/python experiments/q2b_index_kn.py w8k orders= index_orders=5 save_kn=    # order-5 index of the reference vocabulary
.venv/bin/python experiments/q2b2_index_lean.py p32k 5 ; ... p16k 3 ; ... p32k 3   # lean builder: 246 s / 75 s / 83 s
.venv/bin/python experiments/q2f_coverage.py NAME                                   # ~15 s each
# --- training (two jobs side by side, 2 threads each; logs/runq.sh logs/queueA.txt, queueB.txt) ---
OMP_NUM_THREADS=2 NUMBA_NUM_THREADS=2 .venv/bin/python experiments/q2c_train.py RUN tok=NAME tail=count [m= order= L= T= bs= tokens= grad= seed=] threads=2 "machine=..."
# --- analyses of a trained run ---
.venv/bin/python experiments/q2e_tail_orders.py RUN ; .venv/bin/python experiments/q2h_prefix_match.py RUN
# --- decoding (training jobs paused): logs/bench.sh OUT RUN1,RUN2,... [rounds= nseq=] runs q2d_decode.py twice ---
.venv/bin/python experiments/q2g_table.py OUT OUT_repeat                            # tables + results/expq2_summary.json
```
The argument lists of all training runs are in their result files (`results/expq2_run_<RUN>.json`, field `args`).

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


## All tables (generated by `experiments/q2g_table.py`; machine-readable in `results/expq2_summary.json`)

### Tokenizers and count-only baselines

| tokenizer | kind | vocabulary | bytes/token (eval) | index tokens | KN order 4 bits/byte: all / not copies / copies | KN order 5: all / not copies / copies | KN5 bits/token | order-4 index GB | eval tokens unseen in index text |
|---|---|---|---|---|---|---|---|---|---|
| w8k | ref | 8,192 | 4.223 | 200.0M | 0.886 / 0.918 / 0.796 | 0.817 / 0.886 / 0.619 | 3.45 | 0.81 | 0 |
| c32k_s64 | chunk | 32,768 | 7.793 | - | - / - / - | - / - / - | - | - | - |
| p12k | phrase | 12,288 | 6.986 | 122.2M | - / - / - | - / - / - | - | 2.01 | 0 |
| p16k | phrase | 16,384 | 7.609 | 112.0M | 0.767 / 0.893 / 0.401 | 0.730 / - / - | 5.55 | 2.23 | 0 |
| p24k | phrase | 24,576 | 8.304 | 102.4M | - / - / - | - / - / - | - | 2.41 | 0 |
| p32k | phrase | 32,768 | 8.740 | 97.2M | 0.761 / 0.914 / 0.319 | 0.739 / - / - | 6.46 | 2.48 | 0 |
| p64k | phrase | 65,536 | 9.767 | 87.0M | 0.768 / 0.940 / 0.271 | 0.755 / - / - | 7.37 | 2.57 | 0 |
| p128k | phrase | 131,072 | 10.759 | 78.8M | 0.783 / 0.971 / 0.242 | 0.775 / - / - | 8.34 | 2.60 | 0 |
| p512k | phrase | 524,288 | 12.735 | 66.0M | 0.822 / 1.034 / 0.211 | 0.819 / - / - | 10.43 | 2.52 | 0 |
| w32k | word | 32,768 | 4.263 | 198.1M | 0.884 / 0.918 / 0.788 | 0.816 / - / - | 3.48 | 0.83 | 1 |
| w48k | word | 48,344 | 4.264 | 198.1M | 0.884 / - / - | 0.816 / - / - | 3.48 | 0.83 | 6 |

### Two-level models

| run | tokenizer | V | tail | m | index order | T | gradient tokens | bytes/token | bits/byte (all story tokens) | stories that are NOT copies | copies | incl. end marker | bits/token | top-1 (token) | top-1 (byte-weighted) | true token in list | mean P(ESC) | P(ESC) > best candidate | exact token from tail | bits/byte from list / tail positions | index GB | madds/token | madds/byte | train s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cls_w8k | w8k | 8,192 | class | 64 | 4 | 128 | 40M | 4.22 | 0.7087 | **0.7249** | 0.6619 | 0.7101 | 2.993 | 51.1% | 43.9% | 93.2% | 0.121 | 28.5% | 1.16% | 0.543 / 0.166 | 0.81 | 406k | 96.2k | 1674 |
| cls_w8k_L1 | w8k | 8,192 | class | 64 | 4 | 128 | 40M | 4.22 | 0.7241 | **0.7419** | 0.6731 | 0.7257 | 3.058 | 50.3% | 43.2% | 93.2% | 0.112 | 28.0% | 1.15% | 0.555 / 0.169 | 0.81 | 210k | 49.6k | 1234 |
| cls_w8k_L1_m256 | w8k | 8,192 | class | 256 | 4 | 128 | 40M | 4.22 | 0.7106 | **0.7322** | 0.6485 | 0.7121 | 3.001 | 50.6% | 43.5% | 97.7% | 0.039 | 13.6% | 0.34% | 0.642 / 0.069 | 0.81 | 232k | 54.9k | 1988 |
| cls_w8k_d64L1 | w8k | 8,192 | class | 64 | 4 | 128 | 40M | 4.22 | 0.7632 | **0.7851** | 0.7001 | 0.7649 | 3.223 | 48.7% | 41.3% | 93.2% | 0.092 | 25.8% | 0.67% | 0.581 / 0.182 | 0.81 | 55k | 13.1k | 671 |
| cls_w8k_d96L1 | w8k | 8,192 | class | 64 | 4 | 128 | 40M | 4.22 | 0.7392 | **0.7589** | 0.6826 | 0.7409 | 3.122 | 49.6% | 42.4% | 93.2% | 0.104 | 27.2% | 0.96% | 0.565 / 0.174 | 0.81 | 120k | 28.5k | 806 |
| ct_w8k | w8k | 8,192 | count | 64 | 4 | 128 | 40M | 4.22 | 0.7572 | **0.7799** | 0.6919 | 0.7587 | 3.198 | 50.9% | 43.5% | 93.2% | 0.076 | 9.9% | 0.39% | 0.544 / 0.214 | 0.81 | 402k | 95.1k | 1444 |
| ct_w8k_L1 | w8k | 8,192 | count | 64 | 4 | 128 | 40M | 4.22 | 0.7669 | **0.7903** | 0.6992 | 0.7684 | 3.238 | 50.3% | 42.9% | 93.2% | 0.076 | 9.7% | 0.37% | 0.553 / 0.214 | 0.81 | 205k | 48.5k | 858 |
| ct_w8k_d64L1 | w8k | 8,192 | count | 64 | 4 | 128 | 40M | 4.22 | 0.7939 | **0.8198** | 0.7196 | 0.7956 | 3.353 | 48.7% | 41.2% | 93.2% | 0.075 | 9.5% | 0.22% | 0.578 / 0.216 | 0.81 | 53k | 12.6k | 825 |
| ct_w8k_m256 | w8k | 8,192 | count | 256 | 4 | 128 | 40M | 4.22 | 0.7133 | **0.7372** | 0.6445 | 0.7147 | 3.012 | 51.3% | 44.2% | 97.7% | 0.028 | 2.9% | 0.07% | 0.629 / 0.084 | 0.81 | 426k | 100.9k | 2588 |
| ct_w8k_o5 | w8k | 8,192 | count | 64 | 5 | 128 | 40M | 4.22 | 0.7123 | **0.7724** | 0.5394 | 0.7137 | 3.008 | 53.5% | 46.5% | 93.9% | 0.072 | 8.5% | 0.35% | 0.520 / 0.192 | 1.91 | 402k | 95.1k | 1388 |
| ct_w8k_o6 | w8k | 8,192 | count | 64 | 6 | 128 | 40M | 4.22 | 0.6780 | **0.7712** | 0.4097 | 0.6793 | 2.863 | 55.9% | 49.3% | 94.2% | 0.068 | 7.7% | 0.32% | 0.496 / 0.182 | 3.50 | 402k | 95.1k | 2016 |
| cls_p16k | p16k | 16,384 | class | 64 | 4 | 128 | 40M | 7.61 | 0.6356 | **0.7345** | 0.3509 | 0.6366 | 4.836 | 35.4% | 31.0% | 78.6% | 0.318 | 63.1% | 3.00% | 0.356 / 0.279 | 2.23 | 412k | 54.1k | 2443 |
| cls_p16k_L1 | p16k | 16,384 | class | 64 | 4 | 128 | 40M | 7.61 | 0.6461 | **0.7478** | 0.3534 | 0.6473 | 4.917 | 34.9% | 30.6% | 78.6% | 0.312 | 63.0% | 3.08% | 0.362 / 0.284 | 2.23 | 215k | 28.3k | 1394 |
| ct_p16k | p16k | 16,384 | count | 64 | 4 | 128 | 40M | 7.61 | 0.7059 | **0.8321** | 0.3426 | 0.7069 | 5.371 | 34.6% | 30.3% | 78.6% | 0.255 | 45.2% | 0.41% | 0.361 / 0.345 | 2.23 | 402k | 52.8k | 1446 |
| cls_p32k | p32k | 32,768 | class | 64 | 4 | 128 | 40M | 8.74 | 0.6314 | **0.7603** | 0.2605 | 0.6324 | 5.518 | 34.1% | 30.1% | 71.4% | 0.385 | 68.7% | 3.11% | 0.285 / 0.346 | 2.48 | 424k | 48.5k | 2942 |
| cls_p32k_L1 | p32k | 32,768 | class | 64 | 4 | 128 | 40M | 8.74 | 0.6410 | **0.7721** | 0.2639 | 0.6422 | 5.602 | 33.7% | 29.7% | 71.4% | 0.385 | 69.3% | 3.05% | 0.290 / 0.351 | 2.48 | 228k | 26.0k | 2333 |
| cls_p32k_m256 | p32k | 32,768 | class | 256 | 4 | 128 | 40M | 8.74 | 0.6165 | **0.7439** | 0.2500 | 0.6175 | 5.388 | 34.7% | 30.7% | 83.1% | 0.257 | 58.7% | 0.89% | 0.387 / 0.229 | 2.48 | 445k | 51.0k | 3976 |
| ct_p32k | p32k | 32,768 | count | 64 | 4 | 128 | 40M | 8.74 | 0.7167 | **0.8787** | 0.2504 | 0.7177 | 6.264 | 33.3% | 29.5% | 71.4% | 0.332 | 57.6% | 0.46% | 0.295 / 0.422 | 2.48 | 402k | 45.9k | 1752 |
| ct_p32k_L1 | p32k | 32,768 | count | 64 | 4 | 128 | 40M | 8.74 | 0.7169 | **0.8789** | 0.2509 | 0.7181 | 6.266 | 33.3% | 29.4% | 71.4% | 0.332 | 57.5% | 0.43% | 0.295 / 0.422 | 2.48 | 205k | 23.4k | 1987 |
| ct_p32k_m256 | p32k | 32,768 | count | 256 | 4 | 128 | 40M | 8.74 | 0.6779 | **0.8286** | 0.2443 | 0.6790 | 5.925 | 34.5% | 30.4% | 83.1% | 0.197 | 39.9% | 0.05% | 0.394 / 0.283 | 2.48 | 426k | 48.8k | 2871 |
| ct_p64k | p64k | 65,536 | count | 64 | 4 | 128 | 40M | 9.77 | 0.7337 | **0.9217** | 0.1927 | 0.7348 | 7.166 | 32.3% | 28.8% | 65.1% | 0.413 | 66.7% | 0.60% | 0.246 / 0.487 | 2.57 | 402k | 41.1k | 2098 |
| ct_p128k | p128k | 131,072 | count | 64 | 4 | 128 | 40M | 10.76 | 0.7501 | **0.9659** | 0.1290 | 0.7514 | 8.070 | 31.7% | 28.7% | 59.4% | 0.446 | 67.8% | 0.59% | 0.197 / 0.553 | 2.60 | 402k | 37.3k | 2516 |
| ct_p512k | p512k | 524,288 | count | 64 | 4 | 128 | 40M | 12.74 | 0.7940 | **1.0398** | 0.0866 | 0.7953 | 10.112 | 30.0% | 27.6% | 48.8% | 0.581 | 74.3% | 2.23% | 0.129 / 0.665 | 2.52 | 402k | 31.5k | 5220 |

### Decoding, session `s2` (cloud CPU child container (4 vCPU), 1 thread, training jobs paused (SIGSTOP), nothing else running; not target hardware; 5 interleaved rounds, best round; 100 prompts)

| run | V | bits/byte (eval) | bytes/token generated | tok/s exact | bytes/s exact | bytes/s exact (median round) | bytes/s head-only | tok/s exact, fast core | bytes/s exact, fast core | tail consulted per token | tail tokens emitted | engine = PyTorch exact greedy | madds per generated byte | distinct word 4-grams |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ct_w8k | 8,192 | 0.7572 | 3.70 | 13,541 | 50,134 | 36,737 | 50,433 | 24,843 | 91,977 | 0.039 | 0.0015 | 1.0000 | 108.5k | 0.93 |
| ct_w8k_L1 | 8,192 | 0.7669 | 3.82 | 24,935 | 95,233 | 67,056 | 95,662 | 49,962 | 190,813 | 0.043 | 0.0032 | 1.0000 | 53.7k | 0.91 |
| ct_w8k_d64L1 | 8,192 | 0.7939 | 3.72 | 51,481 | 191,581 | 141,177 | 197,101 | 113,929 | 423,974 | 0.041 | 0.0003 | 1.0000 | 14.3k | 0.87 |
| ct_w8k_m256 | 8,192 | 0.7133 | 3.82 | 10,379 | 39,606 | 31,044 | 41,497 | 17,653 | 67,362 | 0.006 | 0.0002 | 1.0000 | 111.7k | 0.93 |
| ct_w8k_o5 | 8,192 | 0.7123 | 3.86 | 12,561 | 48,526 | 31,321 | 49,000 | 24,569 | 94,916 | 0.048 | 0.0015 | 1.0000 | 103.9k | 0.94 |
| ct_w8k_o6 | 8,192 | 0.6780 | 3.85 | 12,497 | 48,154 | 40,878 | 47,810 | 21,334 | 82,203 | 0.039 | 0.0015 | 1.0000 | 104.2k | 0.96 |
| cls_w8k | 8,192 | 0.7087 | 3.77 | 11,971 | 45,163 | 42,726 | 48,089 | - | - | 0.212 | 0.0047 | 1.0000 | 107.5k | 0.92 |
| cls_w8k_L1 | 8,192 | 0.7241 | 3.78 | 23,384 | 88,414 | 63,425 | 93,744 | - | - | 0.186 | 0.0062 | 1.0000 | 55.1k | 0.92 |
| ct_p16k | 16,384 | 0.7059 | 7.57 | 10,633 | 80,517 | 53,216 | 82,811 | 20,191 | 152,903 | 0.387 | 0.0034 | 1.0000 | 53.0k | 0.95 |
| cls_p16k | 16,384 | 0.6356 | 7.78 | 10,040 | 78,073 | 72,100 | 89,225 | - | - | 0.601 | 0.0334 | 1.0000 | 53.6k | 0.95 |
| ct_p32k | 32,768 | 0.7167 | 8.57 | 10,721 | 91,914 | 66,334 | 98,592 | 20,699 | 177,461 | 0.463 | 0.0024 | 1.0000 | 46.8k | 0.98 |
| ct_p32k_m256 | 32,768 | 0.6779 | 8.81 | 8,548 | 75,293 | 50,294 | 79,912 | 14,485 | 127,584 | 0.288 | 0.0002 | 1.0000 | 48.4k | 0.98 |
| cls_p32k | 32,768 | 0.6314 | 8.90 | 9,228 | 82,084 | 49,091 | 100,854 | - | - | 0.633 | 0.0301 | 1.0000 | 48.1k | 0.94 |
| ct_p64k | 65,536 | 0.7337 | 9.55 | 11,130 | 106,344 | 69,342 | 112,809 | 20,502 | 195,895 | 0.480 | 0.0019 | 1.0000 | 42.0k | 0.98 |
| ct_p128k | 131,072 | 0.7501 | 10.53 | 10,792 | 113,631 | 88,002 | 118,271 | 20,581 | 216,705 | 0.349 | 0.0017 | 1.0000 | 38.1k | 0.97 |

### Decoding, session `s2_repeat` (cloud CPU child container (4 vCPU), 1 thread, training jobs paused (SIGSTOP), nothing else running; not target hardware; 5 interleaved rounds, best round; 100 prompts)

| run | V | bits/byte (eval) | bytes/token generated | tok/s exact | bytes/s exact | bytes/s exact (median round) | bytes/s head-only | tok/s exact, fast core | bytes/s exact, fast core | tail consulted per token | tail tokens emitted | engine = PyTorch exact greedy | madds per generated byte | distinct word 4-grams |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ct_w8k | 8,192 | 0.7572 | 3.70 | 13,467 | 49,861 | 48,447 | 50,792 | 25,841 | 95,674 | 0.039 | 0.0015 | 1.0000 | 108.5k | 0.93 |
| ct_w8k_L1 | 8,192 | 0.7669 | 3.82 | 25,665 | 98,021 | 93,914 | 98,289 | 51,244 | 195,710 | 0.043 | 0.0032 | 1.0000 | 53.7k | 0.91 |
| ct_w8k_d64L1 | 8,192 | 0.7939 | 3.72 | 49,185 | 183,037 | 146,366 | 200,021 | 116,842 | 434,814 | 0.041 | 0.0003 | 1.0000 | 14.3k | 0.87 |
| ct_w8k_m256 | 8,192 | 0.7133 | 3.82 | 10,470 | 39,951 | 38,200 | 41,680 | 19,603 | 74,805 | 0.006 | 0.0002 | 1.0000 | 111.7k | 0.93 |
| ct_w8k_o5 | 8,192 | 0.7123 | 3.86 | 12,648 | 48,864 | 43,947 | 50,699 | 24,390 | 94,225 | 0.048 | 0.0015 | 1.0000 | 103.9k | 0.94 |
| ct_w8k_o6 | 8,192 | 0.6780 | 3.85 | 12,281 | 47,321 | 37,016 | 47,704 | 22,158 | 85,379 | 0.039 | 0.0015 | 1.0000 | 104.2k | 0.96 |
| cls_w8k | 8,192 | 0.7087 | 3.77 | 12,900 | 48,667 | 44,728 | 50,635 | - | - | 0.212 | 0.0047 | 1.0000 | 107.5k | 0.92 |
| cls_w8k_L1 | 8,192 | 0.7241 | 3.78 | 24,546 | 92,808 | 83,144 | 100,261 | - | - | 0.186 | 0.0062 | 1.0000 | 55.1k | 0.92 |
| ct_p16k | 16,384 | 0.7059 | 7.57 | 11,504 | 87,117 | 77,082 | 88,895 | 21,760 | 164,779 | 0.387 | 0.0034 | 1.0000 | 53.0k | 0.95 |
| cls_p16k | 16,384 | 0.6356 | 7.78 | 9,791 | 76,133 | 54,171 | 71,214 | - | - | 0.601 | 0.0334 | 1.0000 | 53.6k | 0.95 |
| ct_p32k | 32,768 | 0.7167 | 8.57 | 9,847 | 84,420 | 71,165 | 102,499 | 20,945 | 179,566 | 0.463 | 0.0024 | 1.0000 | 46.8k | 0.98 |
| ct_p32k_m256 | 32,768 | 0.6779 | 8.81 | 8,397 | 73,967 | 68,049 | 82,882 | 15,563 | 137,082 | 0.288 | 0.0002 | 1.0000 | 48.4k | 0.98 |
| cls_p32k | 32,768 | 0.6314 | 8.90 | 9,530 | 84,774 | 83,099 | 103,392 | - | - | 0.633 | 0.0301 | 1.0000 | 48.1k | 0.94 |
| ct_p64k | 65,536 | 0.7337 | 9.55 | 10,777 | 102,975 | 89,005 | 111,662 | 20,919 | 199,873 | 0.480 | 0.0019 | 1.0000 | 42.0k | 0.98 |
| ct_p128k | 131,072 | 0.7501 | 10.53 | 10,312 | 108,573 | 90,095 | 116,347 | 20,173 | 212,408 | 0.349 | 0.0017 | 1.0000 | 38.1k | 0.97 |

### Decoding, session `s3` (cloud CPU child container (4 vCPU), 1 thread, training jobs paused (SIGSTOP), nothing else running; not target hardware; 5 interleaved rounds, best round; 100 prompts)

| run | V | bits/byte (eval) | bytes/token generated | tok/s exact | bytes/s exact | bytes/s exact (median round) | bytes/s head-only | tok/s exact, fast core | bytes/s exact, fast core | tail consulted per token | tail tokens emitted | engine = PyTorch exact greedy | madds per generated byte | distinct word 4-grams |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ct_w8k | 8,192 | 0.7572 | 3.70 | 12,843 | 47,552 | 44,223 | 48,869 | 27,072 | 100,231 | 0.039 | 0.0015 | 1.0000 | 108.5k | 0.93 |
| cls_w8k_d64L1 | 8,192 | 0.7632 | 3.74 | 50,923 | 190,605 | 182,901 | 215,626 | - | - | 0.196 | 0.0029 | 1.0000 | 14.7k | 0.86 |
| cls_w8k_d96L1 | 8,192 | 0.7392 | 3.80 | 35,278 | 133,922 | 130,277 | 156,312 | - | - | 0.191 | 0.0081 | 1.0000 | 31.5k | 0.89 |
| cls_w8k_L1 | 8,192 | 0.7241 | 3.78 | 25,898 | 97,921 | 92,977 | 105,539 | - | - | 0.186 | 0.0062 | 1.0000 | 55.1k | 0.92 |
| cls_w8k_L1_m256 | 8,192 | 0.7106 | 3.86 | 18,245 | 70,373 | 67,314 | 72,521 | - | - | 0.070 | 0.0009 | 1.0000 | 59.8k | 0.87 |
| cls_w8k | 8,192 | 0.7087 | 3.77 | 12,229 | 46,136 | 44,688 | 49,138 | - | - | 0.212 | 0.0047 | 1.0000 | 107.5k | 0.92 |
| cls_p16k_L1 | 16,384 | 0.6461 | 7.58 | 19,903 | 150,852 | 146,492 | 193,867 | - | - | 0.610 | 0.0436 | 1.0000 | 29.1k | 0.90 |
| cls_p16k | 16,384 | 0.6356 | 7.78 | 10,577 | 82,252 | 80,335 | 96,536 | - | - | 0.601 | 0.0334 | 1.0000 | 53.6k | 0.95 |
| cls_p32k | 32,768 | 0.6314 | 8.90 | 9,443 | 84,001 | 81,017 | 104,148 | - | - | 0.633 | 0.0301 | 1.0000 | 48.1k | 0.94 |
| cls_p32k_m256 | 32,768 | 0.6165 | 8.80 | 7,916 | 69,657 | 66,387 | 88,668 | - | - | 0.517 | 0.0083 | 1.0000 | 50.7k | 0.96 |

### Decoding, session `s3_repeat` (cloud CPU child container (4 vCPU), 1 thread, training jobs paused (SIGSTOP), nothing else running; not target hardware; 5 interleaved rounds, best round; 100 prompts)

| run | V | bits/byte (eval) | bytes/token generated | tok/s exact | bytes/s exact | bytes/s exact (median round) | bytes/s head-only | tok/s exact, fast core | bytes/s exact, fast core | tail consulted per token | tail tokens emitted | engine = PyTorch exact greedy | madds per generated byte | distinct word 4-grams |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ct_w8k | 8,192 | 0.7572 | 3.70 | 13,856 | 51,302 | 51,008 | 52,391 | 27,142 | 100,489 | 0.039 | 0.0015 | 1.0000 | 108.5k | 0.93 |
| cls_w8k_d64L1 | 8,192 | 0.7632 | 3.74 | 52,893 | 197,977 | 187,424 | 228,460 | - | - | 0.196 | 0.0029 | 1.0000 | 14.7k | 0.86 |
| cls_w8k_d96L1 | 8,192 | 0.7392 | 3.80 | 37,703 | 143,128 | 136,604 | 156,937 | - | - | 0.191 | 0.0081 | 1.0000 | 31.5k | 0.89 |
| cls_w8k_L1 | 8,192 | 0.7241 | 3.78 | 26,872 | 101,603 | 98,800 | 108,013 | - | - | 0.186 | 0.0062 | 1.0000 | 55.1k | 0.92 |
| cls_w8k_L1_m256 | 8,192 | 0.7106 | 3.86 | 18,842 | 72,675 | 69,989 | 77,561 | - | - | 0.070 | 0.0009 | 1.0000 | 59.8k | 0.87 |
| cls_w8k | 8,192 | 0.7087 | 3.77 | 12,522 | 47,241 | 46,177 | 48,092 | - | - | 0.212 | 0.0047 | 1.0000 | 107.5k | 0.92 |
| cls_p16k_L1 | 16,384 | 0.6461 | 7.58 | 21,159 | 160,376 | 152,793 | 207,945 | - | - | 0.610 | 0.0436 | 1.0000 | 29.1k | 0.90 |
| cls_p16k | 16,384 | 0.6356 | 7.78 | 10,741 | 83,524 | 82,193 | 97,672 | - | - | 0.601 | 0.0334 | 1.0000 | 53.6k | 0.95 |
| cls_p32k | 32,768 | 0.6314 | 8.90 | 10,039 | 89,305 | 88,108 | 110,977 | - | - | 0.633 | 0.0301 | 1.0000 | 48.1k | 0.94 |
| cls_p32k_m256 | 32,768 | 0.6165 | 8.80 | 8,452 | 74,370 | 71,151 | 91,745 | - | - | 0.517 | 0.0083 | 1.0000 | 50.7k | 0.96 |

