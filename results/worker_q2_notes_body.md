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
- One seed per configuration (seed replicates for two runs are at the end of the queue; pending).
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
