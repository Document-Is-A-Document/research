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
| `tiny_infer_tail.generate_tail` | reference layout, V-sized stamp | `generate_tail_n` (reference core `tiny_infer.step`) and `generate_tail_fast_n` (core of `tiny_infer_fast`, w8) |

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

### Tests (`tests/test_bigvocab.py`, 37 tests; `pytest tests`: 131 passed)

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
  gradients reach every parameter; engine == brute-force greedy with both branches and with pruning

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
