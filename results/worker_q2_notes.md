# Worker q2 — EXP-q2: is a very large vocabulary free when the output layer is a short list?

Branch `main-io9rgj-q2`. Cloud child container (4 vCPU, ~15 GB, no GPU), 2026-12-22 from 02:19 UTC.
**Every timing in this file is "cloud CPU child container, not target hardware".** One seed per model unless said.
Nothing was tuned on the evaluation stories. STATUS: IN PROGRESS (this file is rewritten as runs finish; numbers
marked "pending" have not been measured).

Setup check: `bash experiments/setup_tinystories.sh` printed **"TinyStories data identical to the reference"**;
`pytest tests`: 94 passed before my changes.

## What was built (all new files; nothing under `research/` and no existing file was edited)

| File | Content |
|---|---|
| `implementations/phrase_tok.py` | Phrase-level BPE: every reference token (8,192 BPE) is one symbol and BPE continues on the reference-token stream inside sentence-sized pieces, so new tokens are sequences of whole reference tokens (words and multi-word chunks). ids < 8192 are the reference tokens; lossless by construction; a K-merge tokenizer is the first K merges of a longer run. |
| `experiments/q2a_tokenizers.py` | Tokenizers (word-level BPE to exhaustion, phrase BPE, truncations, a plain cross-space byte-level BPE) and the index / gradient / evaluation token streams of the same text; uint16 or uint32. |
| `implementations/bigvocab.py` | Copies of the index / shortlist / tail-table / model / engine code in which nothing but the tables is sized by the vocabulary (details below). |
| `implementations/q2_common.py` | paths and loaders. |
| `experiments/q2b_index_kn.py` | per tokenizer: bigram tail table (checked against `ngram.KneserNey` order 2), count-only Kneser-Ney order 4/5, flat successor index, saved order-4 Kneser-Ney table. |
| `experiments/q2c_train.py` | training and scoring of the two-level model (count tail: `bigvocab.TailHeadN`; neural tail: `escape_lm.Head` unchanged). |
| `experiments/q2d_decode.py` | decoding speed, all vocabularies in one session, interleaved; engine tokens checked against PyTorch. |
| `experiments/q2e_tail_orders.py` | scores a trained count-tail model again with higher-order count tails (no retraining). |
| `experiments/q2f_coverage.py` | shortlist coverage of the true token as a function of the list size m (index only). |
| `experiments/q2g_table.py` | collects the result files into the tables below. |
| `tests/test_bigvocab.py` | 27 tests (list below). |
