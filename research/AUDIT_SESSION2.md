# AUDIT OF SESSION-2 CLAIMS

Report of an independent red-team sub-agent, received 2026-12-22 ~02:40 UTC, saved verbatim below. The corrections it calls for are tracked in MATHEMATICAL_RESULTS.md section M20 and in CURRENT_STATE.md.

---

# Audit of session-2 claims (M13–M19, BENCHMARKS.csv, CURRENT_STATE.md, DISCOVERIES.md)

**Disclosure first.** I ran five low-priority (`nice 19`), single-thread, read-only scans between about 02:16 and 02:26 UTC, roughly six CPU-minutes in total. They overlapped the `05e` re-run that `logs/queue9.sh` started at about 02:19. Treat the timings now being written to `results/exp05e_fast_engine_real_models.json` as contended and re-run them. Nothing in the repository was modified; my scripts and outputs are in `/tmp/claude-0/s/619485272444/scratchpad/`.

`CURRENT_STATE.md`, `DISCOVERIES.md` and `BENCHMARKS.csv` changed while I was auditing; findings refer to the 02:25 versions.

## Findings, most serious first

### 1. TinyStories evaluation set is contaminated: 31.8% of evaluation stories are verbatim in the train file
This invalidates M18(i), D16, the O2 and O4 rows of CURRENT_STATE and Level 1(b) until re-scored.

Evidence, from exact-match hashing of all 1,891 evaluation stories against `data/tinystories/TinyStories-train.txt`, confirmed token-for-token on `ts_bpe8k_train.npy`:

| Where the copy sits | Eval stories | Share of eval content tokens |
|---|---|---|
| Anywhere in train | 602 of 1,891 | 30.1% (30.6% of bytes) |
| Index region `train[0:200M)` | 502 | 25.3% |
| Gradient region `[200M:260M)` | 50 | 2.4% |
| Only beyond 260M (unused by ours) | 50 | — |

- The duplicates form 4 runs of consecutive stories; the duplicate rate by decile of the evaluation set is 0.26, 0.26, 0, 0, 0, 0, 0.45, 1.0, 0.4, 0.8.
- The train stream is also duplicated internally: 15.1% of train stories copy an earlier one, and 11.2% of gradient-region stories have an identical copy in the index region. So "index and gradient data do not overlap" (`tinystories_common.py`, w7 notes) is true by position and false by content. This is the M17 training leak again, in partial form.
- This breaks the project's own quality definition in OBJECTIVE.md ("text never seen in training or in any datastore").

Size of the effect, by proxy only (no checkpoint or index for these models is on this machine):
- I counted the evaluation n-grams in `train[:200M]` in a streaming pass and scored a Dirichlet-smoothed 4-gram with and without each duplicated story's own copy.
- On the duplicated positions it scores 3.34 bits/token with the copy and 4.74 without (smoothing k=4). Over the whole evaluation set that is 0.063–0.107 bits/byte for k=16…1.
- The true token is a 3-token-context successor on 100% of duplicated positions, against 82.2% once the copy is removed and 86.0% on non-duplicated stories. The reported "93% of true tokens in the head" and "tail on 5–9%" are therefore inflated too.
- The claimed margins are the same size or smaller: 0.048 bits/byte (two-level 0.735 vs published 1M 0.783), 0.082 (40M run), 0.096 (vs same-core full softmax).
- The leak is asymmetric. The published models presumably also trained on these stories, but a 1M–3M-parameter network cannot memorise them; an n-gram index stores them exactly.

Fix: drop the 602 stories from the evaluation set (or drop their copies and all internal duplicates from the train stream before building index and gradient data), then re-score every row of the table, including Kneser–Ney 4/5 and the five published models. Until then, change "better than the published 1M model" to "unverified".

### 2. The TinyStories speed factor is a vocabulary factor, and the Level 1(b) claim does not survive removing it
This weakens M18(i) to "no level earned", independently of finding 1.

- The 1M model's core costs exactly what ours does (393,216 multiply-adds per token in both). The whole 7.3× is its 50,257×64 output product.
- The repository's own analytic figure for a 1M-style core with an 8,192-token output is 1.8× ours, which is below the 2× threshold, and that model's quality is unknown.
- The only measured equal-vocabulary comparison is against the project's own under-trained full-softmax model (2.2–2.4×), whose quality gap carries the leak of finding 1.
- The caveat is written down, but Level 1 is still claimed in M18(i), D16 and CURRENT_STATE. Mandate §9 forbids gains from "changing tokenisation" and "artificially slow baselines".
- The O4 row ("smaller models, same intelligence: partial") counts a 0.40M core and ignores the 0.81 GB index, 54× the 1M model's weights. That is not a smaller model.
- Bytes/s is measured on each model's own greedy continuation (ours 3.76–3.86 bytes/token, the 1M model 3.65), not on the same text. The token-rate ratio is 7.3–8.3× against the quoted 7.6–8.5×. Small, but the unit is not the same text.

Fix: train a d=64, 8-layer and a d=128, 2-layer dense model on the 8,192 vocabulary with the same budget, and time both sides teacher-forced over the same evaluation bytes. Round-2 worker p4 appears to be doing the first part.

### 3. Level 1(a) and the O1 headline rest on timings that are not like-for-like
This weakens D9, D11, D15, the O1 row and Level 1(a).

- **M17's 1.38× and 3.07×** divide 5,089 and 11,308 by 3,688. The 3,688 comes from a different process (EXP-05) and a different model (the input-memory variant).
- **Contention.** Both JSON files record "a training job on the other 3 cores". The M17 variants table says "machine otherwise idle", and its other rows were idle. The same architecture run idle (`esc64_knprior`) gives 14,371 head-only against 11,308, so contention is worth about 27%.
- **Exact decoding is below 2×.** The same-container figures are w1's: 1.45× exact and 2.85× head-only. Level 1 is only reached by head-only decoding, which is approximate (27% of 112-token continuations differ), while the "better loss" belongs to the exact model.
- **"1.4–3.4× at equal or better loss"** in CURRENT_STATE: the 3.4× is the post-hoc shortlist, which has no loss at all. It is not a distribution, 6.5% of choices differ, and only 12.5% of sequences are identical.
- **O1, "10,500 tok/s exact and 24,400 head-only".** These numbers exist only in `logs/exp05e_first_run_partly_contended.json`, the project's own name for that run. BENCHMARKS.csv labels them "idle machine" and cites `results/exp05e_fast_engine_real_models.json`, which currently holds 3 models and not this one.
- **The 10,502 is a best of 5; the median is 9,672.** They are also 8k-BPE tokens. In the unit OBJECTIVE.md prescribes (GPT-2 tokens, 4.545 vs 4.005 bytes) 10,502 is about 9,250 tok/s. "10,000 tok/s exact" is not established.
- **Thread count for EXP-05 is unverified.** The script writes `"threads": 1` as a constant and sets no limit, and no queue script for that run exists. Later runs do set `OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1`.
- **Noise.** Rounds within one "idle" session vary by 26% (`exp05d_same_session`), and w7's always-tail figure moved from 2,246 to 3,003 between runs. Best-of-N is optimistic on both sides.
- **D15, "Level 1 on engine speed"**, is a speed-up over the project's own unoptimised engine. That is not an efficiency level under mandate §9–10.

Fix: one process, interleaved rounds, medians: plain full softmax of the same dense core, two-level exact, two-level head-only, both engines, reported in bytes/s. Then delete or re-earn the levels.

### 4. M17 compares numbers scored on different tokens, and "equals interpolation" is over-generalised
This weakens M17, D12 and item 1 of CURRENT_STATE.

- M17 sets the two-level model's 5.48 (whole test) beside the mixture's 5.49 (second half of test only) and says "one model reaches what the interpolated mixture reaches".
- The second half is harder: Kneser–Ney scores 5.749 there against 5.527 overall. In w1's files the same mixture moves by 0.119 bit between "second half" and "all positions". By that shift (my inference) M16's mixture would be about 5.37 on the whole test, about 0.1 better than the two-level model.
- D12's "quality equals linear interpolation with the same count model (5.334 vs 5.331)" holds for the order-4 tier at d=128 only. With the order-5 tier of the same index the mixture is 5.268, which is 0.066 better and above the project's own 0.03 threshold.
- At d=256 the comparison was never made on equal terms. The available number (5.175 on the harder half, whole-corpus tier) against 5.384 suggests the head loses by more than 0.1 bit.

Fix: run `experiments/w1_two_level_halves.py` plus the 50%-index Kneser–Ney mixture for the w2/w3 pair, and replace M17's sentence.

### 5. WikiText-103 test shares long verbatim passages with train
This weakens every count-versus-neural comparison on WikiText.

- 6.4% of test tokens (bpe8k) lie inside a span of at least 32 tokens that occurs verbatim in train: 8.7% in the first half, 4.0% in the second. Validation: 3.9%.
- This is a property of the standard split, not a pipeline bug, and I did not inspect what the passages are.
- It favours the index over a 0.4M core. The index is 0.44 bit better on the first half than the second; the network differs by 0.12.

Fix: disclose it, and report the headline numbers on the test tokens outside these spans as well.

### 6. D13 / M18(f): "the learned escape is worth 0.51 bit over Bengio's fixed list mass" is wrong
This weakens D13.

- 0.512 is 5.989 − 5.477, which also swaps the neural tail for the bigram tail. At equal tail the escape is worth 0.296 (5.989 vs 5.692); w9's notes say so.
- The "Bengio" arm is also a strawman. It takes the list's mass from a bigram while the list comes from 3-token contexts (mean mass 0.555 against 76.5% coverage). Bengio used the same model for both.

Fix: write 0.30 and mark the baseline as mis-specified, or rerun with the mass from the order-4 model.

### 7. M15 / M19: test and store prompts are not disjoint in content
This weakens D5 slightly.

- 7 of 300 test prompts (791 of 29,757 tokens) have a token-identical prompt in the store, and in all 7 the store holds the identical answer. For the 360M run it is 6 prompts. Dolly rows are disjoint; their contents are not.
- That is replay of memorised responses (mandate §9) for 2.7% of tokens.
- My estimate is that removing them moves 2.06 tokens/pass to about 2.01, inside the stated interval. The estimate is arithmetic, not a rerun.

Fix: deduplicate prompts before the split and rerun `03b` (5 minutes).

### 8. Evidence gaps and internal contradictions
- **w6.** M18(g) says "final numbers and the seed check are in `results/worker_w6_notes.md`". The notes stop after the commands, and no seed-1 result file exists. D14 says "final notes pending".
- **w1.** M18 cites "eight worker sessions" but uses w1–w9, and there is no `worker_w1_notes.md`. M18(b) rests on JSON files only; they check out.
- **Levels.** DISCOVERIES.md opens with "No breakthrough level has been earned yet" and then claims Level 1 in D9, D11, D15 and D16.
- **Legend.** MATHEMATICAL_RESULTS.md defines [MEASURED] as "measured on the target laptop"; M13–M19 carry that label and none were.

### 9. Novelty still implied after the Bengio (2000) finding
- **DISCOVERIES, note for D8/D9:** "the survey found no use of n-gram successor lists as the candidate set of a language model". PRIOR_ART §10b contradicts this; that is exactly Bengio's short list.
- **PRIOR_ART §10:** the "provisional verdict" ("no source found… incremental-to-architectural") is still in place above the correction.
- **`worker_w9_notes.md`:** "What is genuinely new: a model… in which training and exact argmax never touch a V·d product". That is Bengio's scheme.
- **M17:** the body has no prior-art sentence; only M18 does.

### 10. Statistical resolution
- One seed almost everywhere. "Differences ≥ 0.03 bit are real" rests on two seeds (5.4766 and 5.4823).
- Many variants (m, prior type, cache, tails) were compared on the test split; validation is hardly used.
- The M17 full-softmax baseline saw 15% of one epoch. This is flagged in M16 but not next to the 0.98-bit headline.
- A stronger framing is missing. The count model alone scores 5.61 on the same index at lookup speed, so the network buys 0.13 bit for a slowdown of about 250×.

### 11. Arithmetic mismatches (all small)
| Where | Stated | Recomputed from JSON |
|---|---|---|
| M17, index RAM | 1.8 GB | 1.491 GB (`exp04g_esc64_prior`, `exp05b`) |
| M13, BENCHMARKS, KN5 GPT-2 bits/byte | 1.37 | 1.3757, i.e. 1.38 |
| M16, CURRENT_STATE (old), input-memory gain | 0.24 | 0.235 (D10 says 0.23) |
| M15 text, D5, human accepted length | 0.24 | 0.2326 (the table says 0.23) |
| M15, D6, BENCHMARKS, smallest store in the fit | 3.6 k | 3,292 tokens |
| M17, "+4.7 points top-1 vs the same core" | 29.5% baseline | measured on a different model (input-memory variant) |
| M14, recall vs index size | one series | mixes 19,996-position runs with the 49,996-position run |
| M18 tables, count tier vs model | same tokens | 321,514 vs 321,472 positions (≤ 0.002 bit) |

## Checked and found correct

- **No future leak in candidates.** `escape_lm._one`, `batch_shortlists` and `tiny_infer._cands` read only tokens ≤ t; candidates are distinct and always fill m slots.
- **The two-level probability is a proper distribution.** Head softmax over m+1, tail softmax over the complement via the −inf scatter; the count prior sits inside the head logits. The exact-greedy rule P(best) ≥ P(ESC) is valid. I read the code; I did not run the tests.
- **Evaluation windows.** Every target is scored exactly once: 321,472 on WikiText (the first token and the last 46 are unscored), 357,267 on TinyStories. Context is 64–127 tokens, so "context 128" is loose.
- **Index/gradient split by position** is disjoint everywhere (asserted in `04g`).
- **Bits/byte conventions on TinyStories.** Same 1,500,706-byte denominator for every row. Not charging the first token and end marker moves ours by 0.002–0.003 and does not favour our model.
- **M13.** All 25 table cells, 1.24 bits/decade, 46 bytes/token, perplexity 76.3, 29% of 5-grams seen, and the 3×10⁹-token / 150 GB extrapolation.
- **M14.** Every cell of the recall table and the gating figures (18.9%, 59%, 75% vs 63%).
- **M15 / M19.** All tokens-per-pass values, both confidence intervals, fits (1.05 + 0.161, exponent 0.22), task breakdown, 0/100 differing prompts in every loop, wall-clock ratios, and the extrapolations (49 decades, 5×10¹¹ tokens).
- **M16.** All bits/token, interpolation and shortlist-recall values, and every row of the timing table.
- **M17.** 5.477, 5.987, 5.421, 5.605, the count tiers 5.723 / 5.606, top-1 and tail rates, and all tok/s as numbers (their comparability is finding 3).
- **M18(a–f).** Seeds, w1's 5.334 / 5.331 / 5.268 and 1.45× / 2.85×, the d=256 table, the index-scaling table and slope (−0.444, rms 0.015, 4.3×10¹¹), the core-size table, and the count-tail figures.
- **M18(g).** The four cache-head numbers match the JSON files.
- **M18(i) as arithmetic.** Every bits/byte, parameter count, multiply-add figure and ratio reproduces; the problems are findings 1 and 2.
- **M0.** All hardware constants match `hardware_calibration.json`.
