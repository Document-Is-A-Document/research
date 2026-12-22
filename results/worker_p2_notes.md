# Worker p2 — EXP-06j: best output head for the tiny two-level model on TinyStories

Branch `main-io9rgj-p2`. All timings: **cloud CPU child container (4 vCPU, 15 GB, no GPU), not target hardware**.

## State at stop (10:33 UTC 2026-12-22, stopped on the parent session's wrap-up request)

**Finished and checked** (40M gradient tokens each, final metrics from the saved checkpoint, clean / strict / all stories): A reference seeds 0 and 1,
B Kneser-Ney prior, C cache, D T=256 without and with cache, E m=128, and the combination KN + cache + m=128 at T=128, seed 0 (`F128_kn_cache16_m128_s0`).
Code and tests (106 pass): `experiments/06j_tinystories_cache.py`, `implementations/tiny_infer_cache.py` (cache-head decoding engine,
tested token-for-token against PyTorch exact greedy on small random models), `tests/test_tiny_infer_cache.py`.

**Partial, killed at the stop request (JSON files contain only the training curve; label: PARTIAL, no final evaluation, do not quote):**
- `exp06j_F128_kn_cache16_m128_s1.json` (second seed of the combination): 16.4M of 40M tokens.
- `exp06j_F256_kn_cache16_m128_s0.json` (combination at T=256): 16.4M of 40M tokens.
- `exp06j_F256_kn_cache16_m128_s1.json`: 4.1M of 40M tokens.
- `exp06j_X128_kn_cache32_m256_s0.json` (exploratory: m=256, 32 cache slots): 16.4M of 40M tokens.
Their resume states are in `data/ckpt/*.resume.pt` of this container only (not in git); `bash experiments/06j_phase3_p2.sh` would continue them here.

**Not done:** second seed of the combination (so the combination's gain rests on ONE seed; the reference's two seeds differ by 0.0001 bits/byte);
decoding speed in bytes/s (`experiments/06k_tinystories_cache_cpu_inference.py` is written but was NEVER RUN on a trained model: speed NOT measured,
analytic cost below); `experiments/06l_tinystories_leak_check.py` written but never run; published-model numbers on the clean stories were not
computed in this container (p0's numbers are quoted and marked as such).

## Answer

At the fixed core (d=128, L=2) and budget (40M gradient tokens, 200M-token index), on the CLEAN evaluation stories:
reference 0.7248 bits/byte -> **0.7098** with Kneser-Ney prior + 16 cache slots with features + m=128 (T=128, one seed), i.e. **-0.015 bits/byte (-2.1%)**.
The head changes move the model a little; they do not come near the published 3M model (0.620 on the same clean stories, p0's measurement;
1M: 0.776). The context cache is the only single change worth more than 0.002 bits/byte.

## Data: contamination and what was done about it

Setup printed "TinyStories data identical to the reference" (raw files, before the notice). Per the DATA CONTAMINATION NOTICE
(experiments/tasks/COMMON.md on main-io9rgj): 602 of the 1,891 evaluation stories are verbatim in the train file, hence in the index.
I used the sanctioned re-scoring route (no rebuild): every checkpoint is scored on CLEAN stories (dup = 0: 1,289 stories, 1,042,199 bytes; headline),
STRICT (dup = 0 and near = 0: 1,133 stories, 915,266 bytes) and all 1,891 (CONTAMINATED, for the record only), same convention restricted to the
stories of the group (`results/tinystories_eval_v1_flags.json`, copied from main). Remaining flaw, not removed: 11% of gradient-slice stories also
occur in the index slice of the raw stream (the model sees count features that contain its own target on those; this works against index models
and is the same for every run here). The progress numbers "eval_first40k_bits" in the curves are on contaminated text (progress only).

## Results (bits/byte = bits of story tokens 2.. / UTF-8 bytes of the same stories; w7's convention)

| run | m | T | prior | cache c / feats / recent | seed | **clean** bits/byte (tokens 2..) | strict bits/byte | all stories (contaminated) | clean bits/byte content | clean bits/byte incl. end | clean bits/token | top-1 | true token in head | mean P(ESC) | tail rate | train tok/s (threads) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A_ref_s0 | 64 | 128 | raw share | 0 / 0 / 0 | 0 | **0.7248** | 0.7424 | 0.7010 | 0.7267 | 0.7282 | 3.0389 | 50.51% | 92.19% | 0.0752 | 9.54% | 3335 (1) |
| A_ref_s1 | 64 | 128 | raw share | 0 / 0 / 0 | 1 | **0.7249** | 0.7423 | 0.7007 | 0.7268 | 0.7283 | 3.0392 | 50.55% | 92.19% | 0.0733 | 9.23% | 4317 (1) |
| B_kn_s0 | 64 | 128 | KN | 0 / 0 / 0 | 0 | **0.7230** | 0.7405 | 0.7019 | 0.7249 | 0.7263 | 3.0312 | 50.59% | 92.19% | 0.0740 | 9.30% | 3317 (1) |
| C_cache16_s0 | 64 | 128 | raw share | 16 / 1 / 1 | 0 | **0.7168** | 0.7343 | 0.6955 | 0.7187 | 0.7202 | 3.0056 | 50.98% | 92.74% | 0.0680 | 8.71% | 3281 (1) |
| D_T256_cache16_s0 | 64 | 256 | raw share | 16 / 1 / 1 | 0 | **0.7151** | 0.7322 | 0.6931 | 0.7170 | 0.7183 | 2.9978 | 51.11% | 92.94% | 0.0648 | 8.11% | 4159 (1) |
| D_T256_s0 | 64 | 256 | raw share | 0 / 0 / 0 | 0 | **0.7288** | 0.7462 | 0.7036 | 0.7307 | 0.7321 | 3.0553 | 50.47% | 92.19% | 0.0717 | 9.03% | 3180 (1) |
| E_m128_s0 | 128 | 128 | raw share | 0 / 0 / 0 | 0 | **0.7228** | 0.7405 | 0.6962 | 0.7247 | 0.7262 | 3.0305 | 50.59% | 95.01% | 0.0466 | 5.35% | 3256 (1) |
| F128_kn_cache16_m128_s0 | 128 | 128 | KN | 16 / 1 / 1 | 0 | **0.7098** | 0.7272 | 0.6886 | 0.7117 | 0.7131 | 2.9761 | 51.22% | 95.81% | 0.0388 | 4.43% | 4218 (1) |

Contributions on the clean stories against A (mean of the two reference seeds 0.72485; seed difference 0.0001):

| change | clean bits/byte | delta | strict delta | clean bits/token delta |
|---|---|---|---|---|
| B Kneser-Ney prior | 0.7230 | -0.0018 | -0.0019 | -0.008 |
| C cache (16 slots, features, recent source) | 0.7168 | -0.0080 | -0.0081 | -0.033 |
| D T=256 (bs=32), no cache | 0.7288 | **+0.0040 (worse)** | +0.0038 | +0.016 |
| D T=256 with cache, against C | 0.7151 | -0.0017 | -0.0021 | -0.008 |
| E m=128 | 0.7228 | -0.0020 | -0.0019 | -0.008 |
| B + C + E together (F128, one seed) | 0.7098 | -0.0150 | -0.0152 | -0.063 |

- Do they add up? B + C + E separately sum to -0.0118; together -0.0150, so slightly more than additive (one seed). A plausible reason, not tested:
  the 16 cache slots displace the 16 lowest index candidates, and m=128 gives them back.
- The cache matters much less than hoped: -0.033 bit/token here against -0.156 to -0.173 on WikiText (w6). The true token is often in a cache slot,
  but the index shortlist already contains it 92.2% of the time, so the cache adds only 0.55 points of head coverage
  (92.19% -> 92.74%); most of its gain comes through the features.
- Longer context alone hurts at this budget (T=256, bs=32, same tokens per step): +0.004. With the cache T=256 is 0.0017 better than T=128 with the
  cache. I did not find out why T=256 alone is worse (candidates: same core capacity spread over more positions, half as many sequences per step).
  Its decoding cost: attention over the KV cache is 2*L*d*t multiply-adds = 512t per token, i.e. ~98k at t~192 against ~49k at t~96, on top of
  393k for the core.
- On the contaminated all-stories set the ordering changes for m=128 and KN (E -0.0048, B +0.0009): memorised stories reward a longer raw
  shortlist. Conclusions above are from clean and strict, which agree.
- Next to the published models on the same 1,289 clean stories (worker p0's measurements, table "not in train", NOT recomputed here):
  TinyStories-1M 0.776, -3M 0.620, -8M 0.515. Ours: reference 0.7248, best finished 0.7098. Still 0.09 above the 3M model.
- Step 0 (leak check): untrained model, training batch vs first 40k evaluation tokens: 5.20 vs 4.74 bits/token (reference), 7.59 vs 7.20 (cache;
  cache candidates outside the index start with offset 0 against log-shares of about -3 for index candidates, which is why the cache models start
  worse). Training is NOT below held-out, so no sign of a count leak into training; the 0.4-0.5 bit gap in the other direction is the easier
  first 40k evaluation tokens (w7 noted the same) plus short-context positions in the training batch. The stronger check (06l) was not run.

## Learned scalars and step-0 losses

- A_ref_s0: a=0.801, off=[-3.62, -0.863, -0.372, 0.396]; step0 {'train_batch_bits_all_positions': 5.201415538787842, 'train_batch_bits_second_half_of_window': 5.297373294830322, 'eval_first40k_bits': 4.737054589790212}
- A_ref_s1: a=0.803, off=[-3.622, -0.896, -0.401, 0.372]; step0 {'train_batch_bits_all_positions': 5.083549976348877, 'train_batch_bits_second_half_of_window': 5.04500150680542, 'eval_first40k_bits': 4.768000227704717}
- B_kn_s0: a=0.804, off=[-3.185, -1.041, -0.388, 0.514]; step0 {'train_batch_bits_all_positions': 5.214413642883301, 'train_batch_bits_second_half_of_window': 5.316911697387695, 'eval_first40k_bits': 4.738191146242998}
- C_cache16_s0: a=0.768, off=[-1.715, 0.84, 1.24, 1.931], off[not index]=-3.208, wc={'log1p_n_bigram_succ': 0.556, 'log1p_n_token_succ': 0.491, 'log1p_n_in_window': 0.301, 'in_window': -0.45, '0.2*log1p_distance': 0.8}, soff=[0.026, 0.128, 0.016]; step0 {'train_batch_bits_all_positions': 7.589704513549805, 'train_batch_bits_second_half_of_window': 7.687250137329102, 'eval_first40k_bits': 7.202698942913851}
- D_T256_cache16_s0: a=0.775, off=[-1.868, 0.858, 1.27, 1.982], off[not index]=-3.283, wc={'log1p_n_bigram_succ': 0.566, 'log1p_n_token_succ': 0.316, 'log1p_n_in_window': 0.243, 'in_window': -0.059, '0.2*log1p_distance': 0.251}, soff=[0.05, 0.155, -0.1]; step0 {'train_batch_bits_all_positions': 7.453825950622559, 'train_batch_bits_second_half_of_window': 7.433707237243652, 'eval_first40k_bits': 7.164817043184763}
- D_T256_s0: a=0.811, off=[-3.713, -0.879, -0.383, 0.406]; step0 {'train_batch_bits_all_positions': 5.089283466339111, 'train_batch_bits_second_half_of_window': 5.145650863647461, 'eval_first40k_bits': 4.845909076495454}
- E_m128_s0: a=0.808, off=[-2.985, -0.808, -0.232, 0.615]; step0 {'train_batch_bits_all_positions': 5.169501781463623, 'train_batch_bits_second_half_of_window': 5.255545616149902, 'eval_first40k_bits': 4.722602979154617}
- F128_kn_cache16_m128_s0: a=0.770, off=[-0.92, 0.651, 1.306, 2.225], off[not index]=-3.645, wc={'log1p_n_bigram_succ': 0.524, 'log1p_n_token_succ': 0.497, 'log1p_n_in_window': 0.317, 'in_window': -0.4, '0.2*log1p_distance': 0.805}, soff=[0.0, 0.102, 0.009]; step0 {'train_batch_bits_all_positions': 7.509716510772705, 'train_batch_bits_second_half_of_window': 7.616447925567627, 'eval_first40k_bits': 7.108040793240396}

## Decoding cost of the cache head (ANALYTIC; speed not measured)

Per generated token, on top of `tiny_infer.generate_escape`: three scans of the tokens so far (integer compares, about 3t operations), 5*m
multiply-adds for the features (640 at m=128) and up to 3*m logarithms; no extra matrix product. Head: (m+1)*d = 16.5k multiply-adds at m=128
(8.3k at m=64); expected tail cost = tail rate * 1,048,576: 100k for A (9.54%), 46k for F128 (4.43%). So core 393k + head + tail:
A about 502k per token, F128 about 456k (teacher-forced tail rate on clean stories), before attention over the KV cache and the cache scans.
The engine `tiny_infer_cache.generate_escape_cache` reuses `tiny_infer.step` and passes the token-for-token test against PyTorch exact greedy
on small random models (4 configurations, including KN index and c=0); it was not run on the trained checkpoints.

## Commands, wall-clock

```
bash experiments/setup_tinystories.sh                       # ~13 min here; index 110 s, peak RSS 8.86 GB
.venv/bin/python experiments/06j_tinystories_cache.py build_index_only prior=2 n_index=2e8     # KN index, 174 s, peak RSS 8.86 GB
bash experiments/06j_phase1_p2.sh    # A_ref_s0, B_kn_s0, C_cache16_s0, E_m128_s0: 1 thread each, 12,053-12,345 s, ~3,300 tok/s each
bash experiments/06j_phase2_p2.sh    # D_T256_s0 (default allocator), D_T256_cache16_s0, A_ref_s1, F128_kn_cache16_m128_s0 (jemalloc, ~4,200 tok/s)
bash experiments/06j_phase3_p2.sh    # F256 s0/s1, F128 s1, X128: killed at the stop request
.venv/bin/python experiments/06j_tinystories_cache.py NAME <same args> eval_only=1      # clean/strict re-scoring of phase 1 checkpoints
.venv/bin/python experiments/06m_p2_table.py                # table + results/exp06j_summary.json
```
Training tokens/s are not comparable between phases: phase 2 used jemalloc (`JEM=1`: +34% in a 30-step check with bitwise identical losses; the
default allocator spent ~45% of the time in the kernel mapping 270 MB tensors).

## Changes, failures, suspicious things

- New files only: `experiments/06j_*`, `06k_*`, `06l_*`, `06m_*`, `implementations/tiny_infer_cache.py`, `tests/test_tiny_infer_cache.py`,
  `results/exp06j_*`, `results/tinystories_eval_v1_flags.json` (copy from main). No existing file changed; nothing under `research/` touched.
  The setup script rewrote `results/exp06_index_200000000.json` (timing fields); I restored the committed version.
- The container was restarted at ~03:06 UTC, 35 minutes into phase 1 (cause unknown; memory was at 10-11 of 15 GB). Phase 1 was restarted from
  scratch (the first 750 steps reproduced bit for bit); 06j then got resume support (state every 250 steps). No finished run was resumed.
- One out-of-memory kill at the start of phase 2 (four jemalloc processes at once, 3.2 GB each): `D_T256_s0` was restarted with the default allocator.
- A reproduces w7's 0.701 on the contaminated set exactly (0.7010 seed 0, 0.7007 seed 1).
- KN prior: essentially nothing (-0.008 bit/token, -0.002 bits/byte); smaller than on WikiText (-0.037 bit/token).
