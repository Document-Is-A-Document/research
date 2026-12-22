# Worker w3 notes — full-softmax baselines for the d=256, 2-layer core

Branch `main-io9rgj-w3`. All runs on **cloud CPU child container, not target hardware** (4 vCPU, 15 GB RAM, no GPU, torch 4 threads for training, 1 thread for timing). Every timing below is of that container and must not be recorded as a laptop measurement.

## Setup check

- `bash experiments/setup_cloud.sh`: finished in about 7 minutes, 21 tests passed.
- `sha256sum data/tok/bpe8k_tokenizer.json` starts with `64b529b29ca16c69` (matches).
- Train split 134,705,784 tokens (matches). Numbers are comparable with the parent's.

## Code change (shared file, backward compatible)

`experiments/04e_core_memory.py`: new argument `train_from=0.0`. Gradient windows are sampled from `train[int(train_from*len):]`:

    LO = int(float(A["train_from"]) * len(train_t))
    ix = torch.randint(0, len(train_t) - LO - T - 1, (BS,), generator=g) + LO

With `train_from=0` this is `LO = 0`, the same `randint` call with the same generator, so the sampled windows are unchanged. The Kneser–Ney and shortlist evaluations still use the full training split. The result file gains one key, `train_from_token`. Nothing else was touched; no file under `research/` and no existing results file was changed.

## Commands and wall-clock

| Run | Command | Start (UTC) | Wall-clock |
|---|---|---|---|
| A | `OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=4 .venv/bin/python experiments/04e_core_memory.py w3_d256L2_dense d=256 L=2 lr=2e-3 tokens=3e7 kn=1 sl=1 machine="cloud CPU child container, not target hardware"` | 22:09 | training 3,364 s (8,919 tok/s), whole run about 64 min |
| B | `OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 .venv/bin/python experiments/05_cpu_inference.py w3_d256L2_dense "cloud CPU child container, 1 thread, idle machine, not target hardware"` | 23:13 | under 7 min (index build 158 s); nothing else was running |
| C | `OMP_NUM_THREADS=4 NUMBA_NUM_THREADS=4 .venv/bin/python experiments/04e_core_memory.py w3_d256L2_dense_secondhalf d=256 L=2 lr=2e-3 tokens=3e7 train_from=0.5 kn=1 sl=1 machine="cloud CPU child container, not target hardware"` | 23:20 | training 3,439 s (8,722 tok/s), whole run about 66 min |

Training ran at about 9,000 tok/s, twice the 4,000–5,000 expected, so run C kept the full 3e7 budget: A and C are matched at equal tokens (3,662 steps × 64 × 128 = 29,999,104 tokens each). No run failed, none was cut short, no script needed a fix.

Result files: `results/exp04e_w3_d256L2_dense.json`, `results/exp05_cpu_inference_w3_d256L2_dense.json`, `results/exp04e_w3_d256L2_dense_secondhalf.json`.

## Key numbers

Model: d=256, 2 layers, context 128, tied embeddings, 1,577,984 core parameters, 2,129,920 embedding parameters, seed 0, lr 2e-3, 30 M training tokens (22% of one epoch). WikiText-103 test, 321,472 scored tokens.

| | Run A: gradient on whole corpus | Run C: gradient on second half only | Parent d=128, 20 M tokens, lr 3e-3 |
|---|---|---|---|
| Validation bits/token at 20.49 M tokens (first 60k tokens) | 5.749 | 5.742 | 6.356 (at 20.0 M, end of its schedule) |
| Validation bits/token at 30.0 M tokens (first 60k tokens) | 5.569 | 5.569 | — |
| Validation bits/token, full split | 5.713 | 5.721 | — |
| **Test bits/token** | **5.682** | **5.688** | 6.460 |
| Test bits/byte | 1.419 | 1.420 | 1.613 |
| Test perplexity | 51.3 | 51.5 | 88.0 |
| Count tier alone (Kneser–Ney 5-gram, whole corpus), test | 5.527 | 5.527 | 5.527 |
| Second half of test: model alone | 5.765 | 5.786 | 6.519 |
| Second half of test: count tier alone | 5.749 | 5.749 | 5.749 |
| **Second half of test: interpolated** | **5.175** (count weight 0.55) | **5.182** (count weight 0.55) | 5.487 (count weight 0.70) |
| Shortlist recall of model argmax, m=16 | 82.7% | 82.9% | — |
| Shortlist recall of model argmax, m=64 | 92.5% | 92.5% | 91.8% |
| Shortlist recall of model argmax, m=256 | 97.3% | 97.3% | 97.0% |
| Shortlist recall of model argmax, m=1024 | 99.2% | 99.1% | — |
| Model probability mass inside shortlist, m=64 / 256 | 64.0% / 76.9% | 64.0% / 76.9% | 57.6% / 71.5% |

Shortlist recall is over 19,900 test positions with the order-4 successor index of the whole training split. Recall of the true next token is a property of the index only: 80.3% at m=64, 88.8% at m=256.

Run B, single thread, greedy, KV cache, 112 new tokens after a 16-token prompt, 200 prompts, best of 3, idle machine (run A model):

| Output layer | new tokens/s | Top-1 accuracy (teacher-forced, 20,092 positions) | Same choice as full softmax | Free-running sequences identical to full softmax | Mean tokens before first divergence |
|---|---|---|---|---|---|
| Full softmax over 8,192 | 1,292 | 32.24% | 100% | — | — |
| Shortlist, m=16 | 2,830 | 32.36% | 82.8% | 1.5% | 7.1 |
| Shortlist, m=64 | 2,870 | 32.22% | 92.3% | 7% | 20.1 |
| Shortlist, m=256 | 2,774 | 32.34% | 97.0% | 28% | 48.3 |
| Shortlist, m=1024 | 2,253 | 32.27% | 99.1% | 81% | 98.9 |

Shortlist index: 1.33 GB in RAM.

## Answers to the questions

1. **d=256 full softmax:** 5.68 bits/token (1.42 bits/byte), top-1 32.2%, 1,292 new tokens/s on one thread.
2. **Count-tier interpolation:** 5.17 bits/token on the second half of test (model alone 5.77, count tier alone 5.75 on the same tokens). The mixture is 0.59 bit better than the model and 0.57 bit better than the count tier.
3. **Shortlist recall of the argmax (`shortlist_in_domain`):** 92.5% at m=64, 97.3% at m=256, 99.2% at m=1024.
4. **Cost of restricting gradient data to the second half:** 0.006 bit/token on test (5.688 vs 5.682), 0.008 on full validation, 0.007 after interpolation. One seed each, and the parent's stated resolution is about 0.03 bit, so this is not distinguishable from zero.

## Reading

- **The w2 comparison is clean.** The two-level model's restriction to the second half for gradient training costs the full-softmax baseline nothing measurable at 30 M tokens. That is expected: 30 M sampled tokens cover at most 45% of the 67 M-token half, so the model never sees a window twice in either setting. Any gap w2 measures against run A is therefore attributable to the output layer and the index, not to the data split. This holds at this token budget only; at several epochs the half-corpus model would start repeating data and the control would need rerunning.
- **The bar for the two-level head moved.** At d=128 the two-level head (5.48) matched the interpolated mixture (5.49). At d=256 the number w2 has to reach to repeat that is **5.17–5.18**, not the bare-model 5.68. Caveat on that comparison, carried over from M16: the interpolated figure is on the second half of test with a count tier built on the whole corpus, while the two-level model uses an index on part of the corpus and is scored on all of test. The bare-model second-half figure (5.77 vs 5.68 on all of test) shows the second half is about 0.08 bit harder.
- **The wider core and the count tier are more complementary, not less.** The count weight fell from 0.70 to 0.55 and the mixture gain over the count tier grew from 0.26 bit (d=128) to 0.57 bit. The bare model is now within 0.02 bit of the count tier on the second half of test, where the d=128 model was 0.77 bit behind.
- **The d=128 vs d=256 gap is not a pure width effect.** The parent's d=128 run used 20 M tokens and lr 3e-3; these runs use 30 M tokens and lr 2e-3. At about 20 M tokens the d=256 model is at 5.75 validation bits against 6.36 for d=128, but its cosine schedule has not finished at that point and the learning rates differ, so 0.6 bit is an upper-quality-side reading of the width effect, not a controlled one.
- **Negative result on speed: the shortlist's speed-up shrinks as the core grows.** 2.22× at m=64 here against 3.4× at d=128. The vocabulary product scales with d and the core with d²: analytically the full softmax is 2·8192·256 = 4.19 M of 7.34 M FLOP/token (57%), which caps the speed-up at 2.33×; the measurement (2.22×) is close to the cap. In absolute terms the d=256 model with an m=64 shortlist (2,870 tok/s) is slower than the d=128 full softmax (3,688 tok/s, measured by the parent on a different container with another job running, so only roughly comparable). An output-layer trick alone will not reach 10,000 tok/s at this width on this CPU; the core is now the larger cost once the softmax is removed.
- **Top-1 accuracy under the shortlist is unchanged** (32.2–32.4% for every m against 32.24% full; differences are below one standard error of about 0.33 point). As in M16 this is partly because the shortlist's candidates are themselves good predictions, and top-1 is not a full quality measure: free-running outputs diverge from the full softmax after 20 tokens on average at m=64.
- **Suspicious / to keep in mind:** nothing crashed. The validation curve has only three evaluation points per run (steps 0, 2500, 3661) because the script evaluates every 2,500 steps. One seed per configuration. The in-training validation figure (5.569) is on the first 60k validation tokens and is 0.14–0.15 bit lower than the full-split figure (5.713 / 5.721); use the full-split and test numbers for comparisons.
