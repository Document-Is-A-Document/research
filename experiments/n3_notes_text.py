"""Prose of results/worker_n3_notes.md (worker n3). build(H) returns the markdown; H is experiments/n3_write_notes.py,
which supplies the numbers from the result files. Edit the prose here, never the numbers."""

STATUS = "STOPPED at 10:32 UTC on 2026-12-22 at the coordinating session's request (project wrap-up); see State at stop"

STATE_AT_STOP = """## State at stop (2026-12-22, 10:32 UTC)

Stopped on a message from the coordinating session (project wrap-up asked for by the repository owner). All jobs were killed, nothing is running, everything is committed and pushed to `main-io9rgj-n3`.

**Finished and checked** (result JSON + per-token log-probabilities exist; every number in this file is generated from those files; 127 tests pass, 94 old + 33 new):
- Setup with data identical to the reference; verbatim-overlap mask (reproduces the audit's percentages); baselines retrained here on identical positions (two-level 5.4766, full softmax 6.5158, count tiers, mixtures).
- Pilot (validation only) of key models, code books, level templates, lagged keys and of every control pattern.
- **Main comparison at the 80% index, 2e7 tokens: neural keys seeds 0 and 1 (5.4931, 5.4890), class-context control seeds 0 and 1 (5.4027, 5.4128), skip-gram control seed 0 (5.4192), two-cores-without-index control (5.5454). The falsifier is triggered on both seeds.**
- Frozen-core (one-core and two-core) variants with refitted head scalars: frozen dense core (with and without the logit scale), frozen two-level core with its own codes, with the dense model's codes, with the class control, and the combinations. Decompositions, paired bootstrap intervals, tail-prior probe, key consistency check.

**Partial:**
- Index-size sweep: only the 80% index is complete for both arms. At the 40% index the neural arm finished (5.6595; w4's baseline 5.6412) and the control was stopped at step ~2,000 of 2,441; at the 20% index the neural arm was stopped at step ~1,500. Their files (`results/n3_ctl_class_i0.4.json`, `results/n3_nk_i0.2.json`) hold the training curve only and carry a `"partial"` field. The 10% index was not started.

**Not done (queued, never started):**
- **Decoding speed (tok/s): NOT MEASURED.** The compiled decoding path exists and is tested against PyTorch, the timing script (`experiments/n3_timing.py`) and its driver were smoke-tested, but the measurement was scheduled for the first moment both job queues were idle (about 10:50 UTC) and never ran. No tok/s number of this task may be quoted; the only cost statement below is arithmetic (multiply-adds per token).
- Feature-only / candidate-only decomposition by retraining, equal-gradient-token baseline (4e7 tokens), frozen core with retrained output embeddings, the stronger mixed non-neural control, warm-start runs, third seeds, and baselines of seed 1 / 2 with per-token files. Rows for these say "not run".

**Was running when stopped:** `ctl_class_i0.4` (queue A), `nk_i0.2` (queue B), and the timing driver waiting for an idle machine.

**What can be relied on:** the falsifier verdict at the full index (two seeds, plus every frozen-core variant) and the by-product about class-context features. What is NOT established: the behaviour at smaller index sizes (one neural point only), any decode speed, and the equal-token baseline.
"""


def build(H):
    J, run, tb, f4, pct, d = H.J, H.run, H.tb, H.f4, H.pct, H.d
    B = J("n3_baselines_0.8.json") or {}
    ov = J("n3_overlap.json")
    P = []
    add = P.append

    def bl(key, sub=None):
        if key not in B:
            return None
        v = B[key] if sub is None else B[key][sub]
        return v["bits_per_token"]

    base, nk, cc, cs = tb("base_s0"), tb("nk_s0"), tb("ctl_class_s0"), tb("ctl_skip_s0")
    base_o, nk_o, cc_o, cs_o = (tb(n, sub="outside_overlap32") for n in ("base_s0", "nk_s0", "ctl_class_s0", "ctl_skip_s0"))

    add(f"""# Worker n3 notes — EXP-N3: neural-key successor index (counts filed under a learned code of the context)

Branch `main-io9rgj-n3`. All timings: **cloud CPU child container, not target hardware** (4 vCPU, 15 GB, no GPU).
Every number below was produced by the runs listed and is written into this file by `experiments/n3_write_notes.py` from the result files; nothing is estimated. **Status: {STATUS}.**
""")
    add(STATE_AT_STOP)
    add(T_ANSWER(H))
    add(f"""## Setup

- `bash experiments/setup_cloud.sh` was run by hand, line by line, because its `pip install` stalled for an earlier worker: `python3 -m venv .venv`, `uv pip install` of the script's package list (torch 2.16.0, numba 0.68.1, numpy 2.5.5, tokenizers 0.23.3), WikiText-103 only from `Salesforce/wikitext` (the SmolLM2 models and Dolly are not needed by this task and were not downloaded), `experiments/04d_bpe8k.py`, then the tests. `results/downloads.json` and `results/exp04a_tokenize_bpe8k.json` are unchanged.
- Data identical to the reference: `sha256sum data/tok/bpe8k_tokenizer.json` = `64b529b29ca16c69…`, train split 134,705,784 tokens, test 321,519, validation 281,272. The 94 existing tests passed before any change.
- M17 split: index = first 80% of train (107,764,627 tokens), gradient = last 20% (26,941,157 tokens).

## Verbatim-overlap mask (COMMON.md, audit finding 5)

`implementations/overlap_mask.py` of worker a1 was not on `main-io9rgj` when this work was done, so the mask was written here (`implementations/n3_overlap.py`, `experiments/n3_overlap_report.py`, `results/n3_overlap.json`): every 32-token window of train is hashed, test positions covered by a matching window are marked.

| span length | test tokens covered | first / second half of test | validation covered |
|---|---|---|---|
""" + "\n".join(
        f"| {n} | {100 * t['covered_all_train']:.2f}% | {100 * t['covered_first_half']:.2f}% / {100 * t['covered_second_half']:.2f}% | {100 * v['covered_all_train']:.2f}% |"
        for n, t, v in ((r["n"], r, next(x for x in ov["rows"] if x["n"] == r["n"] and x["split"] == "valid")) for r in ov["rows"] if r["split"] == "test")) + """

The audit's figures (6.4% of test, 8.7% / 4.0% by half, 3.9% of validation) are reproduced. 5.59% of test tokens are covered by spans found in the index part alone, 1.60% by spans in the gradient part alone. Every evaluation below is reported on all 321,472 scored test tokens and on the 301,006 (93.6%) outside the 32-token spans.
""")
    add(DESIGN)
    add("""## Pilot (model-free, validation only): does a source add candidates?

Shortlist coverage = the true next token is among the 64 candidates. The table gives the change in coverage, in points, when c of the 64 slots are taken from the keyed source instead of literal ranks 65−c…64 (windows of 128, stride 64, second half scored; `results/n3_coverage.json`). "Keyed list alone" = all 64 slots offered to the keyed source first. Last column: the same gain measured on gradient-split text, which the key model was trained on (leak check: it should not be larger than on validation). kd = the dense key model, k2 = the two-level model as key model; t64 = 2 × (64 × 64) tree code book, t32 / t128 = 2 × 1,024 / 2 × 16,384, t64r = residual codes; "lag3" = the code of the state three tokens back.

""" + H.table(["coverage"]) + """

- **Neural codes do add candidates; the non-neural patterns do not.** At the 10% index, 16 code-keyed slots raise coverage by 1.7 points; no skip-gram or class-context pattern gains more than 0.14 points at either index size tried: their successors are already in the literal list.
- The gain on gradient-split text (+1.61) is not larger than on validation (+1.71): no sign that the codes are sharper on text the key model was trained on.
- The code-keyed lists are small: 0.19 GB at the full index (857,014 distinct joint codes over 107.8 M positions), against 1.49 GB for the literal index and 2.31 GB for the class-context control's lists.
- Codes of an older state carry no candidates: keyed by the state three tokens back (with or without the current token in the key) the gain is −1.37 to +0.03 points. What the dense state adds as a key is a soft version of the recent context, not long-range context.
""")
    add(RESULTS(H))
    add(MORE(H))
    add(CLOSING(H))
    add(TAIL(H))
    return "\n".join(P)


def T_ANSWER(H):
    tb, f4, d = H.tb, H.f4, H.d
    base, nk, cc, cs = tb("base_s0"), tb("nk_s0"), tb("ctl_class_s0"), tb("ctl_skip_s0")
    o = lambda n: tb(n, sub="outside_overlap32")
    return f"""## Answer in six lines (seed 0 unless a second seed is shown; test bits/token, all tokens / outside the verbatim-overlap spans)

- Baseline two-level head (04g, retrained here): {f4(base)} / {f4(o('base_s0'))}.
- **Neural-key arm as specified (48 literal + 16 code-keyed slots, prior features, 2 × 4,096 codes of the frozen d128 L2 state, head retrained from scratch for 2e7 tokens): {f4(nk)} / {f4(o('nk_s0'))}, i.e. {f4(d(nk, base), True)} / {f4(d(o('nk_s0'), o('base_s0')), True)} against the baseline.** Coverage does rise ({H.pct(tb('base_s0', 'true_token_in_shortlist'))} → {H.pct(tb('nk_s0', 'true_token_in_shortlist'))}), the loss does not fall.
- Non-neural controls with the same 16 slots, levels and features: class contexts {f4(cc)} / {f4(o('ctl_class_s0'))} ({f4(d(cc, base), True)} / {f4(d(o('ctl_class_s0'), o('base_s0')), True)}), skip-grams {f4(cs)} / {f4(o('ctl_skip_s0'))} ({f4(d(cs, base), True)} / {f4(d(o('ctl_skip_s0'), o('base_s0')), True)}).
- **Falsifier ("less than 0.08 bit over the non-neural control"): TRIGGERED.** Neural keys minus the better control: {f4(d(nk, cc), True)} / {f4(d(o('nk_s0'), o('ctl_class_s0')), True)} bit: the neural arm is not 0.08 better, it is worse. Details, seeds, index sizes and the frozen-core (one-core) reading are below.
- What does help is non-neural: count features under class or skip-gram contexts are worth 0.06–0.07 bit at zero multiply-adds (and 0.6–2.3 GB of extra lists).
- Nothing here is claimed as new; the controls are class-based and skip n-gram statistics, the neural arm is a quantised relative of kNN-LM / RetoMaton-style retrieval (references in IDEAS_ROUND3 are unverified search snippets).
"""


DESIGN = """## The design as built

**Keyed successor lists** (`implementations/keyed_index.py`). A source is a set of levels; each level is a sorted table `key -> successors by count` (key < 2^50, successor, log share, log(1+count)), counted in one pass over the index split: position i files token i+1 under the key of position i. The head (`implementations/escape_keyed_lm.py`, `KeyedHead`) takes the first m−c candidates of the literal index (the 04g order), then up to c tokens from the keyed lists (level 0 first, by count) that are not among those, then literal candidates again until it has m distinct tokens. Every candidate, literal or keyed, gets three features per keyed level (found among the first R = 64 rows of the level's list; its log share there; its log(1+count) there) with learned scalar weights, plus a learned constant for "not a literal candidate":

  logit(w) = E_w·h + a·(literal log share) + off[literal order, or "not literal"] + Σ_levels wx·(found, log share, log(1+count))

ESC unit, tail softmax and exact-greedy rule are those of `escape_lm.Head`; with no keyed source the model IS that head (test: identical log-probabilities; and the evaluation of the 04g checkpoint through the new script reproduces its test loss to all 16 digits). New trained scalars: 1 + 3 per level = 10 for three levels (w6's cache head: 9).

**The only difference between the arms is the key function:**

- *Neural key* (`implementations/neural_key.py`). A frozen key model gives the state h_t of position t (reads tokens ≤ t of the window). It is rounded to int8 per dimension, q = round((h − μ)·24/σ) (μ, σ from gradient-split states; the same rounding everywhere), cut into two halves of 64 dimensions, and each half is assigned to one of 4,096 k-means centroids: codes (c0, c1). Levels: the joint code J = (c0, c1), then c0, then c1.
- *Non-neural controls*: the key is a hash of a pattern of the last tokens with gaps (skip-grams) or of word classes of the last tokens (class contexts). Word classes: exchange algorithm on bigram counts (`implementations/word_classes.py`; 256 classes; a sweep is tested against a brute-force sweep).

**Leak safety, as required.** Key model, its normaliser (μ, σ), the code books and the word classes are fitted on gradient-split text only (train[0.8n:]; `n3_codes.py` asserts it); every list (literal or keyed) is counted on the index split only (train[:n_index]); the head is trained on the gradient split. Tests: changing every token after position t changes no key, candidate, feature or log-probability at positions ≤ t (pattern keys and neural keys); the model sums to 1 over the vocabulary; the compiled decoding path reproduces the PyTorch model's exact-greedy tokens for pattern keys, neural keys with one or two cores, flat and tree quantisers, residual codes, untied heads (`tests/test_n3_*.py`).

### Decisions where the section was vague (and why)

1. **Which "d128 L2 model" is frozen as key model: the full-softmax model for the main arm, the two-level model for the one-core variant.** Both were trained here (gradient split only, 2e7 tokens, seed 0) and piloted at the 10% index on validation: codes of the dense model's state raise shortlist coverage by +1.71 points with 16 slots, codes of the two-level model's state by +1.16; the dense-keyed lists alone (64 slots, no literal index) cover 68.1% of validation targets against 56.3% (literal index: 70.7%). The dense model also never sees the index, so the same frozen key model serves every index size. Price: the main arm runs two cores per token (key core + retrained core). The reading "the frozen model is the model itself" (one core, zero extra multiply-adds) is run separately with the two-level model's own codes.
2. **Tree-structured k-means (64 top centroids × 64 children per sub-quantiser) instead of flat 4,096-way k-means.** Flat assignment costs 2 × 4,096 × 64 = 524k multiply-adds per token, more than the whole core (393k); the tree costs 16k. Code-book size hardly matters on the pilot (2 × 1,024: +1.58; 2 × 4,096: +1.71; 2 × 16,384: +1.65 points at c = 16). Code books: 1,000,000 gradient-split states, 12 Lloyd iterations.
3. **Levels J; c0; c1** (the plain product code and its sub-codes). Adding the current token to the key ("t,J; t,c0; t,c1") was worse on the pilot (+1.38), residual codes (per-token mean state removed first) much worse (+0.15 plain, +0.96 with the token in the key).
4. **Slots: 48 literal + 16 keyed, R = 64 rows read per list**, as the section says, for every arm.
5. **Controls.** Both named kinds are run with the same 16 slots, three levels and the same features: skip-grams "(x[t−2],·,x[t]); (x[t−3],·,x[t−1],x[t]); (x[t−3],x[t−2],·,x[t])" (rows seen once are not stored, to keep the lists at 0.6 GB) and class contexts "(C(x[t−1]),x[t]); (C(x[t−2]),C(x[t−1]),x[t]); (C(x[t−3]),C(x[t−2]),C(x[t−1]),x[t])" (all rows, 2.31 GB). The falsifier is evaluated against the better of the two.
6. **Protocol of the head training (decided before any result):** the w6 protocol, i.e. a fresh d128 L2 core + head trained from scratch for 2e7 tokens with the extra source in place (same optimiser and sampling as 04g/04h), because the baselines it is compared with (5.477, cache 5.304) were produced that way. The frozen-core reading of "freeze the model, retrain the head" is run as well (scalars only, and with retrained output embeddings).
"""


def RESULTS(H):
    J, run, tb, f4, pct, d = H.J, H.run, H.tb, H.f4, H.pct, H.d
    B = J("n3_baselines_0.8.json") or {}
    out = []
    add = out.append

    def brow(name, k):
        if k not in B:
            return f"| {name} | pending | | | |"
        v = B[k]
        return f"| {name} | {v['bits_per_token']:.4f} | {v['outside_overlap32']['bits_per_token']:.4f} | {v['inside_overlap32']['bits_per_token']:.3f} | {v['first_half']['bits_per_token']:.3f} / {v['second_half']['bits_per_token']:.3f} |"

    R0 = run("base_s0")["test"]
    w4 = lambda k: (B.get(k, {}).get("kn_weight_fitted_on_validation"))
    add("""## Results

### 1. Baselines reproduced in this container, on identical positions (test; `results/n3_baselines_0.8.json`, `results/n3_base_s0.json`)

| Model | bits/token, all (321,472) | outside overlap spans (301,006) | inside (20,466) | first / second half of test |
|---|---|---|---|---|
""" + "\n".join([
        brow("Full softmax, same core (gradient on the last 20% only, 2e7 tokens)", "dense_test"),
        brow("Count tier, Kneser-Ney order 4, same 80% index", "kn4_test"),
        brow("Count tier, order 5", "kn5_test"),
        brow(f"Mixture full softmax + order-4 tier (weight {w4('mix_dense_kn4_test')}, fitted on validation)", "mix_dense_kn4_test"),
        brow(f"Mixture full softmax + order-5 tier (weight {w4('mix_dense_kn5_test')}, fitted on validation)", "mix_dense_kn5_test"),
        f"| Two-level head, m = 64 (04g, retrained here, seed 0) | {R0['bits_per_token']:.4f} | {R0['outside_overlap32']['bits_per_token']:.4f} | {R0['inside_overlap32']['bits_per_token']:.3f} | {R0['first_half']['bits_per_token']:.3f} / {R0['second_half']['bits_per_token']:.3f} |"]) + f"""

The 04g baseline retrained here gives {R0['bits_per_token']:.4f} on test (M17: 5.477; `experiments/n3_train.py` evaluating that checkpoint returns the same 16 digits as the 04g script). The plain mixture of the full-softmax model with a count tier of the same index beats the two-level head on identical positions, by {f4(d(R0['bits_per_token'], B.get('mix_dense_kn5_test', {}).get('bits_per_token')))} bit for the order-5 tier: the audit's finding 4, reproduced with the weight fitted on validation.
""")
    add("### 2. Main comparison: 80% index, 2e7 training tokens, two-level head trained from scratch with the source in place\n\n" + H.main_rows([
        ("base_s0", "none (the 04g model)"),
        ("nk_s0", "neural: codes of the frozen dense model's state, J; c0; c1"),
        ("nk_s1", "neural, second seed"),
        ("ctl_class_s0", "control: class contexts (256 classes)"),
        ("ctl_class_s1", "control: class contexts, second seed"),
        ("ctl_skip_s0", "control: skip-grams"),
        ("ctl_mixed_s0", "stronger non-neural source: order-5 literal context + class contexts"),
        ("ens_s0", "two cores, no extra index: candidate logits of the frozen dense model as a feature"),
        ("nk_featonly_s0", "neural, features only (no slot taken from the literal list)"),
        ("nk_candonly_s0", "neural, candidates only (keyed features off)"),
        ("ctl_class_featonly_s0", "control: class contexts, features only"),
        ("base40_s0", "none, 4e7 training tokens (equal total gradient tokens to key model + head)")]) + f"""

Seed 1 of the baseline is w4's / w6's 5.4823 (all tokens; no per-token file exists for it). Paired differences on identical test tokens (block bootstrap over 2,048-token blocks, 95% interval; this is evaluation noise only; seed-to-seed spread of the baseline is 0.004-0.006):
- neural keys − baseline: {H.paired('nk_s0 - base_s0')}
- class-context control − baseline: {H.paired('ctl_class_s0 - base_s0')}
- neural keys − class-context control: {H.paired('nk_s0 - ctl_class_s0')}

Where the differences come from (`experiments/n3_decompose.py`: test positions split by whether the true token is in the baseline's 64 candidates and in the run's 64 candidates).

Neural keys vs baseline:

{H.decomp('nk_s0 vs base_s0 (test)')}

Class-context control vs baseline:

{H.decomp('ctl_class_s0 vs base_s0 (test)')}

Two cores without an index (frozen dense model's candidate logits as a feature) vs baseline:

{H.decomp('ens_s0 vs base_s0 (test)')}
""")
    add("### 3. Index-size sweep (seed 0, 2e7 tokens, gradient data = last 20% at every size; the key model, code books and word classes never change)\n\n"
        + H.table(["sweep", "nk", "ctl_class"]) + "\n\nBaseline column: w4's runs (M18 d) and M17, all tokens only (no per-token files exist for them). In the 40% control cell and the 20% neural cell, 'not run' means stopped before the final evaluation (partial files with the training curve only, see State at stop); the other empty cells were never started. With one neural point below the full index and no control there, nothing can be concluded about index size beyond this: the neural arm is also 0.018 bit behind the baseline at 40%.\n")
    add("### 4. One core per token: the frozen-core reading (\"freeze the model, retrain the head\")\n\n" + H.main_rows([
        ("base_s0", "jointly trained two-level model (reference)"),
        ("fr_base", "frozen two-level core; scalars + ESC + logit scale refitted (3e6 tokens)"),
        ("fr_nk2", "same + neural keys from the core's OWN state (k2 codes)"),
        ("fr_nk2_c0", "same, features only"),
        ("fr_ctl", "same + class-context control"),
        ("fr_ctl_c0", "same, features only"),
        ("fr_nkd", "frozen two-level core + neural keys of the DENSE model (two cores per token)"),
        ("fr_nkd_c0", "same, features only (two cores)"),
        ("fr_ens", "frozen two-level core + candidate logits of the dense model as a feature (two cores, no extra index)"),
        ("fr_nkd_ctl", "frozen two-level core + dense-model keys + class-context control (two cores)"),
        ("fr_nk2_ctl", "frozen two-level core + its own codes + class-context control (one core)"),
        ("fr1_base", "frozen two-level core; OUTPUT EMBEDDINGS + scalars retrained for 2e7 tokens"),
        ("fr1_nk2", "same + neural keys from the core's own state"),
        ("fr1_ctl", "same + class-context control"),
        ("fzt_dense_base", "frozen DENSE core + two-level head (scalars, ESC, logit scale; 3e6 tokens)"),
        ("fzt_dense_nk", "same + neural keys from that core's own state"),
        ("fzt_dense_ctl", "same + class-context control"),
        ("fz_dense_base", "frozen dense core, logit scale fixed at 1"),
        ("fz_dense_nk", "same + neural keys"),
        ("fz_dense_ctl", "same + class-context control")]) + "\n")
    return "\n".join(out)


def MORE(H):
    J, run, tb, f4, pct, d = H.J, H.run, H.tb, H.f4, H.pct, H.d
    o = lambda n: tb(n, sub="outside_overlap32")
    TC = J("n3_tail_check.json")
    out = []
    add = out.append
    # ---- frozen-core reading ---------------------------------------------------------------------------------------------
    add(f"""Reading of section 4 (paired intervals in `results/n3_paired.json`):
- **Frozen two-level core, keys from its own state, only 145 head scalars refitted (the literal "zero extra multiply-adds" form):** no keyed source {f4(tb('fr_base'))}; neural keys {f4(tb('fr_nk2'))} ({f4(d(tb('fr_nk2'), tb('fr_base')), True)}); neural features without taking slots {f4(tb('fr_nk2_c0'))} ({f4(d(tb('fr_nk2_c0'), tb('fr_base')), True)}); class-context control {f4(tb('fr_ctl'))} ({f4(d(tb('fr_ctl'), tb('fr_base')), True)}), features only {f4(tb('fr_ctl_c0'))} ({f4(d(tb('fr_ctl_c0'), tb('fr_base')), True)}). Neural minus control: {f4(d(tb('fr_nk2'), tb('fr_ctl')), True)} with slots, {f4(d(tb('fr_nk2_c0'), tb('fr_ctl_c0')), True)} features only. The neural keys are worth at most 0.015 bit and only as features; as candidates they cost.
- The same with retrained output embeddings (2e7 tokens, core frozen): no source {f4(tb('fr1_base'))}, neural {f4(tb('fr1_nk2'))}, control {f4(tb('fr1_ctl'))}.
- **Keys from a second, independently trained network do carry something, at the price of a second core per token.** On the frozen two-level core the dense model's codes give {f4(d(tb('fr_nkd'), tb('fr_base')), True)} with 16 slots and {f4(d(tb('fr_nkd_c0'), tb('fr_base')), True)} as features only; the same second network used directly (its logits for the 64 candidates as one more feature, no index) gives {f4(d(tb('fr_ens'), tb('fr_base')), True)}; on top of the class-context features the dense-keyed lists add {f4(d(tb('fr_nkd_ctl'), tb('fr_ctl_c0')), True)} ({f4(tb('fr_ctl_c0'))} → {f4(tb('fr_nkd_ctl'))}). This is an ensemble effect read through an index: the gain is in the ranking of tokens that were in the list anyway, not in the candidates (decomposition in `results/n3_decompose.json`). It is still 0.03-0.04 bit short of the non-neural control alone, which needs no second core. When the head's core is trained from scratch together with the same source (section 2) even this disappears ({f4(d(tb('nk_s0'), tb('base_s0')), True)}): the tail softmax degrades as the head leans on the borrowed belief.
- **Frozen dense core** (the key model itself as the core): with the network's logit scale fixed at 1 the neural keys look large (6.053 → 5.749, the control 5.877), but that is a calibration artefact: the code features are a quantised copy of the network's own belief and the head uses them to turn that belief down (their weights on the coarse levels are negative). Once the head may rescale the network's logits (one more scalar, fitted to 0.35-0.39), the baseline is {f4(tb('fzt_dense_base'))}, the neural keys add {f4(d(tb('fzt_dense_nk'), tb('fzt_dense_base')), True)} and the control {f4(d(tb('fzt_dense_ctl'), tb('fzt_dense_base')), True)}.
- A by-product worth noting: the class-context features can be bolted onto an existing two-level model by fitting 145 scalars for 3e6 tokens (about 4 minutes on this CPU): {f4(tb('base_s0'))} → {f4(tb('fr_ctl_c0'))}, as much as retraining the whole model with them ({f4(tb('ctl_class_s0'))}).
""")
    # ---- probes ----------------------------------------------------------------------------------------------------------
    if TC:
        rows = {tuple(r.get("priors", [r.get("prior")])): r for r in TC["rows"]}
        g = lambda *k: rows[tuple(k)]["gain_bits_per_tail_token"]
        add(f"""### 5. Probe: is the code a better address for a TAIL prior? (frozen 04g model, validation only; `experiments/n3_tail_check.py`, `results/n3_tail_check.json`)

Half of the baseline's loss is the {pct(1 - tb('base_s0', 'true_token_in_shortlist'))} of tokens outside the list, at {tb('base_s0', 'bits_where_true_not_in_shortlist'):.2f} bits each. A dense table row of smoothed next-token counts (index split), chosen by a key and added to the tail logits with one fitted scale, lowers the tail softmax's cost ({TC['frozen_model_tail_bits_second_half']:.3f} bits per tail token on the held-out half of the validation tail positions) by: current token as key {g('token x[t]'):.3f}; sub-code c0 {g('code c0'):.3f}; sub-code c1 {g('code c1'):.3f}; previous token {g('token x[t-1]'):.3f}; current token + c0 together {g('token x[t]', 'code c0'):.3f} (the search keeps the token table and gives the code table weight 0). The neural code is no better an address than the current token and adds nothing to it. (A tail prior of about 0.25 bit per tail token, 0.06 bit per token, is available to the plain model from the bigram table; not pursued here: it is not a neural-key effect. The grid of scales is coarse: 0, 0.2, ... 1.)
""")
    # ---- timing ------------------------------------------------------------------------------------------------------------
    add("""### 6. Decoding speed: NOT MEASURED (stopped before the timing session)

`experiments/n3_timing.py` (one process, interleaved rounds, one thread, best and median, CPU/wall check) and `experiments/n3_timing_driver.sh` exist and were smoke-tested; the compiled path of the keyed head (`implementations/tiny_infer_keyed.py`) emits the PyTorch model's exact-greedy tokens for every key kind (tests). No measurement was taken. What can be said without a clock is arithmetic, per token before any tail product: baseline 393,216 (core) + 8,320 (head) multiply-adds; the neural-key arm as specified adds a second core (393,216) and the tree assignment (16,384), i.e. about 2.0 times the baseline's arithmetic, plus 3 more list lookups; the one-core form adds the assignment (16,384, +4%) and 3 lookups; the non-neural controls add 3 lookups and 576 multiply-adds for the feature weights. With flat 4,096-way k-means the assignment alone would be 524,288 multiply-adds.
""")
    return "\n".join(out)


def CLOSING(H):
    J, run, tb, f4, pct, d = H.J, H.run, H.tb, H.f4, H.pct, H.d
    o = lambda n: tb(n, sub="outside_overlap32")
    B = J("n3_baselines_0.8.json") or {}
    T1 = J("n3_timing_s1.json")
    T2 = J("n3_timing_s2.json")

    def sp(T, name, key="tok_per_s_median"):
        return None if not T or name not in T["configs"] else T["configs"][name][key]

    def spd(name):
        a, b = sp(T1, name), sp(T2, name)
        return "pending" if a is None else (f"{a:,.0f}" + (f" / {b:,.0f}" if b is not None else ""))

    def ratio(name, ref="base_two_level_exact"):
        if not T1 or name not in T1["configs"]:
            return "pending"
        k = [x for x in T1["configs"][name] if x.startswith("ratio_to_")][0]
        r1 = T1["configs"][name][k]
        r2 = T2["configs"][name][k] if T2 and name in T2["configs"] else None
        return f"{r1:.2f}×" + (f" / {r2:.2f}×" if r2 is not None else "")

    dense = B.get("dense_test", {}).get("bits_per_token")
    mix5 = B.get("mix_dense_kn5_test", {}).get("bits_per_token")
    nk1, cc1 = tb("nk_s1"), tb("ctl_class_s1")
    out = []
    add = out.append
    add(f"""## Fair-baseline comparison (equal vocabulary 8,192; same index split; same session for the timings)

The speed columns are empty: the same-session timing was not run before the stop.

| System | cores per token | gradient tokens | extra RAM beyond the 1.49 GB literal index | test bits/token: all / outside overlap | exact greedy tok/s | × baseline |
|---|---|---|---|---|---|---|
| Full softmax, same core (equal-vocabulary dense baseline) | 1 | 2e7 | none (no index at all) | {f4(dense)} / {f4(B.get('dense_test', {}).get('outside_overlap32', {}).get('bits_per_token'))} | {spd('dense_full_softmax')} | {ratio('dense_full_softmax')} |
| Full softmax + order-5 count tier, mixture (needs the full softmax) | 1 | 2e7 | count tables | {f4(mix5)} / {f4(B.get('mix_dense_kn5_test', {}).get('outside_overlap32', {}).get('bits_per_token'))} | not timed | - |
| Two-level head (04g), reference engine | 1 | 2e7 | none | {f4(tb('base_s0'))} / {f4(o('base_s0'))} | {spd('base_two_level_exact')} | 1.00× |
| Two-level head, 4e7 tokens (equal total gradient tokens to key model + head) | 1 | 4e7 | none | {f4(tb('base40_s0'))} / {f4(o('base40_s0'))} | as above | 1.00× |
| **Neural keys as specified (key core + retrained core)** | 2 | 2e7 + 2e7 | 0.19 GB | {f4(tb('nk_s0'))} / {f4(o('nk_s0'))} | {spd('nk_s0_exact')} | {ratio('nk_s0_exact')} |
| Neural keys, one core (frozen two-level core, own codes, head scalars refitted) | 1 | 2e7 + 3e6 | 0.34 GB | {f4(tb('fr_nk2'))} / {f4(o('fr_nk2'))} | {spd('fr_nk2_exact')} | {ratio('fr_nk2_exact')} |
| Class-context control (retrained) | 1 | 2e7 | 2.31 GB | {f4(tb('ctl_class_s0'))} / {f4(o('ctl_class_s0'))} | {spd('ctl_class_s0_exact')} | {ratio('ctl_class_s0_exact')} |
| Class-context features on the frozen two-level model (145 scalars refitted) | 1 | 2e7 + 3e6 | 2.31 GB | {f4(tb('fr_ctl_c0'))} / {f4(o('fr_ctl_c0'))} | {spd('fr_ctl_c0_exact')} | {ratio('fr_ctl_c0_exact')} |
| Skip-gram control (retrained) | 1 | 2e7 | 0.60 GB | {f4(tb('ctl_skip_s0'))} / {f4(o('ctl_skip_s0'))} | {spd('ctl_skip_s0_exact')} | {ratio('ctl_skip_s0_exact')} |

- Against the equal-vocabulary dense baseline every two-level variant is about one bit better; that is M17's result and has nothing to do with neural keys.
- **Against its fair baseline, the two-level model without the neural-key index, the neural-key arm is worse in loss ({f4(d(tb('nk_s0'), tb('base_s0')), True)} with 2e7 head tokens on top of a 2e7-token key model) and needs about twice the arithmetic per token (two cores).** The equal-gradient-token baseline (4e7 tokens) was not run; w1 measured 5.258 for the two-level model at 6e7 tokens on this split (M18 b), so more training of the plain model is worth far more than the key model's 2e7 tokens bought here. The one-core form ({f4(d(tb('fr_nk2'), tb('fr_base')), True)} with slots, {f4(d(tb('fr_nk2_c0'), tb('fr_base')), True)} features only) costs the assignment and three lookups.
- **No timing exists** (see "State at stop"): the speed columns are empty and no speed ratio is claimed.

## The falsifier

From IDEAS_ROUND3, N3: *"Falsifier: less than 0.08 bit over the non-neural control. That would be the M16 absorption again."* Expected by the section: coverage 80-83%, −0.15 to −0.35 bit against M17's 5.477.

**Triggered, in every form measured.** Test bits/token, neural keys minus the better non-neural control (class contexts), same slots, levels and features:

| Protocol | neural | control | neural − control, all tokens | outside overlap spans |
|---|---|---|---|---|
| Head and core trained from scratch with the source, seed 0 (two cores) | {f4(tb('nk_s0'))} | {f4(tb('ctl_class_s0'))} | {f4(d(tb('nk_s0'), tb('ctl_class_s0')), True)} | {f4(d(o('nk_s0'), o('ctl_class_s0')), True)} |
| same, seed 1 | {f4(nk1)} | {f4(cc1)} | {f4(d(nk1, cc1), True)} | {f4(d(o('nk_s1'), o('ctl_class_s1')), True)} |
| Frozen two-level core, keys from its own state, head scalars refitted (one core) | {f4(tb('fr_nk2'))} | {f4(tb('fr_ctl'))} | {f4(d(tb('fr_nk2'), tb('fr_ctl')), True)} | {f4(d(o('fr_nk2'), o('fr_ctl')), True)} |
| same, features only (no slot taken from the literal list) | {f4(tb('fr_nk2_c0'))} | {f4(tb('fr_ctl_c0'))} | {f4(d(tb('fr_nk2_c0'), tb('fr_ctl_c0')), True)} | {f4(d(o('fr_nk2_c0'), o('fr_ctl_c0')), True)} |
| Frozen two-level core, keys from the DENSE model's state, head scalars refitted (two cores) | {f4(tb('fr_nkd'))} | {f4(tb('fr_ctl'))} | {f4(d(tb('fr_nkd'), tb('fr_ctl')), True)} | {f4(d(o('fr_nkd'), o('fr_ctl')), True)} |
| same, features only (two cores) | {f4(tb('fr_nkd_c0'))} | {f4(tb('fr_ctl_c0'))} | {f4(d(tb('fr_nkd_c0'), tb('fr_ctl_c0')), True)} | {f4(d(o('fr_nkd_c0'), o('fr_ctl_c0')), True)} |
| Frozen two-level core, output embeddings retrained for 2e7 tokens (one core) | {f4(tb('fr1_nk2'))} | {f4(tb('fr1_ctl'))} | {f4(d(tb('fr1_nk2'), tb('fr1_ctl')), True)} | {f4(d(o('fr1_nk2'), o('fr1_ctl')), True)} |
| Frozen dense core with learned logit scale (one core) | {f4(tb('fzt_dense_nk'))} | {f4(tb('fzt_dense_ctl'))} | {f4(d(tb('fzt_dense_nk'), tb('fzt_dense_ctl')), True)} | {f4(d(o('fzt_dense_nk'), o('fzt_dense_ctl')), True)} |

The neural arm had to be 0.08 bit BETTER than the control; it is worse in every row, on all tokens and on the tokens outside the verbatim-overlap spans. Against its own no-source baseline it ranges from {f4(d(tb('nk_s0'), tb('base_s0')), True)} (worse; trained from scratch, two cores) over {f4(d(tb('fr_nk2_c0'), tb('fr_base')), True)} (one core, own codes, features only) to {f4(d(tb('fr_nkd_c0'), tb('fr_base')), True)} (frozen core, a second network's codes, two cores), against −0.15 to −0.35 expected. Coverage reached {pct(tb('nk_s0', 'true_token_in_shortlist'))}, not 80-83%. The section named the risk itself ("the code comes from a state that already sees the context, so the counts may restate what the core knows"); the decomposition in section 2 is that risk, measured: the tokens the code proposes are the ones the core's own tail already rated likely.
""")
    return "\n".join(out)


def TAIL(H):
    J, run, tb, f4, pct, d = H.J, H.run, H.tb, H.f4, H.pct, H.d
    B = J("n3_baselines_0.8.json") or {}
    mix5 = B.get("mix_dense_kn5_test", {}).get("bits_per_token")
    return f"""## What the result means for the project's goal (large, honestly measured gains at matched quality on a laptop)

1. **N3 is closed as stated: it gives no gain, large or small.** Counts filed under a learned code of a tiny core's state restate what that core knows. Keyed by the model's own state (the only form with zero extra multiply-adds) they are worth {f4(d(tb('fr_nk2_c0'), tb('fr_base')), True)} bit as features and cost {f4(d(tb('fr_nk2'), tb('fr_base')), True)} when they take 16 of the 64 slots; trained from scratch with a second core's codes they cost {f4(d(tb('nk_s0'), tb('base_s0')), True)} and a second core per token. This is the M16 absorption again, as the section's own falsifier anticipated, now measured on the output side.
2. **Coverage is not the lever it looked like.** The code-keyed slots raised coverage by 1.3 points and the loss did not move: the tokens a network's state proposes are the ones its tail softmax already rated likely (9.7 bits in the baseline's tail against 12.1 for the rest), and moving them into the head makes the remaining tail dearer. "0.07 bit per point of coverage" holds only for candidates carrying information the core lacks.
3. **Learned addressing only pays when the addressing network knows more than the network that consumes the lookups.** A second, independently trained core of the same size as key model gives 0.04 bit on a frozen core (an ensemble effect read through an index, and more than that second core's own logits give: {f4(d(tb('fr_ens'), tb('fr_base')), True)}), for double the core arithmetic. For the 20-microsecond budget (M21) that is the wrong direction; the place where it could pay is a much stronger key network off the per-token critical path, which is N1 / N4, not N3.
4. **What helped is count statistics under non-neural keys, and only a little.** Class-context or skip-gram count features lower the loss by 0.06-0.08 bit at zero multiply-adds, can be added to an existing two-level model by fitting 145 scalars ({f4(tb('base_s0'))} → {f4(tb('fr_ctl_c0'))}), and cost 0.6-2.3 GB of RAM and three more lookups per token (decode speed not measured). That is the size of the other head refinements (smoothed prior 0.04, window cache 0.17; whether they add up was not tested) and it does not change the picture of M18: the best two-level variant here ({f4(tb('fr_nkd_ctl'))} with two cores, {f4(tb('fr_ctl_c0'))} with one) is still not better than simply mixing the full-softmax model with an order-5 count tier ({f4(mix5)}), whose only drawback is speed.
5. For Path D (quality per byte of a memory touched at 1e-5 per token): at this scale the informative keys are literal. The 0.19 GB of code-keyed lists bought nothing; 2.3 GB of class-context lists bought 0.07 bit; a decade of literal index buys 0.44 bit (M18 d). No sign of a large gain from changing the key.

## Caveats, every one

- One corpus (WikiText-103, 8k BPE), one core size (d = 128, 2 layers, 0.40 M parameters), 2e7 training tokens. Nothing here says what a learned key does for a larger or longer-trained model, or with a key network stronger than the core.
- Two seeds for the main neural arm and the class control; one seed for everything else. Seed-to-seed spread of the baseline is 0.004-0.006 bit (w4, w6); the paired intervals quoted are evaluation noise only. Differences below about 0.02 bit between single-seed runs should not be read.
- The weights of `nk_s0` and `ens_s0` start from a different random draw than the baseline's seed 0 (building the key model consumed random numbers before the model was built; fixed for all later runs, which re-seed first). Batches are identical. Effect: inside seed noise.
- The pilot choices (key model, code-book form and size, level templates) were made on validation coverage; the frozen-core variants, the feature-only / candidate-only runs and the two-core controls were added after the first test results and are explorations, not pre-registered arms. The specified arm and the two named controls were fixed before any test number was seen.
- The controls' lists are larger than the neural lists (2.31 GB class contexts, 0.60 GB skip-grams with singleton rows dropped, against 0.19 GB). The comparison is at equal slots, levels and features, not at equal bytes; a byte-matched control was not run. Since the control's gain is all in its features and the neural arm gains nothing, byte-matching cannot rescue the neural arm, but the control's 0.07 bit is not free.
- Word classes: 256 classes by the exchange algorithm on gradient-split bigrams (12 sweeps, a local optimum). Other class counts were piloted for coverage only.
- Code books: tree-structured k-means, not flat; fitted on 1e6 states with 12 Lloyd iterations. Flat 4,096-way k-means was not run (its assignment alone would cost more multiply-adds than the core); code-book sizes from 2 × 1,024 to 2 × 16,384 gave the same pilot coverage within 0.13 point.
- The key of a training position with fewer than 64 tokens of context comes from a short-context state, while the index was filed from states with 64-127 tokens of context (the evaluation layout). Evaluation positions always have 64-127.
- The baseline at the smaller index sizes is w4's (another container, all tokens only): the neural-minus-control difference at those sizes is measured here on identical tokens, the differences to the baseline are across containers.
- No timing was taken (stopped first). The compiled decoding path is a reference-style engine with binary-search lookups (not w8's faster engine); lagged keys and the two-core logit control have no compiled path.
- The section asks for four index sizes; that is NOT covered: both arms exist only at the 80% index, at 40% only the neural arm.
- The verbatim-overlap mask is my implementation (worker a1's file was not on the main branch); it reproduces the audit's percentages.
- The tail-prior probe uses a coarse grid of scales and a frozen model; it is a probe, not a trained model.
- Prior art was not checked beyond what IDEAS_ROUND3 lists (search snippets, unverified). Nothing here is claimed as new: class-based and skip n-gram features are textbook, and quantised-state retrieval is the kNN-LM / RetoMaton family.
"""
