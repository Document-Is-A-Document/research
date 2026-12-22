#!/usr/bin/env python3
"""Builds research/DISCOVERY_LINEAGE.json (worker c1, 2026-12-22): for each row D1-D17 of research/DISCOVERIES.md
what it derives from, the experiments and commits that produced it, its classification by the eight classes of
RESEARCH_DIRECTIVE.md section XV, the stage reached, and its status after the audit (MATHEMATICAL_RESULTS.md M20).

  python3 experiments/c1_build_lineage.py

No new claim is made here. Statements are restricted to what M20 and CURRENT_STATE.md say stands; where the row of
DISCOVERIES.md still carries a figure that M20 corrected, the corrected figure is used and the difference is named
in `withdrawn`. Commits are looked up with `git log` (first commit that added each evidence file, first commit in
which the row and its M-section appear), so they are facts of the repository, not recollection.
research/VERIFIED_DISCOVERIES.md is rendered from this file by `implementations/research_controller.py render`.
"""
import json
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "research", "DISCOVERY_LINEAGE.json")
CLASSES = ["speculative insight", "mathematical conjecture", "proven mathematical result", "experimental observation",
           "reproduced discovery", "verified engineering improvement", "potentially original invention",
           "demonstrated scalable breakthrough"]
AUDIT_COMMIT = "c1120a3"


def git(*a):
    return subprocess.run(["git", "-C", ROOT] + list(a), capture_output=True, text=True).stdout.strip()


def first_add(path):
    out = git("log", "--diff-filter=A", "--format=%h|%ad|%s", "--date=format:%Y-%m-%d %H:%M", "--", path)
    return out.splitlines()[-1] if out else None


def first_with(text, path):
    out = git("log", "-S" + text, "--format=%h|%ad|%s", "--date=format:%Y-%m-%d %H:%M", "--", path)
    return out.splitlines()[-1] if out else None


def commits(d):
    seen, out = set(), []

    def add(line, what):
        if not line:
            return
        h, when, subj = line.split("|", 2)
        if (h, what) in seen:
            return
        seen.add((h, what))
        out.append({"commit": h, "date_utc": when, "subject": subj, "what": what})
    for f in d["evidence_files"]:
        add(first_add(f), "added " + f)
    for m in d["m_sections"]:
        add(first_with(f"## {m}.", "research/MATHEMATICAL_RESULTS.md"), f"section {m} first written")
    add(first_with(f"| {d['id']} |", "research/DISCOVERIES.md"), f"row {d['id']} first written in DISCOVERIES.md")
    if d.get("audited"):
        add(git("log", "-1", "--format=%h|%ad|%s", "--date=format:%Y-%m-%d %H:%M", AUDIT_COMMIT), "audit corrections (M20)")
    out.sort(key=lambda c: c["date_utc"])
    return out


HWJ = "results/hardware_calibration.json"
D = [
 dict(id="D1", title="Dense-pass bound on the target laptop",
      statement="No scheme that gives every emitted token a full dense pass through more than ~9e7 parameters reaches 10,000 tok/s on this machine; the CPU single-stream limit is ~1.35e6 parameters (M3). At the directive's 50,000 tok/s the same arithmetic gives 1.8e7 and 2.7e5 parameters (M21).",
      classification="proven mathematical result", classification_reason="Arithmetic from the constants measured on the laptop (M0).",
      stage=1, stage_note="A bound, not a candidate method; the later stages do not apply.",
      audit_status="stands", audit_detail="M20: 'the bounds M0-M11' stand; the reviewer found all hardware constants equal to results/hardware_calibration.json.",
      usefulness="high (as a constraint)", usefulness_detail="It decides which inventions are worth building: Path A cannot reach the target on this hardware.",
      novelty="none", novelty_detail="Not a method (DISCOVERIES.md: 'none of D1-D4 is a new method').",
      derived_from=["M0", "M1", "M2", "M3", "M21"], m_sections=["M0", "M3", "M21"], experiments=["EXP-01"],
      evidence_files=[HWJ, "benchmarks/hardware_calibration.py"], graph_nodes=["P-M3", "P-M21", "Q1", "QA"], audited=True),
 dict(id="D2", title="Multi-terabyte models need sparse access",
      statement="A dense 2 TB model costs 1,504 s per token here; TB-scale parameters are usable only when each token touches <= 1e-5 of them (M4); at 50,000 tok/s about 3e-8 of a 1 TB store per token, with disk reads requested >= 6 tokens ahead (M21).",
      classification="proven mathematical result", classification_reason="Arithmetic from the measured constants M0.",
      stage=1, stage_note="A bound; the later stages do not apply.",
      audit_status="stands", audit_detail="M20: 'the bounds M0-M11' stand.",
      usefulness="high (as a constraint)", usefulness_detail="It is the envelope of Path D (bottleneck BN2).",
      novelty="none", novelty_detail="Not a method.",
      derived_from=["M0", "M4", "M21"], m_sections=["M4", "M21"], experiments=["EXP-01"],
      evidence_files=[HWJ], graph_nodes=["P-M4", "BN2"], audited=True),
 dict(id="D3", title="The vocabulary softmax dominates tiny cores",
      statement="For cores small enough for the CPU budget the vocabulary softmax (12.9 M multiply-adds at V = 50,257, d = 256) costs about 5x the whole per-token budget of M3; a shortlist of m candidates costs m*d (M9).",
      classification="proven mathematical result", classification_reason="Arithmetic identity.",
      stage=1, stage_note="Arithmetic; the later stages do not apply.",
      audit_status="stands", audit_detail="M20: 'the bounds M0-M11' stand.",
      usefulness="medium", usefulness_detail="It motivated the short-list output layer; it is also why the '8x' on TinyStories was a vocabulary factor (M20.2).",
      novelty="none", novelty_detail="Not a method.",
      derived_from=["M3", "M9"], m_sections=["M9"], experiments=[],
      evidence_files=["research/MATHEMATICAL_RESULTS.md"], graph_nodes=["P-M9"], audited=True),
 dict(id="D4", title="Trained weights carry little redundancy beyond their marginal distribution",
      statement="SmolLM2-135M: entropy coding of quantised weights saves about 19% at 4 and 8 bits, the weights are not low-rank (88% of rank for 99% of energy) and adjacent layers are uncorrelated (|r| <= 0.017); SmolLM2-360M shows the same picture. Post-hoc weight re-encoding is worth ~1.2-1.3x [ESTIMATE] (M12).",
      classification="experimental observation", classification_reason="Measured on two models of one family with the same script in the same session; not an independent reproduction.",
      stage=3, stage_note="Formulated as a null hypothesis (B1) with predictions and measured; there is no prototype to speak of.",
      audit_status="not audited; stands", audit_detail="The audit covered M13-M19; M20's list of what stands does not name M12. CURRENT_STATE.md lists it as 'Measured on two models'.",
      usefulness="medium (negative)", usefulness_detail="It bounds Path B's post-hoc re-encoding (entropy coding, seeds, low-rank, sharing) at ~1.2-1.3x and closes B3.",
      novelty="none", novelty_detail="Closest prior art: ZipNN and related lossless weight compression (PRIOR_ART.md topic 6).",
      derived_from=["B1 (null hypothesis)"], m_sections=["M12"], experiments=["EXP-02"],
      evidence_files=["results/exp02_weight_redundancy_SmolLM2-135M-Instruct.json", "results/exp02_weight_redundancy_SmolLM2-360M-Instruct.json", "experiments/02_weight_redundancy.py"],
      graph_nodes=["B1", "R-M12", "A4", "B2", "B3", "QB"], audited=False),
 dict(id="D5", title="Lossless speculation with free suffix-store drafts: about 2 tokens per weight pass",
      statement="On SmolLM2-135M chat answers, drafts from a suffix store of the model's own earlier answers plus the running context certify 2.06 tokens per weight pass (95% CI 1.96-2.15; about 2.01 once 7 duplicated prompts are removed, reviewer's estimate); own-answer text is about twice as useful as human answers; the real loop reproduces greedy output exactly on 100/100 prompts. Wall-clock exists only on a cloud CPU: 1.0-1.2x.",
      classification="reproduced discovery", classification_reason="Token counts replicated on a second model by a separate worker session with the same code (D17); arithmetic reproduced by the audit. Not an independent re-implementation.",
      stage=4, stage_note="Stages 1-4 in order (law M7, predictions, replay, exact loop). Stage 5 is open (no tuned baseline, no target-hardware timing). Evidence also exists for 7 (store size), 8 in the weak sense (second model) and 9 (prior art).",
      audit_status="stands with a pending correction", audit_detail="M20.7: 7 of 300 test prompts (2.7% of tokens) are token-identical to a store prompt with the identical answer; 2.06 -> about 2.01 [ESTIMATE until worker a1's rerun]. M20.10: human-answer accepted length 0.233.",
      usefulness="limited so far", usefulness_detail="The token-count ceiling is ~2x; on a CPU long drafts cost as much as they save; the laptop GPU timing that would decide a level has not been run.",
      novelty="incremental", novelty_detail="Stores built from a model's own outputs exist (SuffixDecoding, SSSD). New here: the equal-prompt comparison of own vs human answers and a fitted law for a sub-1B model (DISCOVERIES.md).",
      derived_from=["M7", "A1", "A2"], m_sections=["M15"], experiments=["EXP-03"],
      evidence_files=["results/exp03b_replay_SmolLM2-135M-Instruct.json", "results/exp03c_loop_SmolLM2-135M-Instruct.json", "results/exp03_gen_SmolLM2-135M-Instruct.json.gz", "implementations/suffix_store.py", "experiments/03b_replay.py", "experiments/03c_speculative_loop.py"],
      graph_nodes=["A1", "R-M15", "VD-SPEC", "ALG-SUFFIXSPEC", "CE-M20-DOLLY"], audited=True,
      frozen="discoveries/lossless_suffix_speculation/"),
 dict(id="D6", title="Scaling law of the speculation gain with store size",
      statement="tokens/pass = 1.05 + 0.161 log10(store tokens) over 2.4 decades (3,292 to 931 k tokens); growing the store cannot reach 10x on open-ended answers (never under the logarithmic law; ~5e11 self-generated tokens under the power-law fit, an extrapolation).",
      classification="reproduced discovery", classification_reason="The slope was re-measured on SmolLM2-360M (+0.150 per decade) by a separate worker session; fits reproduced by the audit.",
      stage=4, stage_note="As D5. The scaling experiment itself (stage 7 evidence) covers 2.4 decades and two models.",
      audit_status="stands with small corrections", audit_detail="M20.10: the smallest store in the fit is 3,292 tokens (M15 and the row say 3.6 k). M20.7 applies.",
      usefulness="medium (a limit)", usefulness_detail="It closes store growth as a route past ~2x on open-ended chat answers.",
      novelty="incremental", novelty_detail="Logarithmic growth is reported for human-corpus stores (REST); the fitted law for self-generated stores on a sub-1B model is the measurement added.",
      derived_from=["D5", "A2"], m_sections=["M15"], experiments=["EXP-03"],
      evidence_files=["results/exp03b_replay_SmolLM2-135M-Instruct.json", "results/exp03b_replay_SmolLM2-360M-Instruct.json"],
      graph_nodes=["A2", "NR-M15-SCALE", "H1"], audited=True),
 dict(id="D7", title="Count n-gram tier: quality against corpus size",
      statement="Kneser-Ney 5-gram tier on WikiText-103 (GPT-2 BPE): 6.25 bits/token at 117.9 M training tokens, improving 1.24 bits per decade of corpus over 2.07 decades, for about 10 memory reads per token; index 46 bytes per training token.",
      classification="experimental observation", classification_reason="One corpus, one implementation (checked against a dictionary reference in tests/test_ngram.py); arithmetic reproduced by the audit.",
      stage=3, stage_note="A measurement of a baseline tier; the scaling relation (stage 7 evidence) is what was measured.",
      audit_status="stands", audit_detail="M20: 'the count-tier scaling M13' stands, all 25 table cells reproduced. M20.10: 1.38 bits/byte, not 1.37.",
      usefulness="medium", usefulness_detail="It is the exchange rate of 'memory instead of computation' for raw counts: nearly free in compute, poor in bits.",
      novelty="none", novelty_detail="A measurement of a classical model.",
      derived_from=["G3"], m_sections=["M13"], experiments=["EXP-04 (04b)"],
      evidence_files=["results/exp04b_ngram_scaling_gpt2.json", "implementations/ngram.py", "experiments/04b_ngram_scaling.py", "tests/test_ngram.py"],
      graph_nodes=["G3", "R-M13"], audited=True),
 dict(id="D8", title="n-gram successor lists cannot replace a pretrained model's softmax losslessly",
      statement="The argmax of SmolLM2-135M is inside 64 order-4 successors on 86.6% of positions and inside 1,024 on 95.7% (126 M-token index); restricting the softmax changes 13% of greedy decisions at m = 64.",
      classification="experimental observation", classification_reason="Two models, one index; arithmetic reproduced by the audit.",
      stage=3, stage_note="A falsification experiment for E3 in its post-hoc form.",
      audit_status="stands", audit_detail="M20: 'shortlist recall on pretrained models M14' stands. M20.10: the recall-vs-index-size series mixes 19,996- and 49,996-position runs.",
      usefulness="medium (negative)", usefulness_detail="It closes the post-hoc shortlist for pretrained general models.",
      novelty="none", novelty_detail="n-gram successor lists as the candidate set of a neural LM are Bengio et al.'s short list (2000); only the recall table is the project's.",
      derived_from=["E3", "M9"], m_sections=["M14"], experiments=["EXP-04 (04c)"],
      evidence_files=["results/exp04c_shortlist_SmolLM2-135M-Instruct_125690275.json", "results/exp04c_shortlist_SmolLM2-360M-Instruct_125690275.json", "experiments/04c_shortlist.py"],
      graph_nodes=["E3", "R-M14", "CE-M14-GATE", "H4"], audited=True),
 dict(id="D9", title="Post-hoc 64-candidate shortlist on a tiny in-domain core",
      statement="For a 0.4 M-parameter core trained on the same corpus, restricting the output layer to 64 successors left next-token top-1 accuracy unchanged (29.9% vs 29.5%, 20 k positions) in one run timed at 12,670 against 3,688 tok/s on a contended cloud CPU core. The restricted model is not a distribution and 6.5% of its choices differ from the full softmax.",
      classification="experimental observation", classification_reason="One run, one seed, contended timing.",
      stage=4, stage_note="A working prototype exists; the baseline comparison (stage 5) is not like-for-like.",
      audit_status="Level 1 WITHDRAWN", audit_detail="M20.3: the 3.4x is a post-hoc shortlist with no loss defined; the run was contended and its thread count unverified. The accuracy and tok/s figures remain as measurements of that run.",
      usefulness="low as it stands", usefulness_detail="A speed point for a weak model (1.55 bits/byte) whose outputs differ from the baseline's.",
      novelty="none", novelty_detail="Bengio et al. (2000); candidate-set output layers in machine translation.",
      derived_from=["D3", "D8", "E3"], m_sections=["M16"], experiments=["EXP-04 (04e)", "EXP-05"],
      evidence_files=["results/exp05_cpu_inference_d128L2_min18.json", "experiments/05_cpu_inference.py", "implementations/tiny_infer.py"],
      graph_nodes=["E3", "R-M16-SPEED", "CE-M20-TIMING"], audited=True,
      withdrawn="The row's 'Level 1' was withdrawn by M20; DISCOVERIES.md already says so."),
 dict(id="D10", title="Hashed n-gram memory helps a tiny core, and a count tier absorbs the gain",
      statement="Hashed n-gram input memory (4 tables x 2^18 rows) lowers the loss of a 0.4 M-parameter core by 0.235 bit/token at equal core FLOPs and training tokens; the gain disappears once a count-based 5-gram tier is interpolated (5.48 vs 5.49 bits).",
      classification="experimental observation", classification_reason="One seed, 20 M training tokens, one corpus.",
      stage=5, stage_note="Stages 1-5 at the 0.4 M-core scale only (baseline: dense core at equal FLOPs, and the count-tier interpolation).",
      audit_status="stands", audit_detail="M20: 'hashed memory vs counts M16' stands. M20.10: the gain is 0.235 bit (the row says 0.23, M16 says 0.24).",
      usefulness="low-medium (negative)", usefulness_detail="At this scale hashed tables learn what counts already know; nothing is known at useful scale.",
      novelty="none", novelty_detail="Hashed n-gram memory next to a neural core is established; the absorption is a small negative result, not a method.",
      derived_from=["C1", "G3"], m_sections=["M16"], experiments=["EXP-04 (04e)"],
      evidence_files=["results/exp04e_d128L2_dense.json", "results/exp04e_d128L2_min18.json", "results/exp04e_d128L2_mout18.json", "experiments/04e_core_memory.py", "implementations/tiny_lm.py"],
      graph_nodes=["C1", "R-M16", "F3"], audited=True),
 dict(id="D11", title="Two-level output layer with the n-gram successor short list as its head",
      statement="A 0.4 M-parameter core with a 64-candidate short-list head, escape unit and count prior scores 5.477 bits/token on WikiText-103 against 6.460 for the same core with a full softmax (0.56-0.64 bit better at 60 M tokens) and 5.61-5.72 for the count tier on the same index. On identical positions it is 0.03-0.13 bit behind a plain mixture of the full-softmax model with the same count tier. Same-container decoding ratios: 1.45x exact, 2.85x head-only (approximate).",
      classification="experimental observation", classification_reason="Bits/token measured by the parent and re-measured with a second seed by worker w4 (5.477 / 5.482); the baseline has one seed; the like-for-like timing is still owed.",
      stage=5, stage_note="Stages 1-5 for quality on tiny cores. Held-out evaluation (6) is not clean (variants compared on test; train/test overlap). Evidence also exists for 7 (M18 b-e) and 9 (Bengio et al. 2000).",
      audit_status="bits stand, subject to M20.5; Level 1 WITHDRAWN", audit_detail="M20.3: 1.38x / 3.07x were not like-for-like; M20.4: behind the mixture; M20.5: 6.4% of test tokens lie in spans that occur verbatim in train; M20.8: the count model alone scores 5.61 at lookup speed; M20.10: the index is 1.49 GB.",
      usefulness="medium, in the tiny in-domain regime", usefulness_detail="Better and cheaper than the same tiny core with a plain softmax; about mixture quality; far from a model of useful ability (1.37 bits/byte against 0.98 for SmolLM2-135M).",
      novelty="none in its core", novelty_detail="Bengio, Ducharme and Vincent (2000), section 3. Incremental differences: learned escape mass, count prior inside the logits, the exact-greedy test (PRIOR_ART.md 10b).",
      derived_from=["D3", "D7", "D8", "D9", "E3"], m_sections=["M17", "M18"], experiments=["EXP-04 (04g)", "EXP-05 (05b)", "w1", "w4"],
      evidence_files=["results/exp04g_esc64_prior.json", "results/exp04g_count_baseline.json", "results/exp05b_cpu_inference_esc64_prior.json", "results/exp04g_w4_idx_0p8_seed1.json", "implementations/escape_lm.py", "experiments/04g_escape_softmax.py"],
      graph_nodes=["E3", "ALG-2LEVEL", "R-M17", "R-M18A", "R-M17-SPEED", "R-M18B", "NR-M18B-MIX", "CE-M20-OVERLAP"], audited=True,
      frozen="discoveries/two_level_shortlist_head/",
      withdrawn="'1.38x (exact greedy) to 3.07x (head-only) faster' and 'exact greedy needs the full vocabulary product on 42% of tokens' in the row: the ratios are superseded (M20.3); the tail rate is 37.9% of teacher-forced test positions in the result file and 42% of free-running tokens in the timing run."),
 dict(id="D12", title="Limits of the two-level head",
      statement="Its speed advantage shrinks as the core grows (output cost grows as d, core cost as d^2: at d = 256 a short list is worth at most 2.2x); index growth is worth 0.44 bit/token per decade against 0.95-1.01 for raw counts; depth beyond one layer adds nothing at 20 M tokens; on identical positions its quality is 0.03-0.13 bit below a plain mixture at 60 M tokens.",
      classification="experimental observation", classification_reason="Four worker sessions, one or two seeds (seed s.d. 0.004 bit from two values).",
      stage=5, stage_note="Stages 1-5; the scaling experiments themselves (stage 7 evidence): core width, index size over 1.5 decades, training tokens.",
      audit_status="stands", audit_detail="M20: M18 a-e reproduced ('its qualitative limits' stand). M20.4: at d = 256 the mixture comparison was not made on equal terms.",
      usefulness="high (as limits)", usefulness_detail="They say where the approach stops: tiny cores, in-domain text; they define bottlenecks BN1 and BN2.",
      novelty="none", novelty_detail="Measurements; nothing claimed as new.",
      derived_from=["D11"], m_sections=["M18"], experiments=["w1", "w2", "w3", "w4", "EXP-04 (04g)"],
      evidence_files=["results/exp04g_w2_esc64_d256L2.json", "results/exp04e_w3_d256L2_dense.json", "results/w4_index_scaling.json", "results/exp04g_esc64_prior_L4.json", "results/w1_two_level_halves_w1_esc64_d128L2_60M.json"],
      graph_nodes=["NR-M18C", "NR-M18D", "NR-M18B-MIX", "R-M18E", "BN1", "BN2", "AN6"], audited=True,
      withdrawn="The row's '3.4x at d=128' is the post-hoc shortlist ratio of D9, withdrawn as a level by M20.3; the measured same-container ratios at d = 128 are 1.45x exact and 2.85x head-only."),
 dict(id="D13", title="Count-model tail: exact decoding with no vocabulary-sized product",
      statement="A Kneser-Ney bigram tail in place of the neural tail costs 0.216 bit/token at m = 64 (5.692 vs 5.477) and 0.16 at m = 256; exact greedy decoding then runs at head-only speed (2.0x the neural-tail exact speed in one session). The learned escape is worth 0.30 bit over a fixed list mass at equal tail.",
      classification="experimental observation", classification_reason="One seed; same-session timing of 7 interleaved rounds.",
      stage=5, stage_note="Stages 1-5 (baseline: the neural tail in the same session).",
      audit_status="stands with a correction", audit_detail="M20.6: the escape is worth 0.30 bit, not 0.51, and the fixed-mass arm is mis-specified as a test of Bengio's form (worker a1 item 5 reruns it properly).",
      usefulness="medium", usefulness_detail="It removes every V*d product from training and decoding at a known cost in bits; it is what makes very large vocabularies affordable (q2).",
      novelty="none", novelty_detail="Bengio et al. (2000) used the trigram for out-of-list words.",
      derived_from=["D11"], m_sections=["M18"], experiments=["w9"],
      evidence_files=["results/exp04j_tail_bi64.json", "results/exp04j_tail_bi256.json", "results/exp04j_tail_bi64_fixedmass.json", "results/exp05d_same_session.json", "implementations/escape_tail_lm.py", "implementations/tiny_infer_tail.py"],
      graph_nodes=["ALG-COUNTTAIL", "R-M18F"], audited=True,
      withdrawn="The row of DISCOVERIES.md (and a line of FAILED_APPROACHES.md) still says 0.51 bit; M20.6 and M18(f) say 0.30."),
 dict(id="D14", title="Context-cache candidates and features in the head",
      statement="Cache candidates and features from the 128-token window lower the two-level model's loss by 0.156 bit/token (5.321); with a recent-token source 5.304 (seed 0) and 5.306 (seed 1) against 5.477 / 5.482, i.e. -0.173 and -0.177. No decoding path or timing exists.",
      classification="experimental observation", classification_reason="Two seeds for the main configuration, in one worker session.",
      stage=5, stage_note="Stages 1-5 for likelihood only; no decoding prototype.",
      audit_status="stands", audit_detail="M20: 'the four cache-head numbers match the JSON files'; the WikiText overlap caveat M20.5 applies.",
      usefulness="medium", usefulness_detail="-0.17 bit at an unchanged core; for scale, quadrupling the core bought 0.105 bit in M18(c), measured on a different split and budget. Its decoding cost is unknown.",
      novelty="none", novelty_detail="The neural cache / pointer idea inside a candidate head.",
      derived_from=["D11"], m_sections=["M18"], experiments=["w6"],
      evidence_files=["results/exp04h_c16_feats.json", "results/exp04h_c16_feats_recent.json", "results/exp04h_c16_feats_recent_seed1.json", "implementations/escape_cache_lm.py", "experiments/04h_escape_cache.py"],
      graph_nodes=["ALG-CACHEHEAD", "R-M18G", "G5", "V-CACHE-DECODE"], audited=True,
      withdrawn="The row says 'one seed; final notes pending'; M18(g) and the result files hold two seeds."),
 dict(id="D15", title="A faster exact engine for tiny models",
      statement="tiny_infer_fast.py emits the same tokens as the reference engine on all 537,600 benchmark tokens (50 tests), including an int8-screened full-vocabulary product with a proven error bound that returns the bit-identical argmax; it is about 2x faster than the project's first engine on one cloud CPU thread.",
      classification="verified engineering improvement", classification_reason="Exactness is tested and the relative speed was measured in two sessions (w8 and the parent). The improvement is over the project's own first engine only, on cloud CPUs.",
      stage=5, stage_note="Stages 1-5 with the project's own reference engine as the baseline; no external tuned baseline; not timed on the laptop.",
      audit_status="exactness and relative speed stand; Level 1 WITHDRAWN", audit_detail="M20.3: a speed-up over the project's own first engine is not an efficiency level; '10,500 tok/s exact' was the best of 5 rounds of a partly contended run (median 9,672), in 8k-BPE tokens.",
      usefulness="medium", usefulness_detail="Every later timing of the tiny models uses it; the screen makes the exact full-vocabulary argmax 2.2x cheaper at d = 128 (273 -> 125 microseconds).",
      novelty="none claimed", novelty_detail="In the family of certified sub-vocabulary decoding (CSV-Decode) and bound-based maximum-inner-product search.",
      derived_from=["D11", "A5"], m_sections=["M18"], experiments=["EXP-07", "EXP-05 (05e)", "w8"],
      evidence_files=["results/exp07_engine_benchmark.json", "results/exp07b_kernel_variants.json", "results/exp05e_fast_engine_real_models.json", "implementations/tiny_infer_fast.py", "tests/test_tiny_infer_fast.py"],
      graph_nodes=["ALG-INT8SCREEN", "R-M18H", "A5", "X-PIPE"], audited=True,
      frozen="discoveries/exact_fast_engine/",
      withdrawn="The row's '10,500 tok/s exact and 24,400 head-only ... 15,500 / 57,100 at one layer' are not the values in results/exp05e_fast_engine_real_models.json (best 10,536 / 24,762 and 15,210 / 51,334; medians 9,978 / 24,454 and 14,952 / 50,745): the row quotes an earlier, partly contended run that is not in git."),
 dict(id="D16", title="Tiny two-level model against the published TinyStories-1M model",
      statement="WITHDRAWN. As measured on the raw files: 0.735 / 0.701 bits/byte against 0.783 for the published 1M model at 7.6-10x its bytes/s. The evaluation set was contaminated (31.8% of its stories verbatim in the train file, hence in the index) and the speed factor is the published model's 50,257-token output layer. 'Better than the published 1M model' is unverified.",
      classification="none (claim withdrawn; the figures are measurements on a contaminated evaluation set)", classification_reason="M20.1-2.",
      stage=4, stage_note="A working prototype was compared with published models, but the baseline comparison and the held-out evaluation it relied on are invalid.",
      audit_status="WITHDRAWN / UNVERIFIED", audit_detail="M20.1: reviewer's proxy puts the leak at 0.06-0.11 bits/byte, as large as the claimed margin (0.048). M20.2: against a 1M-style core with an 8,192-token output the analytic gap is 1.8x at unknown quality. Clean re-run: worker p0; equal-vocabulary baselines: worker p4; sample quality: worker q9.",
      usefulness="none until re-measured", usefulness_detail="The failed result is preserved, as directive XIV requires; worker p0 measures how large the contamination effect was.",
      novelty="none", novelty_detail="A measurement against published models.",
      derived_from=["D11", "D15"], m_sections=["M18", "M20"], experiments=["EXP-06", "w7"],
      evidence_files=["results/exp06_summary.json", "results/exp06a0_tinystories_dedup.json", "results/worker_w7_notes.md", "experiments/06a0_tinystories_dedup.py"],
      graph_nodes=["R-M18I", "Q2", "CE-M20-CONTAM", "CE-M20-VOCAB"], audited=True,
      withdrawn="The whole row."),
 dict(id="D17", title="Lossless speculation replicated on SmolLM2-360M",
      statement="All M15 findings replicate on SmolLM2-360M: 1.90 tokens per pass (95% CI 1.80-2.02), +0.150 per decade of store, own answers 1.8x human answers, exact loop on 100/100 prompts; on a cloud CPU the larger model makes speculation slower than plain greedy (0.88x at k = 16).",
      classification="reproduced discovery", classification_reason="It is the replication of D5 / D6 on a second model by a separate worker session (same code).",
      stage=4, stage_note="As D5; this row is the stage-8 evidence in the weak sense.",
      audit_status="stands with a pending correction", audit_detail="M20.7: 6 test prompts duplicated in the store for the 360M run.",
      usefulness="medium", usefulness_detail="It shows the ~2x ceiling is not a property of one model and that a larger model is slightly less predictable from suffix memory.",
      novelty="none", novelty_detail="A replication.",
      derived_from=["D5", "D6"], m_sections=["M19"], experiments=["w5"],
      evidence_files=["results/exp03b_replay_SmolLM2-360M-Instruct.json", "results/exp03c_loop_SmolLM2-360M-Instruct_k16.json", "results/exp03c_loop_SmolLM2-360M-Instruct_k4.json", "results/exp03d_compare_SmolLM2-360M-Instruct_vs_SmolLM2-135M-Instruct.json", "results/worker_w5_notes.md"],
      graph_nodes=["R-M19", "VD-SPEC", "A1", "A2", "AN3"], audited=True),
]


def main():
    graph_ids = {n["id"] for n in json.load(open(os.path.join(ROOT, "research", "RESEARCH_GRAPH.json")))["nodes"]}
    for d in D:
        assert d["classification"].split(" (")[0] in CLASSES + ["none"], d["id"]
        for f in d["evidence_files"]:
            assert os.path.exists(os.path.join(ROOT, f)), (d["id"], f)
        for n in d["graph_nodes"]:
            assert n in graph_ids, (d["id"], n)
        d["commits"] = commits(d)
    L = {"meta": {"created": "2026-12-22 (worker c1)", "generator": "experiments/c1_build_lineage.py",
                  "source_rows": "research/DISCOVERIES.md (D1-D17)", "classes": CLASSES,
                  "rules": "Classification by RESEARCH_DIRECTIVE.md section XV; 'reproduced discovery' means re-measured by a separate session on a second model with the same code, never an independent re-implementation. Stage = highest stage reached in order. Audit status from MATHEMATICAL_RESULTS.md M20. Commits from git log: the first commit that added each evidence file, the first commit containing the M-section heading and the D-row, and the audit commit.",
                  "breakthrough_level_claimed": "none (CURRENT_STATE.md)",
                  "frozen_implementations": "discoveries/<name>/ holds a frozen copy of the implementation files of a substantial result with its commands; see each folder's README.md and MANIFEST.json",
                  "counts": {}},
         "discoveries": D}
    cls = {}
    for d in D:
        cls[d["classification"].split(" (")[0]] = cls.get(d["classification"].split(" (")[0], 0) + 1
    L["meta"]["counts"] = cls
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(L, f, indent=1, ensure_ascii=False)
        f.write("\n")
    print(f"{len(D)} discoveries -> {OUT}: {cls}")
    for d in D:
        print(" ", d["id"], [c["commit"] for c in d["commits"]])


if __name__ == "__main__":
    main()
