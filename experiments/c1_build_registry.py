#!/usr/bin/env python3
"""Builds research/EXPERIMENT_REGISTRY.json (worker c1, 2026-12-22): one entry per experiment EXP-01 ... EXP-07 and
per worker task. Outcomes of finished experiments are quoted from MATHEMATICAL_RESULTS.md M12-M21 and the worker
notes; nothing is taken from the branches of workers that are still running (the parent session checks and merges
those). For running workers the script only records where their branch stood on origin when it ran.

  python3 experiments/c1_build_registry.py [--offline] [--c1-done]

Re-running refreshes the branch state and the lists of result files; edit the tables below to change an outcome.
"""
import glob
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "research", "EXPERIMENT_REGISTRY.json")
BASE = "d223344"                       # main-io9rgj when the round-2/3 briefs were complete
CLOUD = "cloud CPU container (4 vCPU, 15 GB, no GPU); not target hardware"


def files(*patterns):
    out = []
    for p in patterns:
        hit = sorted(glob.glob(os.path.join(ROOT, p)))
        assert hit, p
        out += [os.path.relpath(h, ROOT) for h in hit]
    return out


def git(*a):
    return subprocess.run(["git", "-C", ROOT] + list(a), capture_output=True, text=True).stdout.strip()


def branch_state(worker, offline):
    b = "main-io9rgj-" + worker
    if offline:
        return {"branch": b, "state": "not checked (offline)"}
    if subprocess.run(["git", "-C", ROOT, "fetch", "-q", "origin", b], capture_output=True).returncode != 0:
        return {"branch": b, "on_origin": False}
    head = git("rev-parse", "--short", "FETCH_HEAD")
    return {"branch": b, "on_origin": True, "head": head,
            "commits_beyond_" + BASE: int(git("rev-list", "--count", f"{BASE}..FETCH_HEAD") or 0),
            "last_commit_utc": git("log", "-1", "--format=%cd", "--date=format:%Y-%m-%d %H:%M", "FETCH_HEAD"),
            "notes_file_on_branch": bool(git("ls-tree", "-r", "--name-only", "FETCH_HEAD", f"results/worker_{worker}_notes.md"))}


SESSION = {"basis": "session window from the first setup to the last commit of the branch; one container; not CPU-hours"}

EXPS = [
 {"id": "EXP-01", "title": "Hardware calibration of the target laptop", "nodes": ["P-M3", "P-M4", "P-M21", "G2", "G1"],
  "branch": "main (session 1, laptop)", "scripts": ["benchmarks/hardware_calibration.py"], "status": "done",
  "result_files": files("results/hardware_calibration.json"), "machine": "target laptop: i5-10300H, GTX 1650 Ti, Windows 11",
  "outcome": "Constants M0: GPU fp32 1.78e12 FLOP/s, 179 GB/s read, 83 us per synchronous call; CPU one-stream in-cache 2.7e10 FLOP/s; DRAM 23.3 GB/s and 3.2e7 random reads/s; SSD 1.33 GB/s sequential, 8.6e3 random 4 KiB reads/s at queue depth 1, >= 4.9e4 in parallel. The only measurements on target hardware in the project.",
  "source": "MATHEMATICAL_RESULTS.md M0", "cost": {"container_hours": None, "basis": "run on the laptop; duration not recorded in the result file"}},
 {"id": "EXP-02", "title": "Redundancy of trained weights beyond quantisation", "nodes": ["B1", "B2", "B3", "A4", "R-M12"],
  "branch": "main-io9rgj", "scripts": ["experiments/02_weight_redundancy.py"], "status": "done",
  "result_files": files("results/exp02_weight_redundancy_*.json"), "machine": CLOUD,
  "outcome": "SmolLM2-135M: 4-bit entropy 3.26 bits (19% saving), fp16 zstd 12.3 of 16 bits, 88% of rank for 99% of energy, adjacent-layer |r| <= 0.017; SmolLM2-360M the same picture (3.34 bits, 12.28 bits). Post-hoc re-encoding is worth ~1.2-1.3x [ESTIMATE].",
  "source": "MATHEMATICAL_RESULTS.md M12 (not covered by the audit, which examined M13-M19)", "cost": {"container_hours": 0.14, "basis": "497 s for the 135M model (M12); the 360M run is not timed in the text"}},
 {"id": "EXP-03", "title": "Lossless speculation with free suffix-store drafts (SmolLM2-135M)", "nodes": ["A1", "A2", "D3", "H1", "E1", "R-M15", "NR-M15-SCALE", "CE-M15-EMIT", "NR-M15-CPU", "VD-SPEC", "ALG-SUFFIXSPEC"],
  "branch": "main-io9rgj", "scripts": ["experiments/03a_generate.py", "experiments/03b_replay.py", "experiments/03c_speculative_loop.py", "experiments/03d_compare_models.py", "implementations/suffix_store.py"], "status": "done",
  "result_files": files("results/exp03_gen_SmolLM2-135M-Instruct.json.gz", "results/exp03b_replay_SmolLM2-135M-Instruct.json", "results/exp03c_loop_SmolLM2-135M-Instruct.json"), "machine": CLOUD,
  "outcome": "2.06 tokens per weight pass with own answers + context (95% CI 1.96-2.15), exact loop on 100/100 prompts; tokens/pass = 1.05 + 0.161 log10(store tokens); unverified emission never exact at useful coverage; cloud CPU wall-clock 1.02x (store) and 1.22x (context only). M20.7: 7 duplicated prompts, about 2.01 after removal [ESTIMATE, worker a1 reruns]. No level claimed.",
  "source": "MATHEMATICAL_RESULTS.md M15, M20.7", "cost": {"container_hours": 1.4, "basis": "store generation 4,788 s for 800 k tokens (BENCHMARKS.csv) + replay 363 s (result file); the loop runs are not timed in the text"}},
 {"id": "EXP-04", "title": "Count tier, shortlists, tiny cores with memory, two-level short-list head (WikiText-103)", "nodes": ["G3", "E3", "C1", "H4", "R-M13", "R-M14", "CE-M14-GATE", "R-M16", "R-M17", "R-M18E", "ALG-2LEVEL", "ALG-CACHEHEAD", "ALG-COUNTTAIL", "NR-M18D", "AN2", "AN6"],
  "branch": "main-io9rgj (+ workers w1-w4, w6, w9)", "status": "done", "machine": CLOUD,
  "scripts": ["experiments/04a_tokenize.py", "experiments/04b_ngram_scaling.py", "experiments/04c_shortlist.py", "experiments/04d_bpe8k.py", "experiments/04e_core_memory.py", "experiments/04g_escape_softmax.py", "experiments/04h_escape_cache.py", "experiments/04h_window_analysis.py", "experiments/04i_count_baselines.py", "experiments/04j_count_tail.py", "experiments/04j_index_scaling_fit.py"],
  "result_files": files("results/exp04a_*.json", "results/exp04b_*.json", "results/exp04c_*.json", "results/exp04e_*.json", "results/exp04g_*.json", "results/exp04h_*.json", "results/exp04j_*.json"),
  "parts": [
   {"id": "EXP-04b", "outcome": "Kneser-Ney order 5 on GPT-2 BPE: 8.82 -> 6.25 bits/token from 1 M to 117.9 M training tokens, 1.24 bits per decade, 46 bytes of index per token (M13; M20.10: 1.38 bits/byte).", "status": "done"},
   {"id": "EXP-04c", "outcome": "Pretrained models: argmax inside 64 n-gram successors on 86.6% of positions (135M), 95.7% at 1,024; count-tier gating not lossless at any threshold (M14).", "status": "done"},
   {"id": "EXP-04e", "outcome": "0.4 M-parameter core, 20 M tokens: hashed input / output memory -0.235 / -0.31 bit; the gain disappears after interpolation with the count tier (5.45-5.49 for all) (M16, M20.10).", "status": "done"},
   {"id": "EXP-04g", "outcome": "Two-level short-list head: 5.477 bits/token against 6.460 for the same core with a full softmax and 5.72 / 5.61 for the count tier (M17); core-size ablation 6.056 (no core) to 5.477 (2 layers), 5.485 (4 layers) (M18 e). Bengio et al. (2000) re-discovered; Level 1 withdrawn (M20).", "status": "done"},
   {"id": "EXP-04h", "outcome": "Context-cache head 5.304 / 5.306 (two seeds) against 5.477 / 5.482 (M18 g, worker w6).", "status": "done"},
   {"id": "EXP-04i / 04j", "outcome": "Count baselines on the index slices and the count tail: see workers w4 and w9.", "status": "done"}],
  "outcome": "A count index read through a short-list output layer makes a sub-million-parameter core 0.56-0.98 bit/token better than the same core with a plain softmax; about level with or slightly behind a plain mixture with the count model; the advantage shrinks with core size and index growth buys 0.44 bit per decade (M17, M18 a-g).",
  "source": "MATHEMATICAL_RESULTS.md M13, M14, M16, M17, M18, M20", "cost": {"container_hours": None, "basis": "parent-session runs are not timed in the documents; one two-level training run is 2,234 s (results/exp04g_esc64_prior.json curve)"}},
 {"id": "EXP-05", "title": "Single-thread CPU decoding of the tiny models", "nodes": ["E3", "R-M16-SPEED", "R-M17-SPEED", "ALG-INT8SCREEN", "AN4"],
  "branch": "main-io9rgj (+ w1, w2, w3, w9)", "status": "superseded", "machine": CLOUD,
  "scripts": ["experiments/05_cpu_inference.py", "experiments/05b_cpu_inference_escape.py", "experiments/05c_count_only_decode.py", "experiments/05d_cpu_inference_count_tail.py", "experiments/05d_ref_neural_tail.py", "experiments/05d_same_session.py", "experiments/05e_fast_engine_real_models.py"],
  "result_files": files("results/exp05_*.json", "results/exp05b_*.json", "results/exp05c_*.json", "results/exp05d_*.json", "results/exp05e_*.json"),
  "outcome": "SUPERSEDED as speed claims (M20.3): 3,688 -> 12,670 tok/s is a post-hoc shortlist with no loss defined; 1.38x / 3.07x divide by a figure from another process and model under contention (same-container figures: 1.45x exact, 2.85x head-only); '10,500 tok/s exact' was the best of 5 rounds of a partly contended run (median 9,672). The numbers remain as measurements of those runs; worker a1 re-measures in one process.",
  "source": "MATHEMATICAL_RESULTS.md M16, M17, M18(h), M20.3; AUDIT_SESSION2.md finding 3", "cost": {"container_hours": None, "basis": "minutes per timing run; not recorded"}},
 {"id": "EXP-06", "title": "TinyStories: tiny two-level model against the published dense models", "nodes": ["Q2", "E3", "R-M18I", "CE-M20-CONTAM", "CE-M20-VOCAB", "AN5"],
  "branch": "main-io9rgj-w7 (merged)", "status": "superseded", "machine": CLOUD,
  "scripts": ["experiments/06a_tinystories_data.py", "experiments/06b_tinystories_dense.py", "experiments/06c_tinystories_index_kn.py", "experiments/06d_tinystories_escape.py", "experiments/06e_tinystories_cpu_inference.py", "experiments/06f_tinystories_dense_engine.py", "experiments/06g_tinystories_table.py", "experiments/06h_tinystories_gpt2tok.py", "experiments/06a0_tinystories_dedup.py", "experiments/06_run_w7.sh", "experiments/06_run_w7_timing.sh", "experiments/setup_tinystories.sh"],
  "result_files": files("results/exp06_*.json", "results/exp06a0_*.json", "results/exp06h_*.json"),
  "outcome": "SUPERSEDED / UNVERIFIED (M20.1-2): measured on raw files in which 602 of the 1,891 evaluation stories occur verbatim in the train file; the 7.3x in multiply-adds is the published model's 50,257-token output layer. As measured: two-level 0.735 (0.701 at 40 M tokens) vs 0.783 bits/byte for TinyStories-1M. Clean re-run: worker p0; equal-vocabulary baselines: worker p4. Still valid: the de-duplication counts (06a0) and the GPT-2-compact vocabulary of 29,364 tokens (06h).",
  "source": "MATHEMATICAL_RESULTS.md M18(i), M20.1-2", "cost": {"container_hours": 4.0, "basis": "worker w7's session window, 22:00 to 01:57 UTC (git log)"}},
 {"id": "EXP-07", "title": "Faster exact single-thread engine", "nodes": ["ALG-INT8SCREEN", "A5"],
  "branch": "main-io9rgj-w8 (merged)", "status": "done", "machine": CLOUD,
  "scripts": ["experiments/07_engine_benchmark.py", "experiments/07b_kernel_variants.py", "implementations/tiny_infer_fast.py"],
  "result_files": files("results/exp07_*.json", "results/exp07b_*.json"),
  "outcome": "Same tokens as the reference engine on all 537,600 benchmark tokens, 50 tests; random-weight timings: d=128 L=2 head-only 69 -> 39 us/token, d=128 L=1 30 -> 16, d=64 L=1 14 -> 6.2, full softmax at d=128 273 -> 125 us. A speed-up over the project's own first engine, not an efficiency level (M20.3).",
  "source": "MATHEMATICAL_RESULTS.md M18(h), M20.3", "cost": {"container_hours": 2.1, "basis": "worker w8's session window, 22:00 to 00:04 UTC (git log)"}},
]

W1 = [
 ("w1", "d=128, 60 M tokens: full softmax vs two-level", ["E3", "R-M18B", "NR-M18B-MIX", "AN1", "AN4"], "done",
  ["experiments/04e_core_memory.py", "experiments/04g_escape_softmax.py", "experiments/05_cpu_inference.py", "experiments/05b_cpu_inference_escape.py", "experiments/w1_count_baseline_50pct.py", "experiments/w1_two_level_halves.py"],
  ["results/exp04e_w1_*.json", "results/exp04g_w1_*.json", "results/exp05_cpu_inference_w1_*.json", "results/exp05b_cpu_inference_w1_*.json", "results/w1_*.json", "results/worker_w1_notes.md"],
  "At 60 M tokens the two-level head is 0.56-0.64 bit better than the full softmax (5.334 / 5.258 vs 5.898) and 1.45x exact / 2.85x head-only faster in the same container, but 0.03-0.13 bit behind a plain mixture with the same count tier on identical positions (M18 b).", 4.5),
 ("w2", "Two-level head at d=256", ["E3", "NR-M18C"], "done",
  ["experiments/04g_escape_softmax.py", "experiments/05b_cpu_inference_escape.py", "experiments/w2_count_baseline.py"],
  ["results/exp04g_w2_*.json", "results/exp05b_cpu_inference_w2_*.json", "results/w2_*.json", "results/worker_w2_notes.md"],
  "d=256: two-level 5.384 bits/token (m=64), 5.368 (m=256); same-container d=128 control 5.489: quadrupling the core buys 0.105 bit and costs 2.9x in exact and 4.5x in head-only speed (M18 c).", 3.8),
 ("w3", "Full-softmax baselines at d=256", ["NR-M18C"], "done",
  ["experiments/04e_core_memory.py", "experiments/05_cpu_inference.py"],
  ["results/exp04e_w3_*.json", "results/exp05_cpu_inference_w3_*.json", "results/worker_w3_notes.md"],
  "d=256 full softmax 5.682 bits/token at 1,292 tok/s; restricting gradient data to half the corpus costs 0.006 bit; a post-hoc shortlist is worth at most 2.2x at this width (M18 c).", 2.5),
 ("w4", "Index-size scaling on WikiText-103", ["NR-M18D", "R-M18A", "G1", "V-M128"], "running",
  ["experiments/04g_escape_softmax.py", "experiments/04i_count_baselines.py", "experiments/04j_index_scaling_fit.py", "experiments/w4_queue.sh"],
  ["results/exp04g_w4_*.json", "results/w4_*.json", "results/worker_w4_notes.md"],
  "Sweep and seed 1 done and merged: index 3.4 M -> 107.8 M tokens gives the two-level model -0.444 bit per decade against -0.946 / -1.010 for Kneser-Ney order 4 / 5; seeds 0 and 1: 5.477 and 5.482 (M18 a, d). Seed 2 is on the worker's branch, not merged; the m=128 run was pending (RESUME.md).", 4.6),
 ("w5", "EXP-03 on SmolLM2-360M", ["A1", "A2", "R-M19", "VD-SPEC", "AN3"], "done",
  ["experiments/03a_generate.py", "experiments/03b_replay.py", "experiments/03c_speculative_loop.py", "experiments/03d_compare_models.py"],
  ["results/exp03*_SmolLM2-360M-Instruct*", "results/exp03d_compare_*.json", "results/worker_w5_notes.md"],
  "Every M15 finding replicates on SmolLM2-360M: 1.90 tokens per pass (95% CI 1.80-2.02), +0.150 per decade of store, exact loop on 100/100 prompts at k=16 and k=4; on the cloud CPU 0.88x with the store at k=16 (M19).", 2.9),
 ("w6", "Context cache in the short-list head", ["ALG-CACHEHEAD", "R-M18G", "G5"], "done",
  ["experiments/04h_escape_cache.py", "experiments/04h_window_analysis.py", "implementations/escape_cache_lm.py", "tests/test_escape_cache.py"],
  ["results/exp04h_*.json", "results/worker_w6_notes.md"],
  "Cache candidates + features: 5.321 bits/token; with a recent-token source 5.304 (seed 0) and 5.306 (seed 1) against 5.477 / 5.482; no decoding path or timing (M18 g).", 4.5),
 ("w7", "TinyStories against the published dense models", ["Q2", "R-M18I", "AN5"], "superseded",
  ["experiments/06a_tinystories_data.py", "experiments/06b_tinystories_dense.py", "experiments/06c_tinystories_index_kn.py", "experiments/06d_tinystories_escape.py", "experiments/06e_tinystories_cpu_inference.py", "experiments/06f_tinystories_dense_engine.py", "experiments/06g_tinystories_table.py", "implementations/tinystories_common.py"],
  ["results/exp06_*.json", "results/worker_w7_notes.md"],
  "SUPERSEDED (M20.1-2): on the raw files the two-level model scored 0.735 bits/byte against 0.783 for the published TinyStories-1M at 7.6-8.5x its bytes/s; 31.8% of the evaluation stories were verbatim in the train file and the speed factor is the published model's vocabulary. The extra d=256, 40 M-token run left only a step-0 curve in results/exp06_ts_esc64_prior_d256_40M.json.", 4.0),
 ("w8", "Faster exact engine", ["ALG-INT8SCREEN", "R-M18H", "A5"], "done",
  ["implementations/tiny_infer_fast.py", "experiments/07_engine_benchmark.py", "experiments/07b_kernel_variants.py", "tests/test_tiny_infer_fast.py"],
  ["results/exp07_*.json", "results/exp07b_*.json", "results/worker_w8_notes.md"],
  "Same tokens as the reference engine on 537,600 benchmark tokens, 50 tests; about 2x over the project's first engine; int8-screened exact vocabulary product 273 -> 125 us at d=128 (M18 h). RESUME.md: the session is blocked on a send_message approval; nothing is lost.", 2.1),
 ("w9", "Count-model tail", ["ALG-COUNTTAIL", "R-M18F"], "done",
  ["experiments/04j_count_tail.py", "experiments/05d_cpu_inference_count_tail.py", "experiments/05d_ref_neural_tail.py", "experiments/05d_same_session.py", "implementations/escape_tail_lm.py", "implementations/tiny_infer_tail.py", "tests/test_tail.py"],
  ["results/exp04j_*.json", "results/exp05d_*.json", "results/worker_w9_notes.md"],
  "Kneser-Ney bigram tail: +0.216 bit at m=64 (5.692 vs 5.477), exact greedy at head-only speed (12,081 vs 5,910 tok/s, same session); unigram tail +0.62 bit; the learned escape is worth 0.30 bit at equal tail (M18 f, M20.6).", 3.6),
]

# worker, question (RESUME.md swarm table), graph nodes, deadline, budget hours, brief
W2 = [
 ("p0", "CLEAN re-baseline of the TinyStories table on de-duplicated data + size of the contamination effect", ["Q2", "E3", "R-M18I"], "12:00 Dec 22", 9.5, "experiments/tasks/p0.md"),
 ("p1", "How far does much longer training (80 M, 240 M tokens) take the 0.40 M-parameter two-level model on TinyStories?", ["E3", "AN6"], "16:00 Dec 22", 13.5, None),
 ("p2", "Best head on TinyStories at fixed core and 40 M tokens: smoothed prior, context cache, context 256, m=128, combination, second seed", ["E3", "ALG-CACHEHEAD"], "16:00 Dec 22", 13.5, None),
 ("p3", "Memory-lean index build; index-size sweep 10 M-400 M tokens and order-5 index on TinyStories", ["G1", "G3", "NR-M18D"], "16:00 Dec 22", 13.5, None),
 ("p4", "Equal-vocabulary dense baselines (8,192 tokens, full softmax): d=128 L=2, d=64 L=8, d=128 L=8, long-trained, with timings", ["Q2", "AN6", "R-M18I"], "16:00 Dec 22", 13.5, None),
 ("p5", "Global trunk running once every K tokens + tiny local decoder", ["C5", "D2", "CI-TRUNK-SHORTLIST"], "18:00 Dec 22", 15.5, "experiments/tasks/p5.md"),
 ("p6", "Distillation from TinyStories-28M into the two-level model, in GPT-2-compact tokens", ["F1"], "18:00 Dec 22", 15.5, "experiments/tasks/p6.md"),
 ("p7", "Tiny model as a free draft model for lossless speed-up of TinyStories-28M/8M/3M", ["A1", "CI-TINY-DRAFTER"], "18:00 Dec 22", 15.5, "experiments/tasks/p7.md"),
 ("p8", "Speed/quality frontier of core sizes with the fast engine; count tail on TinyStories; same-session ratios to the published 1M/3M models", ["E3", "ALG-COUNTTAIL", "ALG-INT8SCREEN"], "16:00 Dec 22", 13.5, None),
 ("p9", "Multi-draft (tree) lossless speculation with free index drafts on SmolLM2-135M/360M", ["A1"], "14:00 Dec 22", 11.5, "experiments/tasks/p9.md"),
 ("p10", "Draft head reading the target's hidden state (EAGLE-style) + index drafts for SmolLM2-135M", ["A1"], "18:00 Dec 22", 15.5, "experiments/tasks/p10.md"),
 ("q1", "Two-exit model: run the core only where the counts are unsure", ["E1", "H4"], "20:00 Dec 22", 17.5, "experiments/tasks/q1.md"),
 ("q2", "Very large vocabulary (32k-512k, multi-word tokens) with short-list head and count tail", ["N5", "CI-BIGVOCAB-COUNTTAIL"], "20:00 Dec 22", 17.5, "experiments/tasks/q2.md"),
 ("q5", "Speculative pipelined decoding of one stream on 2-4 cores, exact output", ["X-PIPE"], "20:00 Dec 22", 17.5, "experiments/tasks/q5.md"),
 ("q6", "Learning by writing to the index instead of gradient steps: domain shift and new names", ["G4"], "18:00 Dec 22", 15.5, "experiments/tasks/q6.md"),
 ("q9", "Sample-quality audit: blind grading and strong-model likelihood of generated stories", ["Q2", "R-M18I"], "18:00 Dec 22", 15.5, "experiments/tasks/q9.md"),
 ("n1", "Lagged heavy lane (IDEAS_ROUND3 N1)", ["N1", "C5", "D2"], "08:00 Dec 23", 29.5, "experiments/tasks/n1.md"),
 ("n2", "Sparse-stream core vs dense at equal multiply-adds (N2)", ["N2"], "08:00 Dec 23", 29.5, "experiments/tasks/n2.md"),
 ("n3", "Neural-key successor index vs a non-neural control (N3)", ["N3"], "08:00 Dec 23", 29.5, "experiments/tasks/n3.md"),
 ("n4", "Teacher-compiled soft index (N4)", ["N4"], "08:00 Dec 23", 29.5, "experiments/tasks/n4.md"),
 ("n6", "Topic-paged index: working-set curve, RAM at matched bits (N6)", ["N6", "G1"], "20:00 Dec 22", 17.5, "experiments/tasks/n6.md"),
 ("n7", "Context-mixing head with no matrix product; the fast baseline at tiny-model quality (N7)", ["N7", "AN2"], "20:00 Dec 22", 17.5, "experiments/tasks/n7.md"),
 ("r1", "Prior-art sweep for all round-2 ideas, reading the papers", ["Q3"], "12:00 Dec 22", 9.5, "experiments/tasks/r1.md"),
 ("r2", "Laptop kit: one command for every pending target-hardware measurement", ["V-LAPTOP"], "12:00 Dec 22", 9.5, "experiments/tasks/r2.md"),
 ("a1", "Audit corrections: WikiText overlap mask and clean-token numbers, one-session like-for-like timings, Dolly prompt duplicates", ["AN1", "AN4", "R-M17", "R-M17-SPEED", "R-M15", "VD-SPEC"], "16:00 Dec 22", 13.5, "experiments/tasks/a1.md"),
]


def main():
    offline = "--offline" in sys.argv
    graph_ids = {n["id"] for n in json.load(open(os.path.join(ROOT, "research", "RESEARCH_GRAPH.json")))["nodes"]}
    entries = []
    for e in EXPS:
        entries.append(e)
    for w, task, nodes, status, scripts, res, outcome, hours in W1:
        entries.append({"id": w, "round": 1, "title": task, "nodes": nodes, "branch": "main-io9rgj-" + w, "scripts": scripts,
                        "status": status, "result_files": files(*res), "machine": CLOUD, "outcome": outcome,
                        "source": f"results/worker_{w}_notes.md; MATHEMATICAL_RESULTS.md M18 / M19 / M20",
                        "cost": dict(container_hours=hours, **SESSION), "origin": branch_state(w, offline)})
    for w, task, nodes, deadline, hours, brief in W2:
        entries.append({"id": w, "round": 3 if w[0] == "n" else 2, "title": task, "nodes": nodes + ["IMPL-" + w],
                        "branch": "main-io9rgj-" + w, "brief": brief or "given in the session prompt; summarised in research/RESUME.md (Swarm status)",
                        "scripts": [], "scripts_note": "new scripts live on the worker's branch until the parent merges it",
                        "status": "running", "deadline_utc": deadline, "result_files": [], "outcome": None,
                        "cost": {"container_hours": hours, "basis": "budget from the launch time stated in RESUME.md to the deadline; not measured use"},
                        "origin": branch_state(w, offline)})
    done = "--c1-done" in sys.argv
    entries.append({"id": "c1", "round": 2, "title": "Research controller, typed graph, experiment registry, lineage and the memory files required by RESEARCH_DIRECTIVE.md",
                    "nodes": ["IMPL-c1"], "branch": "main-io9rgj-c1", "brief": "experiments/tasks/c1.md",
                    "scripts": ["implementations/research_controller.py", "experiments/c1_build_graph.py", "experiments/c1_build_registry.py", "experiments/c1_build_lineage.py", "tests/test_research_controller.py"],
                    "status": "done" if done else "running", "deadline_utc": "10:00 Dec 22",
                    "result_files": [f for f in ["results/worker_c1_notes.md", "results/c1_select_output.txt"] if os.path.exists(os.path.join(ROOT, f))],
                    "outcome": ("No measurement. Typed graph of 140 nodes, executable controller with 29 tests, registry, lineage, frozen discovery folders and the three new memory files; see results/worker_c1_notes.md for the disagreements found between the documents." if done else None),
                    "cost": {"container_hours": 7.5, "basis": "budget from the brief's commit to the deadline; not measured use"}})
    for e in entries:
        for n in e["nodes"]:
            assert n in graph_ids, (e["id"], n)
        for f in e.get("scripts", []) + e.get("result_files", []):
            assert os.path.exists(os.path.join(ROOT, f)), (e["id"], f)
    reg = {"meta": {"created": "2026-12-22 (worker c1)", "generator": "experiments/c1_build_registry.py",
                    "status_values": ["done", "running", "superseded", "failed"],
                    "rules": "Outcomes are quoted from MATHEMATICAL_RESULTS.md (M12-M21) and the worker notes on main-io9rgj. 'superseded' = the experiment ran but M20 withdrew what was concluded from it. Nothing is reported from the branch of a running worker: the parent session checks numbers against result files before they enter the project memory (RESUME.md). `origin` records only where a branch stood when this file was generated.",
                    "nodes": "ids of research/RESEARCH_GRAPH.json",
                    "timings": "every timing in every entry except EXP-01 is a cloud CPU container, not the target laptop",
                    "ids_named_in_the_brief_without_a_task": {"ids": ["q3", "q4", "q7", "q8", "n5"], "note": "experiments/tasks/c1.md asks for entries q1-q9 and n1-n7; RESUME.md's swarm table and experiments/tasks/ contain only q1, q2, q5, q6, q9 and n1-n4, n6, n7. No task, branch or result exists for the others (N5 of IDEAS_ROUND3.md is covered in part by q2, N8 in part by q1, N9 is unassigned)."},
                    "no_failed_experiment": "No experiment is marked failed: failed attempts inside experiments (out-of-memory kills, the training-set leak of M17) are recorded in FAILED_APPROACHES.md and the worker notes."},
           "experiments": entries}
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(reg, f, indent=1, ensure_ascii=False)
        f.write("\n")
    by = {}
    for e in entries:
        by[e["status"]] = by.get(e["status"], 0) + 1
    print(f"{len(entries)} experiments -> {OUT}: {by}")


if __name__ == "__main__":
    main()
