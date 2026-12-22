#!/usr/bin/env python3
"""One-off migration of research/RESEARCH_GRAPH.json to the typed graph required by RESEARCH_DIRECTIVE.md
sections IV-V (worker c1, 2026-12-22), and creation of research/OPERATION_GRAPH.json.

  python3 experiments/c1_build_graph.py            # refuses to run once the graph is at schema version 2
  python3 experiments/c1_build_graph.py --force    # rebuild from research/archive/RESEARCH_GRAPH_v1.json

It rebuilds the graph FROM THE ARCHIVED v1 FILE, so anything recorded later with the controller's operations
(evaluate, reopen, ...) would be lost by --force: after the migration, edit the graph only through
implementations/research_controller.py.

Content rules followed here: every one of the 40 v1 nodes keeps all of its v1 fields verbatim (typed fields are
added beside them); every number in a new node is quoted from the file named in its evidence list; claims that
MATHEMATICAL_RESULTS.md M20 withdrew are recorded as withdrawn; p / impact / cost / information gain are priors
(judgments) and each carries its basis. The combined_invention nodes and the follow-up children are created
through the controller's own combine / expand operations so that those operations are exercised and logged.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import research_controller as rc  # noqa: E402

V1 = os.path.join(ROOT, "research", "archive", "RESEARCH_GRAPH_v1.json")
MR = "research/MATHEMATICAL_RESULTS.md"
IDEAS = "research/IDEAS_ROUND3.md"
AUDIT = "research/AUDIT_SESSION2.md"
FAILED = "research/FAILED_APPROACHES.md"
NEXT = "research/NEXT_ACTIONS.md"


SOURCE_DOCS = ("research/IDEAS_ROUND3.md", "research/NEXT_ACTIONS.md", "research/FAILED_APPROACHES.md", "research/RESUME.md",
               "research/RESEARCH_DIRECTIVE.md", "research/PRIOR_ART.md", "research/CURRENT_STATE.md")


def E(file, ref="", note="", kind=None):
    """Evidence entry. kind 'result' = a measurement, proof or audited statement; 'source' = the document in which
    the idea or task is stated (not evidence for or against it)."""
    assert os.path.exists(os.path.join(ROOT, file)), file
    if kind is None:
        kind = "source" if (file in SOURCE_DOCS or file.startswith("experiments/tasks/")) else "result"
    return {"file": file, "ref": ref, "note": note, "kind": kind}


def S(p, impact, cost, info, success, basis):
    return {"p": p, "impact": impact, "cost_hours": cost, "info_gain": info, "success": success, "basis": basis}


R135 = "results/exp03b_replay_SmolLM2-135M-Instruct.json"
R360 = "results/exp03b_replay_SmolLM2-360M-Instruct.json"
L135 = "results/exp03c_loop_SmolLM2-135M-Instruct.json"
W2_135 = "results/exp02_weight_redundancy_SmolLM2-135M-Instruct.json"
W2_360 = "results/exp02_weight_redundancy_SmolLM2-360M-Instruct.json"
SL135 = "results/exp04c_shortlist_SmolLM2-135M-Instruct_125690275.json"
G04 = "results/exp04g_esc64_prior.json"
HW = "results/hardware_calibration.json"
JB = "judgment of worker c1 from the node's v1 confidence label ('{}') and its stated experiment; not a measurement"

# ------------------------------------------------------------------ typed fields for the 40 v1 nodes
# id: (type, path, title, classification, stage, stage_note, evidence, bottleneck, selection, allocation, extras)
LEG = {
 "A1": ("hypothesis", "A", "Lossless speculation: tokens certified per weight pass", "reproduced discovery", 4,
        "Stages 1-4 have evidence (law M7, predictions, replay EXP-03b, exact loop EXP-03c). Stage 5 is open: the wall-clock baseline is plain greedy in the same framework on a cloud CPU; no tuned baseline and no target-hardware timing exist. Later stages with evidence: 7 (store size over 2.4 decades, two model sizes), 8 in the weak sense (the same code re-run on SmolLM2-360M by a separate worker session, M19), 9 (PRIOR_ART.md section 1).",
        [E(R135, "M15", "2.06 tokens per pass, own answers + context"), E(L135, "M15", "real loop exact on 100/100 prompts; cloud CPU 1.02x-1.22x"), E(R360, "M19", "1.90 tokens per pass on SmolLM2-360M"), E("results/worker_w5_notes.md", "M19")],
        ["QA"], S(0.5, 4, 2, 0.6, "wall-clock ratio >= 1.5x over plain greedy on the laptop GPU with exact output (NEXT_ACTIONS.md section 1.1 predicts ~1.75x if alpha <= 0.02 and ~1.4x at alpha ~ 0.1)", "judgment of worker c1 from NEXT_ACTIONS.md section 1.1; the GPU value of alpha is unmeasured"),
        "implementation_evaluation",
        {"resource": "laptop GPU", "audit_note": "M20.7: 7 of the 300 Dolly test prompts (2.7% of tokens) have a token-identical prompt with the identical answer in the store; the reviewer estimates 2.06 -> about 2.01 tokens per pass [ESTIMATE until worker a1's rerun]. No level is claimed: the only wall-clock numbers are 1.0-1.2x on a cloud CPU."}),
 "A2": ("hypothesis", "A", "Self-generated draft stores and their scaling with store size", "reproduced discovery", 4,
        "Stages 1-4 as A1; stage 7 (2.4 decades of store size) and the weak form of stage 8 (re-run on a second model, M19) have evidence.",
        [E(R135, "M15", "tokens/pass = 1.05 + 0.161 log10(store tokens)"), E(R360, "M19", "+0.150 tokens/pass per decade")],
        ["QA"], None, None,
        {"audit_note": "M20.10: the smallest store in the fit is 3,292 tokens (M15 says 3.6 k); M20.7 applies (duplicate prompts).", "reopen_if": "A workload with repetitive outputs (code edits, SQL, agents), where prior art reports 5x (FAILED_APPROACHES.md)"}),
 "A3": ("hypothesis", "A", "Provable layer skipping once the argmax is certain", "speculative insight", 2, "", [], ["QA"],
        S(0.05, 3, 8, 0.3, "a certified bound skips layers on a useful fraction of tokens", JB.format("low (expect vacuous bounds)")), "unconventional", {}),
 "A4": ("hypothesis", "A", "Entropy coding of weights to cut memory traffic", "experimental observation", 3,
        "The entropy was measured (EXP-02); decoder speed, on which the gain depends, was not.",
        [E(W2_135, "M12", "4-bit entropy 3.26 bits, 8-bit 6.45"), E(W2_360, "M12 replication", "4-bit entropy 3.34 bits")],
        ["QA"], S(0.3, 1, 8, 0.2, "an in-cache decoder faster than DRAM exists, making the <= 1.2-1.3x traffic gain real", JB.format("high that gain is <= 1.25x")), "existing_generalisation",
        {"reopen_if": "A decoder faster than DRAM is shown and 1.2x matters (FAILED_APPROACHES.md)"}),
 "A5": ("hypothesis", "A", "Exact vocabulary argmax without the full V*d product", "speculative insight", 2,
        "The node's own experiment (candidates surviving a norm bound on the SmolLM2 output layer) was not run. A related exact method exists for the tiny models: the int8-screened product of M18(h) (node ALG-INT8SCREEN).",
        [E("results/exp07_engine_benchmark.json", "M18(h)", "bears on it: an int8-screened full-vocabulary product with a proven bound returns the identical argmax")],
        ["QA"], S(0.4, 3, 12, 0.4, "the exact top-1 of a pretrained model's output layer is certified after scoring a small fraction of V", JB.format("medium")), "existing_generalisation", {}),
 "A6": ("hypothesis", "A", "Jacobi fixed-point decoding", "speculative insight", 2, "", [], ["QA"],
        S(0.1, 2, 6, 0.2, "fewer than k passes for k positions beyond what a draft source already gives", JB.format("high that A1 dominates")), "unconventional", {}),
 "B1": ("hypothesis", "B", "NULL: trained weights carry no exploitable redundancy beyond their marginal distribution", "experimental observation", 3,
        "Measured on two models of one family with the same script in the same session; no independent reproduction.",
        [E(W2_135, "M12"), E(W2_360, "M12 replication")], ["QB"], None, None,
        {"audit_note": "M12 was outside the scope of the audit (it covered M13-M19) and M20's list of what stands does not name it; CURRENT_STATE.md lists it as 'Measured on two models'."}),
 "B2": ("hypothesis", "B", "Weights regenerated from PRNG seeds", "speculative insight", 2, "Not run.",
        [E(W2_135, "M12", "bears on it: no structure beyond the marginal distribution was found")], ["QB"],
        S(0.03, 2, 6, 0.15, "below 2 bits/weight at usable accuracy", JB.format("low") + "; FAILED_APPROACHES.md predicts failure"), "unconventional",
        {"reopen_if": "A model with visible weight structure is found (FAILED_APPROACHES.md)"}),
 "B3": ("hypothesis", "B", "One shared block plus low-rank per-layer deltas (post hoc)", "experimental observation", 3, "",
        [E(W2_135, "M12", "adjacent-layer correlation |r| <= 0.017")], ["QB"], None, None,
        {"reopen_if": "Sharing is trained in from scratch (FAILED_APPROACHES.md)"}),
 "B4": ("hypothesis", "B", "Storage lower bound for the knowledge of a multi-TB model", "mathematical conjecture", 1,
        "An estimate (M10) resting on an empirical law, not a theorem.", [E(MR, "M10")], ["BN2"], None, None, {}),
 "B5": ("hypothesis", "B", "Tensor-train / Kronecker embeddings", "speculative insight", 2, "", [], ["QB"],
        S(0.3, 1.5, 12, 0.2, "embedding tables factor with no quality loss at the project's model sizes", JB.format("medium")), "unconventional", {}),
 "C1": ("hypothesis", "D", "Tiny in-cache core plus large sparsely-read hashed n-gram memory", "experimental observation", 5,
        "Stages 1-5 have evidence at 0.4 M-parameter cores and 20 M training tokens only (falsifier not triggered; baseline = dense core at equal FLOPs, and the count-tier interpolation that absorbs the gain). Nothing at useful scale.",
        [E("results/exp04e_d128L2_min18.json", "M16", "input memory 6.225 vs 6.460 bits/token"), E("results/exp04e_d128L2_mout18.json", "M16", "output memory 6.151"), E("results/exp04e_d128L2_dense.json", "M16", "after interpolation with the count tier all models are within 0.04 bit"), E("results/exp04g_esc64_prior_min18.json", "M17 variants", "hashed input memory on top of the index: 5.605 vs 5.477, worse")],
        ["BN2"], S(0.2, 6, 24, 0.6, "the memory gain survives interpolation with a count tier at larger, well-trained cores (NEXT_ACTIONS.md section 3)", "judgment of worker c1: at 20 M tokens the gain did not survive (D10); v1 confidence 'medium at 0.4M-parameter cores; unknown at useful scale'"),
        "existing_generalisation", {"resource": "laptop GPU", "audit_note": "M20.10: the input-memory gain is 0.235 bit (M16 says 0.24)."}),
 "C2": ("hypothesis", "C", "Product-quantised lookups instead of matrix products", "speculative insight", 2, "", [], ["BN1"],
        S(0.2, 5, 6, 0.4, "the synthetic test (PQ error vs number of codebooks on real activations) shows usable error at 10x fewer operations", JB.format("low-medium")), "unconventional", {}),
 "C3": ("hypothesis", "C", "Tree-routed feed-forward layers", "speculative insight", 2, "", [], ["BN1"],
        S(0.08, 4, 48, 0.3, "log-time MLP at small loss on a generative LM", JB.format("low")), "unconventional", {}),
 "C4": ("hypothesis", "C", "Constant-state recurrent core at the 1-5 M parameter scale", "speculative insight", 2, "", [], ["BN1"],
        S(0.3, 4, 24, 0.4, "equal quality to the attention core at lower per-token cost when the index supplies local context", JB.format("medium")), "unconventional", {}),
 "C5": ("hypothesis", "C", "Large model once per K tokens plus a tiny per-token decoder", "speculative insight", 2,
        "No result yet (worker p5 is running; N1 is the lagged variant).", [], ["BN3"],
        S(0.3, 7, 16, 0.7, "a trunk + local-decoder model reaches the published TinyStories-3M quality at >= 10x its bytes/s (the question of experiments/tasks/p5.md)", "judgment of worker c1; IDEAS_ROUND3.md gives 30% for >= 2x to the lagged variant N1, which 'sharpens existing node C5'"),
        "unconventional", {}),
 "C6": ("hypothesis", "C", "Binary hypervector algebra as a language model", "speculative insight", 2, "", [], ["BN1"],
        S(0.05, 4, 24, 0.2, "language-model quality near a neural model of equal cost", JB.format("low")), "unconventional", {}),
 "D1": ("proposition", "none", "Parallel sampling identity (conditional total correlation)", "proven mathematical result", 1,
        "An identity (M8); stages beyond formulation do not apply.", [E(MR, "M8")], [], None, None, {}),
 "D2": ("hypothesis", "C", "Small autoregressive head emitting k tokens from one trunk state", "speculative insight", 2, "Covered conceptually by C5; no experiment of its own.", [], ["BN3"],
        S(0.3, 6, 24, 0.5, "trunk cost amortised over k tokens with graceful loss", JB.format("medium")), "unconventional", {}),
 "D3": ("hypothesis", "A", "Unverified emission of deterministic runs from memory", "experimental observation", 3, "",
        [E(R135, "M15", "order >= 16 and unanimous: 4.5% of tokens at 97.1% precision"), E(R360, "M19 / worker_w5_notes.md", "239/239 correct at 1.0% coverage")], ["QA"], None, None,
        {"reopen_if": "Never as an exact method; usable only as a draft (FAILED_APPROACHES.md)"}),
 "D4": ("hypothesis", "C", "Plan expanded in parallel segments", "speculative insight", 2, "", [], ["BN3"],
        S(0.2, 4, 36, 0.3, "near-linear speed-up in segments without loss of coherence", JB.format("medium")), "unconventional", {}),
 "E1": ("hypothesis", "C", "Compute in proportion to surprisal (skip the heavy model where a cheap predictor suffices)", "experimental observation", 3,
        "The post-hoc form on pretrained models was measured and does not work (M14 gating, M15 decision fraction). The trained-in form (two-exit model, worker q1) has no result yet.",
        [E(R135, "M15", "the model must still be consulted on 48.6% of tokens"), E(SL135, "M14", "count-tier confidence agrees with the model only 59% of the time at its confident 18.9% of positions")],
        ["BN1"], S(0.3, 5, 18, 0.6, "a trained-in gate skips the core on a large fraction of tokens at <= 0.01 bits/byte loss (experiments/tasks/q1.md)", "judgment of worker c1; the post-hoc form was refuted (H4), v1 confidence 'medium'"),
        "unconventional", {}),
 "E2": ("hypothesis", "B", "Skip MLP rows predicted inactive", "speculative insight", 2, "", [], ["QB"],
        S(0.25, 3, 16, 0.3, "3-6x less MLP traffic at small loss on a SiLU/GELU model", JB.format("medium")), "unconventional", {}),
 "E3": ("hypothesis", "C", "Vocabulary softmax restricted to candidates proposed by memory (short list)", "experimental observation", 5,
        "Stages 1-5 have evidence for the trained-in two-level form on tiny cores: quality against the same core with a full softmax, against the count tier and against a plain mixture on identical positions (M17, M18 b). Stage 6 is not clean: many variants were compared on the test split (M20.9) and the WikiText test set shares verbatim passages with train (M20.5). Evidence also exists for stage 7 (index size, core size, training tokens: M18 b-e) and stage 9 (PRIOR_ART.md 10b: Bengio et al. 2000).",
        [E(SL135, "M14", "pretrained models: argmax inside 64 successors 86.6%"), E(G04, "M17", "5.477 bits/token vs 6.460 for the same core with a full softmax"), E("results/exp04g_w1_esc64_d128L2_60M.json", "M18(b)", "5.334 at 60 M tokens"), E("results/w1_two_level_halves_w1_esc64_d128L2_60M.json", "M18(b)", "identical positions: 5.474 vs mixtures 5.442 / 5.387"), E("results/exp04g_w2_esc64_d256L2.json", "M18(c)", "d=256: 5.384"), E("results/w4_index_scaling.json", "M18(d)", "-0.444 bit per decade of index")],
        ["BN1"], S(0.35, 5, 14, 0.8, "Level 1 is re-earned under both conditions of M20: (a) same-process interleaved median timing against a full-softmax model of the same dense core at equal vocabulary, (b) the clean TinyStories comparison against equal-vocabulary dense baselines", "judgment of worker c1: the only same-container exact ratio so far is 1.45x (below 2x); the analytic gap to a 1M-style 8k-vocabulary core is 1.8x (M20.2)"),
        "existing_generalisation",
        {"audit_note": "M20: the Level-1 statements built on this node (M16, M17, M18 i, D9, D11, D16) are WITHDRAWN. The v1 results text of this node predates the audit: 'equals interpolation ... (5.334 vs 5.331)' holds for the order-4 tier only, on identical positions the head is 0.03-0.13 bit BEHIND a plain mixture (M20.4); '1.38x / 3.07x' are not like-for-like, the same-container figures are 1.45x exact and 2.85x head-only (M20.3); 'beats the published 1M model at 7.6-10x its speed' is UNVERIFIED (contaminated evaluation set, vocabulary factor; M20.1-2). Not a new idea: Bengio, Ducharme and Vincent (2000)."}),
 "E4": ("hypothesis", "B", "Greedy token already decided at an intermediate layer", "speculative insight", 2, "", [], ["QB"],
        S(0.4, 2, 4, 0.3, "a large fraction of tokens have their final argmax at mid-depth on SmolLM2 (measurement only; not exact)", JB.format("medium")), "unconventional", {}),
 "E5": ("hypothesis", "D", "Attention over very long contexts replaced by index lookups", "speculative insight", 2, "", [], ["BN2"],
        S(0.2, 5, 48, 0.4, "long-context quality kept at O(log T) lookups per token", JB.format("medium")), "unconventional", {}),
 "F1": ("hypothesis", "B", "Distil a large model into core + memory", "speculative insight", 2, "No result yet (worker p6 is running).", [], ["BN3", "QB"],
        S(0.35, 5, 16, 0.6, "distillation moves the tiny two-level model toward the published 3M model's bits/byte at equal training tokens (experiments/tasks/p6.md)", JB.format("low-medium")), "existing_generalisation", {}),
 "F2": ("hypothesis", "B", "Regular behaviour compiled into explicit programs", "speculative insight", 2, "", [], ["QB"],
        S(0.3, 2, 24, 0.2, "rule-covered tokens emitted at near-zero cost on structured output", JB.format("medium for code/JSON only")), "unconventional", {}),
 "F3": ("hypothesis", "D", "Facts and skills separate: small core for skills, memory for facts", "speculative insight", 2,
        "Not tested directly. The one bearing measurement (M16) is against it at the 0.4 M-core scale: hashed memory and the count tier are substitutes.",
        [E("results/exp04e_d128L2_dense.json", "M16", "bears on it: memory gain vanishes when the count tier is present")], ["BN2"],
        S(0.1, 8, 48, 0.7, "in a core-size x memory-size grid the loss decomposes: d loss / d core-size is small at large memory", JB.format("low") + "; NEXT_ACTIONS.md section 3 says the grid needs the GPU"), "unconventional", {"resource": "laptop GPU"}),
 "G1": ("hypothesis", "D", "TB-scale parameters on SSD, paged sparsely at interactive rates", "speculative insight", 2,
        "Not run. Only the budgets (M0, M4, M21) and the index-size law (M18 d) bear on it.",
        [E(HW, "M0", "SSD random 4 KiB reads: 8.6e3 /s at queue depth 1, >= 4.9e4 /s in parallel"), E("results/w4_index_scaling.json", "M18(d)", "bears on it: 0.44 bit/token per decade of index")], ["BN2"],
        S(0.4, 5, 12, 0.5, "a disk-resident index is read within the per-token budget of M21 (about one page per token, requested >= 6 tokens ahead) without losing its benefit", JB.format("medium") + "; the v1 text is written for 10,000 tok/s, M21 governs now"), "existing_generalisation", {}),
 "G2": ("proposition", "D", "RAM-resident memory budget per token", "proven mathematical result", 1,
        "Arithmetic from the measured constants M0; stages beyond formulation do not apply.",
        [E(HW, "M0", "3.2e7 random DRAM reads/s"), E(MR, "M5, M21", "3,200 reads per token at 10,000 tok/s; 636 at 50,000 tok/s")], ["BN2"], None, None,
        {"audit_note": "The v1 text is stated for 10,000 tok/s. At the directive's 50,000 tok/s the budget is 636 reads per token and 1.9e-5 of a 24 GB memory (M21)."}),
 "G3": ("hypothesis", "D", "Count-based n-gram tier next to a neural core", "experimental observation", 5,
        "Stages 1-5 have evidence at small scale; stage 7 evidence: corpus size over 2.07 decades (M13) and index size over 1.5 decades (M18 d).",
        [E("results/exp04b_ngram_scaling_gpt2.json", "M13", "6.25 bits/token at 117.9 M tokens; 1.24 bits per decade"), E("results/exp04e_d128L2_dense.json", "M16", "interpolation 5.487 on the second half of test"), E("results/exp04g_count_baseline.json", "M17", "5.72 / 5.61 on the 80% index")],
        ["BN2"], None, None, {"audit_note": "M20: M13 stands (all 25 table cells reproduced by the reviewer); M20.10: Kneser-Ney order 5 on GPT-2 BPE is 1.38 bits/byte (M13 says 1.37)."}),
 "G4": ("hypothesis", "D", "Learning by writing to memory instead of gradient descent", "speculative insight", 2, "No result yet (worker q6 is running).", [], ["BN2"],
        S(0.5, 4, 16, 0.5, "adding text to the index gives a substantial fraction of the fine-tuning gain at a small fraction of its cost (experiments/tasks/q6.md)", JB.format("medium")), "unconventional", {}),
 "G5": ("hypothesis", "D", "The context itself indexed: long contexts at O(log T) per token", "speculative insight", 2,
        "Not run. The 128-token window cache of M18(g) bears on the short-context end only.",
        [E("results/exp04h_window_analysis.json", "M18(g)", "bears on it: the index list misses the true token on 23.6% of positions; on 5.0% that token occurs earlier in the 128-token window")], ["BN2"],
        S(0.3, 4, 24, 0.4, "an online suffix index over a long context supplies candidates that keep improving with context length", JB.format("medium")), "existing_generalisation", {}),
 "H1": ("hypothesis", "A", "Generated text is decision-sparse", "experimental observation", 3, "", [E(R135, "M15", "decision fraction 0.486 with the best store"), E(R360, "M19", "0.526")], ["QA"], None, None,
        {"reopen_if": "Much larger stores on repetitive workloads (FAILED_APPROACHES.md)"}),
 "H2": ("hypothesis", "A", "Hidden-state memoisation across contexts", "speculative insight", 1, "Analytical only; merged into E1/A1 in v1.", [], ["QA"],
        S(0.05, 4, 12, 0.2, "a validity certificate cheaper than the forward pass exists", JB.format("low")), "unconventional", {}),
 "H3": ("hypothesis", "C", "Fixed random reservoir with a trained readout", "speculative insight", 2, "", [], ["BN1"],
        S(0.05, 3, 8, 0.2, "approaches trained-RNN quality per parameter", JB.format("low")), "unconventional", {}),
 "H4": ("hypothesis", "C", "Upper tiers run asynchronously, only on prediction error", "experimental observation", 3,
        "Refuted in its post-hoc form on a pretrained model.", [E(SL135, "M14", "gating table: 59% agreement at the count tier's confident 18.9% of positions")], ["BN3"], None, None,
        {"reopen_if": "A core trained on the count tier's residual (FAILED_APPROACHES.md)"}),
 "H5": ("hypothesis", "B", "Partial evaluation of a model with respect to a fixed context", "speculative insight", 2, "", [], ["QB"],
        S(0.1, 3, 24, 0.25, "a fixed system prompt or domain leaves a materially smaller residual network", JB.format("low")), "unconventional", {}),
 "H6": ("hypothesis", "A", "A certificate for a drafted token cheaper than the forward pass", "mathematical conjecture", 1,
        "Closed analytically; the impossibility is a working assumption, not a theorem (M3 consequence 2).", [E(MR, "M3 consequence 2")], ["QA"], None, None,
        {"reopen_if": "A sub-linear certificate for dense networks appears (FAILED_APPROACHES.md)"}),
}


def legacy_nodes(v1):
    out = []
    for n in v1["nodes"]:
        t, path, title, cls, stage, snote, ev, bott, sel, alloc, extra = LEG[n["id"]]
        m = dict(n)                                   # every v1 field kept verbatim
        m.update({"type": t, "path": path, "title": title, "summary": n["hypothesis"],
                  "predictions": ["Expected advantage: " + n["advantage"],
                                  "Predicted failure conditions: " + n["failure_conditions"]],
                  "evidence": ev, "classification": cls, "stage": stage, "stage_note": snote, "bottleneck": bott})
        if sel:
            m["selection"] = sel
            m["allocation"] = alloc
        m.update(extra)
        out.append(m)
    return out


def N(i, type_, path, title, summary, status, cls, stage, evidence, **kw):
    n = {"id": i, "type": type_, "path": path, "title": title, "summary": summary,
         "assumptions": kw.pop("assumptions", ""), "predictions": kw.pop("predictions", []), "evidence": evidence,
         "status": status, "classification": cls, "stage": stage}
    n.update(kw)
    return n


def new_nodes():
    o = []
    # ---------------- questions
    o.append(N("Q1", "question", "none", "Can 50,000 useful tokens/s of general-purpose quality run on the target laptop?",
               "The directive's target (RESEARCH_DIRECTIVE.md section II): 20 microseconds per useful token, single user, offline. M21 reduces it to three deficits (BN1-BN3) and one bound on Path A.",
               "open", "none", 0, [E("research/RESEARCH_DIRECTIVE.md", "II, XI"), E(MR, "M21")],
               assumptions="Hardware constants M0 of the reference laptop.",
               predictions=["Reachable only by a per-token core of about 0.2 M parameters on the CPU, or by a GPU architecture emitting >= 4-20 tokens per call with <= 1.8e7 parameters of dense work per token (M21, CURRENT_STATE.md)."]))
    o.append(N("Q2", "question", "none", "Was the reported ~8x on small models a constant factor, a scaling relation, or an artefact?",
               "Directive sections XII and XIV ask for an independent review of the approximate 8x result (tiny two-level model vs the published TinyStories-1M model). The audit (M20.1-2) found the evaluation set contaminated and the speed factor to be the published model's 50,257-token vocabulary. The clean re-run (p0) and equal-vocabulary baselines (p4) are in progress.",
               "open", "none", 0, [E(AUDIT, "findings 1-2"), E(MR, "M20.1-2, M18(i)")],
               predictions=["Against a 1M-style core with an 8,192-token output the analytic gap is 1.8x at unknown quality (M20.2)."]))
    o.append(N("Q3", "question", "none", "Which of the project's results and running ideas are new relative to published work?",
               "The directive (XIII, XV) requires usefulness and novelty to be reported separately. The two-level head turned out to be Bengio et al.'s short list (PRIOR_ART.md 10b); the references of IDEAS_ROUND3.md are search snippets only.",
               "open", "none", 0, [E("research/PRIOR_ART.md", "10, 10b"), E(IDEAS, "prior-art limits")]))
    o.append(N("QA", "question", "A", "How far can exact execution of existing models go on this hardware?",
               "M21 consequence 1: Path A cannot reach the target on this hardware by any batching or speculation (the arithmetic alone is 7.6x to 5.6e6 x over the GPU budget for 1.35e8-1e14 parameters); it remains worth pursuing for factors of 2-10 on real models.",
               "open", "none", 0, [E(MR, "M3, M21")]))
    o.append(N("QB", "question", "B", "What does transforming an existing model's representation buy beyond quantisation?",
               "M12: post-hoc compression of weights as numbers is worth roughly 1.2-1.3x on memory traffic (two models of one family). Path B candidates must therefore change what is computed, not re-encode the same weights.",
               "open", "none", 0, [E(MR, "M12"), E(W2_135, "M12")]))
    # ---------------- propositions (bounds)
    o.append(N("P-M3", "proposition", "none", "Largest dense model at 10,000 tok/s on the laptop (M3; discovery D1)",
               "No scheme that gives every emitted token a full dense pass through more than ~9e7 parameters reaches 10,000 tok/s on this machine; the CPU single-stream limit is ~1.35e6 parameters. Conditional part: exact acceleration of a larger model cannot reach it, given that certifying a token requires evaluating the network (H6).",
               "stands", "proven mathematical result", 1, [E(MR, "M3"), E(HW, "M0")], assumptions="Measured constants M0; consequence 2 assumes no cheaper certificate (H6: a working assumption, not a theorem)."))
    o.append(N("P-M4", "proposition", "D", "Multi-terabyte models: dense evaluation impossible, sparse access forced (M4; discovery D2)",
               "A dense 2 TB model costs >= 1,504 s per token here; a multi-TB parameter set is usable only if each token touches <= 1e-5 of it (at 10 tok/s) through address-then-read structures; a dependent chain of SSD reads costs 116 microseconds per hop.",
               "stands", "proven mathematical result", 1, [E(MR, "M4"), E(HW, "M0")], assumptions="Measured constants M0."))
    o.append(N("P-M9", "proposition", "C", "Output-layer arithmetic (M9; discovery D3)",
               "A full softmax costs V*d multiply-adds (V = 50,257, d = 256: 12.9 M, nearly five times the one-stream CPU budget of M3); a shortlist of m candidates costs m*d. Greedy decoding is unchanged iff the argmax is inside the shortlist.",
               "stands", "proven mathematical result", 1, [E(MR, "M9")]))
    o.append(N("P-M7", "proposition", "A", "Lossless speculation law (M7)",
               "S = E[L + 1] / (1 + alpha k + c_d/c_0); with independent acceptance p, S -> 1/(1 - p): lossless 10x needs p >= 0.9. S can never exceed the compute bound of M3.",
               "stands", "proven mathematical result", 1, [E(MR, "M7")], assumptions="Verification cost c(k) = c0 (1 + alpha k); greedy decoding."))
    o.append(N("P-M21", "proposition", "none", "Budgets at 50,000 tok/s on the target laptop (M21)",
               "At 20 microseconds per token: GPU 35.7 MFLOP (a dense pass through <= 17.8 M parameters per emitted token, however batched) and >= 4.2 tokens per synchronous GPU call; one CPU thread 0.55 MFLOP (<= 0.27 M parameters); 636 random DRAM reads; about one SSD page, requested >= 6 tokens ahead. Dense use of 1e11-1e14 parameters is 5,600x to 5.6e6 x over the GPU arithmetic budget.",
               "stands", "proven mathematical result", 1, [E(MR, "M21"), E(HW, "M0")],
               assumptions="Measured constants M0 (laptop); the energy row is an estimate; consequence 4 uses cloud CPU timings.",
               predictions=["Path A cannot reach the target on this hardware (consequence 1).", "The GPU is usable only by architectures emitting >= 4, realistically 20-100, tokens per call (consequence 3)."]))
    # ---------------- bottlenecks = the three deficits of M21 (consequence 5)
    o.append(N("BN1", "bottleneck", "C", "Deficit (i): quality per multiply-add of the per-token core",
               "The 20-microsecond budget is met on one CPU thread only by cores of about 0.2 M parameters or less (M21 consequence 4, cloud CPU timings); models that fast are far below a useful assistant (1.3-1.6 bits/byte on WikiText against 0.98 for SmolLM2-135M, CURRENT_STATE.md). Candidates named by M21: sparse-stream cores (n2), gated computation (q1), context mixing (n7), large vocabulary (q2).",
               "open", "proven mathematical result", 1, [E(MR, "M21 consequence 5(i)"), E("research/CURRENT_STATE.md", "Objectives")],
               assumptions="Assumes the per-token work is a dense core whose cost grows as d^2 while the short-list head grows as d (M18 c)."))
    o.append(N("BN2", "bottleneck", "D", "Deficit (ii): quality per byte read of a memory touched at <= 1e-5 per token",
               "A model with 1e11-1e14 stored parameters meets the budget only if each token touches ~3e-8 (1 TB) to ~3e-10 (100 TB) of them from disk and ~2e-5 of RAM. The only such memory measured (count index) costs ~3-10 reads per token but its knowledge is worth only 0.44-1.0 bit per decade of size (M13, M18 d). Candidates named by M21: index scaling (p3), neural keys (n3), topic paging (n6), soft index (n4), writing to memory (q6).",
               "open", "proven mathematical result", 1, [E(MR, "M21 consequences 2 and 5(ii)"), E("results/w4_index_scaling.json", "M18(d)")],
               assumptions="Assumes n-gram-keyed (literal surface form) addressing."))
    o.append(N("BN3", "bottleneck", "C", "Deficit (iii): heavy computation amortised over many tokens or moved off the critical path",
               "The GPU is usable at 50,000 tok/s only by architectures that emit many tokens per call or keep a heavy network off the per-token critical path; its ceiling is a ~1.8e7-parameter dense-equivalent per token. Candidates named by M21: trunk (p5), lagged heavy lane (n1), distillation (p6).",
               "open", "proven mathematical result", 1, [E(MR, "M21 consequences 3 and 5(iii)")],
               assumptions="Assumes semantics change more slowly than tokens, so that state computed K tokens ago is still useful."))
    # ---------------- algorithms (the population of working mechanisms)
    o.append(N("ALG-2LEVEL", "algorithm", "C", "Two-level output layer with the n-gram successor short list as its head",
               "Head = softmax over m successor candidates of the context plus an escape unit, count prior of 5 learned scalars; tail = softmax over the rest. A proper distribution; exact greedy decoding needs the tail only when P(best candidate) < P(ESC) [PROVEN, M17]. Implementation frozen in discoveries/two_level_shortlist_head/.",
               "stands_with_correction", "experimental observation", 5, [E("implementations/escape_lm.py", "M17"), E("experiments/04g_escape_softmax.py", "M17"), E(G04, "M17", "5.477 bits/token, top-1 34.2%"), E("tests/test_tiny_infer.py", "M17", "engine reproduces PyTorch")],
               stage_note="As E3: quality comparisons through stage 5; held-out evaluation not clean (M20.5, M20.9); prior art checked (Bengio et al. 2000: not a new idea).",
               audit_note="M20: bits/token stand subject to the WikiText overlap (M20.5); every Level-1 statement is withdrawn; speed ratios await worker a1's one-process timing.",
               assumptions="An n-gram index disjoint from the gradient data (the leak of M17); in-domain text; tiny core."))
    o.append(N("ALG-COUNTTAIL", "algorithm", "C", "Count-model (Kneser-Ney bigram) tail: no vocabulary-sized product anywhere",
               "Replacing the neural tail by a Kneser-Ney bigram renormalised outside the list costs 0.216 bit at m = 64 (5.692 vs 5.477) and 0.16 bit at m = 256; exact greedy decoding then runs at head-only speed (12,081 vs 5,910 tok/s in one session, cloud CPU).",
               "stands_with_correction", "experimental observation", 5, [E("implementations/escape_tail_lm.py", "M18(f)"), E("results/exp04j_tail_bi64.json", "M18(f)", "5.692 bits/token"), E("results/exp05d_same_session.json", "M18(f)", "2.04x best / 2.01x median over the neural tail, same session")],
               audit_note="M20.6: the learned escape is worth 0.30 bit over the fixed list mass at equal tail (not 0.51), and that arm is mis-specified as a test of Bengio's form. One seed. Follows Bengio et al. (2000), who used the trigram for out-of-list words."))
    o.append(N("ALG-CACHEHEAD", "algorithm", "C", "Context-cache candidates and features in the short-list head",
               "Up to 16 of the 64 slots filled from the 128-token window plus cache features (9 new scalars): 5.321 bits/token; with a recent-token source 5.304 (seed 0) and 5.306 (seed 1) against 5.477 / 5.482. No decoding path or timing exists.",
               "stands", "experimental observation", 5, [E("implementations/escape_cache_lm.py", "M18(g)"), E("results/exp04h_c16_feats_recent.json", "M18(g)", "5.304"), E("results/exp04h_c16_feats_recent_seed1.json", "M18(g)", "5.306"), E("tests/test_escape_cache.py", "M18(g)")],
               audit_note="M20: the four cache-head numbers match the result files; WikiText overlap caveat M20.5 applies. Prior art: neural cache / pointer (PRIOR_ART.md, DISCOVERIES.md note for D14)."))
    o.append(N("ALG-INT8SCREEN", "algorithm", "A", "Faster exact engine with an int8-screened full-vocabulary product",
               "tiny_infer_fast.py: no allocation per token, column-form products, bucket-directory lookups, and an int8-screened vocabulary product with a proven error bound whose selected token is bit-identical to the float32 product's. Same tokens as the reference engine on all 537,600 benchmark tokens; 50 new tests.",
               "stands", "verified engineering improvement", 5, [E("implementations/tiny_infer_fast.py", "M18(h)"), E("tests/test_tiny_infer_fast.py", "M18(h)"), E("results/exp07_engine_benchmark.json", "M18(h)"), E("results/exp05e_fast_engine_real_models.json", "M18(h)", "trained models, both engines, identical tokens")],
               stage_note="The improvement is over the project's own first engine (M20.3), on cloud CPUs only.",
               audit_note="M20: 'the exactness and relative speed of the faster engine' stand; a speed-up over the project's own first engine is not an efficiency level; '10,500 tok/s exact' was the best of 5 rounds of a partly contended run (median 9,672)."))
    o.append(N("ALG-SUFFIXSPEC", "algorithm", "A", "Lossless speculative loop with free suffix-store drafts",
               "Drafts from a suffix store of the model's own earlier answers plus the running context, verified in one pass; output identical to plain greedy (0 of 100 prompts differ on both models). Implementation frozen in discoveries/lossless_suffix_speculation/.",
               "stands_with_correction", "reproduced discovery", 4, [E("implementations/suffix_store.py", "M15"), E("experiments/03c_speculative_loop.py", "M15"), E(L135, "M15"), E("results/exp03c_loop_SmolLM2-360M-Instruct_k16.json", "M19"), E("tests/test_suffix_store.py", "M15")],
               audit_note="M20.7 (duplicate prompts): about 2.01 instead of 2.06 tokens per pass by the reviewer's estimate, pending worker a1."))
    # ---------------- results M12-M19 with their M20 status
    o.append(N("R-M12", "negative_result", "B", "M12: trained weights carry little redundancy beyond their marginal distribution",
               "SmolLM2-135M: entropy after 4-bit quantisation 3.26 bits (19% saving), 8-bit 6.45; fp16 zstd 12.3 of 16 bits; 88% of rank for 99% of energy; adjacent-layer |r| <= 0.017. SmolLM2-360M: 3.34 bits, 12.28 bits, 88%, |r| <= 0.017. Post-hoc re-encoding is worth ~1.2-1.3x on memory traffic [ESTIMATE].",
               "stands", "experimental observation", 3, [E(W2_135, "M12"), E(W2_360, "M12 replication")],
               audit_note="Outside the audit's scope (M13-M19); not named in M20's list of what stands; CURRENT_STATE.md: 'Measured on two models'."))
    o.append(N("R-M13", "result", "D", "M13: count n-gram tier, quality against corpus size",
               "Kneser-Ney order 5 on WikiText-103 (GPT-2 BPE): 8.82 bits/token at 1 M training tokens to 6.25 at 117.9 M; about 1.24 bits per decade, no saturation at 1e8 tokens; 46 bytes of index per training token; ~10 random reads per query.",
               "stands_with_correction", "experimental observation", 3, [E("results/exp04b_ngram_scaling_gpt2.json", "M13")],
               stage_note="A measurement of a baseline tier, not a candidate method: stages 1-3 in order. The scaling relation itself (stage 7 evidence) was measured over 2.07 decades.",
               audit_note="M20: stands; all 25 table cells reproduced by the reviewer. M20.10: 1.38 bits/byte, not 1.37."))
    o.append(N("R-M14", "negative_result", "B", "M14: n-gram successor lists do not contain a pretrained model's argmax often enough",
               "Order-4 successor lists (125.7 M tokens): SmolLM2-135M's argmax is inside 64 candidates on 86.6% of positions, 95.7% at 1,024 (360M: 85.7% / 95.4%); +4.8 points per decade of index. Restricting the softmax changes 13% of greedy decisions at m = 64.",
               "stands_with_correction", "experimental observation", 3, [E(SL135, "M14"), E("results/exp04c_shortlist_SmolLM2-360M-Instruct_125690275.json", "M14")],
               audit_note="M20: stands (every cell reproduced). M20.10: the recall-vs-index-size series mixes 19,996- and 49,996-position runs."))
    o.append(N("CE-M14-GATE", "counterexample", "B", "M14 gating table: count-tier confidence does not identify where the model can be skipped",
               "Where the n-gram tier is confident (context >= 3 tokens, top share >= 0.8; 18.9% of positions) its first candidate equals the 135M model's argmax only 59% of the time, although it is right about the actual next token 75% of the time against 63% for the model.",
               "stands", "experimental observation", 3, [E(SL135, "M14")], audit_note="M20: the gating figures (18.9%, 59%, 75% vs 63%) reproduced."))
    o.append(N("R-M15", "result", "A", "M15: lossless speculation with free suffix-store drafts certifies about 2 tokens per weight pass",
               "SmolLM2-135M, 300 Dolly test prompts, k = 16: own answers + context 2.06 tokens per pass (95% CI 1.96-2.15); own answers alone 1.48, human answers 1.23, context only 1.45. The real loop reproduces greedy on 100/100 prompts with 2.064 tokens per pass.",
               "stands_with_correction", "reproduced discovery", 4, [E(R135, "M15"), E(L135, "M15")],
               audit_note="M20.7: 7 of 300 test prompts are token-identical to a store prompt with the identical answer; estimate 2.06 -> about 2.01 [ESTIMATE until worker a1's rerun]. M20.10: human-answer accepted length is 0.233."))
    o.append(N("NR-M15-SCALE", "negative_result", "A", "M15: the gain grows only logarithmically with store size",
               "tokens/pass = 1.05 + 0.161 log10(store tokens) over 2.4 decades (smallest store 3,292 tokens per M20.10, largest 931 k); power-law fit of accepted length L ~ N^0.22. A 10x lossless ratio needs L ~ 9: never under the logarithmic law, ~5e11 self-generated tokens under the power law [EXTRAPOLATION].",
               "stands_with_correction", "reproduced discovery", 4, [E(R135, "M15", "scaling_fit"), E(R360, "M19", "1.03 + 0.150 per decade")],
               audit_note="M20: fits reproduced (1.05 + 0.161; exponent 0.22); smallest store 3,292 tokens, not 3.6 k.",
               stage_note="In order as A1 (stages 1-4); the scaling experiment itself (stage 7 evidence) covers 2.4 decades of store size on two models."))
    o.append(N("CE-M15-EMIT", "counterexample", "A", "M15: emitting the stored successor without a model pass is never exact at useful coverage",
               "Match order >= 16 and unanimous successors: 4.5% of tokens at 97.1% precision; order >= 12 with >= 8 unanimous matches: 116/116 correct but 0.39% of tokens (360M: 239/239 at 1.0%).",
               "stands", "reproduced discovery", 3, [E(R135, "M15"), E(R360, "M19")]))
    o.append(N("NR-M15-CPU", "negative_result", "A", "M15/M19: on a CPU long drafts cost as much as they save",
               "Cloud CPU, 4 threads: own answers + context at k = 16 gives 1.02x (135M) and 0.88x (360M) over plain greedy; context only 1.22x and 1.15x. Marginal cost of a verified position alpha ~ 0.04-0.14 of a one-token pass (0.10-0.13 on the 360M).",
               "stands", "experimental observation", 5, [E(L135, "M15"), E("results/exp03c_loop_SmolLM2-360M-Instruct_k16.json", "M19"), E("results/exp03c_loop_SmolLM2-360M-Instruct_k4.json", "M19")],
               assumptions="Assumes a compute-bound processor, where extra verified positions are not free (M2). The GPU value of alpha on the laptop is unmeasured."))
    o.append(N("R-M16", "result", "D", "M16: hashed n-gram memory helps a tiny core, and the count tier absorbs the gain",
               "d = 128, 2 layers, 20 M training tokens: dense 6.46 bits/token; + input memory 6.22; + output memory 6.15; doubling depth 6.39. After interpolation with a Kneser-Ney 5-gram tier (second half of test) all four land within 0.04 bit (5.45-5.49); the count tier alone scores 5.53 on the whole test set.",
               "stands_with_correction", "experimental observation", 5, [E("results/exp04e_d128L2_dense.json", "M16"), E("results/exp04e_d128L2_min18.json", "M16"), E("results/exp04e_d128L2_mout18.json", "M16"), E("results/exp04e_d128L4_dense.json", "M16")],
               audit_note="M20: 'hashed memory vs counts M16' stands; M20.10: input-memory gain 0.235 bit."))
    o.append(N("R-M16-SPEED", "result", "C", "M16 timing: post-hoc 64-candidate shortlist on a tiny core, 12,670 vs 3,688 tok/s",
               "One cloud CPU thread with a training job on the other cores: full softmax 3,688 tok/s, post-hoc shortlist m = 64 12,670 tok/s; 6.5% of teacher-forced choices differ from the full softmax.",
               "withdrawn", "none", 4, [E("results/exp05_cpu_inference_d128L2_min18.json", "M16")],
               audit_note="M20.3: WITHDRAWN as a Level-1 result. The 3.4x is a post-hoc shortlist with no loss defined (not a distribution); the run was contended; thread count unverified. The numbers remain as measurements of that run."))
    o.append(N("R-M17", "result", "C", "M17: two-level short-list head on a 0.4 M-parameter core, bits per token",
               "WikiText-103, 8k BPE, index on the first 80% of the corpus, 20 M gradient tokens: 5.477 bits/token (top-1 34.2%) against 6.46 for the same core with a full softmax and 5.72 / 5.61 for the count tier of order 4 / 5 on the same index. Seeds 0 and 1: 5.477 and 5.482.",
               "stands_with_correction", "experimental observation", 5, [E(G04, "M17"), E("results/exp04g_count_baseline.json", "M17"), E("results/exp04e_d128L2_dense.json", "M16", "full-softmax baseline 6.460"), E("results/exp04g_w4_idx_0p8_seed1.json", "M18(a)", "seed 1: 5.482")],
               audit_note="M20: stands subject to item 5 (6.4% of test tokens lie in spans of >= 32 tokens that occur verbatim in train; numbers outside those spans are owed by worker a1). M20.8: on the same index the count model alone scores 5.61 at lookup speed, so the network buys 0.13 bit. M20.10: the index is 1.49 GB, not 1.8. The baseline saw 15% of one epoch; one seed for the baseline."))
    o.append(N("R-M17-SPEED", "result", "C", "M17 timing ratios of the two-level head (1.38x exact, 3.07x head-only)",
               "5,089 tok/s exact greedy and 11,308 head-only on one cloud CPU thread, divided by 3,688 tok/s for a full-softmax model.",
               "superseded", "none", 4, [E("results/exp05b_cpu_inference_esc64_prior.json", "M17"), E("results/exp05b_cpu_inference_w1_esc64_d128L2_60M.json", "M18(b)", "same-container figures of worker w1")],
               audit_note="M20.3: NOT like-for-like (the 3,688 comes from a different process and a different model, timed under contention). Superseded by the same-container figures of worker w1: 1.45x exact and 2.85x head-only (head-only is approximate). Level 1 withdrawn until worker a1's same-process, interleaved, median-based timing exists."))
    o.append(N("R-M18B", "result", "C", "M18(b): at 60 M training tokens the head keeps a 0.56-0.64 bit lead over the full softmax",
               "d = 128: full softmax 5.898; two-level 5.334 (50% index) and 5.258 (80% index); its core adds 0.35-0.57 bit over the count tier on the same index (0.13-0.25 at 20 M). Same-container timing: 6,509 exact / 12,808 head-only vs 4,497 tok/s full softmax.",
               "stands_with_correction", "experimental observation", 5, [E("results/exp04g_w1_esc64_d128L2_60M.json", "M18(b)"), E("results/exp04g_w1_esc64_d128L2_60M_idx80.json", "M18(b)"), E("results/exp04e_w1_d128L2_dense_60M.json", "M18(b)"), E("results/worker_w1_notes.md", "M18(b)")],
               audit_note="M20: numbers reproduced; overlap caveat M20.5; timing drift of 18% between runs in one container (worker_w1_notes.md).",
               stage_note="Stages 1-5 in order; stage 7 evidence: a second training budget (20 M -> 60 M tokens)."))
    o.append(N("NR-M18B-MIX", "negative_result", "C", "M18(b): on identical positions the two-level head is slightly behind a plain mixture",
               "Second half of test, 60 M tokens: two-level 5.474 (50% index) and 5.429 (80%); full softmax + order-4 / order-5 count tier of the same index 5.442 / 5.387 (50%) and 5.374 / 5.300 (80%); + whole-corpus order-5 tier 5.273. The head is 0.03-0.13 bit behind the same-index mixtures.",
               "stands", "experimental observation", 5, [E("results/w1_two_level_halves_w1_esc64_d128L2_60M.json", "M18(b)"), E("results/w1_two_level_halves_w1_esc64_d128L2_60M_idx80.json", "M18(b)"), E("results/w1_count_baseline_50pct.json", "M18(b)"), E("results/w1_count_baseline_80pct.json", "M18(b)")],
               audit_note="M20.4: confirmed; at d = 256 the like-for-like comparison was not made and the available numbers suggest the head loses by more than 0.1 bit.",
               assumptions="The mixture needs the full V*d product on every token, so the head's merit over it is speed, not quality."))
    o.append(N("NR-M18C", "negative_result", "C", "M18(c): the short list's speed advantage shrinks as the core grows",
               "d = 256, 2 layers, 30 M tokens: full softmax 5.682 bits/token at 1,292 tok/s; two-level 5.384 at 1,896 exact / 2,859 head-only. Same-container control at d = 128: 5.489; quadrupling the core buys 0.105 bit and costs 2.9x in exact and 4.5x in head-only speed. A post-hoc shortlist is worth at most 2.2x at this width.",
               "stands", "experimental observation", 5, [E("results/exp04g_w2_esc64_d256L2.json", "M18(c)"), E("results/exp04e_w3_d256L2_dense.json", "M18(c)"), E("results/exp05_cpu_inference_w3_d256L2_dense.json", "M18(c)"), E("results/exp04g_w2_esc64_d128L2_ctrl.json", "M18(c)"), E("results/worker_w2_notes.md", "M18(c)")],
               assumptions="Dense core whose cost grows as d^2 while the output product grows as d; the core runs once per token.",
               reopen_if="Cores whose own cost is amortised (trunk once per K tokens: p5) or linear in d (FAILED_APPROACHES.md; IDEAS_ROUND3.md N2, N9)",
               stage_note="Stages 1-5 in order; stage 7 evidence: two core widths in one container."))
    o.append(N("NR-M18D", "negative_result", "D", "M18(d): index growth is worth only 0.44 bit per decade to the two-level model",
               "Index from 3.4 M to 107.8 M tokens (1.5 decades): two-level 6.151 -> 5.477 bits/token (slope -0.444 per decade, rms residual 0.015); count tier -0.946 (order 4) and -1.010 (order 5). Reaching 3.9 bits/token by index growth alone would need about 4e11 in-domain tokens [EXTRAPOLATION].",
               "stands", "experimental observation", 5, [E("results/w4_index_scaling.json", "M18(d)"), E("results/w4_count_baselines.json", "M18(d)"), E("results/worker_w4_notes.md", "M18(d)")],
               assumptions="Literal n-gram keys; 64 candidates from order-4 successor lists; one tiny, under-trained core; one corpus.",
               reopen_if="A different kind of memory (not n-gram keyed) or a core that uses long context (FAILED_APPROACHES.md)",
               stage_note="Stages 1-5 in order; stage 7 evidence: six index sizes over 1.5 decades."))
    o.append(N("R-M18E", "result", "C", "M18(e): core-size ablation at 20 M tokens",
               "Same index, m = 64: no core (embeddings only) 6.056 bits/token; d = 64, 1 layer 5.603; d = 128, 1 layer 5.508; 2 layers 5.477; 4 layers 5.485. Count index alone 5.72 (order-4 tier). Kneser-Ney smoothed prior: 5.440 (2 layers), 5.991 (no core).",
               "stands", "experimental observation", 5, [E("results/exp04g_esc64_prior_L0.json", "M18(e)"), E("results/exp04g_esc64_prior_d64L1.json", "M18(e)"), E("results/exp04g_esc64_prior_L1.json", "M18(e)"), E(G04, "M18(e)"), E("results/exp04g_esc64_prior_L4.json", "M18(e)"), E("results/exp04g_esc64_knprior.json", "M18(e)"), E("results/exp04g_esc64_knprior_L0.json", "", "5.991; in the result file, not quoted in M18")],
               stage_note="Stages 1-5 in order; stage 7 evidence: five core sizes at one budget."))
    o.append(N("R-M18A", "result", "C", "M18(a): run-to-run noise of the two-level model",
               "Seeds 0 and 1 of the main configuration: 5.477 and 5.482 bits/token (sample standard deviation 0.004 from two values).",
               "stands", "experimental observation", 3, [E("results/exp04g_w4_idx_0p8_seed1.json", "M18(a)"), E(G04, "M18(a)"), E("results/w4_index_scaling.json", "M18(a)", "seed_noise_at_index_frac_0.8_m64")],
               audit_note="M20.9: 'differences >= 0.03 bit are real' rests on two pairs of seeds; a third seed is on worker w4's branch, not merged."))
    o.append(N("R-M18F", "result", "C", "M18(f): count-model tail in place of the neural tail",
               "Kneser-Ney bigram tail: 5.692 bits/token at m = 64 against 5.477 with the neural tail (+0.216), 5.580 at m = 256; unigram tail 6.093 (+0.62); fixed list mass 5.989 (+0.30 at equal tail). Exact greedy at head-only speed: 12,081 against 5,910 tok/s for the neural tail in the same session (cloud CPU).",
               "stands_with_correction", "experimental observation", 5, [E("results/exp04j_tail_bi64.json", "M18(f)"), E("results/exp04j_tail_bi256.json", "M18(f)"), E("results/exp04j_tail_uni64.json", "M18(f)"), E("results/exp04j_tail_bi64_fixedmass.json", "M18(f)"), E("results/exp05d_same_session.json", "M18(f)"), E("results/worker_w9_notes.md", "M18(f)")],
               audit_note="M20.6: the learned escape is worth 0.30 bit, not 0.51 (corrected in M18 f; DISCOVERIES.md D13 still says 0.51); the fixed-mass arm takes the list's mass from a bigram while the list comes from 3-token contexts, so it is mis-specified as a test of Bengio's form (worker a1 item 5). One seed."))
    o.append(N("R-M18G", "result", "C", "M18(g): context cache in the head",
               "Up to 16 cache slots plus cache features: 5.321 bits/token (-0.156 against 5.477); with a recent-token source 5.304 (seed 0) and 5.306 (seed 1) against 5.477 and 5.482; candidates alone and features alone are each worth about 0.074 bit and add up. Model-free bound: the index list misses the true token on 23.6% of positions and on only 5.0% is that token present earlier in the window.",
               "stands", "experimental observation", 5, [E("results/exp04h_c16_feats.json", "M18(g)"), E("results/exp04h_c16_feats_recent.json", "M18(g)"), E("results/exp04h_c16_feats_recent_seed1.json", "M18(g)"), E("results/exp04h_c0_feats.json", "M18(g)", "features only: 5.402"), E("results/exp04h_c16_nofeats.json", "M18(g)", "candidates only: 5.404"), E("results/exp04h_window_analysis.json", "M18(g)"), E("results/worker_w6_notes.md", "M18(g)")],
               audit_note="M20: the four cache-head numbers match the result files; overlap caveat M20.5. No decoding path or timing exists."))
    o.append(N("R-M18H", "result", "A", "M18(h): faster exact engine",
               "Same tokens as the reference engine on all 537,600 benchmark tokens, 50 new tests. Random-weight timings on one cloud CPU thread: d = 128, 2 layers head-only 69 -> 39 microseconds per token; d = 128, 1 layer 30 -> 16; d = 64, 1 layer 14 -> 6.2; full softmax at d = 128 273 -> 125.",
               "stands", "experimental observation", 5, [E("results/exp07_engine_benchmark.json", "M18(h)"), E("results/exp07b_kernel_variants.json", "M18(h)"), E("results/exp05e_fast_engine_real_models.json", "M18(h)", "trained models; this committed re-run overlapped the audit's scans"), E("results/worker_w8_notes.md", "M18(h)")],
               audit_note="M20.3: the speed-up is over the project's own first engine (not an efficiency level); '10,500 tok/s exact' was the best of 5 rounds of a partly contended run (median 9,672), in 8k-BPE tokens. M20: 'the exactness and relative speed of the faster engine' stand."))
    o.append(N("R-M18I", "result", "C", "M18(i): tiny two-level model against the published TinyStories models",
               "As measured by worker w7 on the raw files: two-level d = 128 0.735 bits/byte (0.701 with 40 M tokens) against 0.783 for the published TinyStories-1M model, at 7.6-10x its bytes/s in the same compiled engine and 7.3x fewer multiply-adds per byte.",
               "withdrawn", "none", 5, [E("results/exp06_summary.json", "M18(i)"), E("results/worker_w7_notes.md", "M18(i)"), E("results/exp06a0_tinystories_dedup.json", "M20.1", "320,241 of 2,119,489 train stories repeat an earlier one; 6,601 of 21,990 validation stories occur in train")],
               audit_note="M20.1-2: WITHDRAWN / UNVERIFIED. 602 of the 1,891 evaluation stories (31.8%) occur verbatim in the train file (502 inside the indexed 200 M tokens); the reviewer's proxy puts the effect at 0.06-0.11 bits/byte, as large as the margin claimed (0.048). The whole 7.3x is the published model's 50,257 x 64 output product; against a 1M-style core with an 8,192-token output the analytic gap is 1.8x at unknown quality. Every TinyStories number of M18(i), D16 and the w7 files is superseded pending workers p0 and p4."))
    o.append(N("R-M19", "result", "A", "M19: lossless speculation replicated on SmolLM2-360M",
               "300 test prompts, store of 4,999 prompts (492 k tokens): 1.90 tokens per pass (95% CI 1.80-2.02; 135M at a comparable store size 1.98); own answers accept 1.8x what human answers do; +0.150 tokens/pass per decade; real loop exact on 100/100 prompts at k = 16 and k = 4.",
               "stands_with_correction", "reproduced discovery", 4, [E(R360, "M19"), E("results/exp03d_compare_SmolLM2-360M-Instruct_vs_SmolLM2-135M-Instruct.json", "M19"), E("results/worker_w5_notes.md", "M19")],
               stage_note="Stages 1-4 in order (as A1). Stage 8 evidence in the weak sense: the same code on a second model by a separate worker session, not an independent re-implementation.",
               audit_note="M20.7: 6 test prompts duplicated in the store for the 360M run."))
    o.append(N("VD-SPEC", "verified_discovery", "A", "Lossless speculation with free suffix-store drafts: about 2 tokens per weight pass, exact, logarithmic in store size, on two models",
               "The one experimental result of the project that has been replicated on a second model (M15 -> M19) and whose arithmetic the audit reproduced. It is a token-count law (hardware-independent); it carries no wall-clock gain on a CPU and no level is claimed.",
               "stands_with_correction", "reproduced discovery", 4, [E(R135, "M15"), E(R360, "M19"), E(AUDIT, "Checked and found correct: M15 / M19")],
               stage_note="See A1: stages 1-4 in order; 7, 8 (weak) and 9 also have evidence; 5 (tuned baseline, target hardware) and 10 are open.",
               audit_note="M20: 'what stands', subject to item 7 (about 2.01 after removing duplicated prompts, estimate). Incremental over SuffixDecoding / SSSD / REST (DISCOVERIES.md novelty note)."))
    # ---------------- counterexamples raised by the audit (they invalidate assumptions of earlier results)
    o.append(N("CE-M20-CONTAM", "counterexample", "none", "Audit finding 1: the TinyStories evaluation set was not unseen text",
               "320,241 of 2,119,489 train stories (15.1%) repeat an earlier train story; 6,601 of 21,990 validation stories (30.0%) occur verbatim in the train file, 602 of the 1,891 used for evaluation. An n-gram index stores them exactly; a 1-3 M-parameter network cannot: the leak is one-sided.",
               "stands", "experimental observation", 3, [E("results/exp06a0_tinystories_dedup.json", "M20.1"), E(AUDIT, "finding 1")]))
    o.append(N("CE-M20-VOCAB", "counterexample", "none", "Audit finding 2: the TinyStories speed factor was the published model's vocabulary",
               "The published 1M model's core costs exactly what ours does (393,216 multiply-adds per token); the whole 7.3x is its 50,257 x 64 output product. Against a 1M-style core with an 8,192-token output the analytic gap is 1.8x, at unknown quality.",
               "stands", "proven mathematical result", 1, [E(AUDIT, "finding 2"), E(MR, "M20.2"), E("results/exp06_summary.json", "M18(i)", "multiply-add counts")]))
    o.append(N("CE-M20-TIMING", "counterexample", "none", "Audit finding 3: the speed ratios of M16 / M17 were not like-for-like",
               "M17's 1.38x and 3.07x divide by a full-softmax figure from a different process and model, timed under contention; '10,500 tok/s exact' is the best of 5 rounds of a partly contended run (median 9,672); rounds within one 'idle' session vary by up to 26%.",
               "stands", "experimental observation", 3, [E(AUDIT, "finding 3"), E("results/exp05d_same_session.json", "", "round-to-round spread inside one session")]))
    o.append(N("CE-M20-OVERLAP", "counterexample", "none", "Audit finding 5: WikiText-103 test shares long verbatim passages with train",
               "6.4% of test tokens lie inside spans of 32 or more tokens that occur verbatim in train (8.7% in the first half of test, 4.0% in the second). This favours an index over a small network.",
               "stands", "experimental observation", 3, [E(AUDIT, "finding 5"), E(MR, "M20.5")],
               stage_note="Measured by the reviewer's scratch scripts, which are not in the repository; worker a1 re-measures it with implementations/overlap_mask.py."))
    o.append(N("CE-M20-DOLLY", "counterexample", "none", "Audit finding 7: Dolly test and store prompts are not disjoint in content",
               "7 of 300 test prompts (791 of 29,757 tokens) have a token-identical prompt in the store with the identical answer (6 prompts for the 360M run).",
               "stands", "experimental observation", 3, [E(AUDIT, "finding 7"), E(MR, "M20.7")]))
    # ---------------- N1-N9 (IDEAS_ROUND3.md); priors are the report's own
    IB = "IDEAS_ROUND3.md: prior {} for >= 2x on its stated metric ({} for >= 10x), cost {} in its ranking table; impact and information gain are judgments of worker c1 from the report's text"
    o.append(N("N1", "hypothesis", "C", "Lagged heavy lane", "A per-token fast lane (tiny core + index head) sees a heavy model's state only for tokens <= t - Delta, so the heavy lane processes K = Delta positions per pass exactly, with no speculation or rollback. The unmeasured quantity is rho(Delta), the fraction of the heavy model's advantage that survives the lag.",
               "proposed", "speculative insight", 2, [E(IDEAS, "N1")], bottleneck=["BN3"], allocation="unconventional",
               assumptions="The heavy model's advantage is slow state, not fast local composition; a GPU is available (on a CPU there is no multiply-add gain).",
               predictions=["rho(1) 0.6-0.8, rho(8) 0.3-0.5, rho(32) 0.15-0.3 (expected, IDEAS_ROUND3.md)", "10-18x tokens/s for the same heavy weights on the laptop GPU [ESTIMATE in the source]"],
               falsifier="rho(8) < 0.2; that would also close C5 and D2 at this scale", experiment="experiments/tasks/n1.md: staleness curve rho(K) with TinyStories-28M as the heavy lane",
               prior_art="Tandem Transformers, Block Transformer, N-vium (search snippets only; unverified)",
               selection=S(0.30, 8, 144, 0.9, "falsifier not triggered and >= 2x single-stream tok/s at matched quality (modelled for the laptop)", IB.format("30%", "5%", "6 container-days") + "; the report calls it the experiment most informative about larger scale")))
    o.append(N("N2", "hypothesis", "C", "Activation-addressed sparse-stream core", "A wide (d = 1024-4096), exactly k-sparse residual stream: every matrix product becomes a sum of k weight rows, so core cost is linear in d, the same order as the short-list head.",
               "proposed", "speculative insight", 2, [E(IDEAS, "N2")], bottleneck=["BN1"], allocation="unconventional",
               assumptions="Top-k training works without dead units; row gathers cost about what their arithmetic suggests.",
               predictions=["sparse d1024/k16 is about equal to a dense core costing 2-4x more (expected, IDEAS_ROUND3.md)"],
               falsifier="not at least 0.02 bits/byte better than dense d128 L2 at equal multiply-adds", experiment="experiments/tasks/n2.md",
               prior_art="TopK Language Models, Spark Transformer, product-key memory (search snippets only; unverified)",
               selection=S(0.30, 8, 192, 0.7, "falsifier not triggered and >= 2x fewer multiply-adds at matched bits", IB.format("30%", "5%", "8+ container-days"))))
    o.append(N("N3", "hypothesis", "D", "Neural-key successor index", "Successor lists keyed by a learned discrete code of the context (product-quantised core state) as well as by the literal n-gram, filled by counting: learned context classes pool statistics across surface forms.",
               "proposed", "speculative insight", 2, [E(IDEAS, "N3")], bottleneck=["BN2"], allocation="unconventional",
               assumptions="The code carries information the core does not already use (risk: circularity, the M16 absorption again).",
               predictions=["coverage 80-83%, -0.15 to -0.35 bit at 3-6 extra RAM reads (expected, IDEAS_ROUND3.md)"],
               falsifier="less than 0.08 bit over the non-neural control", experiment="experiments/tasks/n3.md",
               prior_art="kNN-LM, RetoMaton, Lngram (search snippets only; unverified)",
               selection=S(0.35, 5, 72, 0.6, "falsifier not triggered and >= 2x lower decode cost at matched bits", IB.format("35%", "8%", "3 container-days"))))
    o.append(N("N4", "hypothesis", "D", "Teacher-compiled soft index", "Successor lists filled with a strong teacher's next-token distributions averaged over occurrences instead of one-hot corpus successors.",
               "proposed", "speculative insight", 2, [E(IDEAS, "N4")], bottleneck=["BN2"], allocation="unconventional",
               assumptions="Variance, not the bias of a 4-gram key, limits the index.",
               predictions=["soft-50M is about equal to hard-200M to hard-500M (expected, IDEAS_ROUND3.md)"],
               falsifier="corpus multiplier < 2, or < 0.05 bit over hard-50M plus logit distillation", experiment="experiments/tasks/n4.md",
               prior_art="Deoras et al. 2011, Suresh et al. 2019 (search snippets only; unverified)",
               selection=S(0.40, 4, 96, 0.5, "falsifier not triggered and >= 2x fewer index bytes at matched bits", IB.format("40% (index bytes; 20% as decode speed)", "12%", "4 container-days"))))
    o.append(N("N5", "hypothesis", "C", "Phrase vocabulary with spell-out escape", "A short-list head costs m*d whatever V is, so use 1e5-1e6 multi-token units and replace the vocabulary tail by an escape into sub-unit spelling: fewer core passes per byte, no V*d product.",
               "proposed", "speculative insight", 2, [E(IDEAS, "N5")], bottleneck=["BN1"], allocation="unconventional",
               assumptions="Successor lists do not thin out too fast as V grows.",
               predictions=["within +-0.01 bits/byte at 1.6-2.2x bytes/s (expected, IDEAS_ROUND3.md); ceiling about 2-3x"],
               falsifier="more than 0.03 bits/byte worse with less than 1.5x bytes/s at every V", experiment="IDEAS_ROUND3.md N5; worker q2 tests the large-vocabulary part with a count tail (experiments/tasks/q2.md), not the spell-out escape",
               prior_art="SuperBPE, dynamic vocabularies, zip2zip (search snippets only; unverified)",
               selection=S(0.35, 3, 48, 0.4, "falsifier not triggered and >= 1.5x bytes/s at equal bits/byte", IB.format("35%", "1%", "2 container-days"))))
    o.append(N("N6", "hypothesis", "D", "Topic-paged index (working-set law)", "Partition the index by document cluster and keep in RAM only the shards selected by the running context, re-selected every ~64 tokens with sequential SSD reads issued ahead of need.",
               "proposed", "speculative insight", 2, [E(IDEAS, "N6")], bottleneck=["BN2"], allocation="unconventional",
               assumptions="Text has topical structure the selector can read causally (WikiText is the friendly case).",
               predictions=["a selected 5% of the index is within 0.05 bit of the full index (expected, IDEAS_ROUND3.md)"],
               falsifier="selected-5% more than 0.2 bit worse than full, or no better than random-20%", experiment="experiments/tasks/n6.md (phase 1 needs no training)",
               prior_art="Mahajan, Beeferman and Huang 1999 (search snippet only; unverified)",
               selection=S(0.65, 6, 12, 0.8, "falsifier not triggered and >= 2x fewer RAM bytes at matched bits", IB.format("65%", "30%", "0.5 container-day") + "; the report says it decides whether a TB-scale index has a route at all")))
    o.append(N("N7", "hypothesis", "C", "Context-mixing head with no matrix product", "Score candidates by gated logistic mixing of many count statistics, mixer weights selected by a hashed context (PAQ / gated linear networks); also the fast CPU baseline at tiny-model quality that the project has not run.",
               "proposed", "speculative insight", 2, [E(IDEAS, "N7")], bottleneck=["BN1"], allocation="unconventional",
               assumptions="Stays in the tiny-quality regime; does not address capability.",
               predictions=["5.35-5.55 bits/token at 150-400k tok/s (expected, IDEAS_ROUND3.md)"],
               falsifier="no configuration beats 5.60 bits at >= 160k tok/s", experiment="experiments/tasks/n7.md",
               prior_art="PAQ / lpaq, gated linear networks (search snippets only; unverified). Essentially nothing new as a method.",
               selection=S(0.45, 5, 72, 0.8, "falsifier not triggered and >= 2x tok/s over the current frontier at matched bits", IB.format("45%", "12%", "1 container-day plus ~2 days of coding") + "; if it wins, D9 and D11 must be restated against it")))
    o.append(N("N8", "hypothesis", "C", "Stateless on-demand core", "All cross-token state in a cheap path computed for every token; the expensive path is position-local and runs only when a gate computed from index statistics alone says the head is undecided, so the skip pattern is known at training time.",
               "proposed", "speculative insight", 2, [E(IDEAS, "N8")], bottleneck=["BN1"], allocation="unconventional",
               assumptions="A position-local heavy path suffices (it cannot do multi-hop composition).",
               predictions=["30% gating within 0.01 bits/byte of always-on (expected, IDEAS_ROUND3.md); honest ceiling about 3x"],
               falsifier="no better than the dense baseline at equal average cost (+-0.005)", experiment="IDEAS_ROUND3.md N8 (not assigned; worker q1's two-exit model is the nearest running experiment)",
               prior_art="N-vium, M2R2, FlexiDepth (search snippets only; unverified)",
               selection=S(0.30, 3, 72, 0.4, "falsifier not triggered and >= 2x fewer average multiply-adds", IB.format("30%", "1%", "3 container-days"))))
    o.append(N("N9", "hypothesis", "C", "Linear-cost lookup core (C2 refined)", "Each d x d product replaced by C table lookups indexed by learned hash codes of sub-vectors, trained from scratch: core cost C*d int8 adds, linear in d.",
               "proposed", "speculative insight", 2, [E(IDEAS, "N9")], bottleneck=["BN1"], allocation="unconventional",
               assumptions="Error does not compound with depth; lookups beat SIMD multiplies.",
               predictions=["a d = 512 lookup core costs about what a dense d = 128 core costs (IDEAS_ROUND3.md)"],
               falsifier="FFN-only loses more than 0.02 bits/byte against dense d256, or is less than 2x faster in the engine", experiment="IDEAS_ROUND3.md N9 (not assigned)",
               prior_art="MADDNESS, LUT-NN, LookupFFN (search snippets / PRIOR_ART.md section 3)",
               selection=S(0.15, 5, 120, 0.4, "falsifier not triggered and >= 2x lower measured microseconds per token", IB.format("15%", "2%", "5 container-days") + "; the report calls it the least likely of the nine")))
    o.append(N("X-PIPE", "hypothesis", "A", "Speculative pipelined decoding of one stream on idle cores", "While one core computes the network state for position t, other cores already compute position t+1 for the 1-3 most likely values of token t (the index proposes them before the network runs); output exactly equals single-thread greedy.",
               "proposed", "speculative insight", 2, [E("experiments/tasks/q5.md", "task brief")], bottleneck=["BN1"], allocation="unconventional",
               assumptions="Hand-off between threads is cheap relative to a 16-40 microsecond step.",
               predictions=["a two-core pipeline approaches 1/(1 - p/2) for first-guess hit probability p (to be derived exactly, experiments/tasks/q5.md)"],
               falsifier="measured tokens/s on 2-4 threads no better than 1 thread", experiment="experiments/tasks/q5.md",
               prior_art="Value prediction in processors; lookahead decoding (named in the brief; worker r1 checks)",
               selection=S(0.4, 3, 17.5, 0.5, "exact output and >= 1.5x single-stream tokens/s on 2-4 threads", "judgment of worker c1 from the task brief; no prior is given in the source")))
    # ---------------- anomalies
    o.append(N("AN1", "anomaly", "none", "The first half of the WikiText-103 test set is 0.28-0.44 bit easier for index-based models",
               "Index-based models score the first half of the test set 0.28-0.44 bit/token better than the second half; a plain network differs by only 0.12.",
               "open", "experimental observation", 3,
               [E("results/w1_two_level_halves_w1_esc64_d128L2_60M.json", "M18(b)", "two-level: 5.194 first half / 5.474 second half"), E("results/w1_two_level_halves_w1_esc64_d128L2_60M_idx80.json", "M18(b)", "5.088 / 5.429"), E("results/exp04e_d128L2_dense.json", "M16", "Kneser-Ney 5.749 on the second half against 5.527 on the whole set"), E(MR, "M17 correction, M20.5"), E(AUDIT, "findings 4-5")],
               observed="Two-level model at 60 M tokens: 5.194 / 5.474 bits/token on the first / second half (50% index), 5.088 / 5.429 (80% index): 0.28 and 0.34 bit. Count tier: 5.749 on the second half against 5.527 overall; the audit puts the index's half-to-half difference at 0.44 bit and the network's at 0.12.",
               leading_explanation="Verbatim train/test overlap: 8.7% of first-half test tokens lie in spans of >= 32 tokens that occur verbatim in train, against 4.0% in the second half (M20.5). M20 says this explains part of the anomaly, not all of it.",
               competing_explanations="Untested candidate (worker c1): the topic mix of the articles in each half. The audit did not inspect what the overlapping passages are.",
               settling_experiment="Worker a1, item 2: bits/token per half for each model on the tokens OUTSIDE the n = 32 overlap spans (implementations/overlap_mask.py). If the half-to-half gap of index-based models falls to the network's 0.12, overlap is the whole explanation.",
               why_it_matters="Every count-versus-neural comparison on WikiText is affected, and M16 / M17 once compared a whole-test number with a second-half number.",
               explanation_tested="in progress (worker a1)", allocation="replication_falsification",
               selection=S(0.6, 3, 4, 0.6, "the overlap mask removes the excess half-to-half gap", "judgment of worker c1; M20.5 says overlap explains part of it")))
    o.append(N("AN2", "anomaly", "C", "The zero-layer two-level model scores worse than the count tier it reads (6.06 vs 5.72)",
               "With no transformer layers the two-level head reaches 6.056 bits/token, while the order-4 count tier built on the same index scores 5.72 (order 5: 5.61).",
               "open", "experimental observation", 3,
               [E("results/exp04g_esc64_prior_L0.json", "M18(e)", "6.056 bits/token, top-1 31.5%"), E("results/exp04g_count_baseline.json", "M17", "5.723 / 5.606"), E("results/exp05c_count_only_decode.json", "M18(e)", "count-only greedy top-1 31.5%")],
               observed="L = 0 (256 parameters): 6.056 bits/token; count tier on the same 80% index: 5.723 (order 4), 5.606 (order 5). Top-1 accuracy is the same (31.5% for both). Replacing the raw share by a Kneser-Ney smoothed prior moves the zero-layer model only to 5.991.",
               leading_explanation="The head reads the counts through a narrow window: raw order-4 successor shares for 64 candidates and 5 calibration scalars, while Kneser-Ney smooths over all orders and the whole vocabulary; tokens outside the list get no count information (for the 2-layer model they are 23.5% of positions at 11.8 bits each, M18 f) (worker_w1_notes.md, worker_w4_notes.md, IDEAS_ROUND3.md N7: 'multi-order mixing is missing from the cheapest model'). Not isolated by any run.",
               competing_explanations="Untested candidates (worker c1): under-training of the 5 scalars and the embeddings at 20 M tokens; a loss concentrated in the tail rather than in the ranking of the candidates (the equal top-1 accuracy points that way).",
               settling_experiment="Split the zero-layer model's loss into in-list and out-of-list positions and compare each with the count tier on the same positions (the split exists for the 2-layer model in experiments/w1_two_level_halves.py); then give the zero-layer head a count tail (experiments/04j_count_tail.py) and multi-order features (worker n7, form A). If head-with-count-tail + multi-order mixing reaches 5.61-5.72, the explanation holds.",
               why_it_matters="It bounds what the cheapest model (hundreds of thousands of tokens/s) can be, and it is the fair fast baseline the Level-1 claims lacked.",
               explanation_tested="in progress (worker n7, form A)", allocation="replication_falsification", bottleneck=["BN1"],
               selection=S(0.6, 4, 3, 0.6, "the in-list / out-of-list split shows the deficit is in the tail and the missing orders", "judgment of worker c1 from the readings in worker_w1_notes.md and worker_w4_notes.md")))
    o.append(N("AN3", "anomaly", "A", "Pass time steps up between k = 2 and k = 4 in speculative verification",
               "The time of one verification pass is not linear in the number of drafted positions: it jumps between k = 2 and k = 4 on both models.",
               "open", "experimental observation", 3,
               [E("results/worker_w5_notes.md", "'Suspicious' item 1", "360M: 68 -> 99 ms; 135M: 46 -> 62 ms"), E("results/exp03c_loop_SmolLM2-360M-Instruct_k4.json", "M19"), E("results/exp03c_loop_SmolLM2-360M-Instruct_k16.json", "M19"), E(L135, "M15", "alpha_by_k")],
               observed="Pass time between k = 2 and k = 4: 68 -> 99 ms (SmolLM2-360M), 46 -> 62 ms (135M). alpha at k = 4 in the real loop is 0.23 and 0.42 against 0.16-0.195 in the microbenchmark; the microbenchmark's alpha_by_k is itself non-monotonic (135M: 0.081 at k = 2, 0.140 at k = 4, 0.106 at k = 8).",
               leading_explanation="None in the repository: worker w5 wrote 'cause not investigated'. Candidate offered by worker c1, untested: a threading or kernel-selection threshold in the CPU matrix products when the number of positions passes 4-5.",
               competing_explanations="Baseline drift between runs (5.6% for plain greedy, up to a factor 2 for alpha at k = 1 between two runs: worker_w5_notes.md item 2).",
               settling_experiment="One process, interleaved: time a verification pass for 1..8 positions on a fixed cache, with 1 and 4 threads, medians of >= 20 repeats (experiments/03c_speculative_loop.py's alpha microbenchmark with a finer k grid). A step that survives interleaving and moves with the thread count is a kernel threshold; one that disappears was drift.",
               why_it_matters="The best CPU policy predicted by the replay is k = 2 (1.35-1.42x at alpha = 0.1); whether k = 2 sits below the step decides if that policy is real.",
               explanation_tested="no", allocation="replication_falsification", bottleneck=["QA"],
               selection=S(0.5, 2, 2, 0.4, "the step is reproduced in an interleaved microbenchmark and attributed to a cause", "judgment of worker c1; the source gives no explanation")))
    o.append(N("AN4", "anomaly", "none", "Timing drift of 18-26% inside 'idle' sessions",
               "The same arithmetic timed twice in one container, or in consecutive rounds of one session, differs by 18% to 26%.",
               "open", "experimental observation", 3,
               [E("results/worker_w1_notes.md", "'Suspicious / caveat'", "always-tail 3,605 vs 4,271 tok/s 100 minutes apart: 18%"), E("results/exp05d_same_session.json", "audit finding 3", "rounds within one session vary by 26%"), E("results/worker_w7_notes.md", "caveat 8", "repeats differ by ~10% (exact) and ~25% (head-only)"), E(AUDIT, "finding 3")],
               observed="w1: the same always-tail arithmetic at 3,605 and 4,271 tok/s 100 minutes apart (18%). exp05d_same_session: 7 interleaved rounds of one configuration between 3.79 and 4.77 s (26%). w7: always-tail 2,246 -> 3,003 tok/s between runs. w5: plain greedy 18.30 vs 17.33 tok/s (5.6%).",
               leading_explanation="Shared cloud hosts: other tenants and frequency changes on the 4-vCPU containers (RESUME.md: 'containers differ by +-20%'); in some runs the project's own jobs (a training job on the other cores; the audit's scans overlapped the 05e re-run).",
               competing_explanations="Thread-count settings not enforced in early scripts (audit finding 3: EXP-05 writes threads = 1 as a constant). Untested candidate (worker c1): compilation or cache warm-up inside the first rounds.",
               settling_experiment="Worker a1, item 3: one process, >= 9 interleaved rounds, best AND median, thread count verified from inside the process. On the laptop (worker r2's kit) the same protocol gives the drift of the target machine. Record the round-by-round times, not only the best.",
               why_it_matters="Best-of-N is optimistic on both sides of a ratio; the withdrawn '10,000 tok/s exact' was a best of 5 (median 9,672).",
               explanation_tested="in progress (worker a1)", allocation="replication_falsification",
               selection=S(0.7, 3, 3, 0.5, "interleaved medians in one process are stable to a few percent", "judgment of worker c1 from the within-run ratios of worker_w1_notes.md (1.78-1.81x)")))
    o.append(N("AN5", "anomaly", "none", "Training loss above evaluation loss on TinyStories",
               "The two-level models end training with a running training loss above their loss on the evaluation set.",
               "open", "experimental observation", 3,
               [E("results/worker_w7_notes.md", "'Failures and things that looked suspicious'", "3.28 bits/token running training loss vs 3.10 on the evaluation set (d = 128, 20 M tokens)"), E("results/worker_w1_notes.md", "Reading", "WikiText: 5.41 train / 5.23 valid (run B), 5.31 / 5.19 (run E)"), E("results/worker_w9_notes.md", "item 10", "at step 0 training loss is ~0.2 bit above held-out in every run"), E("results/exp06_ts_esc64_prior.json", "M18(i)")],
               observed="TinyStories, d = 128, 20 M tokens: 3.28 bits/token running training loss at the end against 3.10 on the evaluation set. The same sign appears on WikiText (5.41 / 5.23 and 5.31 / 5.19 at 60 M tokens; about 0.2 bit at step 0 in the count-tail runs), where it was read as 'no overfitting'.",
               leading_explanation="Different conventions: training windows start at random positions and include the first 64 positions with short context, the evaluation scores only positions with >= 64 tokens of context (worker w7: 'I did not verify that this is the whole explanation'). The gap of ~0.2 bit already at step 0 on WikiText supports a convention effect.",
               competing_explanations="On TinyStories the evaluation set was contaminated (602 of its 1,891 stories verbatim in the train file, 502 of them inside the indexed part: M20.1), which would lower the evaluation loss of an index-based model [the link to this gap is an untested inference of worker c1]; the train file may differ along its length (worker w7: index = first 43.6%, gradient data = the next 13%).",
               settling_experiment="Score a held-out slice of the TRAIN stream (after the gradient slice) with the evaluation protocol (>= 64 tokens of context) next to the running training loss; do it on the clean data of worker p0. Equal numbers on the train slice and the evaluation set mean the gap is the convention; a remaining gap on raw data that vanishes on clean data was contamination.",
               why_it_matters="'Training loss stays above validation loss' is used in M18(b) as the evidence that the 80/20 split does not overfit; if the gap is a convention artefact that check is weaker than it reads.",
               explanation_tested="no", allocation="replication_falsification",
               selection=S(0.7, 2, 2, 0.4, "the evaluation protocol applied to a train slice reproduces the evaluation loss", "judgment of worker c1 from the step-0 gap reported in worker_w9_notes.md")))
    o.append(N("AN6", "anomaly", "C", "Four layers no better than one at 20 M training tokens",
               "At d = 128 and 20 M training tokens the two-level model with 4 layers (5.485 bits/token) is no better than with 2 (5.477) and only 0.023 bit better than with 1 (5.508).",
               "open", "experimental observation", 3,
               [E("results/exp04g_esc64_prior_L1.json", "M18(e)", "5.508"), E(G04, "M18(e)", "5.477"), E("results/exp04g_esc64_prior_L4.json", "M18(e)", "5.485"), E("results/exp04e_d128L4_dense.json", "M16", "full softmax: 4 layers 6.391 vs 2 layers 6.460"), E(FAILED, "'Deeper tiny cores'")],
               observed="Two-level, m = 64, same index, 20 M tokens: 1 layer 5.508, 2 layers 5.477, 4 layers 5.485 (seed standard deviation 0.004 from two seeds). Full softmax: 2 layers 6.460, 4 layers 6.391. On TinyStories doubling the training budget beat quadrupling the core (worker_w7_notes.md; contaminated data).",
               leading_explanation="Under-training: 20 M tokens is 0.74 pass over the 26.9 M gradient tokens and validation curves were still falling (FAILED_APPROACHES.md: 'Under-trained at this budget'); with the index supplying local statistics, what depth would add needs more data.",
               competing_explanations="Untested candidates (worker c1): the 128-token context and the index leave little for depth to add at any budget; one learning rate was used for every depth.",
               settling_experiment="The same depth sweep at budgets of 1e8 tokens and more with a second seed (workers p1 and p4 run long budgets and d = 64 / 128 with 8 layers on TinyStories). If the 4-layer model pulls ahead by more than 0.03 bit with data, it was under-training.",
               why_it_matters="It decides whether quality per multiply-add (BN1) can be bought with depth at all in this family.",
               explanation_tested="in progress (workers p1, p4)", allocation="replication_falsification", bottleneck=["BN1"],
               selection=S(0.6, 4, 24, 0.5, "depth helps by more than 0.03 bit once the budget is >= 1e8 tokens", "judgment of worker c1 from FAILED_APPROACHES.md")))
    return o


# worker -> (title, deadline, budget hours to deadline, allocation, path, bottleneck, tests nodes, brief)
IMPL = [
 ("p0", "Clean re-baseline of the TinyStories comparison and the size of the contamination", "12:00 Dec 22", 9.5, "replication_falsification", "C", ["BN1"], ["E3", "Q2"], "experiments/tasks/p0.md"),
 ("p1", "Much longer training (80 M, 240 M tokens) of the 0.40 M-parameter two-level model on TinyStories", "16:00 Dec 22", 13.5, "existing_generalisation", "C", ["BN1"], ["E3", "AN6"], None),
 ("p2", "Best head on TinyStories at fixed core: smoothed prior, context cache, context 256, m=128, combination, second seed", "16:00 Dec 22", 13.5, "existing_generalisation", "C", ["BN1"], ["E3"], None),
 ("p3", "Memory-lean index build; index-size sweep 10 M-400 M tokens and order-5 index on TinyStories", "16:00 Dec 22", 13.5, "existing_generalisation", "D", ["BN2"], ["G1"], None),
 ("p4", "Equal-vocabulary dense baselines (8,192 tokens, full softmax), long-trained, with timings", "16:00 Dec 22", 13.5, "replication_falsification", "C", ["BN1"], ["Q2", "AN6"], None),
 ("p5", "Global trunk once every K tokens + tiny local decoder", "18:00 Dec 22", 15.5, "unconventional", "C", ["BN3"], ["C5", "D2"], "experiments/tasks/p5.md"),
 ("p6", "Distillation from TinyStories-28M into the two-level model", "18:00 Dec 22", 15.5, "existing_generalisation", "B", ["BN3"], ["F1"], "experiments/tasks/p6.md"),
 ("p7", "Tiny model as a free draft model for lossless speed-up of TinyStories-28M/8M/3M", "18:00 Dec 22", 15.5, "existing_generalisation", "A", ["QA"], ["A1"], "experiments/tasks/p7.md"),
 ("p8", "Speed/quality frontier of core sizes with the fast engine; count tail on TinyStories; same-session ratios", "16:00 Dec 22", 13.5, "implementation_evaluation", "C", ["BN1"], ["E3"], None),
 ("p9", "Multi-draft (tree) lossless speculation with free index drafts on SmolLM2-135M/360M", "14:00 Dec 22", 11.5, "existing_generalisation", "A", ["QA"], ["A1"], "experiments/tasks/p9.md"),
 ("p10", "Draft head reading the target's hidden state (EAGLE-style) + index drafts", "18:00 Dec 22", 15.5, "existing_generalisation", "A", ["QA"], ["A1"], "experiments/tasks/p10.md"),
 ("q1", "Two-exit model: run the core only where the counts are unsure", "20:00 Dec 22", 17.5, "unconventional", "C", ["BN1"], ["E1"], "experiments/tasks/q1.md"),
 ("q2", "Very large vocabulary (32k-512k, multi-word tokens) with short-list head and count tail", "20:00 Dec 22", 17.5, "unconventional", "C", ["BN1"], ["N5"], "experiments/tasks/q2.md"),
 ("q5", "Speculative pipelined decoding of one stream on 2-4 cores, exact output", "20:00 Dec 22", 17.5, "unconventional", "A", ["BN1"], ["X-PIPE"], "experiments/tasks/q5.md"),
 ("q6", "Learning by writing to the index instead of gradient steps", "18:00 Dec 22", 15.5, "unconventional", "D", ["BN2"], ["G4"], "experiments/tasks/q6.md"),
 ("q9", "Sample-quality audit: blind grading and strong-model likelihood of generated stories", "18:00 Dec 22", 15.5, "replication_falsification", "C", ["BN1"], ["Q2"], "experiments/tasks/q9.md"),
 ("n1", "Lagged heavy lane: staleness curve rho(K)", "08:00 Dec 23", 29.5, "unconventional", "C", ["BN3"], ["N1"], "experiments/tasks/n1.md"),
 ("n2", "Sparse-stream core vs dense at equal multiply-adds", "08:00 Dec 23", 29.5, "unconventional", "C", ["BN1"], ["N2"], "experiments/tasks/n2.md"),
 ("n3", "Neural-key successor index vs a non-neural control", "08:00 Dec 23", 29.5, "unconventional", "D", ["BN2"], ["N3"], "experiments/tasks/n3.md"),
 ("n4", "Teacher-compiled soft index", "08:00 Dec 23", 29.5, "unconventional", "D", ["BN2"], ["N4"], "experiments/tasks/n4.md"),
 ("n6", "Topic-paged index: working-set curve, RAM at matched bits", "20:00 Dec 22", 17.5, "unconventional", "D", ["BN2"], ["N6", "G1"], "experiments/tasks/n6.md"),
 ("n7", "Context-mixing head with no matrix product; the fast baseline at tiny-model quality", "20:00 Dec 22", 17.5, "unconventional", "C", ["BN1"], ["N7", "AN2"], "experiments/tasks/n7.md"),
 ("a1", "Audit corrections: WikiText overlap mask and clean-token numbers, one-session like-for-like timings, Dolly prompt duplicates", "16:00 Dec 22", 13.5, "replication_falsification", "none", [], ["AN1", "AN4"], "experiments/tasks/a1.md"),
 ("r1", "Prior-art sweep for all round-2 ideas, reading the papers", "12:00 Dec 22", 9.5, "prior_art_cross_discipline", "none", ["Q3"], ["Q3"], "experiments/tasks/r1.md"),
 ("r2", "Laptop kit: one command for every pending target-hardware measurement", "12:00 Dec 22", 9.5, "implementation_evaluation", "none", [], [], "experiments/tasks/r2.md"),
 ("c1", "Research controller, typed graph, experiment registry, lineage and memory files", "10:00 Dec 22", 7.5, "infrastructure", "none", [], [], "experiments/tasks/c1.md"),
]

EDGES_NEW = [
 # bounds -> bottlenecks and questions
 ("BN1", "P-M21", "derived_from"), ("BN2", "P-M21", "derived_from"), ("BN3", "P-M21", "derived_from"),
 ("P-M21", "P-M3", "generalises"), ("Q1", "P-M21", "depends_on"), ("QA", "P-M3", "derived_from"), ("QB", "R-M12", "derived_from"),
 ("BN2", "P-M4", "derived_from"), ("P-M9", "E3", "supports"), ("P-M7", "A1", "supports"), ("P-M3", "H6", "depends_on"),
 # results and the hypotheses they bear on
 ("R-M12", "B1", "supports"), ("R-M12", "B2", "contradicts"), ("R-M12", "B3", "contradicts"), ("R-M12", "A4", "supports"),
 ("R-M13", "G3", "supports"), ("R-M14", "E3", "contradicts"), ("CE-M14-GATE", "H4", "contradicts"), ("CE-M14-GATE", "E1", "contradicts"),
 ("R-M15", "A1", "supports"), ("R-M19", "A1", "supports"), ("R-M19", "R-M15", "supports"), ("R-M15", "A2", "supports"),
 ("NR-M15-SCALE", "A2", "specialises"), ("NR-M15-SCALE", "H1", "contradicts"), ("CE-M15-EMIT", "D3", "contradicts"),
 ("NR-M15-CPU", "A1", "derived_from"), ("VD-SPEC", "R-M15", "derived_from"), ("VD-SPEC", "R-M19", "derived_from"),
 ("ALG-SUFFIXSPEC", "A1", "derived_from"), ("R-M16", "C1", "supports"), ("R-M16", "G3", "supports"), ("R-M16", "F3", "contradicts"),
 ("R-M17", "E3", "supports"), ("R-M18B", "E3", "supports"), ("NR-M18B-MIX", "E3", "contradicts"), ("NR-M18C", "ALG-2LEVEL", "derived_from"),
 ("NR-M18D", "G1", "contradicts"), ("NR-M18D", "BN2", "supports"), ("NR-M18C", "BN1", "supports"), ("R-M18E", "E3", "supports"),
 ("ALG-2LEVEL", "E3", "derived_from"), ("ALG-COUNTTAIL", "ALG-2LEVEL", "specialises"), ("ALG-CACHEHEAD", "ALG-2LEVEL", "specialises"),
 ("ALG-CACHEHEAD", "G5", "supports"), ("ALG-INT8SCREEN", "A5", "supports"), ("R-M17-SPEED", "R-M17", "derived_from"),
 ("R-M18I", "ALG-2LEVEL", "derived_from"), ("R-M16-SPEED", "R-M16", "derived_from"),
 ("R-M18A", "R-M17", "supports"), ("R-M18F", "ALG-COUNTTAIL", "supports"), ("R-M18G", "ALG-CACHEHEAD", "supports"),
 ("R-M18H", "ALG-INT8SCREEN", "supports"), ("R-M18H", "IMPL-a1", "requires_verification"),
 # the audit's counterexamples invalidate assumptions of earlier results
 ("CE-M20-CONTAM", "R-M18I", "invalidates_assumption_of"), ("CE-M20-VOCAB", "R-M18I", "invalidates_assumption_of"),
 ("CE-M20-TIMING", "R-M17-SPEED", "invalidates_assumption_of"), ("CE-M20-TIMING", "R-M16-SPEED", "invalidates_assumption_of"),
 ("CE-M20-OVERLAP", "R-M17", "invalidates_assumption_of"), ("CE-M20-OVERLAP", "AN1", "supports"),
 ("CE-M20-DOLLY", "R-M15", "invalidates_assumption_of"), ("CE-M20-CONTAM", "AN5", "contradicts"),
 # claims that wait for a running experiment
 ("R-M18I", "IMPL-p0", "requires_verification"), ("R-M18I", "IMPL-p4", "requires_verification"), ("R-M18I", "IMPL-q9", "requires_verification"),
 ("R-M17-SPEED", "IMPL-a1", "requires_verification"), ("R-M17", "IMPL-a1", "requires_verification"), ("R-M15", "IMPL-a1", "requires_verification"),
 ("VD-SPEC", "IMPL-a1", "requires_verification"), ("Q2", "R-M18I", "derived_from"),
 # round-3 ideas among themselves and against the limits
 ("N1", "C5", "specialises"), ("N1", "D2", "shares_structure_with"), ("N2", "NR-M18C", "invalidates_assumption_of"),
 ("N9", "NR-M18C", "invalidates_assumption_of"), ("C5", "NR-M18C", "invalidates_assumption_of"), ("N9", "C2", "specialises"),
 ("N3", "NR-M18D", "invalidates_assumption_of"), ("N3", "N4", "shares_structure_with"), ("N6", "G1", "specialises"),
 ("N4", "F1", "shares_structure_with"), ("N7", "E3", "competes_with"), ("N7", "ALG-COUNTTAIL", "can_combine_with"),
 ("N5", "ALG-COUNTTAIL", "can_combine_with"), ("N5", "ALG-2LEVEL", "depends_on"), ("N8", "E1", "specialises"), ("N8", "H4", "shares_structure_with"),
 ("N2", "N9", "competes_with"), ("X-PIPE", "ALG-INT8SCREEN", "can_combine_with"), ("X-PIPE", "ALG-2LEVEL", "depends_on"),
 ("N3", "ALG-CACHEHEAD", "can_combine_with"), ("N6", "ALG-2LEVEL", "can_combine_with"), ("G4", "ALG-2LEVEL", "can_combine_with"),
 ("C5", "ALG-2LEVEL", "can_combine_with"), ("F1", "ALG-2LEVEL", "can_combine_with"), ("N1", "ALG-2LEVEL", "can_combine_with"),
 # anomalies
 ("AN2", "R-M18E", "derived_from"), ("AN6", "R-M18E", "derived_from"), ("AN3", "NR-M15-CPU", "derived_from"),
 ("AN4", "CE-M20-TIMING", "shares_structure_with"), ("AN1", "NR-M18B-MIX", "derived_from"), ("AN2", "N7", "shares_structure_with"),
]


def build(force=False):
    if os.path.exists(rc.GRAPH):
        cur = rc.load()
        if cur.get("meta", {}).get("schema_version") == 2 and not force:
            raise SystemExit("RESEARCH_GRAPH.json is already at schema version 2; use the controller's operations "
                             "(or --force to rebuild from the v1 archive and lose later edits)")
    v1 = json.load(open(V1, encoding="utf-8"))
    assert len(v1["nodes"]) == 40 and set(LEG) == {n["id"] for n in v1["nodes"]}
    g = {"meta": {
            "schema_version": 2, "created": v1["meta"]["created"], "migrated": "2026-12-22 (worker c1)",
            "v1_archive": "research/archive/RESEARCH_GRAPH_v1.json",
            "schema": "nodes[id, type, path, title, summary, assumptions, predictions[], evidence[{file, ref, note}], status, classification, stage, + selection{p, impact, cost_hours, info_gain, success, basis} for open candidates, + the v1 fields of the 40 original nodes]; edges[from, to, type]",
            "node_types": rc.NODE_TYPES, "edge_types": rc.EDGE_TYPES, "paths": rc.PATHS,
            "classifications": rc.CLASSES + ["none"], "stages": {str(k): v for k, v in rc.STAGES.items()},
            "status_values": rc.STATUSES,
            "conventions": {
                "classification": "RESEARCH_DIRECTIVE.md section XV. 'none' = not a claim (a question or a running experiment) or a claim that M20 withdrew. 'reproduced discovery' is used only where a separate session re-ran the measurement on a second model; it never means an independent re-implementation here.",
                "stage": "Highest stage of section XV reached IN ORDER, i.e. every earlier stage also has evidence; later stages that have evidence out of order are named in stage_note. 0 = none.",
                "selection": "Priors for the select operation. p = probability that the node's stated success criterion (selection.success) is met, judged from the node's own content and source BEFORE the evidence edges of the graph are applied; propagate applies those and writes p_current and impact_current, so evidence is counted once. Impact on a 0-10 scale (8 = attacks a deficit of M21 or a scaling law at the regime that matters; 6 = >= 10x on a narrower metric or decides whether a path has a route; 4 = a constant factor of 2-10x; 2 = <= 2x or the check of one claim), cost in hours of one 4-vCPU cloud container, information gain 0-1 = how much either outcome would change what is done next. All are judgments, never measurements; each carries its basis.",
                "allocation": "The six classes of directive section IX. unconventional = a mechanism not derived from one of the project's discoveries D1-D17; existing_generalisation = follow-ups and generalisations of D1-D17; implementation_evaluation; replication_falsification; prior_art_cross_discipline; infrastructure.",
                "edge direction": "'X depends_on Y': X needs Y. 'X derived_from Y': Y is X's origin (an implementation derived_from a hypothesis tests it). 'X supports / contradicts / invalidates_assumption_of Y': X is the evidence. 'X generalises Y': X is the more general statement; 'X specialises Y': X is the special case. 'X requires_verification Y': claim X waits for experiment Y.",
                "legacy": "v1 edge types combines_with -> can_combine_with and alternative_to -> competes_with. v1 statuses are kept."},
            "notation": v1["meta"]["notation"]},
         "nodes": legacy_nodes(v1) + new_nodes(), "edges": []}
    for e in v1["edges"]:
        g["edges"].append({"from": e["from"], "to": e["to"], "type": rc.LEGACY_EDGE.get(e["type"], e["type"])})
    for w, title, deadline, hours, alloc, path, bott, tests, brief in IMPL:
        ev = [E(brief, "task brief")] if brief else [E("research/RESUME.md", "Swarm status", "brief given in the session prompt, summarised in RESUME.md")]
        g["nodes"].append(N("IMPL-" + w, "implementation", path, f"Worker {w}: {title}",
                            f"Experiment of worker {w} (branch main-io9rgj-{w}); deadline {deadline} UTC. No result has been merged and checked by the parent session yet.",
                            "running", "none", 0, ev, worker=w, branch="main-io9rgj-" + w, deadline_utc=deadline,
                            cost_hours=hours, cost_basis="budget from the launch time stated in RESUME.md to the deadline, one 4-vCPU container; not measured use",
                            allocation=alloc, bottleneck=bott, registry="research/EXPERIMENT_REGISTRY.json#" + w))
    ids = {n["id"] for n in g["nodes"]}
    for w, *_rest in IMPL:
        for t in _rest[6]:
            g["edges"].append({"from": "IMPL-" + w, "to": t, "type": "derived_from"})
    for a, b, t in EDGES_NEW:
        assert a in ids and b in ids, (a, b)
        g["edges"].append({"from": a, "to": b, "type": t})

    ops = rc.load_ops()
    ops["meta"] = {"created": "2026-12-22 (worker c1)",
                   "what": "Executable graph of operations over the research artefacts. `operations` are the nodes; `then` are the edges: after an operation the controller (implementations/research_controller.py, function run) executes the operations listed under its `then`, each at most once per chain. `parameters` are read by propagate and select. `runs` is the log of executions (latest 200), each with what it read, wrote and returned.",
                   "executor": "implementations/research_controller.py"}
    G, O, NX = "research/RESEARCH_GRAPH.json", "research/OPERATION_GRAPH.json", "research/NEXT_EXPERIMENTS.md"
    views = ["research/HYPOTHESES.md", "research/UNEXPLAINED_ANOMALIES.md", "research/VERIFIED_DISCOVERIES.md"]
    ops["operations"] = {
        "validate": {"does": "Schema check: node and edge types, required fields, evidence entries carry a file, open candidates carry priors.", "inputs": [], "outputs": ["list of errors; a chain stops on any error"], "reads": [G], "writes": [], "then": []},
        "generate": {"does": "Add a candidate node (question, bottleneck, hypothesis, algorithm, planned implementation, ...) with its priors.", "inputs": ["id", "type", "path", "title", "summary", "priors", "edges"], "outputs": ["new node"], "reads": [G], "writes": [G], "then": ["validate", "propagate"]},
        "expand": {"does": "Tree-of-thoughts step: a child candidate under a question / bottleneck (derived_from) or a hypothesis (specialises); it inherits path and bottleneck.", "inputs": ["parent id", "child id", "title", "summary", "priors"], "outputs": ["new node", "edge to the parent"], "reads": [G], "writes": [G], "then": ["validate", "propagate"]},
        "evaluate": {"does": "Record a result on a node (evidence file must exist) and update status, stage and classification.", "inputs": ["node id", "outcome", "evidence file", "note", "status / stage / classification"], "outputs": ["evidence entry", "new status"], "reads": [G, "the evidence file"], "writes": [G], "then": ["validate", "propagate"]},
        "combine": {"does": "Cross-branch invention: a combined_invention node derived from two nodes with the expected interaction stated; factors are never multiplied.", "inputs": ["node a", "node b", "new id", "expected interaction", "prediction", "incompatibilities"], "outputs": ["new node", "derived_from and can_combine_with edges"], "reads": [G], "writes": [G], "then": ["validate", "propagate"]},
        "reopen": {"does": "Put a refuted, deferred or closed node back among the candidates, with the reason.", "inputs": ["node id", "reason", "new prior"], "outputs": ["status reopened"], "reads": [G], "writes": [G], "then": ["validate", "propagate"]},
        "propagate": {"does": "Push evidence along edges: recompute every candidate's current probability and impact from its prior and its neighbours' statuses; list reopen candidates.", "inputs": ["parameters.factors"], "outputs": ["selection.p_current", "selection.impact_current", "selection.graph_terms", "meta.reopen_candidates"], "reads": [G, O], "writes": [G], "then": ["select"]},
        "select": {"does": "Rank open candidates by expected value with and without the graph terms, add the exploration bonus, apply the allocation targets, write the next experiments.", "inputs": ["budget (container-hours)", "parameters"], "outputs": ["two rankings", "picks"], "reads": [G, O], "writes": [NX, G], "then": ["render"]},
        "render": {"does": "Regenerate the Markdown views of the graph and of the discovery lineage.", "inputs": [], "outputs": [], "reads": [G, "research/DISCOVERY_LINEAGE.json"], "writes": views, "then": []},
        "set": {"does": "Legacy graph_tool command: edit fields of a node by hand.", "inputs": ["node id", "key value pairs"], "outputs": [], "reads": [G], "writes": [G], "then": ["validate", "propagate"]},
        "edge": {"does": "Add a typed edge.", "inputs": ["from", "to", "type"], "outputs": ["edge"], "reads": [G], "writes": [G], "then": ["validate", "propagate"]},
    }
    ops["edges"] = [{"from": k, "to": t, "type": "then"} for k, v in ops["operations"].items() for t in v["then"]]
    ops["parameters"] = dict(rc.DEFAULT_PARAMS, default_budget_hours=96)
    ops["runs"] = []          # the log restarts at the migration

    # ---- nodes created THROUGH the controller's operations (logged in OPERATION_GRAPH.json)
    def op(name, args, do):
        return rc.run(name, g, ops, args, do=do, quiet=True)

    def comb(a, b, i, **kw):
        op("combine", dict(a=a, b=b, id=i), lambda: {"node": rc.combine(g, a, b, i, **kw)["id"]})

    def exp(parent, i, title, summary, **kw):
        op("expand", dict(parent=parent, id=i), lambda: {"node": rc.expand(g, parent, i, title, summary, **kw)["id"]})

    def gen(i, type_, path, title, summary, edges=(), **kw):
        op("generate", dict(id=i, type=type_), lambda: {"node": rc.generate(g, i, type_, path, title, summary, edges=edges, **kw)["id"]})

    comb("C5", "ALG-2LEVEL", "CI-TRUNK-SHORTLIST", title="Global trunk once per K tokens + short-list local decoder",
         interaction="The trunk's cost is divided by K while the tiny index-backed decoder still emits every token, so the per-token core stays inside the CPU budget and the d^2-versus-d shrinkage of M18(c) applies only to the small local part.",
         prediction="Cost per token = trunk/K + local core + head: with a D = 256, 4-layer trunk about 3.1 M multiply-adds per call, 0.79 M per token at K = 4 (experiments/tasks/p5.md); the quality is what is being measured.",
         incompatibilities="The local decoder may be too weak to use a stale block summary; Block Transformer and MegaByte are known prior art.",
         evidence=[E("experiments/tasks/p5.md", "task brief")], status="proposed", stage=2, allocation="unconventional", path="C", bottleneck=["BN3", "BN1"],
         experiment="experiments/tasks/p5.md", falsifier="does not reach the published 3M model's bits/byte at >= 26,000 bytes/s (the question of the brief)",
         p=0.25, impact=7, cost_hours=15.5, info_gain=0.7, basis="judgment of worker c1; components C5 (p 0.3) and the working two-level head", success="3M-model quality at >= 10x its bytes/s")
    g["edges"].append({"from": "IMPL-p5", "to": "CI-TRUNK-SHORTLIST", "type": "derived_from"})
    comb("A1", "ALG-2LEVEL", "CI-TINY-DRAFTER", title="The tiny two-level model as a free draft model for lossless speculation",
         interaction="The tiny model generates 10,000-60,000 tokens/s on one CPU thread, hundreds of times faster than the model it drafts for, so drafts cost nothing and can be long or several in parallel; the gain is bounded by how often its greedy token equals the target's.",
         prediction="None quantified in the source; token and pass counts are the primary result (experiments/tasks/p7.md).",
         incompatibilities="Agreement with the target, not likelihood of the text, is what matters; a drafter trained for likelihood may agree too rarely.",
         evidence=[E("experiments/tasks/p7.md", "task brief")], status="proposed", stage=2, allocation="existing_generalisation", path="A", bottleneck=["QA"],
         experiment="experiments/tasks/p7.md", falsifier="tokens per target pass no higher than suffix-match drafts alone",
         p=0.35, impact=4, cost_hours=15.5, info_gain=0.5, basis="judgment of worker c1", success="more tokens per target pass than suffix-match drafts, exactly")
    g["edges"].append({"from": "IMPL-p7", "to": "CI-TINY-DRAFTER", "type": "derived_from"})
    comb("N5", "ALG-COUNTTAIL", "CI-BIGVOCAB-COUNTTAIL", title="Very large vocabulary made free by the short-list head and a count tail",
         interaction="With a short-list head and a count-model tail the output cost is 64 candidates whatever the vocabulary size, so tokens can be whole words and multi-word chunks: each step emits more bytes at no cost in arithmetic.",
         prediction="None quantified in the brief; IDEAS_ROUND3.md N5 expects 1.6-2.2x bytes/s within +-0.01 bits/byte.",
         incompatibilities="Sparser counts per token, more escapes, slower index lookups, under-trained embeddings (experiments/tasks/q2.md).",
         evidence=[E("experiments/tasks/q2.md", "task brief"), E(IDEAS, "N5")], status="proposed", stage=2, allocation="unconventional", path="C", bottleneck=["BN1"],
         experiment="experiments/tasks/q2.md", falsifier="no vocabulary gives more bytes/s at equal or better bits/byte",
         p=0.3, impact=3, cost_hours=17.5, info_gain=0.4, basis="judgment of worker c1 from IDEAS_ROUND3.md N5 (35% for >= 2x)", success=">= 1.5x bytes/s at equal bits/byte")
    g["edges"].append({"from": "IMPL-q2", "to": "CI-BIGVOCAB-COUNTTAIL", "type": "derived_from"})
    comb("N7", "C5", "CI-MIXHEAD-TRUNK", title="Context-mixing head under a larger, amortised core",
         interaction="IDEAS_ROUND3.md lists 'use as the head under a larger core' as what is still new in N7: a head with no matrix product leaves the whole per-token arithmetic budget to a core that runs once per K tokens.",
         prediction="None quantified in the source; to be derived after workers n7 and p5 report.",
         incompatibilities="Both components are unproven; the mixing head stays in the tiny-quality regime.",
         evidence=[E(IDEAS, "N7 'Still new'")], status="proposed", stage=1, allocation="unconventional", path="C", bottleneck=["BN1", "BN3"],
         experiment="Not designed yet: needs the results of n7 (does the mixing head reach 5.60 bits at >= 160k tok/s) and p5 (does a trunk help the tiny decoder).",
         falsifier="either component fails its own falsifier", cost_hours=48, info_gain=0.5, impact=7,
         basis="created by the combine operation: p = 0.8 x min(p of N7, p of C5); cost and impact are judgments of worker c1", success="the combined model beats both components at matched cost")

    exp("A2", "A2-REP", "Lossless speculation on a repetitive workload (code edits, SQL)",
        "EXP-03 on a workload with repetitive outputs, where prior art reports the largest speculation gains; the project's own extraction and closed-QA prompts already give 3.2-3.7 tokens per pass.",
        evidence=[E(NEXT, "section 4"), E(FAILED, "A2 'Reopen if'"), E(R135, "M15", "information extraction 3.70, closed QA 3.24 tokens per pass")],
        status="proposed", stage=2, allocation="existing_generalisation", assumptions="A repetitive workload is available locally (code edits or SQL).",
        predictions=["tokens per pass well above the 2.06 of open-ended chat answers; prior art reports 5x (FAILED_APPROACHES.md)"],
        experiment="experiments/03a_generate.py + 03b_replay.py on a code-edit or SQL prompt set", falsifier="tokens per pass <= 2.5 on such a workload",
        p=0.5, impact=4, cost_hours=6, info_gain=0.5, basis="judgment of worker c1 from the task breakdown of M15", success=">= 3 tokens per pass, exact")
    # planned verification experiments taken from the audit and the worker notes (implementation nodes, status planned)
    PV = dict(status="planned", classification="none", stage=0)
    gen("V-D256-MIX", "implementation", "C", "Like-for-like mixture comparison at d = 256",
        "Audit finding 4: at d = 256 the two-level head was never compared with a plain mixture on identical positions; the available numbers (5.175 on the harder half with a whole-corpus tier against 5.384) suggest it loses by more than 0.1 bit.",
        edges=[("V-D256-MIX", "NR-M18B-MIX", "derived_from"), ("NR-M18B-MIX", "V-D256-MIX", "requires_verification")],
        evidence=[E(AUDIT, "finding 4"), E(MR, "M20.4")], allocation="replication_falsification", bottleneck=["BN1"],
        experiment="experiments/w1_two_level_halves.py plus the 50%-index Kneser-Ney mixture (experiments/w1_count_baseline_50pct.py) for the w2 / w3 pair; the checkpoints are not in git, so both d = 256 models are retrained (about 66 min each)",
        falsifier="the head is within 0.03 bit of the same-index mixture at d = 256",
        p=0.7, impact=3, cost_hours=3, info_gain=0.5, basis="judgment of worker c1 from audit finding 4; cost from the wall-clock of worker_w2_notes.md and worker_w3_notes.md", success="the gap at d = 256 is measured on identical positions", **PV)
    gen("V-CACHE-DECODE", "implementation", "C", "Decoding path and timing for the context-cache head",
        "M18(g): 'No decoding path or timing exists yet for the cache head'. Its 0.17 bit gain is so far a likelihood number only.",
        edges=[("V-CACHE-DECODE", "ALG-CACHEHEAD", "derived_from"), ("ALG-CACHEHEAD", "V-CACHE-DECODE", "requires_verification")],
        evidence=[E(MR, "M18(g)"), E("results/worker_w6_notes.md", "M18(g)")], allocation="implementation_evaluation", bottleneck=["BN1"],
        experiment="a compiled decoding path for implementations/escape_cache_lm.py in the style of tiny_infer_fast.py, tested against PyTorch, timed in one session with the plain head",
        falsifier="exact greedy with the cache head is more than 20% slower than the plain head",
        p=0.6, impact=3, cost_hours=8, info_gain=0.4, basis="judgment of worker c1", success="the cache head keeps most of the plain head's decoding speed", **PV)
    gen("V-PRIOR-2026", "implementation", "none", "Re-verify the 2026 citations of PRIOR_ART.md",
        "NEXT_ACTIONS.md section 4: the cloud session could not reach arXiv when PRIOR_ART.md was written; the environment now allows arxiv.org.",
        edges=[("V-PRIOR-2026", "Q3", "derived_from")],
        evidence=[E(NEXT, "section 4"), E("research/PRIOR_ART.md", "References that could not be verified in this pass")], allocation="prior_art_cross_discipline", bottleneck=["Q3"],
        experiment="fetch the abstract of every [S] / [U] entry of PRIOR_ART.md and mark it [V] or remove it", falsifier="a cited 2026 paper does not exist or says something else",
        p=0.8, impact=2, cost_hours=3, info_gain=0.4, basis="judgment of worker c1", success="every entry carries a verified label", **PV)
    gen("V-PRIOR-N", "implementation", "none", "Read the closest prior art for N1-N9",
        "IDEAS_ROUND3.md: 'every external source is [snippet]'; the task briefs tell workers to treat every reference there as unverified. Worker r1's sweep covers the round-2 ideas, not N1-N9.",
        edges=[("V-PRIOR-N", "Q3", "derived_from")] + [(n, "V-PRIOR-N", "requires_verification") for n in ("N1", "N2", "N3", "N7")],
        evidence=[E(IDEAS, "Prior-art limits; References"), E("experiments/tasks/r1.md", "scope of r1")], allocation="prior_art_cross_discipline", bottleneck=["Q3"],
        experiment="read Tandem Transformers, N-vium, TopK Language Models, Lngram v1/v2, COUNT, gated linear networks in full and compare point by point (method of experiments/tasks/r1.md)",
        falsifier="one of the running ideas is already published in full",
        p=0.5, impact=3, cost_hours=6, info_gain=0.6, basis="judgment of worker c1: the project re-discovered a 26-year-old idea once (PRIOR_ART.md 10b)", success="each N idea has a verified closest-prior-art entry and a defensible claim", **PV)
    gen("V-LAPTOP", "implementation", "none", "Run the laptop kit: every pending target-hardware measurement",
        "Every timing so far is a cloud CPU container and has not been reproduced on the target laptop (CURRENT_STATE.md). NEXT_ACTIONS.md section 1 lists the runs: EXP-03c on the GPU (decides whether D5 is a Level-1 result), EXP-05 on the laptop CPU, a tuned llama.cpp baseline, energy.",
        edges=[("V-LAPTOP", "IMPL-r2", "depends_on"), ("VD-SPEC", "V-LAPTOP", "requires_verification"), ("ALG-INT8SCREEN", "V-LAPTOP", "requires_verification"), ("A1", "V-LAPTOP", "depends_on")],
        evidence=[E(NEXT, "section 1"), E("experiments/tasks/r2.md", "task brief")], allocation="implementation_evaluation", resource="laptop",
        experiment="laptop/run_all.py (worker r2's kit) on the i5-10300H / GTX 1650 Ti", falsifier="-",
        p=0.9, impact=6, cost_hours=4, info_gain=0.9, basis="judgment of worker c1; the cost is a guess until the kit states its own time estimate", success="target-hardware numbers exist for every cloud timing", **PV)
    gen("V-M128", "implementation", "D", "m = 128 at the 80% index: is the flat index slope a coverage effect?",
        "Worker w4's hypothesis for the flat slope of M18(d): the shortlist's coverage grows slowly (66.5% -> 76.5% over the sweep) and tokens outside it are priced by the tiny core. 'The m = 128 run is the direct test of the coverage explanation; it had not finished when these notes were written.'",
        edges=[("V-M128", "NR-M18D", "derived_from")],
        evidence=[E("results/worker_w4_notes.md", "'What the numbers mean' item 3"), E("research/RESUME.md", "Swarm status: w4 'seed 2 and m=128 pending'")], allocation="replication_falsification", bottleneck=["BN2"],
        experiment="experiments/w4_queue.sh 3 w4_idx_0p8_m128:0.8:0:128 (queued on worker w4's branch); then the same at a small index fraction to get a slope",
        falsifier="m = 128 does not steepen the index slope", p=0.5, impact=3, cost_hours=2, info_gain=0.4,
        basis="judgment of worker c1; m = 256 bought only 0.06 bit at the 80% index (M17 variants)", success="the coverage explanation is confirmed or excluded", **PV)
    m128 = rc.node_map(g)["V-M128"]      # already queued on worker w4's branch, so it is not a free candidate
    m128.update(status="running", worker="w4", branch="main-io9rgj-w4", cost_hours=2,
                cost_basis="one training run of about 40 minutes plus evaluation (wall-clock of the sweep runs in worker_w4_notes.md); judgment",
                summary=m128["summary"] + " Status at migration: queued on worker w4's branch (RESUME.md: 'seed 2 and m=128 pending').")
    # a result that is in the repository but in no document, recorded with the evaluate operation
    op("evaluate", dict(id="AN2", outcome="mixed", file="results/exp04g_esc64_knprior_L0.json"),
       lambda: {"node": "AN2", "status": rc.evaluate(
           g, "AN2", "mixed", "results/exp04g_esc64_knprior_L0.json", status="open", ref="EXP-04g, prior=2, L=0",
           note="Kneser-Ney smoothed prior, no core: 5.991 bits/token against 6.056 with the raw share, i.e. 0.065 of the 0.33-0.45 bit gap to the count tier (5.723 / 5.606); the file is quoted in no document")["status"]})
    g["meta"]["counts"] = {"nodes": len(g["nodes"]), "edges": len(g["edges"]), "v1_nodes": 40, "v1_edges": len(v1["edges"])}
    errs = rc.validate(g)
    if errs:
        raise SystemExit("\n".join(errs))
    return g, ops


if __name__ == "__main__":
    g, ops = build(force="--force" in sys.argv)
    rc.run("propagate", g, ops, {}, quiet=True)     # propagate -> select -> render, as the operation graph says
    rc.save(g)
    rc.save(ops, rc.OPGRAPH)
    print(f"{len(g['nodes'])} nodes, {len(g['edges'])} edges written to {rc.GRAPH}")
