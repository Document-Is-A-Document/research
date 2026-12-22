"""Q1c (worker q1): single-stream CPU decoding speed of the gated two-exit models next to the plain two-level models,
all in ONE timing session, interleaved (implementations/tiny_infer_gated.py and tiny_infer_fast.py).

  python experiments/q1c_decode.py TAG "machine label" plain=ref_L0,ref_L1,ref_L2 gated=NAME:top:0.3,NAME:mlptok:0.5,... [nseq=50 reps=3 verify=8]
     plain : plain two-level checkpoints of q1a_train.py (exits=1), decoded with tiny_infer_fast.generate_escape_fast
     gated : NAME:GATE:FRACTION  -> gate GATE of results/q1_curve_NAME.json at the threshold chosen on the held-out
             train slice for that target fraction of full-exit tokens; NAME:always / NAME:never = one exit only
             NAME:theta:P  -> top-probability gate at threshold P (models whose curve was scored with the gate in the loop)
             NAME:GATE:@X or NAME:theta:@X -> the cheapest MEASURED point of that curve whose clean bits/byte is within X of
                                              the plain model `ref` (default ref_L1; or a fourth field: NAME:GATE:@X:REF);
                                              X = 0 for equal bits/byte
Protocol of experiments/06e: greedy, KV cache, batch 1, ONE thread, 100 new tokens after a 16-token prompt (separator +
first 15 tokens of an evaluation story), the first `nseq` evaluation stories with >= 40 tokens that are NOT in the train
file (dup = 0 in results/tinystories_eval_v1_flags.json: data contamination notice). Each configuration is
timed `reps` times in each of two passes over all configurations (so every configuration is interleaved with every
other); reported: best of the first pass, best of the second pass (the repeat), best overall; with passes=N also the
best of every pass and the median over passes (the shared host's speed drifts by tens of percent within minutes).
Modes: exact greedy (tail on demand; int8-screened full product, same tokens as the unscreened one) and head-only
(tail never evaluated: approximate). Bytes/s = UTF-8 bytes of the decoded new tokens / seconds. Tokens/s counts the
100 new tokens against the whole time (prompt included, as 06e does); "us per token after the first" removes the
prompt: (time for 100 new tokens - time for the prompt and one new token) / 99. The gated engine reads prompt positions
as skipped positions (keys/values only) when no exit depends on the gate pattern, the plain engine runs the core on
them: the prompt is cheaper for the gated model by construction.
Check: for the first `verify` prompts the engine's exact-greedy tokens are compared with the PyTorch model's
(gated_tools.reference_generate; plain models: tiny_infer.generate_escape, the reference engine).
Out: results/q1_decode_<TAG>.json.     Cloud CPU child container, NOT target hardware.
"""
import json, os, sys, time
import numpy as np
import torch
from tokenizers import Tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tiny_infer as ti  # noqa: E402
import tiny_infer_fast as tf  # noqa: E402
import tiny_infer_gated as tg  # noqa: E402
import tinystories_common as tc  # noqa: E402
import gated_tools as gt  # noqa: E402

TAG, machine = sys.argv[1], sys.argv[2]
A = dict(plain="", gated="", nseq=50, reps=3, verify=8, new=100, screen=1, ref="ref_L1", passes=2)
for kv_ in sys.argv[3:]:
    k, v = kv_.split("=", 1)
    A[k] = type(A[k])(float(v)) if isinstance(A[k], (int, float)) else v
torch.set_num_threads(1)
inf = tc.info()
SEP, V = inf["sep_id"], inf["vocab"]
tk = Tokenizer.from_file(os.path.join(ROOT, "data", "tok", "ts_bpe8k_tokenizer.json"))
ev = tc.load_eval().astype(np.int64)
story_starts = np.flatnonzero(ev[:-1] == SEP)
PROMPT, NEW, NSEQ = 16, int(A["new"]), int(A["nseq"])
# data contamination notice: prompts only from evaluation stories that are NOT in the train file (dup = 0)
DUP = json.load(open(gt.FLAGS_FILE))["dup"]
starts = [int(s) for k, (s, e) in enumerate(zip(story_starts, list(story_starts[1:]) + [len(ev)])) if e - s >= 40 and DUP[k] == 0][:NSEQ]
IDX = tc.cached_index(200_000_000, V)
E = tf.prepare_index_escape(*IDX)
nbytes = lambda toks: len(tk.decode([int(t) for t in toks], skip_special_tokens=False).encode("utf-8"))

CFG = {}          # label -> dict(run=callable(prompt, tail_mode) -> (tokens, n_full, n_tail), info=..., verify=callable)
for name in [n for n in A["plain"].split(",") if n]:
    meta = json.load(open(os.path.join(ROOT, "results", f"q1_{name}.json")))
    state = torch.load(os.path.join(ROOT, "data", "ckpt", f"q1_{name}.pt"), map_location="cpu")
    W, heads, ew, eb, a, off = ti.load_escape(state)
    FW = tf.prepare(W)
    SC = tf.prepare_screen(FW[0]) if int(A["screen"]) else tf.NO_SCREEN
    m = int(meta["args"]["m"])

    def run(p, mode, n_new=NEW, FW=FW, heads=heads, ew=ew, eb=eb, a=a, off=off, SC=SC, m=m):
        o = tf.generate_escape_fast(p, n_new, m, mode, *FW, heads, ew, eb, a, off, *E, *SC)
        return o[0], n_new, o[1]

    def ver(p, W=W, heads=heads, ew=ew, eb=eb, a=a, off=off, m=m):
        return ti.generate_escape(p, NEW, m, 0, *W, heads, ew, eb, a, off, *IDX)[0]
    CFG[f"plain:{name}"] = {"run": run, "verify": ver, "info": {"kind": "plain", "model": name, "d": int(meta["args"]["d"]), "L": int(meta["args"]["L"]),
                                                                  "bits_per_byte_clean": meta["eval_clean"]["full"]["bits_per_byte_excl_first_token"],
                                                                  "bits_per_byte_strict": meta["eval_strict"]["full"]["bits_per_byte_excl_first_token"],
                                                                  "bits_per_byte_all_contaminated": meta["eval"]["full"]["bits_per_byte_excl_first_token"],
                                                                  "top1_clean": meta["eval_clean"]["full"]["top1_acc_exact_greedy_content"],
                                                                  "tail_rate_clean": meta["eval_clean"]["full"]["frac_positions_greedy_needs_tail"]}}
MODELS = {}
for spec in [s for s in A["gated"].split(",") if s]:
    parts = spec.split(":")
    name, gname = parts[0], parts[1]
    refname = parts[3] if len(parts) > 3 else A["ref"]      # NAME:GATE:@X:REF = within X bits/byte of the plain model REF
    if name not in MODELS:
        model, meta = gt.load_model(name, IDX)
        G = tg.prepare_gated(model)
        MODELS[name] = (model, meta, G, tf.prepare_screen(G[0]) if int(A["screen"]) else tf.NO_SCREEN, tg.cfg(model))
    model, meta, G, SC, cf = MODELS[name]
    info = {"kind": "gated", "model": name, "gate": gname, "d": int(meta["args"]["d"]), "L": int(meta["args"]["L"]), "kv": meta["args"]["kv"],
            "exit_layer": int(meta["args"]["exit_layer"])}
    def tf_info(row):
        e = row["eval"]
        return {"bits_per_byte_clean": e["clean"]["bits_per_byte_excl_first_token"], "bits_per_byte_strict": e["strict"]["bits_per_byte_excl_first_token"],
                "bits_per_byte_all_contaminated": e["all"]["bits_per_byte_excl_first_token"], "frac_full_teacher_forced_clean": e["clean"]["frac_full"],
                "top1_clean": e["clean"]["top1_exact_greedy_content"], "tail_rate_clean": e["clean"]["tail_rate_exact_greedy"],
                "madds_per_token_head_only_clean": e["clean"]["madds_per_token_head_only"], "madds_per_token_exact_greedy_clean": e["clean"]["madds_per_token_exact_greedy"]}

    if gname in ("always", "never"):
        gate = gt.Gate(gname)
        cp = os.path.join(ROOT, "results", f"q1_curve_{name}.json")
        if os.path.exists(cp):
            info.update(tf_info(json.load(open(cp))["gates"]["top"][-1 if gname == "always" else 0]))   # the end points of the measured curve
        else:                                               # no curve (e.g. a model without core): the exit's own evaluation
            ex = "full" if gname == "always" else "cheap"
            info.update(bits_per_byte_clean=meta["eval_clean"][ex]["bits_per_byte_excl_first_token"], bits_per_byte_strict=meta["eval_strict"][ex]["bits_per_byte_excl_first_token"],
                        bits_per_byte_all_contaminated=meta["eval"][ex]["bits_per_byte_excl_first_token"], frac_full_teacher_forced_clean=float(gname == "always"),
                        top1_clean=meta["eval_clean"][ex]["top1_acc_exact_greedy_content"], tail_rate_clean=meta["eval_clean"][ex]["frac_positions_greedy_needs_tail"])
    elif gname == "theta":                                  # top-probability gate at a fixed threshold (curves scored with the gate in the loop)
        curve = json.load(open(os.path.join(ROOT, "results", f"q1_curve_{name}.json")))
        if parts[2].startswith("@"):
            loss = float(parts[2][1:])
            refb = json.load(open(os.path.join(ROOT, "results", f"q1_{refname}.json")))["eval_clean"]["full"]["bits_per_byte_excl_first_token"]
            ok_rows = [r for r in curve["gates"]["top"] if r["eval"]["clean"]["bits_per_byte_excl_first_token"] <= refb + loss]
            if not ok_rows:
                print(f"SKIPPED {spec}: the curve never reaches {refname} + {loss} bits/byte", flush=True)
                continue
            row = min(ok_rows, key=lambda r: r["eval"]["clean"]["frac_full"])
            info.update(chosen_as=f"cheapest measured point within +{loss} clean bits/byte of {refname} ({refb:.4f})")
            th = float(row["theta"])
        else:
            th = float(parts[2])
            row = min(curve["gates"]["top"], key=lambda r: abs((r.get("theta") if r.get("theta") is not None else -9) - th))
            assert abs(row["theta"] - th) < 1e-9, f"theta {th} is not on the measured curve of {name}"
        gate = gt.Gate("never") if th <= 0 else (gt.Gate("always") if th > 1 else gt.Gate("top", float(np.log(th))))
        info.update(theta=th, **tf_info(row))
    else:
        curve = json.load(open(os.path.join(ROOT, "results", f"q1_curve_{name}.json")))
        if parts[2].startswith("@"):
            # the cheapest MEASURED point of the curve whose clean bits/byte is within the given loss of the plain reference
            loss = float(parts[2][1:])
            refb = json.load(open(os.path.join(ROOT, "results", f"q1_{refname}.json")))["eval_clean"]["full"]["bits_per_byte_excl_first_token"]
            ok_rows = [r for r in curve["gates"][gname] if r["eval"]["clean"]["bits_per_byte_excl_first_token"] <= refb + loss]
            if not ok_rows:
                print(f"SKIPPED {spec}: the curve never reaches {refname} + {loss} bits/byte", flush=True)
                continue
            row = min(ok_rows, key=lambda r: r["eval"]["clean"]["frac_full"])
            info.update(chosen_as=f"cheapest measured point within +{loss} clean bits/byte of {refname} ({refb:.4f})")
            frac = row["target_frac"]
        else:
            frac = float(parts[2])
            row = min(curve["gates"][gname], key=lambda r: abs(r["target_frac"] - frac))
            assert abs(row["target_frac"] - frac) < 1e-9, f"fraction {frac} is not on the measured curve of {name}"
        th = row["threshold_on_score"]
        if gname == "top":
            gate = gt.Gate("top", -th)
        else:
            z = np.load(os.path.join(ROOT, "data", "q1", f"{name}_gates.npz"))
            net = {k: z[f"{gname}__{k}"] for k in ("W1", "b1", "w2", "b2", "mu", "sd", "tokbias")}
            net["b2"] = float(net["b2"]); net["tokbias"] = None if net["tokbias"].size == 0 else net["tokbias"]
            gate = gt.Gate("net", th, net)
        info.update(target_frac=frac, threshold_on_score=th, **tf_info(row))
    gm, gthr, GN = gate.engine_args(V)
    m = int(meta["args"]["m"])

    def run(p, mode, n_new=NEW, G=G, SC=SC, cf=cf, gm=gm, gthr=gthr, GN=GN, m=m):
        o = tg.generate_gated(p, n_new, m, mode, gm, gthr, False, *cf, *G, *GN, *E, *SC)
        return o[0], o[1], o[2]

    def ver(p, model=model, gate=gate):
        return gt.reference_generate(model, p, NEW, gate)[0]
    CFG[f"gated:{spec}"] = {"run": run, "verify": ver, "info": info}

R = {"tag": TAG, "machine": machine, "threads": 1, "prompt_tokens": PROMPT, "new_tokens": NEW, "sequences": NSEQ, "reps_per_pass": int(A["reps"]), "passes": int(A["passes"]),
     "int8_screen": bool(int(A["screen"])), "prompts": "first stories of the evaluation set with >= 40 tokens that are not in the train file (dup = 0)",
     "configs": {}}
prompts = [ev[s:s + PROMPT] for s in starts]
for label, c in CFG.items():                                   # compile + correctness check
    c["run"](prompts[0], 0); c["run"](prompts[0], 2)
    nv = min(int(A["verify"]), NSEQ)
    same = [bool((c["run"](p, 0)[0] == c["verify"](p)).all()) for p in prompts[:nv]]
    c["info"]["exact_greedy_equals_reference_on_prompts"] = f"{sum(same)}/{nv}"
    print(label, "verified", c["info"]["exact_greedy_equals_reference_on_prompts"], flush=True)
NP = int(A["passes"])
times = {(label, mode): [[] for _ in range(NP)] for label in CFG for mode in (0, 2, "prompt")}
last = {}
for label, c in CFG.items():                                   # warm-up pass over every configuration, not timed
    for p in prompts:
        c["run"](p, 0)
for pss in range(NP):
    for rep in range(int(A["reps"])):
        for label, c in CFG.items():
            for mode in (0, 2):
                t0 = time.perf_counter()
                res = [c["run"](p, mode) for p in prompts]
                times[(label, mode)][pss].append(time.perf_counter() - t0)
                last[(label, mode)] = res
            t0 = time.perf_counter()                                  # the prompt and ONE new token (head-only): the fixed cost
            for p in prompts:
                c["run"](p, 2, 1)
            times[(label, "prompt")][pss].append(time.perf_counter() - t0)
for label, c in CFG.items():
    row = dict(c["info"])
    for mode, mname in ((0, "exact_greedy"), (2, "head_only")):
        res = last[(label, mode)]
        nb = sum(nbytes(r[0][PROMPT:]) for r in res)
        pb = [min(t) for t in times[(label, mode)]]                  # best of each pass
        t1, t2 = pb[0], pb[1]
        best = min(pb)
        tp = min(min(t) for t in times[(label, "prompt")])
        row[mname] = {"seconds_best_pass1": t1, "seconds_best_pass2": t2, "tokens_per_s_pass1": NSEQ * NEW / t1, "tokens_per_s_pass2": NSEQ * NEW / t2,
                      "tokens_per_s_best": NSEQ * NEW / best, "us_per_token_best": 1e6 * best / (NSEQ * NEW), "generated_utf8_bytes": nb,
                      "tokens_per_s_by_pass": [NSEQ * NEW / t for t in pb], "tokens_per_s_median_of_passes": NSEQ * NEW / float(np.median(pb)),
                      "us_per_token_after_the_first_median_of_passes": 1e6 * (float(np.median(pb)) - float(np.median([min(t) for t in times[(label, "prompt")]]))) / (NSEQ * (NEW - 1)),
                      "seconds_prompt_plus_one_token_best": tp, "us_per_token_after_the_first_best": 1e6 * (best - tp) / (NSEQ * (NEW - 1)),
                      "bytes_per_s_pass1": nb / t1, "bytes_per_s_pass2": nb / t2, "bytes_per_s_best": nb / best,
                      "frac_full_exit_free_running": sum(int(r[1]) for r in res) / (NSEQ * NEW),
                      "tail_evaluations_per_new_token": sum(int(r[2]) for r in res) / (NSEQ * NEW)}
    ex, ho = last[(label, 0)], last[(label, 2)]
    row["head_only_sequences_identical_to_exact"] = float(np.mean([(x[0] == y[0]).all() for x, y in zip(ex, ho)]))
    row["sample_continuation"] = tk.decode([int(t) for t in ex[0][0][:PROMPT]]) + " || " + tk.decode([int(t) for t in ex[0][0][PROMPT:]])
    R["configs"][label] = row
    print(label, {k: (round(v["tokens_per_s_best"]), round(v["bytes_per_s_best"]), round(v["frac_full_exit_free_running"], 3), round(v["tail_evaluations_per_new_token"], 3))
                  for k, v in row.items() if isinstance(v, dict) and "tokens_per_s_best" in v}, flush=True)
json.dump(R, open(os.path.join(ROOT, "results", f"q1_decode_{TAG}.json"), "w"), indent=1)
