"""p9 step 3: the real loop of tree-shaped lossless speculation (not a replay).

For each test prompt and each configuration: decode with implementations/tree_spec.tree_decode (one weight pass per
step over [uncached tokens] + [draft tree], tree attention mask, positions = depth, cache entries of the accepted
path kept by a gather). Checks: (1) the output equals the plain greedy reference of 03a token for token and the
plain greedy output of this run; (2) passes, drafted nodes and accepted lengths equal the offline replay;
(3) wall-clock against plain greedy ON THE MACHINE THIS RUNS ON (label passed in; configurations are interleaved
prompt by prompt so that drift of the shared machine cancels); (4) the per-node cost alpha as a function of N.
Rank tables are fitted on test prompts [150:300]; the loop runs on the first n_test prompts (all in [0:150]).

  python experiments/p9c_tree_loop.py [model_dir] [n_test] [threads] [machine_label] [tag] [configs comma-separated] [repeats]
With repeats > 1 the whole set is decoded that many times; counts come from the first time, timings are kept per
repeat and the fastest repeat of each configuration is the headline ("best of" protocol of COMMON.md).
Out: results/p9c_tree_loop_<model>_<tag>.json (de-duplicated store, the default) or ..._origstore.json (P9_STORE=orig)
"""
import os, sys, time
import numpy as np
import torch
from transformers import AutoModelForCausalLM
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p9_common import ROOT, N_FIT_FROM, SUFFIX, load, ranked_store, legacy_store, dump, td     # noqa: E402
import tree_spec as ts                                                                   # noqa: E402

model_dir = sys.argv[1] if len(sys.argv) > 1 else "models/SmolLM2-135M-Instruct"
n_test = int(sys.argv[2]) if len(sys.argv) > 2 else 100
threads = int(sys.argv[3]) if len(sys.argv) > 3 else 1
machine = sys.argv[4] if len(sys.argv) > 4 else "unlabelled"
tag = sys.argv[5] if len(sys.argv) > 5 else f"t{threads}"
want = sys.argv[6].split(",") if len(sys.argv) > 6 else ["greedy", "bf2_N16", "bf2_N64", "legacy_chain16"]
repeats = int(sys.argv[7]) if len(sys.argv) > 7 else 1
torch.set_num_threads(threads)
name = os.path.basename(model_dir.rstrip("/\\"))
G = load(name)
EOS, MAX_NEW = G["eos"], G["max_new"]
S, SL = ranked_store(G), legacy_store(G)
tests = G["test"][:n_test]
assert n_test <= N_FIT_FROM
tabs = td.fit_tables(td.teacher_forced(td.TreeDrafter(S, eos=EOS), G["test"][N_FIT_FROM:]))
model = AutoModelForCausalLM.from_pretrained(os.path.join(ROOT, model_dir), dtype=torch.float32).eval()
out_path = os.path.join(ROOT, "results", f"p9c_tree_loop_{name}_{tag}{SUFFIX}.json")


def policy(cname):
    if cname == "greedy":
        return {"kind": "none"}, None
    if cname.startswith("bf2_N"):
        return {"kind": "bestfirst", "table": tabs[2], "key_mode": 2, "N": int(cname[5:])}, None
    if cname.startswith("bf2_thr"):
        return {"kind": "bestfirst", "table": tabs[2], "key_mode": 2, "N": 512, "min_score": float(cname[7:])}, None
    if cname.startswith("legacy_chain"):
        return {"kind": "legacy", "N": int(cname[12:])}, {"store": SL, "ctx": True}
    if cname.startswith("chain"):
        trie, nn = td.make_trie(td.chain_paths(int(cname[5:])))
        return {"kind": "static", "trie": trie, "N": nn}, None
    raise ValueError(cname)


drafters = {}
for c in want:
    pol, leg = policy(c)
    drafters[c] = td.TreeDrafter(S, pol, eos=EOS, legacy=leg)
KEYS = ("t_draft", "t_prep", "t_prefill", "t_model", "t_cache")
R = {"model": name, **G["store_info"], "machine": machine, "threads": threads, "torch": torch.__version__, "n_test": len(tests),
     "store_tokens": int(S.n_tokens), "max_new": MAX_NEW, "tables_fitted_on": f"test prompts [{N_FIT_FROM}:{len(G['test'])}]",
     "note": "timings are for the machine named in 'machine' only; token and pass counts are hardware-independent",
     "configs": {c: {"tokens": 0, "passes": 0, "nodes": 0, "gathers": 0, "prompts_differing_from_reference": 0,
                     "prompts_differing_from_greedy_this_run": 0, "prompts_with_passes_unequal_replay": 0,
                     "prompts_with_accept_lengths_unequal_replay": 0, "replay_passes": 0, "replay_nodes": 0,
                     "wall_seconds": 0.0, **{k: 0.0 for k in KEYS}, "passes_per_prompt": []} for c in want}}

# warm-up (numba compilation, torch thread pool); not timed
for c in want:
    ts.tree_decode(model, tests[0]["prompt"], drafters[c], 8, EOS)

t_start = time.time()
R["repeats"] = repeats
timing = {c: [{"wall_seconds": 0.0, **{k: 0.0 for k in KEYS}} for _ in range(repeats)] for c in want}
for rep_i in range(repeats):
    for j, it in enumerate(tests):
        g0 = None
        for c in want:
            d = drafters[c]
            rep = td.replay(d, [it], MAX_NEW)[0]
            t0 = time.perf_counter()
            g, st = ts.tree_decode(model, it["prompt"], d, MAX_NEW, EOS)
            wall = time.perf_counter() - t0
            if c == "greedy":
                g0 = g
            r = R["configs"][c]
            tm = timing[c][rep_i]
            tm["wall_seconds"] += wall
            for k in KEYS:
                tm[k] += st[k]
            if rep_i == 0:
                r["tokens"] += len(g); r["passes"] += st["passes"]; r["nodes"] += st["nodes"]; r["gathers"] += st["gathers"]
                r["replay_passes"] += rep[1]; r["replay_nodes"] += rep[2]
                r["passes_per_prompt"].append(st["passes"])
            r["prompts_differing_from_reference"] += int(g != it["gen"])
            if g0 is not None:
                r["prompts_differing_from_greedy_this_run"] += int(g != g0)
            r["prompts_with_passes_unequal_replay"] += int(st["passes"] != rep[1] or st["nodes"] != rep[2])
            r["prompts_with_accept_lengths_unequal_replay"] += int(st["accepted_per_pass"] != rep[3])
        if j % 10 == 9 or j == len(tests) - 1:
            R["prompts_done"] = [rep_i, j + 1]
            R["timing_by_repeat"] = timing
            dump(R, out_path)
            print(rep_i, j + 1, round(time.time() - t_start), "s",
                  {c: (v["tokens"], v["passes"], v["prompts_differing_from_reference"], v["prompts_with_passes_unequal_replay"],
                       round(timing[c][rep_i]["wall_seconds"], 1)) for c, v in R["configs"].items()}, flush=True)
for c, r in R["configs"].items():                                  # headline timing = the fastest repeat
    best = min(timing[c], key=lambda x: x["wall_seconds"])
    r.update(best)
    r["tok_per_s_by_repeat"] = [r["tokens"] / x["wall_seconds"] for x in timing[c]]

g = R["configs"].get("greedy")
for c, r in R["configs"].items():
    r["tokens_per_pass"] = r["tokens"] / r["passes"]
    r["nodes_per_pass"] = r["nodes"] / r["passes"]
    r["tok_per_s"] = r["tokens"] / r["wall_seconds"]
    npass = r["passes"] - len(tests)                              # passes other than the one that reads the prompt
    r["model_ms_per_pass_after_prefill"] = 1e3 * r["t_model"] / max(npass, 1)
    r["overhead_ms_per_pass"] = {k[2:]: 1e3 * r[k] / r["passes"] for k in ("t_draft", "t_prep", "t_cache")}
    if g is not None and c != "greedy":
        r["wall_clock_ratio_vs_greedy_same_run"] = r["tok_per_s"] / g["tok_per_s"]
        r["wall_clock_ratio_vs_greedy_by_repeat"] = [a / b for a, b in zip(r["tok_per_s_by_repeat"], g["tok_per_s_by_repeat"])]
        c0 = g["t_model"] / (g["passes"] - len(tests))
        cost = (r["t_model"] + r["t_draft"] + r["t_prep"] + r["t_cache"]) / max(npass, 1)
        # alpha in the loop: extra cost of a pass per drafted node, relative to a one-token greedy pass of this run
        r["alpha_in_loop_model_only"] = (r["t_model"] / max(npass, 1) / c0 - 1) / max(r["nodes_per_pass"], 1e-9)
        r["alpha_in_loop_all_overheads"] = (cost / c0 - 1) / max(r["nodes_per_pass"], 1e-9)
dump(R, out_path)

# ---- per-node cost alpha(N): one pass over 1 + N positions on a ~150-token cache; tree mask vs plain chain
it = tests[0]
ctx = it["prompt"] + it["gen"][:64]
sizes = (0, 1, 2, 4, 8, 16, 32, 64, 128, 256)
rounds = {"tree": {N: [] for N in sizes}, "chain": {N: [] for N in sizes}}
with torch.no_grad():
    base = model(torch.tensor([ctx[:-1]]), use_cache=True).cache
    c = len(ctx) - 1
    for rnd in range(4):
        for N in sizes:
            for kind in ("tree", "chain"):
                tsamp = []
                for _ in range(7):
                    npar = np.array([i - 4 if i >= 4 else -1 for i in range(N)], dtype=np.int64)   # four chains
                    ndep = np.array([i // 4 + 1 for i in range(N)], dtype=np.int64)
                    ntok = np.full(N, 5, dtype=np.int64)
                    t0 = time.perf_counter()
                    if N == 0 or kind == "chain":
                        o = model(torch.tensor([[ctx[-1]] + [5] * N]), cache=base, use_cache=True, logits_to_keep=1 + N)
                    else:
                        ids, pos, mask = ts.tree_inputs([ctx[-1]], c, N, npar, ntok, ndep)
                        o = model(ids, attention_mask=mask, position_ids=pos, cache=base, use_cache=True, logits_to_keep=1 + N)
                    o.logits[0].argmax(-1).tolist()
                    tsamp.append(time.perf_counter() - t0)
                    base.crop(-(1 + N))
                rounds[kind][N].append(float(np.median(tsamp)))
R["alpha_microbenchmark"] = {"cache_tokens": c, "rounds": 4, "samples_per_round": 7, "statistic": "best round median",
                             "pass_seconds": {}, "alpha": {}, "round_medians": {}}
for kind in ("tree", "chain"):
    best = {N: min(v) for N, v in rounds[kind].items()}
    R["alpha_microbenchmark"]["pass_seconds"][kind] = {str(N): best[N] for N in sizes}
    R["alpha_microbenchmark"]["alpha"][kind] = {str(N): (best[N] / best[0] - 1) / N for N in sizes if N}
    R["alpha_microbenchmark"]["round_medians"][kind] = {str(N): rounds[kind][N] for N in sizes}
R["seconds"] = time.time() - t_start
dump(R, out_path)
print("alpha tree ", {k: round(v, 4) for k, v in R["alpha_microbenchmark"]["alpha"]["tree"].items()})
print("alpha chain", {k: round(v, 4) for k, v in R["alpha_microbenchmark"]["alpha"]["chain"].items()})
for c, r in R["configs"].items():
    print(c, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k not in ("passes_per_prompt",)})
