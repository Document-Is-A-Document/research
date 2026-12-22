"""p7f: the real lossless speculative loop on a published TinyStories target with a free drafter (step 4 of task p7).

  python experiments/p7f_loop.py TARGET DRAFTER [ks=4,8,16 n_time=100 rounds=3 tag= set=test check=1 machine=...]
     DRAFTER: a name understood by implementations/p7_factory.py, e.g.  tiny   tinyA   "self+context>=6|tinyA"
              "par:self+context;tinyA^"  = several drafts verified in one pass as rows of a batch (replay-identical
              pass counts are checked against p7_replay.scan_multi; drafted positions there count duplicate rows too)
Checks on ALL prompts of the set, for every k:
  (1) the output equals the plain greedy reference of p7a token for token (losslessness); a prompt that differs is
      listed with the position and the reference's top-1/top-2 logit margin there (a numerical near-tie or a bug);
  (2) the number of target passes equals the offline replay of the same drafter (p7_replay.build_table + scan).
Timing (PyTorch, ONE thread, batch 1, KV cache; "cloud CPU child container, not target hardware"): the first n_time
prompts, plain greedy (the same loop with k = 0) and each k, interleaved, `rounds` rounds, best round per configuration.
alpha: median time of a pass over 1 + k positions behind an 80-token cache, relative to a one-position pass.
Out: results/p7_loop_<TARGET><tag>.json
"""
import gzip, json, os, re, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import p7_common as pc  # noqa: E402
import p7_replay as pr  # noqa: E402
import p7_factory as pf  # noqa: E402
import p7_loop as pl  # noqa: E402

TARGET, DRAFTER = sys.argv[1], sys.argv[2]
A = dict(ks="4,8,16", n_time=100, rounds=3, tag="", set="test", check=1, tau=0.0, machine="unlabelled")
for kv in sys.argv[3:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(float(v)) if isinstance(A[k], (int, float)) else v
torch.set_num_threads(1)
KS = [int(x) for x in A["ks"].split(",")]
G = json.load(gzip.open(os.path.join(ROOT, "results", f"p7_ref_{TARGET}_{A['set']}.json.gz"), "rt"))
items = G["items"]
model = pc.load_target(TARGET)
drafter = pf.make(DRAFTER, TARGET)
MULTI = DRAFTER.startswith("par:")                  # several drafts per pass (rows of a batch)
if A["tau"] > 0:
    assert not MULTI
    drafter = pr.ConfCut(drafter, np.log(A["tau"]))


def spec(prompt, k):
    return pl.decode_multi(model, prompt, drafter, k) if MULTI else pl.decode(model, prompt, drafter, k)


R = {"target": f"roneneldan/TinyStories-{TARGET}", "drafter": DRAFTER, "confidence_cut_tau": A["tau"], "set": A["set"],
     "machine": A["machine"], "threads": torch.get_num_threads(), "torch": torch.__version__, "prompts": len(items),
     "reference_tokens": sum(len(it["gen"]) for it in items), "exactness": {}, "timing": {}}
out_path = os.path.join(ROOT, "results", f"p7_loop_{TARGET}{A['tag']}.json")



@torch.no_grad()
def diagnose(i, g):
    """where and how output g of prompt i leaves the reference: the two best tokens of the target there (one full pass
    over the reference prefix) and the margin recorded when the reference was generated."""
    it = items[i]
    j = next((j for j, (x, y) in enumerate(zip(g, it["gen"])) if x != y), min(len(g), len(it["gen"])))
    lg = model(input_ids=torch.tensor([[pc.EOT, pc.NL] + it["prompt"] + it["gen"][:j]])).logits[0, -1]
    top = torch.topk(lg, 3)
    return {"prompt": i, "position": j, "reference_token": it["gen"][j] if j < len(it["gen"]) else None,
            "loop_token": g[j] if j < len(g) else None, "top3_tokens_full_pass": top.indices.tolist(),
            "top1_minus_top2_full_pass": float(top.values[0] - top.values[1]),
            "top1_minus_top3_full_pass": float(top.values[0] - top.values[2]),
            "reference_margin_there": it["margin"][j] if j < len(it["margin"]) else None}


# ---- (1) + (2): losslessness and pass count on every prompt -------------------------------------------------------------
if int(A["check"]):
    t0 = time.time(); diff = []
    for i, it in enumerate(items):                       # the baseline loop (k = 0) must itself reproduce the reference
        g = pl.decode(model, it["prompt"], None, 0)[0]
        if g != it["gen"]:
            diff.append(diagnose(i, g))
    R["exactness"]["greedy_k0"] = {"prompts": len(items), "prompts_differing_from_reference": len(diff), "differences": diff,
                                   "seconds_all_prompts_not_a_timing": time.time() - t0}
    print("exact greedy", len(diff), diff[:5], flush=True)
    t0 = time.time()
    if MULTI:
        rows_tab, off_tab = pr.build_table_multi(items, drafter, K=max(KS))
    else:
        tab = pr.build_table(items, drafter, K=max(KS))
    R["replay_table_seconds"] = time.time() - t0
    for k in KS:
        Ts, Ps, Ds, Ls = pr.scan_multi(rows_tab, off_tab, k) if MULTI else pr.scan(tab["M"], tab["D"], tab["off"], k)
        T = P = Dr = 0; diff = []; pass_mismatch = 0; t0 = time.time(); tm = td = 0.0
        for i, it in enumerate(items):
            g, p, dr, a, b, _ = spec(it["prompt"], k)
            T += len(g); P += p; Dr += dr; tm += a; td += b
            if g != it["gen"]:
                diff.append(diagnose(i, g))
            elif p != int(Ps[i]):
                pass_mismatch += 1
        R["exactness"][str(k)] = {"prompts": len(items), "prompts_differing_from_reference": len(diff), "differences": diff,
                                  "tokens": T, "passes": P, "drafted_positions": Dr, "tokens_per_pass": T / P,
                                  "replay_passes": int(Ps.sum()), "replay_tokens_per_pass": float(Ts.sum() / Ps.sum()),
                                  "replay_drafted_positions": int(Ds.sum()),
                                  "identical_prompts_with_pass_count_different_from_replay": pass_mismatch,
                                  "seconds_all_prompts_not_a_timing": time.time() - t0, "target_seconds": tm, "draft_seconds": td}
        print("exact", k, {x: y for x, y in R["exactness"][str(k)].items() if x != "differences"}, diff[:5], flush=True)
        json.dump(R, open(out_path, "w"), indent=1)

# ---- timing: interleaved rounds on the first n_time prompts ---------------------------------------------------------------
sub = items[:int(A["n_time"])]
cfgs = [0] + KS
runs = {k: [] for k in cfgs}
spec(sub[0]["prompt"], KS[0]); pl.decode(model, sub[0]["prompt"], None, 0)        # warm up
for rnd in range(int(A["rounds"])):
    for k in cfgs:
        T = P = Dr = 0; tm = td = 0.0; t0 = time.perf_counter()
        for it in sub:
            g, p, dr, a, b, _ = spec(it["prompt"], k) if k else pl.decode(model, it["prompt"], None, 0)
            T += len(g); P += p; Dr += dr; tm += a; td += b
        wall = time.perf_counter() - t0
        runs[k].append({"tokens": T, "passes": P, "drafted_positions": Dr, "wall_seconds": wall, "target_seconds": tm,
                        "draft_seconds": td, "tok_per_s": T / wall})
        print("round", rnd, "k", k, runs[k][-1], flush=True)
g0 = max(runs[0], key=lambda r: r["tok_per_s"])
for k in cfgs:
    best = max(runs[k], key=lambda r: r["tok_per_s"])
    e = {"best_of_rounds": best, "all_rounds_tok_per_s": [r["tok_per_s"] for r in runs[k]],
         "tokens_per_pass": best["tokens"] / best["passes"], "drafted_positions_per_pass": best["drafted_positions"] / best["passes"],
         "draft_seconds_per_pass": best["draft_seconds"] / best["passes"], "target_seconds_per_pass": best["target_seconds"] / best["passes"],
         "draft_share_of_wall": best["draft_seconds"] / best["wall_seconds"]}
    if k:
        e["wall_clock_speedup_vs_plain_greedy_same_session"] = best["tok_per_s"] / g0["tok_per_s"]
        e["speedup_same_round"] = [r["tok_per_s"] / q["tok_per_s"] for r, q in zip(runs[k], runs[0])]
        e["speedup_if_drafting_were_free"] = (best["tokens"] / best["target_seconds"]) / (g0["tokens"] / g0["target_seconds"])
    R["timing"]["greedy" if k == 0 else f"k={k}"] = e
R["timing_prompts"] = len(sub)
it = sub[0]
sec, al = pl.pass_cost(model, [pc.EOT, pc.NL] + it["prompt"] + it["gen"][:62])
R["pass_seconds_by_k"] = {str(k): v for k, v in sec.items()}
R["alpha_by_k"] = {str(k): v for k, v in al.items()}
print("alpha", R["alpha_by_k"], flush=True)
json.dump(R, open(out_path, "w"), indent=1)
print(json.dumps(R["timing"], indent=1), flush=True)
