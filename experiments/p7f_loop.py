"""p7f: the real lossless speculative loop on a published TinyStories target with a free drafter (step 4 of task p7).

  python experiments/p7f_loop.py TARGET DRAFTER [ks=4,8,16 check=1 time=1 n_clean=60 n_mem=40 n_strict=0 rounds=3 tag= tau=0 machine=...]
     DRAFTER: a name understood by implementations/p7_factory.py, e.g.  tiny   tinyA   "self+context>=12|tinyA"
              "par:self+context;tinyA^"  = several drafts verified in one pass as rows of a batch (pass counts are checked
              against p7_replay.scan_multi; drafted positions there count duplicate rows too)
Prompts: the test and extra sets (p7_common.prompt_sets), flagged clean / memorised by results/p7_prompt_flags.json.
check=1  on ALL prompts, for plain greedy in this loop (k = 0) and for every k:
  (1) the output equals the plain greedy reference of p7a token for token (losslessness); a prompt that differs is
      listed with the position, the target's three best tokens there and the top-1/top-2 margin (numerical near-tie?);
  (2) the number of target passes equals the offline replay of the same drafter (p7_replay.build_table + scan).
  This part is not a timing and may run beside other jobs.
time=1   PyTorch, ONE thread, batch 1, KV cache ("cloud CPU child container, not target hardware", machine otherwise
  idle): the first n_clean clean, the first n_mem memorised and the first n_strict strict prompts (strict as in p7d; a
  strict prompt may also be among the clean ones and is then timed twice); plain greedy (the same loop with k = 0) and each k,
  interleaved, `rounds` rounds; per configuration the best round (by total time) is reported, for the clean prompts (the
  headline), the memorised prompts and both. alpha: median time of a pass over 1 + k positions behind an 80-token cache,
  relative to a one-position pass.
Out: results/p7_loop_<TARGET><tag>.json
"""
import gzip, json, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import p7_common as pc  # noqa: E402
import p7_replay as pr  # noqa: E402
import p7_factory as pf  # noqa: E402
import p7_loop as pl  # noqa: E402

TARGET, DRAFTER = sys.argv[1], sys.argv[2]
A = dict(ks="4,8,16", check=1, time=1, n_clean=60, n_mem=40, n_strict=0, rounds=3, tag="", tau=0.0, machine="unlabelled")
for kv in sys.argv[3:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(float(v)) if isinstance(A[k], (int, float)) else v
torch.set_num_threads(1)
KS = [int(x) for x in A["ks"].split(",")]
parts = [p for p in ("test", "extra") if os.path.exists(os.path.join(ROOT, "results", f"p7_ref_{TARGET}_{p}.json.gz"))]
items = [it for p in parts for it in json.load(gzip.open(os.path.join(ROOT, "results", f"p7_ref_{TARGET}_{p}.json.gz"), "rt"))["items"]]
FL = json.load(open(os.path.join(ROOT, "results", "p7_prompt_flags.json")))
dup = np.concatenate([np.asarray(FL["sets"][p]["dup"]) for p in parts])
assert [s for p in parts for s in FL["sets"][p]["story"]] == [it["story"] for it in items]
SUB = {"clean": np.flatnonzero(dup == 0), "memorised": np.flatnonzero(dup == 1), "all": np.arange(len(items))}
_sg = os.path.join(ROOT, "data", "p7", f"selfgen_{TARGET}.npz")
_seen = "seen65k" if os.path.exists(_sg) and len(np.load(_sg)["lens"]) > 16384 else "seen16k"
near, seen = (np.concatenate([np.asarray(FL["sets"][p][f]) for p in parts]) for f in ("near", _seen))
STRICT = np.flatnonzero((dup == 0) & (near == 0) & (seen == 0))            # as in p7d: clean, no near-duplicate, prompt unseen
model = pc.load_target(TARGET)
drafter = pf.make(DRAFTER, TARGET)
MULTI = DRAFTER.startswith("par:")                  # several drafts per pass (rows of a batch)
if A["tau"] > 0:
    assert not MULTI
    drafter = pr.ConfCut(drafter, np.log(A["tau"]))


def spec(prompt, k):
    return pl.decode_multi(model, prompt, drafter, k) if MULTI else pl.decode(model, prompt, drafter, k)


R = {"target": f"roneneldan/TinyStories-{TARGET}", "drafter": DRAFTER, "confidence_cut_tau": A["tau"], "parts": parts,
     "machine": A["machine"], "threads": torch.get_num_threads(), "torch": torch.__version__,
     "prompts": {s: int(len(v)) for s, v in SUB.items()}, "reference_tokens": sum(len(it["gen"]) for it in items),
     "exactness": {}, "timing": {}}
out_path = os.path.join(ROOT, "results", f"p7_loop_{TARGET}{A['tag']}.json")


@torch.no_grad()
def diagnose(i, g):
    """where and how output g of prompt i leaves the reference: the three best tokens of the target there (one full pass
    over the reference prefix) and the margin recorded when the reference was generated."""
    it = items[i]
    j = next((j for j, (x, y) in enumerate(zip(g, it["gen"])) if x != y), min(len(g), len(it["gen"])))
    lg = model(input_ids=torch.tensor([[pc.EOT, pc.NL] + it["prompt"] + it["gen"][:j]])).logits[0, -1]
    top = torch.topk(lg, 3)
    return {"prompt": int(i), "clean": bool(dup[i] == 0), "position": j, "reference_token": it["gen"][j] if j < len(it["gen"]) else None,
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
        diff = []; pass_mismatch = 0; t0 = time.time(); tm = td = 0.0
        Tl = np.zeros(len(items), dtype=np.int64); Pl = np.zeros(len(items), dtype=np.int64); Dl = np.zeros(len(items), dtype=np.int64)
        same = np.ones(len(items), dtype=bool)
        for i, it in enumerate(items):
            g, p, dr, a, b, _ = spec(it["prompt"], k)
            Tl[i], Pl[i], Dl[i] = len(g), p, dr; tm += a; td += b
            if g != it["gen"]:
                diff.append(diagnose(i, g)); same[i] = False
            elif p != int(Ps[i]):
                pass_mismatch += 1
        e = {"prompts": len(items), "prompts_differing_from_reference": len(diff), "differences": diff,
             "identical_prompts_with_pass_count_different_from_replay": pass_mismatch,
             "seconds_all_prompts_not_a_timing": time.time() - t0, "target_seconds": tm, "draft_seconds": td, "by_subset": {}}
        for s, ix in SUB.items():
            if len(ix):
                e["by_subset"][s] = {"prompts": int(len(ix)), "identical_to_reference": int(same[ix].sum()),
                                     "tokens": int(Tl[ix].sum()), "passes": int(Pl[ix].sum()), "drafted_positions": int(Dl[ix].sum()),
                                     "tokens_per_pass": float(Tl[ix].sum() / Pl[ix].sum()),
                                     "replay_passes": int(Ps[ix].sum()), "replay_tokens_per_pass": float(Ts[ix].sum() / Ps[ix].sum()),
                                     "replay_drafted_positions": int(Ds[ix].sum()),
                                     "passes_equal_replay_on_identical_prompts": bool((Pl[ix][same[ix]] == Ps[ix][same[ix]]).all())}
        R["exactness"][str(k)] = e
        print("exact", k, {x: y for x, y in e.items() if x not in ("differences", "by_subset")}, e["by_subset"], diff[:3], flush=True)
        json.dump(R, open(out_path, "w"), indent=1)

# ---- timing: interleaved rounds on clean and memorised prompts ------------------------------------------------------------
if int(A["time"]):
    tix = np.concatenate([SUB["clean"][:int(A["n_clean"])], SUB["memorised"][:int(A["n_mem"])], STRICT[:int(A["n_strict"])]]).astype(int)
    grp = np.array(["clean"] * min(int(A["n_clean"]), len(SUB["clean"])) + ["memorised"] * min(int(A["n_mem"]), len(SUB["memorised"]))
                   + ["strict"] * min(int(A["n_strict"]), len(STRICT)))
    tclean = grp == "clean"
    cfgs = [0] + KS
    runs = {k: [] for k in cfgs}
    spec(items[tix[0]]["prompt"], KS[0]); pl.decode(model, items[tix[0]]["prompt"], None, 0)        # warm up
    not_identical = {k: 0 for k in cfgs}
    for rnd in range(int(A["rounds"])):
        for k in cfgs:
            rec = np.zeros((len(tix), 6))                # tokens, passes, drafted, wall, target seconds, draft seconds
            for j, i in enumerate(tix):
                it = items[i]
                t0 = time.perf_counter()
                g, p, dr, a, b, _ = spec(it["prompt"], k) if k else pl.decode(model, it["prompt"], None, 0)
                rec[j] = (len(g), p, dr, time.perf_counter() - t0, a, b)
                if rnd == 0 and g != it["gen"]:
                    not_identical[k] += 1
            runs[k].append(rec)
            print("round", rnd, "k", k, "tok/s", round(rec[:, 0].sum() / rec[:, 3].sum(), 2), flush=True)

    def agg(rec, m):
        T, P, Dr, w, tm, td = rec[m].sum(0)
        return {"tokens": int(T), "passes": int(P), "drafted_positions": int(Dr), "wall_seconds": float(w), "target_seconds": float(tm),
                "draft_seconds": float(td), "tok_per_s": float(T / w)}

    for s, m in (("clean", tclean), ("memorised", grp == "memorised"), ("strict", grp == "strict"), ("all", np.ones(len(tix), dtype=bool))):
        if not m.any():
            continue
        R["timing"][s] = {"prompts": int(m.sum())}
        best0 = None
        for k in cfgs:
            rr = [agg(rec, m) for rec in runs[k]]
            best = max(rr, key=lambda r: r["tok_per_s"])
            e = {"best_of_rounds": best, "all_rounds_tok_per_s": [r["tok_per_s"] for r in rr],
                 "tokens_per_pass": best["tokens"] / best["passes"], "drafted_positions_per_pass": best["drafted_positions"] / best["passes"],
                 "draft_seconds_per_pass": best["draft_seconds"] / best["passes"], "target_seconds_per_pass": best["target_seconds"] / best["passes"],
                 "draft_share_of_wall": best["draft_seconds"] / best["wall_seconds"]}
            if k == 0:
                best0, rr0 = best, rr
            else:
                e["wall_clock_speedup_vs_plain_greedy_same_session"] = best["tok_per_s"] / best0["tok_per_s"]
                e["speedup_same_round"] = [r["tok_per_s"] / q["tok_per_s"] for r, q in zip(rr, rr0)]
                e["speedup_if_drafting_were_free"] = (best["tokens"] / best["target_seconds"]) / (best0["tokens"] / best0["target_seconds"])
                e["outputs_differing_from_reference_in_round_0"] = not_identical[k]
            R["timing"][s]["greedy" if k == 0 else f"k={k}"] = e
    it = items[tix[0]]
    sec, al = pl.pass_cost(model, [pc.EOT, pc.NL] + it["prompt"] + it["gen"][:62])
    R["pass_seconds_by_k"] = {str(k): v for k, v in sec.items()}
    R["alpha_by_k"] = {str(k): v for k, v in al.items()}
    print("alpha", R["alpha_by_k"], flush=True)
    print(json.dumps({s: {c: (round(e["best_of_rounds"]["tok_per_s"], 1), round(e.get("wall_clock_speedup_vs_plain_greedy_same_session", 1.0), 3))
                          for c, e in v.items() if c != "prompts"} for s, v in R["timing"].items()}, indent=1), flush=True)
json.dump(R, open(out_path, "w"), indent=1)
