"""EXP-03b: offline replay of lossless speculative decoding with free suffix-match drafts.

Input : results/exp03_gen_<model>.json.gz  (from 03a)
Method: for every test prompt the exact greedy output y is known. A speculative pass at position t
        proposes a draft d (<= k tokens) from a store, the model would verify all drafted positions in
        one pass, accept the longest prefix of d that equals y[t:], and contribute one more token of its
        own. So a pass with L accepted tokens emits min(L + 1, T - t) tokens. Counting passes this way is
        exact for greedy decoding and independent of hardware; wall-clock is NOT measured here.
Stores: context (prompt + generated so far, prompt-lookup), human (Dolly human answers to the store
        prompts), self (the model's own greedy answers to the store prompts), and combinations
        (longest match order wins; ties go to the first store listed).
Out   : results/exp03b_replay_<model>.json

  python experiments/03b_replay.py [model_name] [dedup_prompts=1]
     dedup_prompts=1 (worker a1, audit finding 7): store entries whose prompt token sequence equals a test prompt's
       are removed from every store before the replay (the Dolly rows are disjoint, their contents are not), and
       the output goes to results/exp03b_replay_<model>_dedup.json with a "dedup_prompts" block that lists what was
       removed. Default 0 = unchanged behaviour and output file.
     dedup_prompts=2: stricter; additionally removes store entries whose Dolly row has the same non-empty context
       passage as a test row (same passage, different question; needs data/dolly/databricks-dolly-15k.jsonl).
       Output: results/exp03b_replay_<model>_dedup2.json.
  Options added by worker x1 (task x1, repetitive workloads; all default to the old behaviour and old output):
     hist=1        every summary also gets the acceptance-length distribution ("accepted_L_hist": share of passes and
                   share of emitted tokens by accepted length), quantiles of L and the per-prompt (tokens, passes).
     cluster=1     the bootstrap interval resamples clusters of prompts (items that share the "cluster" field, e.g.
                   two instructions for the same file) instead of single prompts.
     sections=a,b  which parts to run, from sources,min_order,policy,scaling,confidence (default: all five).
     ks=4,8,..     draft lengths of the source comparison (default 4,8,16,32,64).
     policies=PATH JSON file {"arms": {name: {EditDrafter keyword arguments, "use_store": bool}}}: each arm is
                   replayed with implementations/edit_drafts.py (the copy-pointer policies for edits) for every
                   draft length in ks ("k" in the arm is overridden) and reported under "edit_policies".
     tag=NAME      appended to the output file name.
"""
import gzip, json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from suffix_store import SuffixStore, ContextStore  # noqa: E402

name = sys.argv[1] if len(sys.argv) > 1 else "SmolLM2-135M-Instruct"
G = json.load(gzip.open(os.path.join(ROOT, "results", f"exp03_gen_{name}.json.gz"), "rt"))
SEP = G["vocab"] + 7
TAIL, MAX_N = 16, 16
test, store = G["test"], G["store"]
print(name, "test prompts", len(test), "store prompts", len(store), flush=True)
OPTS = dict(dedup_prompts=0)
XOPT = dict(hist="0", cluster="0", sections="sources,min_order,policy,scaling,confidence", ks="4,8,16,32,64", policies="", tag="")
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    if k in XOPT:
        XOPT[k] = v
    else:
        OPTS[k] = int(v)
SECTIONS = set(XOPT["sections"].split(","))
assert SECTIONS <= {"sources", "min_order", "policy", "scaling", "confidence"}, SECTIONS
KS = tuple(int(x) for x in XOPT["ks"].split(","))
HIST, CLUSTER = bool(int(XOPT["hist"])), bool(int(XOPT["cluster"]))
DEDUP = None
if OPTS["dedup_prompts"]:
    by_prompt = {}
    for j, s_ in enumerate(store):
        by_prompt.setdefault(tuple(s_["prompt"]), []).append(j)
    hit = [(i, by_prompt[tuple(t["prompt"])]) for i, t in enumerate(test) if tuple(t["prompt"]) in by_prompt]
    drop = sorted({j for _, js in hit for j in js})
    DEDUP = {"test_prompts_with_token_identical_store_prompt": len(hit),
             "their_generated_tokens": int(sum(len(test[i]["gen"]) for i, _ in hit)),
             "of_which_some_store_copy_has_the_identical_model_answer": int(sum(any(store[j]["gen"] == test[i]["gen"] for j in js) for i, js in hit)),
             "of_which_some_store_copy_has_the_identical_human_answer": int(sum(any(store[j]["human"] == test[i]["human"] for j in js) for i, js in hit)),
             "store_entries_removed": len(drop), "store_prompts_before": len(store),
             "removed_store_answer_tokens_self": int(sum(len(store[j]["gen"]) for j in drop)),
             "pairs": [{"test_index": i, "test_row": test[i]["row"], "category": test[i]["category"], "gen_tokens": len(test[i]["gen"]),
                        "store_rows": [store[j]["row"] for j in js],
                        "identical_model_answer": [store[j]["gen"] == test[i]["gen"] for j in js]} for i, js in hit]}
    if OPTS["dedup_prompts"] >= 2:
        rows = [json.loads(l) for l in open(os.path.join(ROOT, "data", "dolly", "databricks-dolly-15k.jsonl"), encoding="utf-8")]
        ctx = lambda r: rows[r]["context"].strip()
        test_ctx = {ctx(t["row"]) for t in test if ctx(t["row"])}
        same_ctx = [j for j, s_ in enumerate(store) if ctx(s_["row"]) in test_ctx]
        test_hit = {ctx(store[j]["row"]) for j in same_ctx}
        DEDUP["level2_same_context_passage"] = {
            "test_prompts_with_a_context": int(sum(bool(ctx(t["row"])) for t in test)),
            "test_prompts_whose_context_passage_is_also_in_the_store": int(sum(ctx(t["row"]) in test_hit for t in test)),
            "their_generated_tokens": int(sum(len(t["gen"]) for t in test if ctx(t["row"]) in test_hit)),
            "store_entries_with_such_a_context": len(same_ctx), "of_which_not_already_removed": len(set(same_ctx) - set(drop))}
        drop = sorted(set(drop) | set(same_ctx))
        DEDUP["store_entries_removed"] = len(drop)
        DEDUP["removed_store_answer_tokens_self"] = int(sum(len(store[j]["gen"]) for j in drop))
    keep = set(range(len(store))) - set(drop)
    store = [s_ for j, s_ in enumerate(store) if j in keep]
    print("dedup_prompts:", {k: v for k, v in DEDUP.items() if k != "pairs"}, "store prompts now", len(store), flush=True)


def build(docs, field, max_n=MAX_N, min_n=1):
    seq = []
    for d in docs:
        seq += d["prompt"][-TAIL:] + d[field] + [SEP]
    return SuffixStore(np.asarray(seq, dtype=np.int64), SEP, max_n=max_n, min_n=min_n), len(seq)


def replay(items, statics, use_ctx, k, ctx_min_n=2):
    """returns per-item list of (T, passes, drafted positions, [L per pass])"""
    out = []
    for it in items:
        y, p = it["gen"], it["prompt"]
        T = len(y)
        full = list(p) + list(y)
        cs = None
        if use_ctx:
            cs = ContextStore(max_n=MAX_N, min_n=ctx_min_n); cs.extend(p)
        t, passes, drafted, Ls = 0, 0, 0, []
        while t < T:
            best, bn = [], 0
            if cs is not None:
                d, n = cs.draft(k)
                if n > bn and len(d):
                    best, bn = d, n
            ctx = full[max(0, len(p) + t - MAX_N):len(p) + t]
            for s in statics:
                d, n, _, _ = s.draft(ctx, k)
                if n > bn and len(d):
                    best, bn = d, n
            L = 0
            while L < len(best) and t + L < T and int(best[L]) == y[t + L]:
                L += 1
            adv = min(L + 1, T - t)
            if cs is not None:
                cs.extend(y[t:t + adv])
            t += adv; passes += 1; drafted += len(best); Ls.append(L)
        out.append((T, passes, drafted, Ls))
    return out


def summarise(rep, items=None):
    T = sum(r[0] for r in rep); P = sum(r[1] for r in rep); Dr = sum(r[2] for r in rep)
    Ls = np.concatenate([np.asarray(r[3]) for r in rep]) if rep else np.zeros(0)
    s = {"tokens": int(T), "passes": int(P), "mean_accepted_L": float(Ls.mean()), "speed_ratio_alpha0": T / P,
         "decision_fraction": P / T, "drafted_positions_per_pass": Dr / P,
         "frac_passes_L0": float((Ls == 0).mean()),
         "speed_ratio_alpha": {str(a): T / (P + a * Dr) for a in (0.02, 0.05, 0.1, 0.2)}}
    # per-prompt bootstrap CI of the speed ratio
    rng = np.random.default_rng(0)
    Ts = np.array([r[0] for r in rep]); Ps = np.array([r[1] for r in rep])
    if CLUSTER and items is not None and all("cluster" in it for it in items):
        ids = sorted({it["cluster"] for it in items}); pos = {c: j for j, c in enumerate(ids)}
        Tc = np.zeros(len(ids)); Pc = np.zeros(len(ids))
        for it, r in zip(items, rep):
            Tc[pos[it["cluster"]]] += r[0]; Pc[pos[it["cluster"]]] += r[1]
        Ts, Ps = Tc, Pc
        s["ci_resamples"] = f"{len(ids)} clusters of prompts"
    bs = [Ts[i].sum() / Ps[i].sum() for i in (rng.integers(0, len(Ts), len(Ts)) for _ in range(500))]
    s["speed_ratio_alpha0_ci95"] = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    if HIST:
        edges = [0, 1, 2, 3, 5, 9, 17, 33, 65]
        labels = ["0", "1", "2", "3-4", "5-8", "9-16", "17-32", "33-64", ">=65"]
        b = np.digitize(Ls, edges) - 1
        emitted = np.concatenate([np.diff(np.concatenate([[0], np.minimum(np.cumsum(np.asarray(r[3]) + 1), r[0])])) for r in rep])
        s["accepted_L_hist"] = {lab: {"share_of_passes": float((b == j).mean()), "share_of_tokens": float(emitted[b == j].sum() / T)}
                                for j, lab in enumerate(labels)}
        s["accepted_L_quantiles"] = {str(q): float(np.percentile(Ls, q)) for q in (50, 75, 90, 95, 99)}
        s["per_prompt_tokens_passes"] = [[int(r[0]), int(r[1])] for r in rep]
        pp = np.array([r[0] / r[1] for r in rep])
        s["per_prompt_ratio_quantiles"] = {str(q): float(np.percentile(pp, q)) for q in (5, 25, 50, 75, 95)}
        s["share_of_prompts_at_or_below_2.5"] = float((pp <= 2.5).mean())
    if items is not None:
        cats = {}
        for it, r in zip(items, rep):
            c = cats.setdefault(it["category"], [0, 0]); c[0] += r[0]; c[1] += r[1]
        s["by_category"] = {c: {"tokens": v[0], "speed_ratio_alpha0": v[0] / v[1]} for c, v in sorted(cats.items())}
    return s


R = {"model": name, "n_test": len(test), "n_store_prompts": len(store), "tail": TAIL, "max_n": MAX_N,
     "test_tokens": sum(len(t["gen"]) for t in test), "note": "token/pass counts only; no wall-clock; hardware-independent"}
if DEDUP is not None:
    R["dedup_prompts"] = DEDUP
t0 = time.time()
S_self, n_self = build(store, "gen")
S_hum, n_hum = build(store, "human")
R["store_tokens"] = {"self": n_self, "human": n_hum}
R["store_bytes"] = {"self": S_self.nbytes(), "human": S_hum.nbytes()}
print("stores built", n_self, n_hum, f"{time.time() - t0:.1f}s", flush=True)

# 1. source comparison at full store size, k sweep
R["sources"] = {}
configs = {"none": ([], False), "context": ([], True), "human": ([S_hum], False), "self": ([S_self], False),
           "self+context": ([S_self], True), "human+context": ([S_hum], True), "self+human+context": ([S_self, S_hum], True)}
for cname, (st, uc) in configs.items() if "sources" in SECTIONS else ():
    R["sources"][cname] = {}
    for k in KS:
        if cname == "none" and k > KS[0]:
            continue
        R["sources"][cname][str(k)] = summarise(replay(test, st, uc, k), test)
        print(cname, k, round(R["sources"][cname][str(k)]["speed_ratio_alpha0"], 3), flush=True)

# 1b. (worker x1) draft policies for edits from implementations/edit_drafts.py, same pass accounting
if XOPT["policies"]:
    import edit_drafts
    ARMS = json.load(open(XOPT["policies"] if os.path.isabs(XOPT["policies"]) else os.path.join(ROOT, XOPT["policies"])))["arms"]
    R["edit_policies"] = {}
    for aname, spec in ARMS.items():
        spec = dict(spec); use_store = spec.pop("use_store", False); spec.pop("k", None)
        R["edit_policies"][aname] = {"params": dict(spec, use_store=use_store), "by_k": {}}
        for k in KS:
            rep = []; kinds = {}
            for it in test:
                dr = edit_drafts.EditDrafter(it["prompt"], k=k, store=S_self if use_store else None, max_n=MAX_N, **spec)
                p_, d_, Ls_ = edit_drafts.replay(it["prompt"], it["gen"], dr, G["max_new"])
                rep.append((len(it["gen"]), p_, d_, Ls_))
                for kk, v in dr.kinds.items():
                    a_ = kinds.setdefault(kk, [0, 0, 0]); a_[0] += v[0]; a_[1] += v[1]; a_[2] += v[2]
            sm = summarise(rep, test)
            sm["draft_kinds"] = {kk: {"drafts": v[0], "drafted_tokens": v[1], "accepted_tokens": v[2]} for kk, v in sorted(kinds.items())}
            R["edit_policies"][aname]["by_k"][str(k)] = sm
            print("policy", aname, k, round(sm["speed_ratio_alpha0"], 3), round(sm["drafted_positions_per_pass"], 1), flush=True)
    # bound for any single-draft policy that copies from the context (the source position is chosen knowing the future)
    R["oracle_copy_bound"] = {"note": "NOT a policy: at every pass the context position whose continuation agrees longest with the "
                                      "true future output supplies the draft; upper bound for context-copy drafts of length k", "by_k": {}}
    for k in KS:
        rep = [(len(it["gen"]),) + edit_drafts.oracle_copy_replay(it["prompt"], it["gen"], k, G["max_new"]) for it in test]
        R["oracle_copy_bound"]["by_k"][str(k)] = summarise(rep, test)
        print("oracle copy bound", k, round(R["oracle_copy_bound"]["by_k"][str(k)]["speed_ratio_alpha0"], 3), flush=True)

# 2. minimum match order (precision of drafts vs coverage), self store, k=16
R["min_order"] = {}
for mn in (1, 2, 3, 4, 6, 8) if "min_order" in SECTIONS else ():
    s, _ = build(store, "gen", min_n=mn)
    R["min_order"][str(mn)] = summarise(replay(test, [s], False, 16))
    print("min_n", mn, round(R["min_order"][str(mn)]["speed_ratio_alpha0"], 3),
          round(R["min_order"][str(mn)]["speed_ratio_alpha"]["0.1"], 3), flush=True)

# 2b. draft-policy grid for self+context: tokens per pass and speed at several verification costs alpha
R["policy_grid"] = []
for mn in (1, 2, 3, 4, 6) if "policy" in SECTIONS else ():
    s, _ = build(store, "gen", min_n=mn)
    for k in (2, 4, 8, 16, 32):
        sm = summarise(replay(test, [s], True, k, ctx_min_n=max(2, mn)))
        R["policy_grid"].append({"min_n": mn, "k": k, "speed_ratio_alpha0": sm["speed_ratio_alpha0"],
                                 "drafted_positions_per_pass": sm["drafted_positions_per_pass"], **sm["speed_ratio_alpha"]})
for a in ("0.02", "0.05", "0.1", "0.2") if R["policy_grid"] else ():
    b = max(R["policy_grid"], key=lambda r: r[a])
    R.setdefault("best_policy", {})[a] = {"min_n": b["min_n"], "k": b["k"], "speed": b[a]}
print("best policy", R.get("best_policy"), flush=True)

# 3. scaling with store size (random subsets of store prompts), k=16
R["scaling"] = {"self": [], "human": [], "self+context": []}
n_docs = len(store)
sizes = sorted({int(round(n_docs * f)) for f in (1 / 256, 1 / 128, 1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1)} - {0})
for nd in sizes if "scaling" in SECTIONS else ():
    for seed in range(1 if nd == n_docs else 3):
        sub = [store[i] for i in np.random.default_rng(100 + seed).permutation(n_docs)[:nd]]
        for src, field, uc in (("self", "gen", False), ("human", "human", False), ("self+context", "gen", True)):
            s, ntok = build(sub, field)
            sm = summarise(replay(test, [s], uc, 16))
            R["scaling"][src].append({"docs": nd, "store_tokens": ntok, "seed": seed, "mean_accepted_L": sm["mean_accepted_L"],
                                      "speed_ratio_alpha0": sm["speed_ratio_alpha0"], "decision_fraction": sm["decision_fraction"]})
    print("scaling", nd, [round(x["speed_ratio_alpha0"], 3) for x in R["scaling"]["self"][-1:]], flush=True)
for src, pts in R["scaling"].items() if "scaling" in SECTIONS else ():
    x = np.log10([p["store_tokens"] for p in pts]);
    for key in ("mean_accepted_L", "speed_ratio_alpha0"):
        yv = np.array([p[key] for p in pts])
        a, b = np.polyfit(x, yv, 1)
        al, bl = np.polyfit(x, np.log10(np.maximum(yv, 1e-9)), 1)
        R.setdefault("scaling_fit", {}).setdefault(src, {})[key] = {
            "linear_per_decade": float(a), "linear_intercept": float(b),
            "power_law_exponent": float(al), "power_law_log10_intercept": float(bl)}

# 4. per-position confidence statistics (nodes D3/E1): could a token be emitted WITHOUT verification?
rows = []
for it in test if "confidence" in SECTIONS else ():
    y, p = it["gen"], it["prompt"]; full = list(p) + list(y)
    for t in range(len(y)):
        d, n, cnt, agree = S_self.draft(full[max(0, len(p) + t - MAX_N):len(p) + t], 1)
        rows.append((n, cnt, agree, int(len(d) > 0 and int(d[0]) == y[t])))
A = np.array(rows, dtype=np.float64).reshape(-1, 4)
R["confidence"] = {"positions": len(A), "top1_precision_any_match": float(A[:, 3].mean()) if len(A) else None, "table": []}
for n0 in (1, 2, 3, 4, 6, 8, 12, 16) if len(A) else ():
    for c0 in (1, 2, 4, 8):
        for unanimous in (False, True):
            m = (A[:, 0] >= n0) & (A[:, 1] >= c0) & ((A[:, 2] == 1.0) | (not unanimous))
            if m.sum() == 0:
                continue
            R["confidence"]["table"].append({"min_order": n0, "min_count": c0, "unanimous": unanimous,
                                             "coverage": float(m.mean()), "precision": float(A[m, 3].mean()),
                                             "n": int(m.sum())})
R["seconds"] = time.time() - t0
if any(XOPT[k] != d for k, d in (("hist", "0"), ("cluster", "0"), ("sections", "sources,min_order,policy,scaling,confidence"), ("ks", "4,8,16,32,64"), ("policies", ""), ("tag", ""))):
    R["x1_options"] = XOPT
json.dump(R, open(os.path.join(ROOT, "results", f"exp03b_replay_{name}{('_dedup' if OPTS['dedup_prompts'] == 1 else '_dedup2') if DEDUP is not None else ''}{XOPT['tag']}.json"), "w"), indent=1)
print("done", round(R["seconds"]), "s")
