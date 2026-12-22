"""Task x1, step 4: the real lossless loop on the test prompts, and the plain greedy reference, in ONE process per
prompt (so every wall-clock ratio compares runs made back to back on the same core).

For every test prompt: (1) plain greedy decoding, batch 1, KV cache (edit_drafts.decode with a NullDrafter = one token
per pass; identical to spec_decode.decode with k = 0) -> the reference output; (2) for the first n_loop prompts of
each workload, every speculative arm of results/x1_arms.json, in an order rotated by prompt index. For each arm the
output is compared token by token with the greedy output of step (1).

Workers share a job queue through claim files; start one per core, pinned, 1 thread each:
  taskset -c 0 python experiments/x1c_loop.py worker [model_dir] n_loop=50 threads=1 machine="..."
  taskset -c 0 python experiments/x1c_loop.py extra  [model_dir] ...   arms missing from already decoded loop prompts
  python experiments/x1c_loop.py summary [model_dir]        -> results/x1_loop_<model>.json
Per-prompt records: data/x1/gen/test/<workload>_<index>.json (not in git; the summary file carries what matters).

EVERY TIMING IS A CLOUD CPU CHILD CONTAINER, NOT TARGET HARDWARE. While this runs, the other three cores run the
same script on other prompts (recorded in the machine label); the quiet-machine check is experiments/x1e_alpha.py.
"""
import glob, json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
mode = sys.argv[1]
model_dir = sys.argv[2] if len(sys.argv) > 2 and "=" not in sys.argv[2] else "models/Qwen2.5-Coder-0.5B-Instruct"
OPT = dict(n_loop="50", threads="1", machine="unlabelled", limit="0", arms="results/x1_arms.json", out="test", only="")
OPT.update(dict(a.split("=", 1) for a in sys.argv[2:] if "=" in a))
name = os.path.basename(model_dir.rstrip("/"))
MAX_NEW, TAIL, MAX_N = 512, 16, 16
GEN = os.path.join(ROOT, "data", "x1", "gen")
OUT = os.path.join(GEN, OPT["out"])
WORKLOADS = ("canitedit", "hefix", "wikifix", "hesynth")
STORE_OF = {"canitedit": "canitedit", "hefix": "canitedit", "wikifix": "wikifix", "hesynth": "hesynth"}


def store_items(w):
    items = {}
    for f in sorted(glob.glob(os.path.join(GEN, "store", f"store_{w}_*.json"))):
        for r in json.load(open(f))["items"]:
            items[r["index"]] = r
    return [items[i] for i in sorted(items)]


def build_store(w, vocab):
    from suffix_store import SuffixStore
    SEP = vocab + 7
    seq = []
    for d in store_items(STORE_OF[w]):
        seq += d["prompt"][-TAIL:] + d["gen"] + [SEP]
    return SuffixStore(np.asarray(seq, dtype=np.int64), SEP, max_n=MAX_N), len(seq)


def worker():
    import torch
    from transformers import AutoTokenizer
    from hf_compat import load_causal_lm
    import edit_drafts as ed
    torch.set_num_threads(int(OPT["threads"]))
    tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, model_dir))
    EOS = tok.convert_tokens_to_ids("<|im_end|>")
    model = load_causal_lm(os.path.join(ROOT, model_dir), torch.float32)
    P = json.load(open(os.path.join(ROOT, "data", "x1", "prompts.json")))["workloads"]
    ARMS = json.load(open(os.path.join(ROOT, OPT["arms"])))["arms"]
    n_loop, limit = int(OPT["n_loop"]), int(OPT["limit"])
    only = [w for w in OPT["only"].split(",") if w] or list(WORKLOADS)
    stores = {w: build_store(w, len(tok)) for w in only}
    os.makedirs(os.path.join(OUT, "claims"), exist_ok=True)
    nmax = max(len(P[w]["test"]) for w in only)
    order = [(w, i) for stage in (0, 1) for i in range(nmax) for w in only
             if i < len(P[w]["test"]) and (i < n_loop) == (stage == 0) and (not limit or i < limit)]

    def run(prompt, drafter):
        st = {}
        t0 = time.perf_counter()
        g, passes, drafted, tm, td, Ls = ed.decode(model, prompt, drafter, eos=EOS, max_new=MAX_NEW, stats=st)
        wall = time.perf_counter() - t0
        return g, {"tokens": len(g), "passes": passes, "drafted": drafted, "model_seconds": tm, "draft_seconds": td,
                   "wall_seconds": wall, "first_pass_seconds": st["pass_seconds"][0], "L": Ls,
                   "pass_seconds": [round(x, 5) for x in st["pass_seconds"]], "drafted_by_pass": st["drafted"],
                   "kinds": {k: list(v) for k, v in getattr(drafter, "kinds", {}).items()}}

    if mode == "extra":
        # second pass: loop prompts decoded before an arm was added to the arms file get that arm now, together with a
        # fresh plain-greedy run in this process (its timing reference; its tokens must equal the stored greedy output)
        os.makedirs(os.path.join(OUT, "claims_extra"), exist_ok=True)
        for w, i in order:
            jid = f"{w}_{i:03d}"; path = os.path.join(OUT, jid + ".json")
            if i >= n_loop or not os.path.exists(path):
                continue
            J = json.load(open(path))
            missing = [a for a in ARMS if a not in J["arms"]]
            if not missing:
                continue
            try:
                os.close(os.open(os.path.join(OUT, "claims_extra", jid), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            except FileExistsError:
                continue
            g, rec = run(J["prompt"], ed.NullDrafter())
            rec.pop("L"); rec.pop("drafted_by_pass")
            rec["identical_to_first_greedy_run"] = bool(g == J["gen"])
            for a in missing:
                spec = dict(ARMS[a]); use_store = spec.pop("use_store", False)
                ga, ra = run(J["prompt"], ed.EditDrafter(J["prompt"], store=stores[w][0] if use_store else None, **spec))
                ra["identical_to_greedy"] = bool(ga == J["gen"]); ra["greedy_ref"] = rec; ra["added_in_extra_pass"] = True
                J["arms"][a] = ra
            json.dump(J, open(path + ".tmp", "w")); os.replace(path + ".tmp", path)
            print("extra", jid, missing, rec["identical_to_first_greedy_run"],
                  {a: (round(rec["wall_seconds"] / J["arms"][a]["wall_seconds"], 2), J["arms"][a]["identical_to_greedy"]) for a in missing}, flush=True)
        return
    for w, i in order:
        jid = f"{w}_{i:03d}"
        try:
            os.close(os.open(os.path.join(OUT, "claims", jid), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            continue
        it = P[w]["test"][i]
        s = tok.apply_chat_template([{"role": "user", "content": it["user"]}], tokenize=False, add_generation_prompt=True)
        prompt = tok(s, add_special_tokens=False)["input_ids"]
        g, rec = run(prompt, ed.NullDrafter())
        rec.pop("L"); rec.pop("drafted_by_pass")
        J = {"workload": w, "index": i, "row": it["row"], "prompt": prompt, "gen": g, "greedy": rec, "arms": {},
             "machine": OPT["machine"], "threads": int(OPT["threads"]), "store_tokens": stores[w][1], "pid": os.getpid()}
        if i < n_loop:
            names = list(ARMS)
            for a in names[i % len(names):] + names[:i % len(names)]:
                spec = dict(ARMS[a]); use_store = spec.pop("use_store", False)
                ga, ra = run(prompt, ed.EditDrafter(prompt, store=stores[w][0] if use_store else None, **spec))
                ra["identical_to_greedy"] = bool(ga == g)
                if ga != g:
                    ra["gen"] = ga
                J["arms"][a] = ra
        json.dump(J, open(os.path.join(OUT, jid + ".json.tmp"), "w")); os.replace(os.path.join(OUT, jid + ".json.tmp"), os.path.join(OUT, jid + ".json"))
        print(jid, "tokens", len(g), "greedy", round(rec["wall_seconds"], 1), "s",
              {a: (round(rec["wall_seconds"] / r["wall_seconds"], 2), round(r["tokens"] / r["passes"], 1), r["identical_to_greedy"]) for a, r in J["arms"].items()}, flush=True)


def boot(recs, f, clusters, n=1000, seed=0):
    """cluster bootstrap (prompts that share a problem / an article are resampled together) of a ratio statistic"""
    rng = np.random.default_rng(seed)
    ids = sorted(set(clusters)); by = {c: [j for j, x in enumerate(clusters) if x == c] for c in ids}
    vals = []
    for _ in range(n):
        pick = [j for c in rng.integers(0, len(ids), len(ids)) for j in by[ids[c]]]
        vals.append(f([recs[j] for j in pick]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def summary():
    P = json.load(open(os.path.join(ROOT, "data", "x1", "prompts.json")))["workloads"]
    R = {"model": name, "max_new": MAX_NEW, "arms": json.load(open(os.path.join(ROOT, OPT["arms"]))),
         "note": "cloud CPU child container, NOT target hardware; 1 thread per process, pinned to a core, the other cores "
                 "run the same script on other prompts; every arm of a prompt runs back to back in one process",
         "workloads": {}}
    for w in WORKLOADS:
        recs = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(OUT, f"{w}_*.json")))]
        if not recs:
            continue
        loop = [r for r in recs if r["arms"]]
        cl = [P[w]["test"][r["index"]]["cluster"] for r in loop]
        S = {"test_prompts_done": len(recs), "test_tokens": sum(len(r["gen"]) for r in recs),
             "greedy_tok_per_s_all_prompts": sum(len(r["gen"]) for r in recs) / sum(r["greedy"]["wall_seconds"] for r in recs),
             "loop_prompts": len(loop), "loop_tokens": sum(len(r["gen"]) for r in loop), "machines": sorted({r["machine"] for r in recs}),
             "store_tokens": sorted({r["store_tokens"] for r in recs}), "arms": {}}
        if loop:
            gw = sum(r["greedy"]["wall_seconds"] for r in loop); gf = sum(r["greedy"]["first_pass_seconds"] for r in loop)
            S["greedy"] = {"wall_seconds": gw, "tok_per_s": S["loop_tokens"] / gw, "prompt_pass_seconds": gf,
                           "seconds_per_token_after_prompt": (sum(r["greedy"]["model_seconds"] for r in loop) - gf) / max(1, S["loop_tokens"] - len(loop))}
            for a in R["arms"]["arms"]:
                rs = [r for r in loop if a in r["arms"]]
                if not rs:
                    continue
                f_tp = lambda rr: sum(x["arms"][a]["tokens"] for x in rr) / sum(x["arms"][a]["passes"] for x in rr)
                gr = lambda x: x["arms"][a].get("greedy_ref") or x["greedy"]       # the plain-greedy run of the same process
                f_w = lambda rr: sum(gr(x)["wall_seconds"] for x in rr) / sum(x["arms"][a]["wall_seconds"] for x in rr)
                f_d = lambda rr: (sum(gr(x)["wall_seconds"] - gr(x)["first_pass_seconds"] for x in rr)
                                  / sum(x["arms"][a]["wall_seconds"] - x["arms"][a]["first_pass_seconds"] for x in rr))
                Ls = np.concatenate([np.asarray(x["arms"][a]["L"]) for x in rs])
                cla = [P[w]["test"][r["index"]]["cluster"] for r in rs]
                S["arms"][a] = {"prompts": len(rs), "tokens": sum(x["arms"][a]["tokens"] for x in rs), "passes": sum(x["arms"][a]["passes"] for x in rs),
                                "prompts_identical_to_plain_greedy": sum(x["arms"][a]["identical_to_greedy"] for x in rs),
                                "tokens_per_pass": f_tp(rs), "tokens_per_pass_ci95": boot(rs, f_tp, cla),
                                "drafted_per_pass": sum(x["arms"][a]["drafted"] for x in rs) / sum(x["arms"][a]["passes"] for x in rs),
                                "mean_accepted_L": float(Ls.mean()), "frac_passes_L0": float((Ls == 0).mean()),
                                "wall_clock_speedup_vs_greedy": f_w(rs), "wall_clock_speedup_ci95": boot(rs, f_w, cla),
                                "speedup_excluding_the_prompt_pass": f_d(rs), "speedup_excluding_the_prompt_pass_ci95": boot(rs, f_d, cla),
                                "per_prompt_speedup_median": float(np.median([gr(x)["wall_seconds"] / x["arms"][a]["wall_seconds"] for x in rs])),
                                "prompts_added_in_extra_pass": sum(bool(x["arms"][a].get("added_in_extra_pass")) for x in rs),
                                "extra_pass_greedy_identical_to_first_greedy": sum(bool(x["arms"][a]["greedy_ref"]["identical_to_first_greedy_run"]) for x in rs if x["arms"][a].get("greedy_ref")),
                                "draft_seconds_share": sum(x["arms"][a]["draft_seconds"] for x in rs) / sum(x["arms"][a]["wall_seconds"] for x in rs)}
        if loop:
            # cost of a verification pass in the loop, by number of drafted positions, relative to this prompt's plain-greedy
            # one-token pass (first passes, which read the prompt, are left out)
            bins = [(0, 0), (1, 2), (3, 4), (5, 8), (9, 16), (17, 32), (33, 64)]
            acc = {b: [] for b in bins}
            for r in loop:
                g1 = float(np.mean(r["greedy"]["pass_seconds"][1:])) if len(r["greedy"]["pass_seconds"]) > 1 else None
                if not g1:
                    continue
                for a, ra in r["arms"].items():
                    g_ref = ra.get("greedy_ref")
                    gg = float(np.mean(g_ref["pass_seconds"][1:])) if g_ref and len(g_ref["pass_seconds"]) > 1 else g1
                    for t, d in zip(ra["pass_seconds"][1:], ra["drafted_by_pass"][1:]):
                        for b in bins:
                            if b[0] <= d <= b[1]:
                                acc[b].append((t / gg, d))
            S["pass_cost_in_the_loop_by_drafted_positions"] = {
                f"{b[0]}-{b[1]}": {"passes": len(v), "mean_drafted": float(np.mean([x[1] for x in v])), "mean_cost_in_one_token_passes": float(np.mean([x[0] for x in v])),
                                   "alpha": (float(np.mean([x[0] for x in v])) - 1) / float(np.mean([x[1] for x in v])) if b[0] > 0 else None}
                for b, v in acc.items() if v}
        R["workloads"][w] = S
        print(w, json.dumps({k: v for k, v in S.items() if k != "arms"})[:400])
        for a, v in S["arms"].items():
            print("   ", a, v["prompts_identical_to_plain_greedy"], "/", v["prompts"], "t/p", round(v["tokens_per_pass"], 2), "wall x", round(v["wall_clock_speedup_vs_greedy"], 2),
                  v["wall_clock_speedup_ci95"], "excl prompt x", round(v["speedup_excluding_the_prompt_pass"], 2))
    json.dump(R, open(os.path.join(ROOT, "results", f"x1_loop_{name}{'' if OPT['out'] == 'test' else '_' + OPT['out']}.json"), "w"), indent=1)


if __name__ == "__main__":
    worker() if mode in ("worker", "extra") else summary()
