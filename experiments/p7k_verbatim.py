"""p7k: how often does a target's reference continuation occur verbatim in the train file? (asked for in the parent's
data-contamination notice)

  python experiments/p7k_verbatim.py
For every reference output (targets 28M / 8M / 3M; prompt sets test, extra, dev) and, as a check of the duplicate flags,
for the HUMAN continuation of the same prompts (its first 128 tokens): the text is put in the file layout (paragraph
break = one NL, as the train file has it) and, for every position e of the continuation, the longest run of tokens ending
at e that occurs somewhere in the raw train stream is found with the suffix array over the whole train file
(implementations/sa_store.py; a run is counted only inside one train story). Reported per target and per prompt subset
(clean / memorised / strict, as in p7d):
  prompts_with_run_ge_32          share of prompts whose continuation contains a run of >= 32 tokens (the run must lie
                                  entirely inside the continuation, the prompt does not count) that is verbatim in train
  tokens_in_runs_ge_32            share of continuation tokens that lie inside such runs
  prompts_fully_verbatim          share of prompts whose prompt + whole continuation is one verbatim run of the train file
  mean_longest_run                mean over prompts of the longest verbatim run inside the continuation
Out: results/p7_verbatim.json
"""
import gzip, json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import p7_common as pc  # noqa: E402
import p7_replay as pr  # noqa: E402
import p7_stores as ps  # noqa: E402
from sa_store import longest_runs  # noqa: E402

RUN = 32


def analyse(store, lay, prompt_g, cont_g):
    """returns (continuation length in file-layout tokens, longest run inside the continuation, tokens of the continuation
    inside runs >= RUN, 1 if prompt + continuation is one verbatim run)."""
    lay.reset()
    p = lay.to_D(prompt_g)
    c = lay.to_D([g for g in cont_g if g != pc.EOT])
    if len(c) and lay.pending and cont_g and cont_g[-1] == pc.EOT:
        c = c[:-1]                                           # the NL of the closing "NL EOT" is not story text
    seq = np.asarray(p + c, dtype=np.int64)
    if not len(c):
        return 0, 0, 0, 0
    M = longest_runs(store.tok, store.sa, store.off, seq, store.max_n, store.max_n)
    inside = np.minimum(M[len(p):], np.arange(1, len(c) + 1))          # part of the run that lies in the continuation
    cov = np.zeros(len(c), dtype=bool)
    for e in np.flatnonzero(inside >= RUN):
        cov[e - inside[e] + 1:e + 1] = True
    return len(c), int(inside.max()), int(cov.sum()), int(M[-1] == len(seq))


t0 = time.time()
store = ps.human_store(0)
cmap, inv = pc.compact_maps()
lay = pr.Layout(cmap, inv)
FL = json.load(open(os.path.join(ROOT, "results", "p7_prompt_flags.json")))
sets = pc.prompt_sets()
R = {"run_length": RUN, "store_tokens": store.n_tokens(), "layout": "file layout (NL NL of the targets collapsed to NL)", "results": {}}


def n_own_docs(t):
    f = os.path.join(ROOT, "data", "p7", f"selfgen_{t}.npz")
    return len(np.load(f)["lens"]) if os.path.exists(f) else 0


def summarise(rows, flags, target=None):
    """strict uses the prompts of the own-output documents of THIS target (as p7d does); 16,384 for the human rows."""
    rows = np.asarray(rows)
    dup, near = np.asarray(flags["dup"]), np.asarray(flags["near"])
    seen = np.asarray(flags["seen65k" if target and n_own_docs(target) > 16384 else "seen16k"])
    out = {}
    for s, m in (("clean", dup == 0), ("memorised", dup == 1), ("strict", (dup == 0) & (near == 0) & (seen == 0)), ("all", dup >= 0)):
        if m.sum() == 0:
            continue
        r = rows[m]
        out[s] = {"prompts": int(m.sum()), "continuation_tokens": int(r[:, 0].sum()),
                  "prompts_with_run_ge_32": float((r[:, 1] >= RUN).mean()), "tokens_in_runs_ge_32": float(r[:, 2].sum() / max(1, r[:, 0].sum())),
                  "prompts_fully_verbatim": float(r[:, 3].mean()), "mean_longest_run": float(r[:, 1].mean()),
                  "median_longest_run": float(np.median(r[:, 1]))}
    return out


for group, parts in (("test+extra", ("test", "extra")), ("dev", ("dev",))):
    flags = {k: sum((FL["sets"][p][k] for p in parts if p in FL["sets"]), []) for k in ("dup", "near", "seen16k", "seen65k")}
    items = [it for p in parts if p in sets for it in sets[p]]
    R["results"].setdefault("human continuation (first 128 tokens)", {})[group] = summarise(
        [analyse(store, lay, it["prompt"], it["human"][:pc.MAX_NEW]) for it in items], flags)
    print(group, "human", R["results"]["human continuation (first 128 tokens)"][group], flush=True)
    for t in pc.TARGETS:
        fs = [os.path.join(ROOT, "results", f"p7_ref_{t}_{p}.json.gz") for p in parts]
        if not all(os.path.exists(f) for f in fs):
            continue
        ref = [it for f in fs for it in json.load(gzip.open(f, "rt"))["items"]]
        assert [it["story"] for it in ref] == [it["story"] for it in items]
        R["results"].setdefault(f"TinyStories-{t} greedy continuation", {})[group] = summarise(
            [analyse(store, lay, it["prompt"], it["gen"]) for it in ref], flags, t)
        print(group, t, R["results"][f"TinyStories-{t} greedy continuation"][group], flush=True)
R["seconds"] = time.time() - t0
json.dump(R, open(os.path.join(ROOT, "results", "p7_verbatim.json"), "w"), indent=1)
