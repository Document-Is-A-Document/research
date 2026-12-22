"""q9m: how often and how far does a continuation reproduce a training story? (worker q9; added after the
data-contamination notice of 2026-12-22: 30% of the validation stories are verbatim in the raw train file)

For every sample of results/q9_samples.jsonl (six models x two temperatures, and the reference continuation), on
the canonical text tokenised with the 8k BPE of the train stream (so all sources are measured in the same tokens):
  overlap_train   longest run of continuation tokens that occurs verbatim anywhere in the raw train stream
  overlap_index   the same inside the index slice, train tokens [0, n_index) (what the two-level model's index holds)
  follow_train    how far the continuation follows a train text from the prompt on: the largest k such that
                  prompt + the first k continuation tokens occur verbatim in the train stream (0 also when the
                  prompt itself does not occur);  follow_index: the same inside the index slice
  source_prefix   number of leading continuation tokens equal to the continuation of the prompt's own validation
                  story ("recites the story the prompt was cut from"; that story is in the train file for the
                  prompts of the memorised group and is not for the clean group)
Summaries per source and prompt group (results/q9_prompt_flags.json): clean, strict, memorised, memorised with a copy
inside the index slice, memorised with copies only outside it.  Per measure: mean (95% bootstrap interval over
prompts), median, 90th percentile, maximum, fraction of samples with >= 16 / 32 / 64 tokens.
Out: results/q9_memorisation.json, results/q9_memorisation_per_sample.jsonl
  python experiments/q9m_memorisation.py [samples=results/q9_samples.jsonl] [out=results/q9_memorisation]
                                         [n_index=200000000] [which=prompts]
"""
import json, os, sys, time
import numpy as np
from tokenizers import Tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from overlap import longest_overlaps, common_prefix  # noqa: E402
from q9_common import MODELS, canon, load_prompts  # noqa: E402
from q9l_prompt_flags import stories, src  # noqa: E402

B = 2000
MEASURES = ("overlap_train", "overlap_index", "follow_train", "follow_index", "source_prefix")
THRESHOLDS = (16, 32, 64)


def ci(x):
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


if __name__ == "__main__":
    A = dict(samples="results/q9_samples.jsonl", out="results/q9_memorisation", n_index=200_000_000, which="prompts")
    for kv in sys.argv[1:]:
        k, v = kv.split("=", 1); A[k] = int(v) if isinstance(A[k], int) else v
    t0 = time.time()
    tk = Tokenizer.from_file(os.path.join(ROOT, "data", "tok", "ts_bpe8k_tokenizer.json"))
    enc = lambda s: tk.encode(s).ids
    prompts = load_prompts(A["which"])
    flags = {r["prompt_id"]: r for r in json.load(open(os.path.join(ROOT, "results", "q9_prompt_flags.json")))["prompts"]}
    rows = [json.loads(l) for l in open(os.path.join(ROOT, A["samples"]))]
    rows = [r for r in rows if r["prompt_id"] in prompts]
    # the full validation story of every prompt (canonical form), for source_prefix
    need = {p["story_index"]: pid for pid, p in prompts.items()}
    full = {}
    for i, s in enumerate(stories(src("valid"))):
        if i in need:
            full[need[i]] = canon(s)
    src_cont, n_not_prefix = {}, 0
    for pid, p in prompts.items():
        f = full[pid] if full[pid].startswith(p["prompt"]) else p["prompt"] + p["human_continuation"]
        n_not_prefix += int(not full[pid].startswith(p["prompt"]))
        jt, pt = enc(f), enc(p["prompt"])
        src_cont[pid] = jt[common_prefix(jt, pt):]
    joint, cont, n_prompt_tok, n_boundary = [], [], [], 0
    for r in rows:
        p = prompts[r["prompt_id"]]
        jt, pt = enc(p["prompt"] + canon(r["text"])), enc(p["prompt"])
        c = common_prefix(jt, pt)
        n_boundary += int(c < len(pt))             # the continuation changed the tokenisation of the prompt's end
        joint.append(np.array(jt, np.uint16)); cont.append(np.array(jt[c:], np.uint16)); n_prompt_tok.append(c)
    print(f"{len(rows)} samples tokenised, {time.time() - t0:.0f} s; prompt/continuation token boundary moved in "
          f"{n_boundary}; source story not starting with the prompt text: {n_not_prefix}", flush=True)

    tr = np.load(os.path.join(ROOT, "data", "tok", "ts_bpe8k_train.npy"), mmap_mode="r")
    N, NI = int(tr.shape[0]), int(A["n_index"])
    res = {}
    for name, hi in (("train", N), ("index", NI)):
        t1 = time.time()
        L, qp, sp = longest_overlaps(tr, cont, hi=hi, ks=(12, 6, 3, 1), verbose=True)
        res["overlap_" + name] = L; res["overlap_" + name + "_pos"] = sp
        print(f"overlap_{name}: {time.time() - t1:.0f} s", flush=True)
        t1 = time.time()
        Pf, _, spf = longest_overlaps(tr, joint, hi=hi, ks=(8, 4, 2, 1), anchored=True, verbose=True)
        res["follow_" + name] = np.maximum(Pf - np.array(n_prompt_tok), 0)
        res["prompt_in_" + name] = (Pf >= np.array(n_prompt_tok)).astype(int)
        res["follow_" + name + "_pos"] = spf
        print(f"follow_{name}: {time.time() - t1:.0f} s", flush=True)
    res["source_prefix"] = np.array([common_prefix(c, src_cont[r["prompt_id"]]) for c, r in zip(cont, rows)])

    per = []
    for i, r in enumerate(rows):
        f = flags[r["prompt_id"]]
        e = {"model": r["model"], "temperature": r["temperature"], "prompt_id": r["prompt_id"],
             "dup": f["dup"], "strict": f["strict"], "copy_in_index": int(f["n_copies_whole_in_index"] > 0),
             "continuation_tokens_bpe8k": int(len(cont[i])), "source_continuation_tokens_bpe8k": len(src_cont[r["prompt_id"]])}
        for m in MEASURES:
            e[m] = int(res[m][i])
        e["prompt_in_train"] = int(res["prompt_in_train"][i]); e["prompt_in_index"] = int(res["prompt_in_index"][i])
        e["overlap_train_stream_pos"] = int(res["overlap_train_pos"][i])
        e["follow_train_stream_pos"] = int(res["follow_train_pos"][i])
        per.append(e)
    with open(os.path.join(ROOT, A["out"] + "_per_sample.jsonl"), "w") as fo:
        for e in per:
            fo.write(json.dumps(e) + "\n")

    groups = {"all": lambda f: True, "clean": lambda f: f["dup"] == 0, "strict": lambda f: f["strict"],
              "memorised": lambda f: f["dup"] == 1,
              "memorised_copy_in_index": lambda f: f["n_copies_whole_in_index"] > 0,
              "memorised_only_outside_index": lambda f: f["dup"] == 1 and f["n_copies_whole_in_index"] == 0}
    temps = sorted({r["temperature"] for r in rows if r["temperature"] is not None}, reverse=True)   # 1.0, 0.7 (or 0.0: greedy)
    srcs = [(m, t) for t in temps for m in MODELS] + [("human", None)]
    srcs = [s_ for s_ in srcs if any(e["model"] == s_[0] and e["temperature"] == s_[1] for e in per)]
    S = {"samples": len(rows), "train_tokens": N, "n_index": NI, "tokens": "8k BPE of the train stream, canonical text",
         "prompt_continuation_token_boundary_moved": n_boundary, "bootstrap_resamples": B,
         "measures": {"overlap_train": "longest run of continuation tokens verbatim anywhere in the raw train stream",
                      "overlap_index": "the same inside train tokens [0, n_index)",
                      "follow_train": "largest k with prompt + first k continuation tokens verbatim in the train stream",
                      "follow_index": "the same inside train tokens [0, n_index)",
                      "source_prefix": "leading continuation tokens equal to the prompt's own validation story"},
         "groups": {}, "seconds": None,
         "machine": "cloud CPU child container (4 vCPU, 15 GB, no GPU), not target hardware"}
    rng = np.random.default_rng(0)
    for g, pred in groups.items():
        pids = sorted(pid for pid in prompts if pred(flags[pid]))
        if not pids:
            continue
        ix = {p: i for i, p in enumerate(pids)}
        boot = rng.integers(0, len(pids), (B, len(pids)))
        G = {"prompts": len(pids), "sources": {}}
        for (m, t) in srcs:
            sel = [e for e in per if e["model"] == m and e["temperature"] == t and e["prompt_id"] in ix]
            a = {k: np.full(len(pids), np.nan) for k in MEASURES + ("continuation_tokens_bpe8k",)}
            for e in sel:
                for k in a:
                    a[k][ix[e["prompt_id"]]] = e[k]
            E = {"n": len(sel), "mean_continuation_tokens": float(np.nanmean(a["continuation_tokens_bpe8k"])),
                 "prompt_in_train_fraction": float(np.mean([e["prompt_in_train"] for e in sel])),
                 "prompt_in_index_fraction": float(np.mean([e["prompt_in_index"] for e in sel]))}
            for k in MEASURES:
                x = a[k]
                E[k] = {"mean": float(x.mean()), "mean_ci95": ci(x[boot].mean(1)), "median": float(np.median(x)),
                        "p90": float(np.percentile(x, 90)), "max": int(x.max()),
                        **{f"fraction_ge_{th}": float((x >= th).mean()) for th in THRESHOLDS},
                        "fraction_ge_32_ci95": ci((x[boot] >= 32).mean(1))}
            x, n_c = a["overlap_train"], a["continuation_tokens_bpe8k"]
            E["overlap_train_as_fraction_of_continuation"] = float(np.mean(x / np.maximum(n_c, 1)))
            E["whole_continuation_verbatim_in_train"] = float(np.mean((x >= n_c) & (n_c > 0)))
            G["sources"][f"{m}|{t}"] = E
        S["groups"][g] = G
    S["seconds"] = round(time.time() - t0, 1)
    json.dump(S, open(os.path.join(ROOT, A["out"] + ".json"), "w"), indent=1)
    for g in ("clean", "memorised", "memorised_copy_in_index", "memorised_only_outside_index"):
        if g not in S["groups"]:
            continue
        print(f"--- {g}: {S['groups'][g]['prompts']} prompts;  mean / median / p90 / max / fraction >= 32 tokens")
        for k, E in S["groups"][g]["sources"].items():
            print(f"{k:22s} " + "  ".join(f"{m[:10]}:{E[m]['mean']:6.1f}/{E[m]['median']:5.0f}/{E[m]['p90']:5.0f}/{E[m]['max']:4d}/{E[m]['fraction_ge_32']:.2f}"
                                          for m in ("overlap_train", "follow_train", "source_prefix")))
