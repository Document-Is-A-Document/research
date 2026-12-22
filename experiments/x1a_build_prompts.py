"""Task x1, step 1: build the prompts of the "repetitive workload" experiment (code edits, document rewriting, control).

Public datasets (huggingface.co), pinned revisions in DATASETS below; download with `download=1` (the default when a
file is missing). Every workload has TEST prompts and a DISJOINT set of STORE prompts (the model's answers to the
store prompts are the "own-answer" draft store of EXP-03).

  canitedit   (a)  code editing. Test: nuprl/CanItEdit (105 problems x {descriptive, lazy} instruction). Store:
                   nuprl/EditPackFT (real commits: old file, commit instruction), same prompt template.
  hefix       (a2) bug fixing. Test: bigcode/humanevalpack python, HumanEvalFix: declaration + buggy solution,
                   instruction "Fix bugs in <entry_point>."; same template as (a). Store: the EditPackFT store of (a)
                   (a different sample of rows than the canitedit store).
  wikifix     (b)  document rewriting. WikiText-103 (raw) paragraphs, de-tokenised to ordinary English, with seeded
                   synthetic spelling / grammar errors; "fix the mistakes, return the corrected text". Test paragraphs
                   from the test split, store paragraphs from the validation split (different articles).
  hesynth     (c)  control, little to copy: HumanEvalSynthesize instruction (python) = signature + docstring -> the
                   model writes the function. Store: google-research-datasets/mbpp (full), rendered in the same
                   instruction form with the signature taken from the reference code.

All prompts are one user message in the model's chat template (default system prompt of the template), must be
shorter than MAX_PROMPT_TOKENS = 1024 tokens, and are written with their reference answers to data/x1/prompts.json
(not in git: rebuilt by this script). results/x1_prompts_meta.json records datasets, revisions, templates, counts and
token statistics.

  python experiments/x1a_build_prompts.py [model_dir] [n_store=300] [n_wiki_test=150] [seed=0]
"""
import json, os, re, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
model_dir = sys.argv[1] if len(sys.argv) > 1 and "=" not in sys.argv[1] else "models/Qwen2.5-Coder-0.5B-Instruct"
OPT = dict(n_store=300, n_wiki_test=150, seed=0)
for kv in sys.argv[1:]:
    if "=" in kv:
        k, v = kv.split("=", 1); OPT[k] = int(v)
MAX_PROMPT_TOKENS = 1024
DATASETS = {
    "nuprl/CanItEdit": ("3c07f38b1f9385f3214fcea94d4664c79df0d36a", "data/x1/CanItEdit", None),
    "nuprl/EditPackFT": ("067b4c882f44eca19329fedd275438fc3c060f3f", "data/x1/EditPackFT", None),
    "bigcode/humanevalpack": ("9a41762f73a8cb23bb5811b73d5aab164efcf378", "data/x1/humanevalpack", ["python/*", "README.md"]),
    "google-research-datasets/mbpp": ("4bb6404fdc6cacfda99d4ac4205087b89d32030c", "data/x1/mbpp", None),
}
EDIT_TEMPLATE = ("Edit the following Python file according to the instruction. Return the complete edited file in a "
                 "single ```python code block, with no explanation.\n\n## File\n```python\n{code}\n```\n\n## Instruction\n{instruction}")
FIX_TEMPLATE = ("Fix the spelling and grammar mistakes in the following text. Return only the corrected text, "
                "without any explanation.\n\n{text}")
SYNTH_TEMPLATE = "Write a Python function `{signature}` to solve the following problem:\n{text}"


def ensure_downloads():
    from huggingface_hub import snapshot_download
    for repo, (rev, dest, pats) in DATASETS.items():
        d = os.path.join(ROOT, dest)
        if not any(f.endswith(".parquet") for _, _, fs in os.walk(d) for f in fs):
            snapshot_download(repo_id=repo, repo_type="dataset", local_dir=d, allow_patterns=pats, revision=rev)


def parquet(path):
    import pyarrow.parquet as pq
    return pq.read_table(os.path.join(ROOT, path)).to_pylist()


# ---------------------------------------------------------------- WikiText paragraphs -> ordinary text -> errors
def detok(s):
    s = s.strip()
    s = s.replace(" @-@ ", "-").replace(" @,@ ", ",").replace(" @.@ ", ".")
    s = re.sub(r'" ([^"]*?) "', r'"\1"', s)
    s = re.sub(r" ([,.;:!?%)\]])", r"\1", s)
    s = re.sub(r"([(\[$£]) ", r"\1", s)
    s = re.sub(r" (n't|'s|'re|'ve|'m|'ll|'d)\b", r"\1", s)
    s = re.sub(r"(\w)s ' ", r"\1s' ", s)
    return re.sub(r"\s+", " ", s)


SWAP = {"is": "are", "are": "is", "was": "were", "were": "was", "has": "have", "have": "has", "their": "there",
        "there": "their", "its": "it's", "than": "then", "then": "than", "a": "an", "an": "a", "to": "too"}


def corrupt(text, rng):
    """seeded spelling / agreement errors; returns (corrupted text, number of errors)"""
    out, nerr = [], 0
    for w in text.split(" "):
        core = w.strip('.,;:!?()[]"\'')
        r = rng.random()
        if core in SWAP and r < 0.20:
            w = w.replace(core, SWAP[core], 1); nerr += 1
        elif core == "the" and r < 0.05:
            nerr += 1
            continue                                         # dropped article
        elif core.isalpha() and len(core) >= 5 and r < 0.06:
            i = int(rng.integers(1, len(core) - 1)); kind = int(rng.integers(0, 3))
            if kind == 0:
                c2 = core[:i] + core[i + 1] + core[i] + core[i + 2:]        # transposition
            elif kind == 1:
                c2 = core[:i] + core[i + 1:]                                # deletion
            else:
                c2 = core[:i] + core[i] + core[i:]                          # doubled letter
            if c2 != core:
                w = w.replace(core, c2, 1); nerr += 1
        out.append(w)
    return " ".join(out), nerr


def wiki_paragraphs(split):
    rows = parquet(f"data/wikitext/wikitext-103-raw-v1/{split}-00000-of-00001.parquet")
    out, art = [], -1
    for i, r in enumerate(rows):
        t = r["text"]
        if re.match(r"^ = [^=].* = \n$", t):
            art += 1
        if t.strip() and not t.startswith(" = "):
            p = detok(t)
            if 60 <= len(p.split(" ")) <= 160:
                out.append((i, art, p))
    return out


def main():
    ensure_downloads()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, model_dir))
    ntok = lambda s: len(tok(s, add_special_tokens=False)["input_ids"])

    def chat(user):
        return tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)

    def item(row, category, cluster, user, ref, **extra):
        return dict(row=row, category=category, cluster=cluster, user=user, ref=ref, prompt_tokens=ntok(chat(user)),
                    ref_tokens=ntok(ref), **extra)

    rng = np.random.default_rng(OPT["seed"])
    W, dropped = {}, {}

    # (a) CanItEdit test, EditPackFT store
    cie = parquet("data/x1/CanItEdit/data/test-00000-of-00001.parquet")
    test = []
    for r in cie:
        for kind in ("descriptive", "lazy"):
            test.append(item(f"{r['full_name']}/{kind}", kind, r["full_name"],
                             EDIT_TEMPLATE.format(code=r["before"].rstrip("\n"), instruction=r[f"instruction_{kind}"].strip()),
                             r["after"].rstrip("\n"), source_tokens=ntok(r["before"])))
    ep = parquet("data/x1/EditPackFT/data/train-00000-of-00001.parquet")
    order = rng.permutation(len(ep))
    cand = []
    for i in order:
        r = ep[int(i)]
        if not (150 <= len(r["old_contents"]) <= 2400 and len(r["new_contents"]) <= 2600):
            continue                                                         # cheap character pre-filter
        it = item(f"EditPackFT/{int(i)}/{r['commit'][:10]}", "commit", f"EditPackFT/{int(i)}",
                  EDIT_TEMPLATE.format(code=r["old_contents"].rstrip("\n"), instruction=r["instruction"].strip()),
                  r["new_contents"].rstrip("\n"), source_tokens=ntok(r["old_contents"]))
        if 40 <= it["source_tokens"] <= 450 and it["ref_tokens"] <= 480 and it["prompt_tokens"] < MAX_PROMPT_TOKENS:
            cand.append(it)
        if len(cand) >= 2 * OPT["n_store"]:
            break
    W["canitedit"] = {"test": test, "store": cand[:OPT["n_store"]]}

    # (a2) HumanEvalFix test, second EditPackFT sample as store
    he = parquet("data/x1/humanevalpack/python/test-00000-of-00001.parquet")
    W["hefix"] = {"test": [item(r["task_id"], r["bug_type"], r["task_id"],
                                EDIT_TEMPLATE.format(code=(r["declaration"] + r["buggy_solution"]).rstrip("\n"),
                                                     instruction=f"Fix bugs in {r['entry_point']}."),
                                (r["declaration"] + r["canonical_solution"]).rstrip("\n"),
                                source_tokens=ntok(r["declaration"] + r["buggy_solution"])) for r in he],
                  "store": cand[OPT["n_store"]:2 * OPT["n_store"]]}

    # (b) WikiText typo fixing
    wk = {}
    for split, n in (("test", OPT["n_wiki_test"]), ("validation", OPT["n_store"])):
        ps = wiki_paragraphs(split)
        sel = sorted(rng.permutation(len(ps))[:n].tolist())
        its = []
        for j in sel:
            line, art, p = ps[j]
            c, nerr = corrupt(p, np.random.default_rng([OPT["seed"], line]))
            its.append(item(f"wikitext-103-raw-v1/{split}/line{line}", "fixtypos", f"{split}/article{art}",
                            FIX_TEMPLATE.format(text=c), p, source_tokens=ntok(c), injected_errors=nerr))
        wk[split] = its
    W["wikifix"] = {"test": wk["test"], "store": wk["validation"]}

    # (c) control: HumanEvalSynthesize test, MBPP store in the same instruction form
    mb = []
    for split in ("train", "validation", "test", "prompt"):
        mb += parquet(f"data/x1/mbpp/full/{split}-00000-of-00001.parquet")
    mstore = []
    for i in rng.permutation(len(mb)):
        r = mb[int(i)]
        m = re.search(r"^def\s+(\w+\s*\(.*?\))\s*:", r["code"], re.M | re.S)
        if not m:
            continue
        sig = re.sub(r"\s+", " ", m.group(1))
        mstore.append(item(f"mbpp/{r['task_id']}", "mbpp", f"mbpp/{r['task_id']}",
                           SYNTH_TEMPLATE.format(signature=sig, text=r["text"].strip()), r["code"].strip()))
        if len(mstore) >= OPT["n_store"]:
            break
    W["hesynth"] = {"test": [item(r["task_id"], "synthesize", r["task_id"], r["instruction"].strip(),
                                  (r["declaration"] + r["canonical_solution"]).rstrip("\n")) for r in he],
                    "store": mstore}

    meta = {"model_tokenizer": os.path.basename(model_dir), "max_prompt_tokens": MAX_PROMPT_TOKENS, "options": OPT,
            "datasets": {k: {"revision": v[0], "url": f"https://huggingface.co/datasets/{k}"} for k, v in DATASETS.items()},
            "wikitext": "Salesforce/wikitext, wikitext-103-raw-v1 (experiments/00_download_assets.py), test split -> test prompts, validation split -> store prompts",
            "templates": {"edit (canitedit, hefix)": EDIT_TEMPLATE, "wikifix": FIX_TEMPLATE,
                          "hesynth (MBPP store; the HumanEval test prompts are the dataset's own `instruction` field, same form)": SYNTH_TEMPLATE},
            "chat_template_example": chat("<user message>"), "workloads": {}}
    for w, d in W.items():
        for part in ("test", "store"):
            before = len(d[part])
            d[part] = [it for it in d[part] if it["prompt_tokens"] < MAX_PROMPT_TOKENS]
            dropped[f"{w}/{part}"] = before - len(d[part])
        seen = {it["user"] for it in d["test"]}
        d["store"] = [it for it in d["store"] if it["user"] not in seen]
        pt = lambda part, key: [it[key] for it in d[part]]
        meta["workloads"][w] = {part: {"prompts": len(d[part]), "clusters": len({it["cluster"] for it in d[part]}),
                                       "dropped_prompt_too_long": dropped[f"{w}/{part}"],
                                       "prompt_tokens_mean_median_max": [float(np.mean(pt(part, "prompt_tokens"))), float(np.median(pt(part, "prompt_tokens"))), int(np.max(pt(part, "prompt_tokens")))],
                                       "reference_answer_tokens_mean_median_max": [float(np.mean(pt(part, "ref_tokens"))), float(np.median(pt(part, "ref_tokens"))), int(np.max(pt(part, "ref_tokens")))],
                                       "categories": {c: sum(it["category"] == c for it in d[part]) for c in sorted({it["category"] for it in d[part]})}}
                                for part in ("test", "store")}
        if w == "wikifix":
            for part in ("test", "store"):
                meta["workloads"][w][part]["injected_errors_mean"] = float(np.mean(pt(part, "injected_errors")))
        print(w, json.dumps(meta["workloads"][w])[:900], flush=True)
    os.makedirs(os.path.join(ROOT, "data", "x1"), exist_ok=True)
    json.dump({"meta": meta, "workloads": W}, open(os.path.join(ROOT, "data", "x1", "prompts.json"), "w"))
    json.dump(meta, open(os.path.join(ROOT, "results", "x1_prompts_meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
