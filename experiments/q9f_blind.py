"""q9f: blinded files for the grading (worker q9, step 4).

  python experiments/q9f_blind.py [debug | verify]
In : results/q9_prompts.json (the 60 prompts with graded = true), results/q9_samples.jsonl
Out: results/q9_blind/batch_01.txt .. batch_15.txt   the items to grade: opaque id, prompt, continuation
     results/q9_blind/key.json                        opaque id -> model, temperature, prompt_id, batch (NOT to be opened
                                                      before all grades are saved)
60 prompts x 13 sources (6 models x 2 temperatures + the human continuation) = 780 items. The prompts are assigned at
random to 15 batches of 4; inside a batch the 52 items are shuffled. Every batch therefore holds each source exactly 4
times, so a drift of the grader between batches cannot favour a source.
What the grader sees is identical in form for every source: the continuation in canonical layout (q9_common.canon),
leading white space dropped, paragraph breaks shown as " ¶ ", then [END OF STORY] if the end-of-story marker was
generated within the 150-token limit (for the human text: if the story ends within 150 tokens) or
[CUT OFF AT LENGTH LIMIT] otherwise.
This script prints nothing about the items.
"""
import json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from q9_common import canon, cells  # noqa: E402

SEED, PER_BATCH = 20261225, 4
ALPHABET = "abcdefghjkmnpqrstuvwxyz23456789"



def verify():
    """Re-read the batch files and the key and check them against the samples (prints counts only, no item)."""
    import re
    PJ = {p["prompt_id"]: p for p in json.load(open(os.path.join(ROOT, "results", "q9_prompts.json")))["prompts"]}
    S = {(r["model"], r["temperature"], r["prompt_id"]): r for r in map(json.loads, open(os.path.join(ROOT, "results", "q9_samples.jsonl")))}
    D = os.path.join(ROOT, "results", "q9_blind")
    key = json.load(open(os.path.join(D, "key.json")))
    seen, per_batch = set(), {}
    for b in range(1, 16):
        txt = open(os.path.join(D, f"batch_{b:02d}.txt")).read()
        items = re.findall(r"### ITEM (\w+)\nPROMPT: (.*)\nCONTINUATION: (.*) (\[END OF STORY\]|\[CUT OFF AT LENGTH LIMIT\])\n", txt)
        assert len(items) == 52, (b, len(items))
        for iid, prompt, text, end in items:
            k = key[iid]
            assert iid not in seen and k["batch"] == b
            seen.add(iid)
            r = S[(k["model"], k["temperature"], k["prompt_id"])]
            want = canon(r["text"]).strip().replace("\n", " ¶ ") or "(empty)"
            assert prompt == PJ[k["prompt_id"]]["prompt"] and PJ[k["prompt_id"]]["graded"] and text == want
            assert (end == "[END OF STORY]") == bool(r["ended"])
            per_batch.setdefault(b, {}).setdefault((k["model"], k["temperature"]), 0)
            per_batch[b][(k["model"], k["temperature"])] += 1
    assert seen == set(key) and len(key) == 780
    assert all(len(c) == 13 and set(c.values()) == {4} for c in per_batch.values())
    assert len({k["prompt_id"] for k in key.values()}) == 60
    print("verified: 15 batches x 52 items, every id in the key once, every source 4 times per batch, texts and end marks match the samples")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "verify":
        verify(); sys.exit(0)
    DEBUG = len(sys.argv) > 1 and sys.argv[1] == "debug"   # dry run on the 12 debugging prompts (never graded) -> logs/q9_blind_debug
    PJ = json.load(open(os.path.join(ROOT, "results", "q9_prompts.json")))
    P = PJ["debug_prompts"] if DEBUG else [p for p in PJ["prompts"] if p["graded"]]
    src = os.path.join(ROOT, "logs", "q9_debug_samples.jsonl") if DEBUG else os.path.join(ROOT, "results", "q9_samples.jsonl")
    S = {(r["model"], r["temperature"], r["prompt_id"]): r for r in map(json.loads, open(src))}
    rng = np.random.default_rng(SEED + (1 if DEBUG else 0))
    order = rng.permutation(len(P))
    used, key = set(), {}
    out_dir = os.path.join(ROOT, "logs", "q9_blind_debug") if DEBUG else os.path.join(ROOT, "results", "q9_blind")
    os.makedirs(out_dir, exist_ok=True)
    n_batches = len(P) // PER_BATCH
    assert n_batches * PER_BATCH == len(P)
    for b in range(n_batches):
        items = []
        for j in order[b * PER_BATCH:(b + 1) * PER_BATCH]:
            p = P[int(j)]
            for model, temp in cells():
                r = S[(model, temp, p["prompt_id"])]
                while True:
                    iid = "".join(ALPHABET[int(k)] for k in rng.integers(0, len(ALPHABET), 5))
                    if iid not in used:
                        used.add(iid); break
                text = canon(r["text"]).strip().replace("\n", " ¶ ")
                items.append((iid, p["prompt"], text if text else "(empty)", "[END OF STORY]" if r["ended"] else "[CUT OFF AT LENGTH LIMIT]"))
                key[iid] = {"model": model, "temperature": temp, "prompt_id": p["prompt_id"], "batch": b + 1}
        perm = rng.permutation(len(items))
        with open(os.path.join(out_dir, f"batch_{b + 1:02d}.txt"), "w") as f:
            f.write(f"BATCH {b + 1:02d}: {len(items)} items. Grade each item G, C, P (1-5) by the rubric in results/worker_q9_notes.md.\n\n")
            for i in perm:
                iid, prompt, text, end = items[int(i)]
                f.write(f"### ITEM {iid}\nPROMPT: {prompt}\nCONTINUATION: {text} {end}\n\n")
    json.dump(key, open(os.path.join(out_dir, "key.json"), "w"), indent=0, sort_keys=True)
    print(n_batches, "batches,", len(key), "items written to", out_dir, "(key.json not to be opened before grading is complete)")
