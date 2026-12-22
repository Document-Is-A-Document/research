"""q9: merge the per-model sample files and the human continuations into results/q9_samples.jsonl (worker q9).

  python experiments/q9_merge_samples.py [debug | greedy]      (greedy: the temperature-0 part files -> results/q9_samples_greedy.jsonl)
In : results/q9_samples_<label>.jsonl for the six models (q9b, q9c), results/q9_prompts.json
Out: results/q9_samples.jsonl   one row per continuation:
       model, prompt_id, temperature (null for the human continuation), text (as generated, trailing white space removed;
       paragraph breaks are "\\n\\n" for the published models and "\\n" for ours and the human text: downstream scripts
       canonicalise), ended (the end-of-story marker came before the 150-token limit), n_tokens (own tokens before the
       marker), tokenizer; for the two-level model also source_counts and tail_products.
"""
import json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from q9_common import MODELS, TEMPS  # noqa: E402

DEBUG = len(sys.argv) > 1 and sys.argv[1] == "debug"       # the 12 debugging prompts: logs/q9_debug_<label>.jsonl -> logs/q9_debug_samples.jsonl
GREEDY = len(sys.argv) > 1 and sys.argv[1] == "greedy"     # temperature-0 runs (q9_run_greedy.sh) -> results/q9_samples_greedy.jsonl
if GREEDY:
    TEMPS = [0.0]
P = json.load(open(os.path.join(ROOT, "results", "q9_prompts.json")))["debug_prompts" if DEBUG else "prompts"]
part_path = (lambda m: os.path.join(ROOT, "logs", f"q9_debug_{m}.jsonl")) if DEBUG else (lambda m: os.path.join(ROOT, "results", f"q9_samples_{m}.jsonl"))
out_path = (os.path.join(ROOT, "logs", "q9_debug_samples.jsonl") if DEBUG else
            os.path.join(ROOT, "results", "q9_samples_greedy.jsonl" if GREEDY else "q9_samples.jsonl"))
rows = []
for m in MODELS:
    part = [json.loads(l) for l in open(part_path(m))]
    assert len(part) == len(P) * len(TEMPS) and all(r["model"] == m for r in part), m
    assert sorted((r["temperature"], r["prompt_id"]) for r in part) == sorted((t, p["prompt_id"]) for t in TEMPS for p in P)
    rows += sorted(part, key=lambda r: (-r["temperature"], r["prompt_id"]))
for p in P:
    rows.append({"model": "human", "prompt_id": p["prompt_id"], "temperature": None, "text": p["human_continuation"],
                 "ended": p["human_ended"], "n_tokens": p["human_tokens_gpt2"], "tokenizer": "gpt2"})
with open(out_path, "w") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(len(rows), "rows ->", out_path)
