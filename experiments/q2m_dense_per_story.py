"""EXP-q2m (worker q2): bits per evaluation STORY of a published TinyStories model, so that the reference numbers of
EXP-06 can be split into stories that are verbatim copies of train stories and the others.

Scoring exactly as experiments/06b_tinystories_dense.py (main pass): each story tokenised on its own with the GPT-2
tokenizer, context = the story so far, tokens 2.. scored, first token and end marker not charged.
  python experiments/q2m_dense_per_story.py MODEL [threads=1]        MODEL: 1M | 3M | 8M | 28M | 33M
Out: results/expq2_perstory_dense<MODEL>.json  (story_bits = bits of tokens 2.. of each story; story_bytes = all its bytes)
"""
import json, math, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = sys.argv[1]
threads = int(sys.argv[2].split("=")[1]) if len(sys.argv) > 2 else 1
torch.set_num_threads(threads)
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

repo = f"roneneldan/TinyStories-{MODEL}"
cache = os.path.join(ROOT, "models", "hf")
tok = AutoTokenizer.from_pretrained("EleutherAI/gpt-neo-125M", cache_dir=cache)
model = AutoModelForCausalLM.from_pretrained(repo, cache_dir=cache).eval()
stories = json.load(open(os.path.join(ROOT, "data", "tinystories", "eval_stories.json")))
ids = [tok(s, add_special_tokens=False)["input_ids"] for s in stories]
nb = [len(s.encode("utf-8")) for s in stories]
order = np.argsort([len(x) for x in ids])
BOS = tok.eos_token_id
per = np.zeros(len(ids))
t0 = time.time()
with torch.no_grad():
    batches, cur = [], []
    for i in order:
        if cur and (len(cur) + 1) * (len(ids[i]) + 1) > 2048:
            batches.append(cur); cur = []
        cur.append(i)
    batches.append(cur)
    for b, bi in enumerate(batches):
        ml = max(len(ids[i]) for i in bi)
        x = torch.full((len(bi), ml), BOS, dtype=torch.long)
        for r, i in enumerate(bi):
            x[r, :len(ids[i])] = torch.tensor(ids[i])
        lp = torch.log_softmax(model(input_ids=x).logits, -1)
        for r, i in enumerate(bi):
            n = len(ids[i])
            per[i] = float(-lp[r, :n - 1].gather(1, torch.tensor(ids[i][1:])[:, None]).double().sum()) / math.log(2)
        if b % 100 == 0:
            print(b, len(batches), round(time.time() - t0), "s", flush=True)
R = {"run": f"dense{MODEL}", "model": repo, "stories": len(ids), "story_bits": per.tolist(), "story_bytes": nb,
     "bits_per_byte_excl_first_token": float(per.sum() / sum(nb)), "seconds": time.time() - t0,
     "convention": "tokens 2.. of each story charged, first token and end marker not (as 06b)"}
ref = os.path.join(ROOT, "results", f"exp06_dense_{MODEL}_eval.json")
if os.path.exists(ref):
    R["value_in_exp06_dense_eval"] = json.load(open(ref))["bits_per_byte_excl_first_token"]
print(R["run"], R["bits_per_byte_excl_first_token"], R.get("value_in_exp06_dense_eval"), flush=True)
json.dump(R, open(os.path.join(ROOT, "results", f"expq2_perstory_dense{MODEL}.json"), "w"))
