"""Worker p3: per-story bits of the published TinyStories models (same scoring as 06b eval: each story tokenised on
its own with the GPT-2 tokenizer, no leading token, tokens 2.. charged), so that evaluation stories that occur
verbatim in the train file can be separated (results/p3_stream_check.json).

  python experiments/08f_p3_dense_per_story.py MODEL [threads=1]        MODEL: 1M | 3M | 8M | 28M | 33M
Out: results/p3_dense_per_story_<MODEL>.json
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
bits = np.zeros(len(ids)); n = np.zeros(len(ids), dtype=np.int64); top1 = np.zeros(len(ids), dtype=np.int64)
t0 = time.time()
with torch.no_grad():
    batches, cur = [], []
    for i in order:
        if cur and (len(cur) + 1) * (len(ids[i]) + 1) > 2048:
            batches.append(cur); cur = []
        cur.append(i)
    batches.append(cur)
    for bi in batches:
        ml = max(len(ids[i]) for i in bi)
        x = torch.full((len(bi), ml), tok.eos_token_id, dtype=torch.long)
        for r, i in enumerate(bi):
            x[r, :len(ids[i])] = torch.tensor(ids[i])
        lg = model(input_ids=x).logits
        lp = torch.log_softmax(lg, -1)
        for r, i in enumerate(bi):
            k = len(ids[i]); tgt = torch.tensor(ids[i][1:])
            bits[i] = float(-lp[r, :k - 1].gather(1, tgt[:, None]).double().sum()) / math.log(2)
            n[i] = k - 1; top1[i] = int((lg[r, :k - 1].argmax(-1) == tgt).sum())
R = {"model": repo, "stories": len(ids), "utf8_bytes": int(sum(nb)), "bits_per_byte_tokens_2_onward": float(bits.sum() / sum(nb)),
     "top1": float(top1.sum() / n.sum()), "seconds": time.time() - t0, "threads": threads,
     "eval_per_story": {"bits": bits.tolist(), "n": n.tolist(), "top1": top1.tolist(), "utf8_bytes": nb}}
print({k: v for k, v in R.items() if k != "eval_per_story"}, flush=True)
json.dump(R, open(os.path.join(ROOT, "results", f"p3_dense_per_story_{MODEL}.json"), "w"), indent=1)
