"""EXP-08a: per-token scores of the published TinyStories models on the clean evaluation stories.

  python experiments/08a_gap_score.py MODEL [threads=3]        MODEL: 1M | 3M | 8M | 28M | 33M
In : data/tinystories/eval_stories.json (the 1,888 de-duplicated evaluation stories, 06a0 + 06a)
Out: data/gap/ts_<MODEL>.npz, per scored token (tokens 2.. of every story, the convention of p0 / w7: each story
     tokenised on its own with the GPT-2 tokenizer, scored from its start, first token not charged):
       lp      natural-log probability of the true token (float32)
       ent     entropy of the predicted distribution in nats (float32)
       top     ids of the 8 most probable tokens (int32, [n, 8]); ptop their probabilities (float16)
       story   story index of each scored token; tgt the true token id
     results/exp08a_gap_score_<MODEL>.json  totals (bits/byte must reproduce p0's clean table)
Hardware-independent quantities only (no timing is reported).
"""
import json, math, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = sys.argv[1]
A = dict(threads=3)
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = int(v)
torch.set_num_threads(int(A["threads"]))
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

cache = os.path.join(ROOT, "models", "hf")
tok = AutoTokenizer.from_pretrained("EleutherAI/gpt-neo-125M", cache_dir=cache)
model = AutoModelForCausalLM.from_pretrained(f"roneneldan/TinyStories-{MODEL}", cache_dir=cache).eval()
stories = json.load(open(os.path.join(ROOT, "data", "tinystories", "eval_stories.json")))
ids = [tok(s, add_special_tokens=False)["input_ids"] for s in stories]
nbytes = sum(len(s.encode("utf-8")) for s in stories)
assert max(len(x) for x in ids) + 4 <= model.config.max_position_embeddings
order = np.argsort([len(x) for x in ids], kind="stable")
out = {k: [None] * len(ids) for k in ("lp", "ent", "top", "ptop")}
PAD = tok.eos_token_id
t0 = time.time()
with torch.no_grad():
    batches, cur = [], []
    for i in order:
        if cur and (len(cur) + 1) * (len(ids[i]) + 1) > 2048:
            batches.append(cur); cur = []
        cur.append(int(i))
    batches.append(cur)
    for b, bi in enumerate(batches):
        ml = max(len(ids[i]) for i in bi)
        x = torch.full((len(bi), ml), PAD, dtype=torch.long)
        for r, i in enumerate(bi):
            x[r, :len(ids[i])] = torch.tensor(ids[i])
        lp = torch.log_softmax(model(input_ids=x).logits, -1)      # right padding + causal model: earlier positions unaffected
        ent = -(lp.exp() * lp).sum(-1)
        pt, it = lp.topk(8, -1)
        for r, i in enumerate(bi):
            n = len(ids[i])
            tgt = torch.tensor(ids[i][1:])
            out["lp"][i] = lp[r, :n - 1].gather(1, tgt[:, None])[:, 0].numpy().astype(np.float32)
            out["ent"][i] = ent[r, :n - 1].numpy().astype(np.float32)
            out["top"][i] = it[r, :n - 1].numpy().astype(np.int32)
            out["ptop"][i] = pt[r, :n - 1].exp().numpy().astype(np.float16)
        if b % 40 == 0:
            print(MODEL, b, len(batches), round(time.time() - t0), "s", flush=True)
story = np.concatenate([np.full(len(ids[i]) - 1, i, dtype=np.int32) for i in range(len(ids))])
tgt = np.concatenate([np.asarray(ids[i][1:], dtype=np.int32) for i in range(len(ids))])
lp = np.concatenate(out["lp"])
np.savez_compressed(os.path.join(ROOT, "data", "gap", f"ts_{MODEL}.npz"), lp=lp, ent=np.concatenate(out["ent"]),
                    top=np.concatenate(out["top"]), ptop=np.concatenate(out["ptop"]), story=story, tgt=tgt)
R = {"model": f"roneneldan/TinyStories-{MODEL}", "stories": len(ids), "utf8_bytes": nbytes, "tokens_scored": int(len(lp)),
     "bits_per_byte_excl_first_token": float(-lp.astype(np.float64).sum() / math.log(2) / nbytes),
     "bits_per_token_scored": float(-lp.astype(np.float64).mean() / math.log(2)),
     "top1_acc": float((np.concatenate(out["top"])[:, 0] == tgt).mean()), "seconds": time.time() - t0}
json.dump(R, open(os.path.join(ROOT, "results", f"exp08a_gap_score_{MODEL}.json"), "w"), indent=1)
print(R)
