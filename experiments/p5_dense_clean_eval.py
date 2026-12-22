"""Task p5: the published TinyStories models scored on the CLEAN evaluation stories (DATA CONTAMINATION NOTICE in
experiments/tasks/COMMON.md). The main pass of experiments/06b_tinystories_dense.py (worker w7), unchanged in what it
computes (each story tokenised on its own with the GPT-2 tokenizer, scored from its start with no leading token,
context = the whole story so far, tokens 2.. charged), with the per-story sums kept so that the same convention can be
restricted to a group of stories:
   all     the 1,891 stories (CONTAMINATED; must reproduce w7's number in results/exp06_dense_<MODEL>_eval.json)
   clean   dup = 0               1,289 stories, 1,042,199 bytes
   strict  dup = 0 and near = 0  1,133 stories,   915,266 bytes
   dup     dup = 1                 602 stories
  python experiments/p5_dense_clean_eval.py MODEL [threads=1]          MODEL: 1M | 3M | 8M | 28M | 33M
Out: results/p5_dense_clean_<MODEL>.json
"""
import json, math, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = sys.argv[1]
A = dict(threads=1)
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = int(v)
torch.set_num_threads(int(A["threads"]))
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

repo = f"roneneldan/TinyStories-{MODEL}"
cache = os.path.join(ROOT, "models", "hf")
tok = AutoTokenizer.from_pretrained("EleutherAI/gpt-neo-125M", cache_dir=cache)
model = AutoModelForCausalLM.from_pretrained(repo, cache_dir=cache).eval()
cfg = model.config
d, L, V = cfg.hidden_size, cfg.num_layers, cfg.vocab_size
dff = cfg.intermediate_size or 4 * d
stories = json.load(open(os.path.join(ROOT, "data", "tinystories", "eval_stories.json")))
flags = json.load(open(os.path.join(ROOT, "results", "tinystories_eval_v1_flags.json")))
dup, near = np.array(flags["dup"], dtype=bool), np.array(flags["near"], dtype=bool)
assert len(stories) == len(dup) == 1891
BOS = tok.eos_token_id
ids = [tok(s, add_special_tokens=False)["input_ids"] for s in stories]
nbytes = np.array([len(s.encode("utf-8")) for s in stories])
assert max(len(x) for x in ids) + 1 <= cfg.max_position_embeddings
order = np.argsort([len(x) for x in ids])
bits = np.zeros(len(ids)); ntok = np.zeros(len(ids), dtype=np.int64); corr = np.zeros(len(ids), dtype=np.int64)
t0 = time.time()
with torch.no_grad():
    batches, cur = [], []                                   # length-sorted batches of <= 2,048 padded positions (as 06b)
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
        lg = model(input_ids=x).logits
        lp = torch.log_softmax(lg, -1)
        for r, i in enumerate(bi):
            n = len(ids[i])
            tgt = torch.tensor(ids[i][1:])
            bits[i] = float(-lp[r, :n - 1].gather(1, tgt[:, None]).double().sum()) / math.log(2)
            ntok[i] = n - 1
            corr[i] = int((lg[r, :n - 1].argmax(-1) == tgt).sum())
        if b % 100 == 0:
            print(b, len(batches), round(time.time() - t0), "s", flush=True)
R = {"model": repo, "d": d, "layers": L, "vocab": V, "threads": int(A["threads"]), "eval_seconds": time.time() - t0,
     "madds_per_token_total": int(L * (4 * d * d + 2 * d * dff) + V * d), "groups": {},
     "definition": "bits of tokens 2.. of every story of the group (context = the story so far, no leading token) / UTF-8 "
                   "bytes of the stories of the group; the first token and the end-of-story marker are not charged"}
for g, m in (("all", np.ones(len(dup), dtype=bool)), ("clean", ~dup), ("strict", ~dup & ~near), ("dup", dup)):
    nb = int(nbytes[m].sum()); ncont = int(sum(len(ids[i]) for i in np.flatnonzero(m)))
    R["groups"][g] = {"stories": int(m.sum()), "utf8_bytes": nb, "tokens_2_onward": int(ntok[m].sum()),
                      "bits_per_byte": float(bits[m].sum() / nb), "bits_per_token_2_onward": float(bits[m].sum() / ntok[m].sum()),
                      "top1_tokens_2_onward": float(corr[m].sum() / ntok[m].sum()), "bytes_per_content_token": nb / ncont,
                      "madds_per_byte": R["madds_per_token_total"] / (nb / ncont)}
w7 = os.path.join(ROOT, "results", f"exp06_dense_{MODEL}_eval.json")
if os.path.exists(w7):
    R["w7_all_stories_bits_per_byte"] = json.load(open(w7))["bits_per_byte_excl_first_token"]
    assert abs(R["w7_all_stories_bits_per_byte"] - R["groups"]["all"]["bits_per_byte"]) < 1e-4
json.dump(R, open(os.path.join(ROOT, "results", f"p5_dense_clean_{MODEL}.json"), "w"), indent=1)
print(MODEL, {g: round(v["bits_per_byte"], 4) for g, v in R["groups"].items()}, {g: round(v["top1_tokens_2_onward"], 4) for g, v in R["groups"].items()}, flush=True)
