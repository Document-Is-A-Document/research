"""EXP-08f (worker p8): the published TinyStories models scored per story, so that bits/byte can be reported on the
CLEAN / STRICT stories of the original evaluation set (DATA CONTAMINATION NOTICE, experiments/tasks/COMMON.md).

  python experiments/08f_tinystories_dense_clean.py MODEL [threads=1 machine=...]      MODEL: 1M | 3M | ...
Out: results/exp08_dense_clean_<MODEL>.json
Scoring is the main pass of experiments/06b_tinystories_dense.py (w7), line for line: each story tokenised on its
own with the GPT-2 tokenizer, no leading token, tokens 2.. scored given the story so far; length-sorted batches of
<= 2,048 padded positions. Only the bookkeeping differs: bits, scored tokens and top-1 hits are kept per story and
summed over  all (1,891; CONTAMINATED: 602 of them are verbatim in the raw train file)  /  clean (dup = 0)  /
strict (dup = 0 and near = 0)  /  dup_only.  bits/byte = bits of tokens 2.. of the subset / UTF-8 bytes of the subset.
The all-stories number must reproduce results/exp06_dense_<MODEL>_eval.json (stored as a check).
"""
import json, math, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = sys.argv[1]
A = dict(threads=1, machine="unlabelled")
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = int(v) if isinstance(A[k], int) else v
torch.set_num_threads(int(A["threads"]))
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

repo = f"roneneldan/TinyStories-{MODEL}"
cache = os.path.join(ROOT, "models", "hf")
tok = AutoTokenizer.from_pretrained("EleutherAI/gpt-neo-125M", cache_dir=cache)
model = AutoModelForCausalLM.from_pretrained(repo, cache_dir=cache).eval()
cfg = model.config
BOS = tok.eos_token_id
stories = json.load(open(os.path.join(ROOT, "data", "tinystories", "eval_stories.json")))
flags = json.load(open(os.path.join(ROOT, "results", "tinystories_eval_v1_flags.json")))
dup, near = np.array(flags["dup"]), np.array(flags["near"])
assert len(stories) == len(dup)
ids = [tok(s, add_special_tokens=False)["input_ids"] for s in stories]
sbytes = np.array([len(s.encode("utf-8")) for s in stories])
assert max(len(x) for x in ids) + 1 <= cfg.max_position_embeddings
order = np.argsort([len(x) for x in ids])
bits = np.zeros(len(ids)); ntok = np.zeros(len(ids), dtype=np.int64); hit = np.zeros(len(ids), dtype=np.int64)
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
        lg = model(input_ids=x).logits
        lp = torch.log_softmax(lg, -1)
        for r, i in enumerate(bi):
            n = len(ids[i])
            tgt = torch.tensor(ids[i][1:])
            bits[i] = float(-lp[r, :n - 1].gather(1, tgt[:, None]).double().sum()) / math.log(2)
            ntok[i] = n - 1
            hit[i] = int((lg[r, :n - 1].argmax(-1) == tgt).sum())
        if b % 100 == 0:
            print(b, len(batches), round(time.time() - t0), "s", flush=True)
ntk = np.array([len(x) for x in ids])
SUB = {"all_contaminated": np.ones(len(ids), bool), "clean": dup == 0, "strict": (dup == 0) & (near == 0), "dup_only": dup == 1}
R = {"model": repo, "machine": A["machine"], "threads": int(A["threads"]), "eval_seconds": time.time() - t0, "subsets": {}}
for k, sel in SUB.items():
    nb = float(sbytes[sel].sum())
    R["subsets"][k] = {"stories": int(sel.sum()), "utf8_bytes": int(nb), "content_tokens": int(ntk[sel].sum()),
                       "bytes_per_content_token": nb / float(ntk[sel].sum()), "tokens_scored": int(ntok[sel].sum()),
                       "bits_per_byte_excl_first_token": float(bits[sel].sum() / nb),
                       "bits_per_token_scored": float(bits[sel].sum() / ntok[sel].sum()),
                       "top1_acc_scored": float(hit[sel].sum() / ntok[sel].sum())}
    print(MODEL, k, R["subsets"][k], flush=True)
ref = json.load(open(os.path.join(ROOT, "results", f"exp06_dense_{MODEL}_eval.json")))
R["check_all_stories_vs_w7"] = {"w7_bits_per_byte": ref["bits_per_byte_excl_first_token"],
                                "abs_diff": abs(ref["bits_per_byte_excl_first_token"] - R["subsets"]["all_contaminated"]["bits_per_byte_excl_first_token"])}
print(R["check_all_stories_vs_w7"])
json.dump(R, open(os.path.join(ROOT, "results", f"exp08_dense_clean_{MODEL}.json"), "w"), indent=1)
