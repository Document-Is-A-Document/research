"""p7x: do the published TinyStories models read paragraph breaks the way the text files write them? (found in task p7)

The published models write a paragraph break as "\\n\\n" (two tokens 198) in their own greedy output; the files
TinyStories-train.txt / -valid.txt used in this project have ONE "\\n" between paragraphs. Worker w7 scored the
published models on the file text as it is. This script scores the same evaluation stories, same convention as
06b_tinystories_dense.py (tokens 2.. of every story, no leading token, context = the story so far), in two layouts:
    file    the story text as in the file (reproduces w7's number)
    target  every run of newlines inside a story replaced by "\\n\\n"
Both are divided by the UTF-8 bytes of the ORIGINAL story text, so the two numbers are the cost of the same stories.

  python experiments/p7x_layout_check.py MODEL [max_stories=0] [threads=1]      MODEL: 1M | 3M | 8M | 28M | 33M
Out: results/p7_layout_check_<MODEL>.json
"""
import json, math, os, re, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = sys.argv[1]
A = dict(max_stories=0, threads=1)
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = int(v)
torch.set_num_threads(A["threads"])
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

cache = os.path.join(ROOT, "models", "hf")
tok = AutoTokenizer.from_pretrained("EleutherAI/gpt-neo-125M", cache_dir=cache)
model = AutoModelForCausalLM.from_pretrained(f"roneneldan/TinyStories-{MODEL}", cache_dir=cache).eval()
stories = json.load(open(os.path.join(ROOT, "data", "tinystories", "eval_stories.json")))
if A["max_stories"]:
    stories = stories[:A["max_stories"]]
nbytes = sum(len(s.encode("utf-8")) for s in stories)
NL = 198


def score(texts):
    ids = [tok(s, add_special_tokens=False)["input_ids"] for s in texts]
    order = np.argsort([len(x) for x in ids])
    tot = dict(bits=0.0, n=0, correct=0, bits_nl=0.0, n_nl=0, bits_after_nl=0.0, n_after_nl=0)
    batches, cur = [], []
    for i in order:
        if cur and (len(cur) + 1) * (len(ids[i]) + 1) > 2048:
            batches.append(cur); cur = []
        cur.append(i)
    batches.append(cur)
    with torch.no_grad():
        for bi in batches:
            ml = max(len(ids[i]) for i in bi)
            x = torch.full((len(bi), ml), 50256, dtype=torch.long)
            for r, i in enumerate(bi):
                x[r, :len(ids[i])] = torch.tensor(ids[i])
            lg = model(input_ids=x).logits
            lp = torch.log_softmax(lg, -1)
            for r, i in enumerate(bi):
                n = len(ids[i])
                seq = np.asarray(ids[i])
                tgt = torch.tensor(ids[i][1:])
                b = (-lp[r, :n - 1].gather(1, tgt[:, None])[:, 0].double() / math.log(2)).numpy()     # bits of tokens 2..
                tot["bits"] += float(b.sum()); tot["n"] += n - 1
                tot["correct"] += int((lg[r, :n - 1].argmax(-1) == tgt).sum())
                is_nl = seq[1:] == NL
                prev_nl = seq[:-1] == NL
                first_after = prev_nl & ~is_nl                       # first ordinary token after a newline run
                tot["bits_nl"] += float(b[is_nl].sum()); tot["n_nl"] += int(is_nl.sum())
                tot["bits_after_nl"] += float(b[first_after].sum()); tot["n_after_nl"] += int(first_after.sum())
    return {"tokens_scored": tot["n"], "bits_per_token": tot["bits"] / tot["n"], "top1": tot["correct"] / tot["n"],
            "bits_per_byte_original_bytes": tot["bits"] / nbytes, "newline_tokens": tot["n_nl"],
            "bits_on_newline_tokens": tot["bits_nl"], "mean_bits_per_newline_token": tot["bits_nl"] / max(tot["n_nl"], 1),
            "tokens_right_after_a_newline_run": tot["n_after_nl"],
            "mean_bits_of_the_token_after_a_newline_run": tot["bits_after_nl"] / max(tot["n_after_nl"], 1),
            "bits_per_byte_on_newlines_and_the_token_after": (tot["bits_nl"] + tot["bits_after_nl"]) / nbytes}


t0 = time.time()
R = {"model": f"roneneldan/TinyStories-{MODEL}", "stories": len(stories), "utf8_bytes_original": nbytes,
     "convention": "as 06b: tokens 2.. of every story, no leading token; bits / UTF-8 bytes of the ORIGINAL story text",
     "paragraph_breaks_in_these_stories": sum(len(re.findall(r"\n+", s)) for s in stories)}
R["file_layout_single_newline"] = score(stories)
print("file", R["file_layout_single_newline"], flush=True)
R["target_layout_double_newline"] = score([re.sub(r"\n+", "\n\n", s) for s in stories])
print("target", R["target_layout_double_newline"], flush=True)
R["bits_per_byte_file_minus_target_layout"] = (R["file_layout_single_newline"]["bits_per_byte_original_bytes"]
                                               - R["target_layout_double_newline"]["bits_per_byte_original_bytes"])
R["seconds"] = time.time() - t0
json.dump(R, open(os.path.join(ROOT, "results", f"p7_layout_check_{MODEL}.json"), "w"), indent=1)
print(R["bits_per_byte_file_minus_target_layout"], round(R["seconds"]), "s", flush=True)
