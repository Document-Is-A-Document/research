"""p7a: reference greedy outputs of the published TinyStories targets (step 1 of task p7).

  python experiments/p7a_reference.py MODEL SET [threads=1] [check=60]        MODEL: 28M | 8M | 3M     SET: test | dev
Prompt  = EOT NL + the first 16 GPT-2 tokens of a validation story outside w7's evaluation set (p7_common.prompt_sets);
          the "EOT NL" prefix is the raw-file layout the models were trained on (w7's convention check).
Decoding: single stream, greedy, KV cache, one token per pass (the manual loop of 06b), float32, <= 128 new tokens,
          stops after EOT. This is THE reference every speculative loop must reproduce.
Stored  : per prompt the generated GPT-2 ids and the top-1 minus top-2 logit margin of every generated token (to
          recognise numerical near-ties later).
Check   : HF generate() in batches of 20 on the first `check` prompts against the single-stream output (the answer to
          "do batched and single-stream generation agree").
Out: results/p7_ref_<MODEL>_<SET>.json.gz
"""
import gzip, json, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import p7_common as pc  # noqa: E402

MODEL, SET = sys.argv[1], sys.argv[2]
A = dict(threads=1, check=60)
for kv in sys.argv[3:]:
    k, v = kv.split("=", 1)
    A[k] = int(v)
torch.set_num_threads(A["threads"])
tok = pc.gpt2_tokenizer()
items = pc.prompt_sets(tok)[SET]
model = pc.load_target(MODEL)
PRE = [pc.EOT, pc.NL]


@torch.no_grad()
def greedy(prompt):
    out = model(input_ids=torch.tensor([PRE + prompt]), use_cache=True)
    pkv = out.past_key_values
    gen, mar = [], []
    while True:
        lg = out.logits[0, -1]
        top = torch.topk(lg, 2)
        nxt = int(top.indices[0])
        gen.append(nxt); mar.append(float(top.values[0] - top.values[1]))
        if nxt == pc.EOT or len(gen) == pc.MAX_NEW:
            return gen, mar
        out = model(input_ids=torch.tensor([[nxt]]), past_key_values=pkv, use_cache=True)
        pkv = out.past_key_values


t0 = time.time()
R = {"model": f"roneneldan/TinyStories-{MODEL}", "set": SET, "threads": A["threads"], "torch": torch.__version__,
     "prompt_tokens": pc.PROMPT, "prefix": PRE, "max_new": pc.MAX_NEW, "items": []}
for i, it in enumerate(items):
    g, m = greedy(it["prompt"])
    R["items"].append({"story": it["story"], "prompt": it["prompt"], "gen": g, "margin": [round(x, 5) for x in m]})
    if i % 50 == 0:
        print(i, len(g), round(time.time() - t0), "s", flush=True)
R["seconds_single_stream"] = time.time() - t0
T = sum(len(x["gen"]) for x in R["items"])
R["tokens"] = T
R["prompts_ending_with_eot"] = sum(x["gen"][-1] == pc.EOT for x in R["items"])
R["prompts_eot_preceded_by_nl"] = sum(len(x["gen"]) > 1 and x["gen"][-1] == pc.EOT and x["gen"][-2] == pc.NL for x in R["items"])
R["margin_below_1e-3"] = int(sum(sum(m < 1e-3 for m in x["margin"]) for x in R["items"]))
# batched generate() against single stream
nchk = min(A["check"], len(items)); same = 0; first_div = []
with torch.no_grad():
    for b in range(0, nchk, 20):
        chunk = R["items"][b:b + 20]
        x = torch.tensor([PRE + c["prompt"] for c in chunk])
        o = model.generate(x, attention_mask=torch.ones_like(x), do_sample=False, max_new_tokens=pc.MAX_NEW, use_cache=True,
                           pad_token_id=pc.EOT)[:, x.shape[1]:].tolist()
        for c, row in zip(chunk, o):
            if pc.EOT in row:
                row = row[:row.index(pc.EOT) + 1]
            ok = row == c["gen"]
            same += ok
            if not ok:
                j = next((j for j, (a, b_) in enumerate(zip(row, c["gen"])) if a != b_), min(len(row), len(c["gen"])))
                first_div.append({"story": c["story"], "position": j, "single_stream_margin_there": c["margin"][j] if j < len(c["margin"]) else None})
R["batched_generate_check"] = {"prompts": nchk, "identical_to_single_stream": int(same), "first_divergences": first_div}
R["sample"] = tok.decode(R["items"][0]["prompt"]) + " || " + tok.decode(R["items"][0]["gen"])
R["seconds"] = time.time() - t0
with gzip.open(os.path.join(ROOT, "results", f"p7_ref_{MODEL}_{SET}.json.gz"), "wt") as f:
    json.dump(R, f)
print({k: v for k, v in R.items() if k != "items"}, flush=True)
