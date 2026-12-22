"""p7g: context for the tiny drafter's agreement rate: how often do the SMALLER PUBLISHED models pick the target's greedy
token? (They are not free drafters: the 1M model costs 3.6M multiply-adds per token, 7 times the tiny model.)

  python experiments/p7g_dense_agreement.py TARGET [set=test threads=1]
For every published model smaller than TARGET: teacher-forced along the target's reference outputs (EOT NL + prompt +
output, the target's own layout; the test and extra prompt sets), the share of generated positions where the smaller
model's argmax equals the target's token, for prompts from clean stories, from stories memorised in the train file, and
all. One forward pass per sequence; no decoding, no timing.
Out: results/p7_dense_agreement_<TARGET>.json
"""
import gzip, json, os, sys
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import p7_common as pc  # noqa: E402

TARGET = sys.argv[1]
A = dict(set="test", threads=1)
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = type(A[k])(v)
torch.set_num_threads(int(A["threads"]))
order = ["1M", "3M", "8M", "28M"]
parts = [p for p in (("test", "extra") if A["set"] == "test" else (A["set"],))
         if os.path.exists(os.path.join(ROOT, "results", f"p7_ref_{TARGET}_{p}.json.gz"))]
items = [it for p in parts for it in json.load(gzip.open(os.path.join(ROOT, "results", f"p7_ref_{TARGET}_{p}.json.gz"), "rt"))["items"]]
FL = json.load(open(os.path.join(ROOT, "results", "p7_prompt_flags.json")))
dup = np.concatenate([np.asarray(FL["sets"][p]["dup"]) for p in parts])
R = {"target": f"roneneldan/TinyStories-{TARGET}", "parts": parts, "positions": sum(len(it["gen"]) for it in items),
     "prompts": {"clean": int((dup == 0).sum()), "memorised": int((dup == 1).sum())}, "drafters": {}}
for small in order[:order.index(TARGET)]:
    model = pc.load_target(small)
    acc = {s: np.zeros(4) for s in ("clean", "memorised", "all")}        # hits, n, ordinary hits, ordinary n
    with torch.no_grad():
        for b in range(0, len(items), 16):
            chunk = items[b:b + 16]
            seqs = [[pc.EOT, pc.NL] + it["prompt"] + it["gen"] for it in chunk]
            ml = max(len(s) for s in seqs)
            x = torch.full((len(seqs), ml), pc.EOT, dtype=torch.long)
            for r, s in enumerate(seqs):
                x[r, :len(s)] = torch.tensor(s)
            am = model(input_ids=x).logits.argmax(-1).numpy()
            for r, (s, it) in enumerate(zip(seqs, chunk)):
                p0 = 2 + len(it["prompt"])                         # index of the first generated token
                pred = am[r, p0 - 1:len(s) - 1]; y = np.asarray(it["gen"])
                ok = pred == y
                lay = np.zeros(len(y), dtype=bool)                 # layout tokens: second NL of a pair, EOT
                run = 0
                for t, g in enumerate(y):
                    run = run + 1 if g == pc.NL else 0
                    lay[t] = (g == pc.NL and run % 2 == 0) or g == pc.EOT
                v = np.array([ok.sum(), len(y), ok[~lay].sum(), (~lay).sum()], dtype=float)
                acc["all"] += v; acc["clean" if dup[b + r] == 0 else "memorised"] += v
    R["drafters"][small] = {"madds_per_token": {"1M": 3.61e6, "3M": 8.01e6, "8M": 19.16e6, "28M": 50.90e6}[small]}
    for s, v in acc.items():
        if v[1]:
            p = v[0] / v[1]
            R["drafters"][small][s] = {"top1_agreement_all_positions": p, "top1_agreement_ordinary_tokens": v[2] / v[3],
                                       "independence_limit_1_over_1_minus_p": 1 / (1 - p)}
    print(TARGET, small, R["drafters"][small], flush=True)
json.dump(R, open(os.path.join(ROOT, "results", f"p7_dense_agreement_{TARGET}.json"), "w"), indent=1)
