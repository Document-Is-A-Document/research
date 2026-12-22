"""Task x1: cost of a verification pass over 1 + k positions relative to a one-token pass ("alpha by k"), on a QUIET
machine (run it with nothing else running), for 1 and 4 threads and for two cache sizes.

For each (threads, cached positions): rounds of passes over 1 + k filler positions on top of a fixed KV cache,
k interleaved within a round; median and best seconds per k; ratio t_k / t_0 and alpha_k = (t_k / t_0 - 1) / k.
Also: plain greedy tok/s of a short decode, as a sanity value for the one-token pass.

  python experiments/x1e_alpha.py [model_dir] machine="..." [rounds=15] [threads=1,4] [ctx=256,768] [ks=0,1,2,4,8,16,32,64,128]
Out: results/x1_alpha_<model>.json     EVERY TIMING IS A CLOUD CPU CHILD CONTAINER, NOT TARGET HARDWARE.
"""
import json, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from hf_compat import load_causal_lm, crop_cache, versions  # noqa: E402

model_dir = sys.argv[1] if len(sys.argv) > 1 and "=" not in sys.argv[1] else "models/Qwen2.5-Coder-0.5B-Instruct"
OPT = dict(machine="unlabelled", rounds="15", threads="1,4", ctx="256,768", ks="0,1,2,4,8,16,32,64,128", tag="")
OPT.update(dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a))
name = os.path.basename(model_dir.rstrip("/"))
KS = [int(x) for x in OPT["ks"].split(",")]
model = load_causal_lm(os.path.join(ROOT, model_dir), torch.float32)
P = json.load(open(os.path.join(ROOT, "data", "x1", "prompts.json")))["workloads"]
from transformers import AutoTokenizer  # noqa: E402
tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, model_dir))
text = "\n".join(it["user"] for it in P["canitedit"]["store"][:40])
ids = tok(text, add_special_tokens=False)["input_ids"]
filler = ids[2000:2200]
R = {"model": name, "machine": OPT["machine"], "rounds": int(OPT["rounds"]), "load_average_at_start": os.getloadavg(),
     "note": "cloud CPU child container, NOT target hardware; quiet machine; t_k = seconds of one forward pass over 1 + k "
             "new positions on top of a KV cache of `ctx` positions", "runs": []}
R.update(versions())
with torch.no_grad():
    for th in [int(x) for x in OPT["threads"].split(",")]:
        torch.set_num_threads(th)
        for ctx in [int(x) for x in OPT["ctx"].split(",")]:
            cache = model(torch.tensor([ids[:ctx]]), use_cache=True).past_key_values
            ts = {k: [] for k in KS}
            for r in range(int(OPT["rounds"]) + 2):
                for k in (KS if r % 2 == 0 else KS[::-1]):
                    x = torch.tensor([filler[:1 + k]])
                    t0 = time.perf_counter()
                    o = model(x, past_key_values=cache, use_cache=True)
                    o.logits[0, -1].argmax().item()
                    dt = time.perf_counter() - t0
                    cache = crop_cache(o.past_key_values, 1 + k)
                    if r >= 2:                                    # two warm-up rounds
                        ts[k].append(dt)
            med = {k: float(np.median(v)) for k, v in ts.items()}; best = {k: float(np.min(v)) for k, v in ts.items()}
            run = {"threads": th, "cached_positions": ctx,
                   "median_seconds": {str(k): med[k] for k in KS}, "best_seconds": {str(k): best[k] for k in KS},
                   "ratio_to_one_token_pass_median": {str(k): med[k] / med[0] for k in KS},
                   "ratio_to_one_token_pass_best": {str(k): best[k] / best[0] for k in KS},
                   "alpha_median": {str(k): (med[k] / med[0] - 1) / k for k in KS if k},
                   "alpha_best": {str(k): (best[k] / best[0] - 1) / k for k in KS if k}}
            R["runs"].append(run)
            print(th, "threads, cache", ctx, "| one-token pass", round(med[0] * 1e3, 1), "ms |",
                  {k: round(med[k] / med[0], 2) for k in KS if k}, flush=True)
R["load_average_at_end"] = os.getloadavg()
json.dump(R, open(os.path.join(ROOT, "results", f"x1_alpha_{name}{OPT['tag']}.json"), "w"), indent=1)
