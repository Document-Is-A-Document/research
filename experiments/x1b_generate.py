"""Task x1, step 2: greedy answers of the model to the STORE prompts of every workload (draft material and the
development set for draft policies; they need not be bit-exact, as in 03a: left-padded batched greedy decoding),
and assembly of the 03a-format files that 03b / 03c read.

Several worker processes share one job queue through claim files, so that 4 single-thread processes can run side by
side (4 x 1 thread gives ~1.5x the throughput of 1 x 4 threads for this model on the cloud CPU):

  python experiments/x1b_generate.py worker [model_dir] [batch=8] [threads=1] [machine=...] [dev_first=1] [only=w1,w2]
  python experiments/x1b_generate.py merge  [model_dir] [machine=...]
      -> results/exp03_gen_<model>_x1-<workload>.json.gz   (test part from experiments/x1c_loop.py's greedy arm)

Greedy means argmax of the logits: the model's generation_config (sampling, repetition_penalty 1.05) is NOT used.
EOS is <|im_end|>; at most MAX_NEW = 512 new tokens.
"""
import glob, gzip, json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
mode = sys.argv[1]
model_dir = sys.argv[2] if len(sys.argv) > 2 and "=" not in sys.argv[2] else "models/Qwen2.5-Coder-0.5B-Instruct"
OPT = dict(batch="8", threads="1", machine="unlabelled", dev_first="1", only="canitedit,wikifix,hesynth,hefix")
OPT.update(dict(a.split("=", 1) for a in sys.argv[2:] if "=" in a))
name = os.path.basename(model_dir.rstrip("/"))
MAX_NEW = 512
GEN = os.path.join(ROOT, "data", "x1", "gen")
WORKLOADS = ("canitedit", "hefix", "wikifix", "hesynth")
DEV = {"canitedit": 48, "wikifix": 32}            # store prompts generated first (development set for draft policies)


def load_prompts():
    return json.load(open(os.path.join(ROOT, "data", "x1", "prompts.json")))["workloads"]


def tokenizer():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, model_dir))
    tok.padding_side = "left"
    return tok


def prompt_ids(tok, user):
    s = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)
    return tok(s, add_special_tokens=False)["input_ids"]


def jobs(P, batch):
    """store batches; development subsets first, then the rest, each sorted by reference length (less padding)."""
    out = []
    first = {w: list(range(min(DEV.get(w, 0), len(P[w]["store"])))) for w in WORKLOADS} if int(OPT["dev_first"]) else {w: [] for w in WORKLOADS}
    for stage in (0, 1):
        for w in ("canitedit", "wikifix", "hesynth", "hefix"):
            idx = first[w] if stage == 0 else [i for i in range(len(P[w]["store"])) if i not in set(first[w])]
            idx = sorted(idx, key=lambda i: P[w]["store"][i]["ref_tokens"])
            for b in range(0, len(idx), batch):
                out.append((f"store_{w}_{stage}_{b // batch:03d}", w, idx[b:b + batch]))
    return out


def worker():
    import torch
    from hf_compat import load_causal_lm
    torch.set_num_threads(int(OPT["threads"]))
    tok = tokenizer()
    EOS, PAD = tok.convert_tokens_to_ids("<|im_end|>"), tok.pad_token_id
    model = load_causal_lm(os.path.join(ROOT, model_dir), torch.float32)
    P = load_prompts()
    os.makedirs(os.path.join(GEN, "claims"), exist_ok=True); os.makedirs(os.path.join(GEN, "store"), exist_ok=True)
    for jid, w, idx in jobs(P, int(OPT["batch"])):
        if w not in OPT["only"].split(","):
            continue
        try:
            os.close(os.open(os.path.join(GEN, "claims", jid), os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        except FileExistsError:
            continue
        t0 = time.time()
        ps = [prompt_ids(tok, P[w]["store"][i]["user"]) for i in idx]
        L = max(len(p) for p in ps)
        ids = torch.full((len(ps), L), PAD, dtype=torch.long); att = torch.zeros((len(ps), L), dtype=torch.long)
        for j, p in enumerate(ps):
            ids[j, L - len(p):] = torch.tensor(p); att[j, L - len(p):] = 1
        with torch.no_grad():
            out = model.generate(ids, attention_mask=att, do_sample=False, max_new_tokens=MAX_NEW, repetition_penalty=1.0,
                                 temperature=None, top_p=None, top_k=None, pad_token_id=PAD, eos_token_id=EOS)
        res = []
        for i, p, o in zip(idx, ps, out):
            g = [int(x) for x in o[L:].tolist()]
            if EOS in g:
                g = g[:g.index(EOS) + 1]
            res.append({"index": i, "prompt": p, "gen": g})
        sec = time.time() - t0
        json.dump({"job": jid, "workload": w, "seconds": sec, "machine": OPT["machine"], "items": res},
                  open(os.path.join(GEN, "store", jid + ".json"), "w"))
        print(jid, len(idx), "prompts", sum(len(r["gen"]) for r in res), "tokens", round(sec), "s", flush=True)


def merge():
    tok = tokenizer()
    EOS = tok.convert_tokens_to_ids("<|im_end|>")
    P = load_prompts()
    ref_ids = lambda s: tok(s, add_special_tokens=False)["input_ids"][:MAX_NEW] + [EOS]
    store = {w: {} for w in WORKLOADS}; secs = {w: 0.0 for w in WORKLOADS}
    for f in sorted(glob.glob(os.path.join(GEN, "store", "*.json"))):
        J = json.load(open(f)); secs[J["workload"]] += J["seconds"]
        for r in J["items"]:
            store[J["workload"]][r["index"]] = r
    for w in WORKLOADS:
        test = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(GEN, "test", f"{w}_*.json")))]
        tdone = {t["index"]: t for t in test}
        sw = "canitedit" if (w == "hefix" and not store[w]) else w    # hefix has no store of its own: the canitedit (EditPackFT) store
        res = {"model": name, "workload": w, "machine": OPT["machine"], "seed": 0, "max_new": MAX_NEW, "eos": EOS, "vocab": len(tok),
               "note": "test: batch-1 plain greedy with a KV cache (the greedy arm of experiments/x1c_loop.py, 1 thread); "
                       "store: left-padded batched greedy (draft material, need not be exact); 'human' = the dataset's "
                       "reference answer, tokenised",
               "test": [], "store": [], "store_seconds_batched_generation": secs[sw], "store_from_workload": sw,
               "test_generated_on": sorted({t["machine"] for t in test}),
               "test_greedy_seconds": sum(t["greedy"]["wall_seconds"] for t in test)}
        for i in sorted(tdone):
            it = P[w]["test"][i]; t = tdone[i]
            assert t["prompt"] == prompt_ids(tok, it["user"])
            res["test"].append({"row": it["row"], "category": it["category"], "cluster": it["cluster"], "index": i,
                                "prompt": t["prompt"], "gen": t["gen"], "human": ref_ids(it["ref"])})
        for i in sorted(store[sw]):
            it = P[sw]["store"][i]
            res["store"].append({"row": it["row"], "category": it["category"], "cluster": it["cluster"], "index": i,
                                 "dev": bool(i < DEV.get(sw, 0)), "prompt": store[sw][i]["prompt"], "gen": store[sw][i]["gen"],
                                 "human": ref_ids(it["ref"])})
        res["test_tokens"] = sum(len(t["gen"]) for t in res["test"]); res["store_tokens"] = sum(len(t["gen"]) for t in res["store"])
        res["test_hit_max_new_without_eos"] = sum(t["gen"][-1] != EOS for t in res["test"])
        res["store_hit_max_new_without_eos"] = sum(t["gen"][-1] != EOS for t in res["store"])
        out = os.path.join(ROOT, "results", f"exp03_gen_{name}_x1-{w}.json.gz")
        with gzip.open(out, "wt", encoding="utf-8") as f:
            json.dump(res, f)
        print(w, "test", len(res["test"]), res["test_tokens"], "store", len(res["store"]), res["store_tokens"],
              "no-eos", res["test_hit_max_new_without_eos"], res["store_hit_max_new_without_eos"], flush=True)


if __name__ == "__main__":
    worker() if mode == "worker" else merge()
