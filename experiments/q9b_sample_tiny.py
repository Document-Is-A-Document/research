"""q9b: story continuations sampled from our tiny models (two-level and same-core full softmax) for the
sample-quality audit (worker q9).

  python experiments/q9b_sample_tiny.py NAME LABEL [which=prompts|debug_prompts] [temps=1.0,0.7] [head_only=0]
     head_only=1 (two-level model only): the approximate head-only sampler (never ESCAPE, the 64 candidates
     renormalised), NOT the model's distribution; used for the appendix on truncated sampling, never for the audit proper.
In : data/ckpt/ts_NAME.pt, results/exp06_ts_NAME.json (experiments/06d), results/q9_prompts.json (q9a)
Out: results/q9_samples_LABEL.jsonl  (which=prompts)  or  logs/q9_debug_LABEL.jsonl  (which=debug_prompts)

Sampling: the model sees  SEP + prompt tokens  (SEP = the end-of-story separator that precedes every story in the
training stream) and continues by ancestral sampling for up to 150 tokens or until it emits SEP.
Two-level model: the exact distribution (candidates, ESCAPE, then the tail), temperature = scaling of the flat
distribution (implementations/tiny_sample.py). Window of T = 128 tokens, slid by 64 when full (as in the evaluation).
Random numbers: uniforms from numpy default_rng([SEED, prompt_id, round(100 * temperature)]), the same stream that
the dense models use for the same prompt and temperature (experiments/q9c_sample_dense.py).
"""
import json, os, sys, time
import numpy as np
import torch
from tokenizers import Tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tiny_infer as ti  # noqa: E402
import tiny_sample as ts  # noqa: E402
import tinystories_common as tc  # noqa: E402

SEED, N_NEW = 20261222, 150


def uniforms(prompt_id, temp):
    return np.random.default_rng([SEED, prompt_id + 1000, int(round(100 * temp))]).random((N_NEW, 2))


if __name__ == "__main__":
    NAME, LABEL = sys.argv[1], sys.argv[2]
    A = dict(which="prompts", temps="1.0,0.7", head_only="0")
    for kv in sys.argv[3:]:
        k, v = kv.split("=", 1); A[k] = v
    HEAD_ONLY = int(A["head_only"])
    torch.set_num_threads(1)
    meta = json.load(open(os.path.join(ROOT, "results", f"exp06_ts_{NAME}.json")))
    FULL, m, T = bool(int(meta["args"]["full"])), int(meta["args"]["m"]), int(meta["args"]["T"])
    state = torch.load(os.path.join(ROOT, "data", "ckpt", f"ts_{NAME}.pt"), map_location="cpu")
    SEP = tc.info()["sep_id"]
    tk = Tokenizer.from_file(os.path.join(ROOT, "data", "tok", "ts_bpe8k_tokenizer.json"))
    P = json.load(open(os.path.join(ROOT, "results", "q9_prompts.json")))[A["which"]]
    if FULL:
        W, heads = ti.load(state)
        run = lambda ids, temp, U: (ts.sample_full(ids, N_NEW, temp, U, SEP, T // 2, *W, heads), None, 0)
    else:
        W, heads, ew, eb, a, off = ti.load_escape(state)
        IDX = tc.cached_index(int(meta["index_tokens"]), W[0].shape[0])
        run = lambda ids, temp, U: ts.sample_escape(ids, N_NEW, m, temp, U, SEP, T // 2, *W, heads, ew, eb, a, off, *IDX, HEAD_ONLY)
    out_path = (os.path.join(ROOT, "results", f"q9_samples_{LABEL}.jsonl") if A["which"] == "prompts"
                else os.path.join(ROOT, "logs", f"q9_debug_{LABEL}.jsonl"))
    t0 = time.time(); ntok = 0; rows = []
    for temp in [float(x) for x in A["temps"].split(",")]:
        for p in P:
            ids = np.asarray([SEP] + tk.encode(p["prompt"], add_special_tokens=False).ids, dtype=np.int64)
            out, src, tails = run(ids, temp, uniforms(p["prompt_id"], temp))
            new = [int(t) for t in out[len(ids):]]
            ended = bool(new) and new[-1] == SEP
            if ended:
                new = new[:-1]
            full = tk.decode([int(t) for t in ids[1:]] + new, skip_special_tokens=False)
            assert full.startswith(p["prompt"]), (full[:80], p["prompt"])
            row = {"model": LABEL, "prompt_id": p["prompt_id"], "temperature": temp, "text": full[len(p["prompt"]):].rstrip(),
                   "ended": ended, "n_tokens": len(new), "tokenizer": "bpe8k"}
            if src is not None:                       # where each sampled token (incl. the end marker) came from
                row["source_counts"] = {str(k): int((src == k).sum()) for k in (3, 2, 1, 0, -1)}
                row["tail_products"] = int(tails)
            rows.append(row); ntok += len(out) - len(ids)
    with open(out_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(LABEL, len(rows), "samples", ntok, "tokens", round(time.time() - t0, 1), "s ->", out_path, flush=True)
