"""q9c: story continuations sampled from the published TinyStories models (worker q9).

  python experiments/q9c_sample_dense.py MODEL [which=prompts|debug_prompts] [temps=1.0,0.7] [top_k=0]
     top_k=64: top-k truncated sampling (NOT the model's distribution; label ts<MODEL>_top64), for the appendix on
     truncated sampling only.
     MODEL: 1M | 3M | 8M | 28M | 33M   (HF roneneldan/TinyStories-<MODEL>, loaded as in experiments/06b)
In : results/q9_prompts.json     Out: results/q9_samples_ts<MODEL>.jsonl  (or logs/q9_debug_ts<MODEL>.jsonl)

The model is fed the GPT-2 tokens of the prompt with no leading token (w7's measured convention, and the usage on
the model cards) and continued by ancestral sampling (softmax(logits / temperature), inverse CDF in float64, KV
cache, batch 1, PyTorch, 1 thread) for up to 150 tokens or until it emits <|endoftext|>. The published models end a
story with "\\n<|endoftext|>"; the stored text is stripped of trailing white space.
Random numbers: the same uniforms as our tiny models use for the same prompt and temperature (q9b.uniforms, column 0).
"""
import json, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
import tiny_sample as ts  # noqa: E402
from q9b_sample_tiny import uniforms, N_NEW  # noqa: E402

if __name__ == "__main__":
    MODEL = sys.argv[1]
    A = dict(which="prompts", temps="1.0,0.7", top_k="0")
    for kv in sys.argv[2:]:
        k, v = kv.split("=", 1); A[k] = v
    TOP_K = int(A["top_k"])
    torch.set_num_threads(1)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    cache = os.path.join(ROOT, "models", "hf")
    tok = AutoTokenizer.from_pretrained("EleutherAI/gpt-neo-125M", cache_dir=cache)
    model = AutoModelForCausalLM.from_pretrained(f"roneneldan/TinyStories-{MODEL}", cache_dir=cache).eval()
    EOS = tok.eos_token_id
    LABEL = f"ts{MODEL}" + (f"_top{TOP_K}" if TOP_K else "")
    P = json.load(open(os.path.join(ROOT, "results", "q9_prompts.json")))[A["which"]]
    out_path = (os.path.join(ROOT, "results", f"q9_samples_{LABEL}.jsonl") if A["which"] == "prompts"
                else os.path.join(ROOT, "logs", f"q9_debug_{LABEL}.jsonl"))
    t0 = time.time(); ntok = 0; rows = []
    for temp in [float(x) for x in A["temps"].split(",")]:
        for p in P:
            ids = tok(p["prompt"], add_special_tokens=False)["input_ids"]
            assert tok.decode(ids, clean_up_tokenization_spaces=False) == p["prompt"]
            new = ts.sample_hf_causal(model, ids, N_NEW, temp, uniforms(p["prompt_id"], temp)[:, 0], EOS, TOP_K)
            ntok += len(new)
            ended = bool(new) and new[-1] == EOS
            if ended:
                new = new[:-1]
            full = tok.decode(ids + new, clean_up_tokenization_spaces=False)
            assert full.startswith(p["prompt"])
            rows.append({"model": LABEL, "prompt_id": p["prompt_id"], "temperature": temp, "text": full[len(p["prompt"]):].rstrip(),
                         "ended": ended, "n_tokens": len(new), "tokenizer": "gpt2"})
        print(LABEL, "temperature", temp, "done", round(time.time() - t0), "s", flush=True)
    with open(out_path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(LABEL, len(rows), "samples", ntok, "tokens", round(time.time() - t0, 1), "s ->", out_path, flush=True)
