"""p6 step 4: single-stream CPU decoding speed of a p6 student with the compiled reference engine
(implementations/tiny_infer.py, unchanged): 06e_tinystories_cpu_inference.py ported to the gpt2c token stream.

  python experiments/p6_decode.py NAME [machine_label] [suffix]
In : data/ckpt/p6_NAME.pt, results/p6_NAME.json     Out: results/p6_cpu_inference_NAME[suffix].json
Exact greedy (tail on demand), always-tail (same tokens, no shortcut), head-only (approximate).
Single thread, KV cache, 100 new tokens after a 16-token prompt. The prompt is the separator plus the first 15
tokens of an evaluation story; the stories are the first 50 (and, as a lower-noise repeat, 200) evaluation stories
with >= 16 GPT-2 tokens (the selection rule of 06b; the tokens are the published models' tokens here) that are NOT in
the raw train file (dup = 0 in results/tinystories_eval_v1_flags.json; contamination notice). Best of 3.
Bytes/s = UTF-8 bytes of the decoded new tokens / seconds. Before timing, the engine's tokens are checked against
the PyTorch model's exact greedy tokens (escape_lm.Head.logp) on 5 prompts.
"""
import json, os, sys, time
import numpy as np
import torch
from tokenizers import Tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tiny_infer as ti  # noqa: E402
import tinystories_gpt2c as tg  # noqa: E402
from escape_lm import Head  # noqa: E402

NAME = sys.argv[1]
machine = sys.argv[2] if len(sys.argv) > 2 else "unlabelled"
suffix = sys.argv[3] if len(sys.argv) > 3 else ""
torch.set_num_threads(1)
meta = json.load(open(os.path.join(ROOT, "results", f"p6_{NAME}.json")))
m = int(meta["args"]["m"])
state = torch.load(os.path.join(ROOT, "data", "ckpt", f"p6_{NAME}.pt"), map_location="cpu")
cm = tg.cmap()
tk = Tokenizer.from_file(os.path.join(ROOT, "models", "gpt2-tokenizer", "tokenizer.json"))
ev = tg.load_eval().astype(np.int64)
SEP = 0
story_starts = np.flatnonzero(ev[:-1] == SEP)                      # position of the separator before each story
PROMPT, NEW = 16, 100
flags = os.path.join(ROOT, "results", "tinystories_eval_v1_flags.json")     # prompts only from stories that are not in the train file
dup = json.load(open(flags))["dup"] if os.path.exists(flags) else [0] * len(story_starts)
starts = [int(s) for s, e, f in zip(story_starts, list(story_starts[1:]) + [len(ev) - 1], dup) if e - s - 1 >= PROMPT and not f][:200]


def text(ids):
    return tk.decode([int(cm[t]) for t in ids if t != 1], skip_special_tokens=False)


R = {"name": NAME, "machine": machine, "threads": 1, "m": m, "prompt_tokens": PROMPT, "new_tokens": NEW, "vocab": meta["vocab"],
     "prompts": "evaluation stories with >= 16 tokens and dup = 0" if os.path.exists(flags) else "evaluation stories with >= 16 tokens",
     "eval_bits_per_byte_clean": meta["eval"].get("subsets", {}).get("clean", {}).get("bits_per_byte"), "core_params": meta["core_params"],
     "index_bytes": meta["shortlist_index_bytes"], "runs": {}}
W, heads, ew, eb, a, off = ti.load_escape(state)
IDX = [np.ascontiguousarray(x) for x in tg.cached_index(int(meta["index_tokens"]), W[0].shape[0])]   # in RAM for timing
mk = lambda force: (lambda p: ti.generate_escape(p, NEW, m, force, *W, heads, ew, eb, a, off, *IDX))
fns = {"exact_greedy_tail_on_demand": mk(0), "always_tail": mk(1), "head_only_never_tail": mk(2)}
for f in fns.values():
    f(ev[:PROMPT])                                                  # compile
# the compiled path must reproduce the PyTorch model's exact greedy tokens
A = meta["args"]
model = Head(meta["vocab"], int(A["d"]), int(A["L"]), int(A["T"]), m, IDX, 0, bool(int(A["prior"]))).eval()
model.load_state_dict(state)
agree = []
with torch.no_grad():
    for s in starts[:5]:
        out = ti.generate_escape(ev[s:s + PROMPT], 40, m, 0, *W, heads, ew, eb, a, off, *IDX)[0]
        ref = list(ev[s:s + PROMPT])
        for _ in range(40):
            x = torch.tensor([ref])
            ref.append(int(model.logp(x, torch.zeros_like(x))[4][0, -1]))
        agree.append(bool(list(out) == ref))
R["engine_reproduces_pytorch_exact_greedy_5_prompts_40_tokens"] = agree
print("engine == PyTorch exact greedy:", agree, flush=True)
outs = {}
for nseq in (50, 200):
    R["runs"][str(nseq)] = {}
    for cname, fn in fns.items():
        best = 1e9
        for rep in range(3):
            t0 = time.perf_counter()
            res = [fn(ev[s:s + PROMPT]) for s in starts[:nseq]]
            best = min(best, time.perf_counter() - t0)
        outs[cname] = [r[0] for r in res]
        nb = sum(len(text(r[0][PROMPT:]).encode("utf-8")) for r in res)
        R["runs"][str(nseq)][cname] = {"sequences": nseq, "seconds_best_of_3": best, "new_tokens_per_s": nseq * NEW / best,
                                       "generated_utf8_bytes": nb, "generated_bytes_per_s": nb / best,
                                       "tail_evaluations_per_new_token": sum(r[1] for r in res) / (nseq * NEW),
                                       "unk_tokens_generated": int(sum((r[0][PROMPT:] == 1).sum() for r in res))}
        print(nseq, cname, R["runs"][str(nseq)][cname], flush=True)
ex, al, ho = outs["exact_greedy_tail_on_demand"], outs["always_tail"], outs["head_only_never_tail"]
R["outputs_identical_exact_vs_always_tail"] = bool(all((x == y).all() for x, y in zip(ex, al)))
R["head_only_sequences_identical_to_exact"] = float(np.mean([(x == y).all() for x, y in zip(ho, ex)]))
R["sample_continuation"] = text(ex[0][1:PROMPT]) + " || " + text(ex[0][PROMPT:])
print(R["sample_continuation"])
json.dump(R, open(os.path.join(ROOT, "results", f"p6_cpu_inference_{NAME}{suffix}.json"), "w"), indent=1)
