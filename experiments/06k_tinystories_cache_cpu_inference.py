"""EXP-06k (worker p2): single-stream CPU decoding speed of the 06j models (plain or cache head) with the compiled
engine: tiny_infer.generate_escape for escape_lm.Head, tiny_infer_cache.generate_escape_cache for CacheHead.
Same protocol as 06e (w7): one thread, KV cache, 100 new tokens after a 16-token prompt (the separator plus the first
15 tokens of an evaluation story), the first 50 (and 200) evaluation stories of >= 40 tokens that are not verbatim
in the train file (dup = 0 in results/tinystories_eval_v1_flags.json; w7's 06e did not filter), best of 3.
With T >= 256 additionally 230 new tokens after the same prompt (longer KV cache, longer cache scans).

  python experiments/06k_tinystories_cache_cpu_inference.py NAME [machine_label]
In : data/ckpt/ts06j_NAME.pt, results/exp06j_NAME.json     Out: results/exp06k_cpu_inference_NAME.json
Also checks, on the first 20 prompts, that the engine's exact-greedy tokens equal the PyTorch model's exact-greedy
tokens (teacher-forced on the engine's own output).
"""
import json, os, sys, time
import numpy as np
import torch
from tokenizers import Tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tiny_infer as ti  # noqa: E402
import tiny_infer_cache as tic  # noqa: E402
import tinystories_common as tc  # noqa: E402
from escape_lm import Head  # noqa: E402
from escape_cache_lm import CacheHead  # noqa: E402

NAME = sys.argv[1]
machine = sys.argv[2] if len(sys.argv) > 2 else "unlabelled"
torch.set_num_threads(1)
meta = json.load(open(os.path.join(ROOT, "results", f"exp06j_{NAME}.json")))
A = meta["args"]
m, c, recent, feats, T, d, L = int(A["m"]), int(A["c"]), int(A["recent"]), int(A["feats"]), int(A["T"]), int(A["d"]), int(A["L"])
CACHE = c > 0 or feats > 0
state = torch.load(os.path.join(ROOT, "data", "ckpt", f"ts06j_{NAME}.pt"), map_location="cpu")
inf = tc.info()
SEP, V = inf["sep_id"], inf["vocab"]
tk = Tokenizer.from_file(os.path.join(ROOT, "data", "tok", "ts_bpe8k_tokenizer.json"))
ev = tc.load_eval().astype(np.int64)
n_index = int(meta["index_tokens"])
if int(A["prior"]) == 2:
    z = np.load(os.path.join(ROOT, "data", "idx", f"ts_bpe8k_succ4kn_{n_index}.npz"))
    IDX = [z[f"a{i}"] for i in range(len(z.files))]
else:
    IDX = tc.cached_index(n_index, V)
story_starts = np.flatnonzero(ev[:-1] == SEP)
PROMPT = 16
_dup = json.load(open(os.path.join(ROOT, "results", "tinystories_eval_v1_flags.json")))["dup"]     # 1 = story verbatim in train
starts = [int(s) for k, (s, e) in enumerate(zip(story_starts, list(story_starts[1:]) + [len(ev)]))
          if e - s >= 40 and k < len(_dup) and _dup[k] == 0][:200]                      # prompts only from clean stories
R = {"name": NAME, "machine": machine, "threads": 1, "m": m, "cache_slots": c, "context_T": T, "prompt_tokens": PROMPT,
     "prompts": "first 16 tokens (separator + 15) of evaluation stories that are NOT verbatim in the train file (dup = 0)",
     "eval_clean_bits_per_byte_excl_first_token": meta["eval_clean"]["bits_per_byte_excl_first_token"],
     "core_params": meta["core_params"], "index_bytes": meta["shortlist_index_bytes"], "runs": {}}
if CACHE:
    W, heads, ew, eb, a, off, wc, soff0 = tic.load_escape_cache(state)
    mk = lambda mode, new: (lambda p: tic.generate_escape_cache(p, new, m, c, recent, mode, *W, heads, ew, eb, a, off, wc, soff0, *IDX))
    model = CacheHead(V, d, L, T, m, IDX, c=c, feats=bool(feats), recent=bool(recent), prior=bool(int(A["prior"])))
else:
    W, heads, ew, eb, a, off = ti.load_escape(state)
    mk = lambda mode, new: (lambda p: ti.generate_escape(p, new, m, mode, *W, heads, ew, eb, a, off, *IDX))
    model = Head(V, d, L, T, m, IDX, 0, bool(int(A["prior"])))
model.load_state_dict(state); model.eval()
MODES = {"exact_greedy_tail_on_demand": 0, "always_tail": 1, "head_only_never_tail": 2}
for mode in MODES.values():
    mk(mode, 4)(ev[:PROMPT])                                            # compile

# engine vs PyTorch: exact-greedy tokens on the engine's own continuation
agree, total = 0, 0
for s in starts[:20]:
    out = mk(0, 100)(ev[s:s + PROMPT])[0]
    with torch.no_grad():
        x = torch.from_numpy(out[:-1])[None]
        et = model.logp(x, torch.zeros_like(x))[4][0].numpy()
    agree += int((et[PROMPT - 1:] == out[PROMPT:]).sum()); total += 100
R["engine_vs_pytorch_exact_greedy_token_agreement"] = agree / total
R["engine_vs_pytorch_tokens_compared"] = total
print("engine vs PyTorch exact greedy agreement", agree, "/", total, flush=True)

outs = {}
for NEW, nseqs in ((100, (50, 200)),) + (((230, (50,)),) if T >= 256 else ()):
    for nseq in nseqs:
        key = f"{nseq}x{NEW}"
        R["runs"][key] = {}
        for cname, mode in MODES.items():
            fn = mk(mode, NEW)
            best = 1e9
            for rep in range(3):
                t0 = time.perf_counter()
                res = [fn(ev[s:s + PROMPT]) for s in starts[:nseq]]
                best = min(best, time.perf_counter() - t0)
            outs[cname] = [r[0] for r in res]
            nb = sum(len(tk.decode([int(t) for t in r[0][PROMPT:]], skip_special_tokens=False).encode("utf-8")) for r in res)
            R["runs"][key][cname] = {"sequences": nseq, "new_tokens": NEW, "seconds_best_of_3": best, "new_tokens_per_s": nseq * NEW / best,
                                     "generated_utf8_bytes": nb, "generated_bytes_per_s": nb / best,
                                     "tail_evaluations_per_new_token": sum(r[1] for r in res) / (nseq * NEW)}
            print(key, cname, R["runs"][key][cname], flush=True)
        ex, al, ho = outs["exact_greedy_tail_on_demand"], outs["always_tail"], outs["head_only_never_tail"]
        R["runs"][key]["outputs_identical_exact_vs_always_tail"] = bool(all((x == y).all() for x, y in zip(ex, al)))
        R["runs"][key]["head_only_sequences_identical_to_exact"] = float(np.mean([(x == y).all() for x, y in zip(ho, ex)]))
        if key == "50x100":
            o = outs["exact_greedy_tail_on_demand"][0]
            R["sample_continuation"] = tk.decode([int(t) for t in o[:PROMPT]]) + " || " + tk.decode([int(t) for t in o[PROMPT:]])
            print(R["sample_continuation"])
        json.dump(R, open(os.path.join(ROOT, "results", f"exp06k_cpu_inference_{NAME}.json"), "w"), indent=1)
