"""EXP-06b: reference quality, size and decoding speed of the published TinyStories models (worker w7).

  python experiments/06b_tinystories_dense.py MODEL MODE [threads=1] [machine=...] [max_stories=0]
     MODEL: 1M | 3M | 8M | 28M | 33M   (HF roneneldan/TinyStories-<MODEL>, GPT-Neo, GPT-2 BPE)
     MODE : eval  -> bits per byte on data/tinystories/eval_stories.json
            time  -> single-stream greedy decoding speed with a KV cache (PyTorch)
Out: results/exp06_dense_<MODEL>_<MODE>.json

Scoring convention (eval). Each evaluation story (stripped text) is tokenised on its own with the GPT-2 tokenizer
(EleutherAI/gpt-neo-125M, as the model cards say) and scored from its start, context = the whole story so far
(max_position_embeddings is 2048; no story is longer), NO leading token: tokens 2.. of each story are scored.
   bits/byte = sum of -log2 P over tokens 2.. of every story / UTF-8 bytes of ALL story text
The first token of a story and the end-of-story marker are not charged. Reason (measured, "convention_check"):
these models give <|endoftext|> after a story ~15 bits and the first story token after a leading <|endoftext|>
~16 bits, and a leading <|endoftext|> makes the later tokens slightly worse, i.e. they were evidently not trained
with it as a BOS/EOS. Charging nothing for those two tokens is the convention most favourable to the published
models; the tiny models of 06d are reported under the same convention (and with everything charged).

Timing (time). Batch 1, greedy, KV cache, 100 new tokens after the first 16 tokens of each of the first 50
evaluation stories; best of 3 passes over the 50 prompts. Two loops are timed: HF model.generate, and a minimal
manual loop (model(last_token, past_key_values) -> argmax) to bound generate()'s Python overhead.
Analytic cost per generated token with a KV cache (multiply-adds, attention over the cache ignored as elsewhere in
this repository): core = L * (4 d^2 + 2 d d_ff), output layer = V d.
"""
import json, math, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL, MODE = sys.argv[1], sys.argv[2]
A = dict(threads=1, machine="unlabelled", max_stories=0)
for kv in sys.argv[3:]:
    k, v = kv.split("=", 1)
    A[k] = int(v) if isinstance(A[k], int) else v
torch.set_num_threads(int(A["threads"]))
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

repo = f"roneneldan/TinyStories-{MODEL}"
cache = os.path.join(ROOT, "models", "hf")
tok = AutoTokenizer.from_pretrained("EleutherAI/gpt-neo-125M", cache_dir=cache)
model = AutoModelForCausalLM.from_pretrained(repo, cache_dir=cache).eval()
cfg = model.config
d, L, V = cfg.hidden_size, cfg.num_layers, cfg.vocab_size
dff = cfg.intermediate_size or 4 * d
n_total = sum(p.numel() for p in model.parameters())
n_wte, n_wpe = model.transformer.wte.weight.numel(), model.transformer.wpe.weight.numel()
tied = model.lm_head.weight is model.transformer.wte.weight
R = {"model": repo, "mode": MODE, "machine": A["machine"], "threads": int(A["threads"]), "torch": torch.__version__,
     "d": d, "layers": L, "heads": cfg.num_heads, "d_ff": dff, "vocab": V, "max_positions": cfg.max_position_embeddings,
     "attention_types": cfg.attention_types, "window_size": cfg.window_size,
     "params_total_unique": int(n_total), "params_token_embedding": int(n_wte), "params_position_embedding": int(n_wpe),
     "output_layer_tied_to_embedding": bool(tied), "params_core_excl_embeddings": int(n_total - n_wte - n_wpe),
     "madds_per_token_core": int(L * (4 * d * d + 2 * d * dff)), "madds_per_token_output_layer": int(V * d)}
R["madds_per_token_total"] = R["madds_per_token_core"] + R["madds_per_token_output_layer"]
stories = json.load(open(os.path.join(ROOT, "data", "tinystories", "eval_stories.json")))
out_path = os.path.join(ROOT, "results", f"exp06_dense_{MODEL}_{MODE}.json")
BOS = tok.eos_token_id
print(repo, {k: R[k] for k in ("d", "layers", "params_total_unique", "params_core_excl_embeddings", "madds_per_token_total")}, flush=True)

if MODE == "eval":
    if int(A["max_stories"]):
        stories = stories[:int(A["max_stories"])]
    ids = [tok(s, add_special_tokens=False)["input_ids"] for s in stories]
    nbytes = sum(len(s.encode("utf-8")) for s in stories)
    assert max(len(x) for x in ids) + 1 <= cfg.max_position_embeddings, "a story exceeds the model context"
    order = np.argsort([len(x) for x in ids])
    bits_2on = 0.0; n_2on = correct = 0                     # main pass: no leading token, tokens 2.. of each story
    chk = dict(stories=0, tokens_2_onward=0, bits_2on_with_bos=0.0, bits_2on_without=0.0, bits_first=0.0, bits_end=0.0, raw_first=0.0, raw_2on=0.0, raw_end=0.0)
    t0 = time.time()
    with torch.no_grad():
        batches, cur = [], []                               # length-sorted batches of <= 2,048 padded positions
        for i in order:                                     # (logits are positions x 50,257 floats)
            if cur and (len(cur) + 1) * (len(ids[i]) + 1) > 2048:
                batches.append(cur); cur = []
            cur.append(i)
        batches.append(cur)
        for b, bi in enumerate(batches):
            ml = max(len(ids[i]) for i in bi)
            x = torch.full((len(bi), ml), BOS, dtype=torch.long)
            for r, i in enumerate(bi):
                x[r, :len(ids[i])] = torch.tensor(ids[i])
            # right padding with a causal model: padded positions cannot influence earlier ones
            lg = model(input_ids=x).logits
            lp = torch.log_softmax(lg, -1)
            per = {}
            for r, i in enumerate(bi):
                n = len(ids[i])
                tgt = torch.tensor(ids[i][1:])
                per[i] = float(-lp[r, :n - 1].gather(1, tgt[:, None]).double().sum()) / math.log(2)
                bits_2on += per[i]; n_2on += n - 1
                correct += int((lg[r, :n - 1].argmax(-1) == tgt).sum())
            rows = [r for r, i in enumerate(bi) if i < 300]
            if rows:                                        # convention check: the same stories with a leading <|endoftext|>
                xb = torch.cat([torch.full((len(rows), 1), BOS, dtype=torch.long), x[rows]], 1)
                lpb = torch.log_softmax(model(input_ids=xb).logits, -1)
                for q, r in enumerate(rows):
                    i = bi[r]; n = len(ids[i])
                    l = lpb[q, :n + 1].gather(1, torch.tensor(ids[i] + [BOS])[:, None])[:, 0].double() / -math.log(2)
                    chk["stories"] += 1; chk["tokens_2_onward"] += n - 1
                    chk["bits_2on_with_bos"] += float(l[1:n].sum()); chk["bits_2on_without"] += per[i]
                    chk["bits_first"] += float(l[0]); chk["bits_end"] += float(l[n])
                # third convention, the raw file layout "<|endoftext|>\nstory\n<|endoftext|>" (id 198 is "\n")
                xc = torch.full((len(rows), x.shape[1] + 4), BOS, dtype=torch.long)
                for q, r in enumerate(rows):
                    sq = [BOS, 198] + ids[bi[r]] + [198, BOS]
                    xc[q, :len(sq)] = torch.tensor(sq)
                lpc = torch.log_softmax(model(input_ids=xc).logits, -1)
                for q, r in enumerate(rows):
                    i = bi[r]; n = len(ids[i])
                    sq = torch.tensor([BOS, 198] + ids[i] + [198, BOS])
                    l = lpc[q, :n + 3].gather(1, sq[1:, None])[:, 0].double() / -math.log(2)   # l[j] = bits of sq[j+1]
                    chk["raw_first"] += float(l[1]); chk["raw_2on"] += float(l[2:n + 1].sum()); chk["raw_end"] += float(l[n + 1] + l[n + 2])
            if b % 50 == 0:
                print(b, len(batches), round(time.time() - t0), "s", flush=True)
    n_content = sum(len(x) for x in ids)
    R.update(stories=len(stories), utf8_bytes=nbytes, content_tokens=n_content, bytes_per_content_token=nbytes / n_content,
             tokens_scored=n_2on, bits_per_token_scored=bits_2on / n_2on, top1_acc_scored=correct / n_2on,
             bits_per_byte_excl_first_token=bits_2on / nbytes,
             definition="bits of tokens 2.. of every story (context = the story so far, no leading token) / UTF-8 bytes of "
                        "ALL story text; the first token of each story and the end-of-story marker are not charged",
             convention_check_first300={
                 "stories": chk["stories"], "tokens_2_onward": chk["tokens_2_onward"],
                 "bits_per_token_2on_with_leading_endoftext": chk["bits_2on_with_bos"] / max(chk["tokens_2_onward"], 1),
                 "bits_per_token_2on_without": chk["bits_2on_without"] / max(chk["tokens_2_onward"], 1),
                 "mean_bits_first_token_given_endoftext": chk["bits_first"] / max(chk["stories"], 1),
                 "mean_bits_endoftext_after_story": chk["bits_end"] / max(chk["stories"], 1),
                 "raw_layout": "<|endoftext|>\\n story \\n<|endoftext|> (the layout of the training text file)",
                 "raw_layout_bits_per_token_2on": chk["raw_2on"] / max(chk["tokens_2_onward"], 1),
                 "raw_layout_mean_bits_first_token": chk["raw_first"] / max(chk["stories"], 1),
                 "raw_layout_mean_bits_newline_plus_endoftext_after_story": chk["raw_end"] / max(chk["stories"], 1),
                 "utf8_bytes_these_stories": sum(len(stories[i].encode("utf-8")) for i in range(min(300, len(stories)))),
                 "raw_layout_bits_per_byte_everything_charged": (chk["raw_first"] + chk["raw_2on"] + chk["raw_end"])
                 / sum(len(stories[i].encode("utf-8")) for i in range(min(300, len(stories)))),
                 "bits_per_byte_excl_first_token_these_stories": chk["bits_2on_without"]
                 / sum(len(stories[i].encode("utf-8")) for i in range(min(300, len(stories))))},
             eval_seconds=time.time() - t0)
else:
    PROMPT, NEW, NSEQ = 16, 100, 50
    prompts = []
    for s in stories:
        t = tok(s, add_special_tokens=False)["input_ids"]
        if len(t) >= PROMPT:
            prompts.append(torch.tensor(t[:PROMPT])[None])
        if len(prompts) == NSEQ:
            break

    def gen_hf(p):
        return model.generate(p, attention_mask=torch.ones_like(p), do_sample=False, max_new_tokens=NEW, min_new_tokens=NEW,
                              use_cache=True, pad_token_id=BOS)[0, PROMPT:]

    def gen_manual(p):
        out = model(input_ids=p, use_cache=True)
        pkv = out.past_key_values
        nxt = out.logits[0, -1].argmax()
        res = [nxt]
        for _ in range(NEW - 1):
            out = model(input_ids=nxt.view(1, 1), past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            nxt = out.logits[0, -1].argmax()
            res.append(nxt)
        return torch.stack(res)

    R.update(prompt_tokens=PROMPT, new_tokens=NEW, sequences=NSEQ, loops={})
    outs = {}
    with torch.no_grad():
        gen_hf(prompts[0]); gen_manual(prompts[0])
        for name, fn in (("hf_generate", gen_hf), ("manual_kv_loop", gen_manual)):
            best = 1e9
            for rep in range(3):
                t0 = time.perf_counter()
                res = [fn(p) for p in prompts]
                best = min(best, time.perf_counter() - t0)
            outs[name] = res
            nb = sum(len(tok.decode(r).encode("utf-8")) for r in res)
            R["loops"][name] = {"seconds_best_of_3": best, "new_tokens_per_s": NSEQ * NEW / best,
                                "generated_utf8_bytes": nb, "generated_bytes_per_s": nb / best}
            print(name, R["loops"][name], flush=True)
    R["loops_identical_output"] = float(np.mean([bool((a == b).all()) for a, b in zip(outs["hf_generate"], outs["manual_kv_loop"])]))
    R["sample_continuation"] = tok.decode(prompts[0][0]) + " || " + tok.decode(outs["manual_kv_loop"][0])
json.dump(R, open(out_path, "w"), indent=1)
print(json.dumps({k: v for k, v in R.items() if k not in ("attention_types",)}, indent=1), flush=True)
