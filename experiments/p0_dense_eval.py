"""P0 step 2 and 5: the published TinyStories models scored PER STORY on the union of the clean evaluation set and
the old (raw-file) evaluation set, so that any group of stories can be reported from one pass.

  python experiments/p0_dense_eval.py MODEL [threads=1] [machine=...]        MODEL: 1M | 3M | 8M | 28M | 33M
In : data/p0/union_stories.json, data/p0/evalsets.json (experiments/p0_evalsets.py)
Out: data/p0/dense_<MODEL>_perstory.json   per union story: GPT-2 tokens, bits of tokens 2.., correct top-1 of tokens 2..
     results/exp06clean_dense_<MODEL>.json group results

Scoring convention = worker w7's (06b), unchanged: each story (stripped text) is tokenised on its own with the GPT-2
tokenizer and scored from its start with NO leading token; tokens 2.. are charged, the first token and the
end-of-story marker are not;   bits/byte = sum of -log2 P over tokens 2.. of the stories of a group / UTF-8 bytes of
ALL text of those stories.  Top-1 = share of tokens 2.. whose argmax is the true token.
Also (first 300 clean stories, for the record, as w7): the raw training-file layout "<|endoftext|>\\n story
\\n<|endoftext|>" with everything charged.
"""
import json, math, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = sys.argv[1]
A = dict(threads=1, machine="unlabelled")
for kv in sys.argv[2:]:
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
R = {"model": repo, "machine": A["machine"], "threads": int(A["threads"]), "torch": torch.__version__,
     "d": d, "layers": L, "heads": cfg.num_heads, "d_ff": dff, "vocab": V, "max_positions": cfg.max_position_embeddings,
     "attention_layers": list(cfg.attention_layers), "window_size": cfg.window_size,
     "params_total_unique": int(n_total), "params_token_embedding": int(n_wte), "params_position_embedding": int(n_wpe),
     "output_layer_tied_to_embedding": bool(model.lm_head.weight is model.transformer.wte.weight),
     "params_core_excl_embeddings": int(n_total - n_wte - n_wpe),
     "madds_per_token_core": int(L * (4 * d * d + 2 * d * dff)), "madds_per_token_output_layer": int(V * d)}
R["madds_per_token_total"] = R["madds_per_token_core"] + R["madds_per_token_output_layer"]
stories = json.load(open(os.path.join(ROOT, "data", "p0", "union_stories.json")))
E = json.load(open(os.path.join(ROOT, "data", "p0", "evalsets.json")))
BOS = tok.eos_token_id
ids = [tok(s, add_special_tokens=False)["input_ids"] for s in stories]
assert max(len(x) for x in ids) + 4 <= cfg.max_position_embeddings, "a story exceeds the model context"
order = np.argsort([len(x) for x in ids], kind="stable")
bits = np.zeros(len(ids)); corr = np.zeros(len(ids), dtype=np.int64)
first300 = set(e["union"] for e in E["clean"][:300])
chk = dict(stories=0, tok2=0, raw_first=0.0, raw_2on=0.0, raw_end=0.0, plain_2on=0.0, nbytes=0)
t0 = time.time()
with torch.no_grad():
    batches, cur = [], []                                   # length-sorted batches of <= 2,048 padded positions
    for i in order:
        if cur and (len(cur) + 1) * (len(ids[i]) + 1) > 2048:
            batches.append(cur); cur = []
        cur.append(int(i))
    batches.append(cur)
    for b, bi in enumerate(batches):
        ml = max(len(ids[i]) for i in bi)
        x = torch.full((len(bi), ml), BOS, dtype=torch.long)
        for r, i in enumerate(bi):
            x[r, :len(ids[i])] = torch.tensor(ids[i])
        lg = model(input_ids=x).logits                      # right padding, causal model: no effect on earlier positions
        lp = torch.log_softmax(lg, -1)
        for r, i in enumerate(bi):
            n = len(ids[i])
            tgt = torch.tensor(ids[i][1:])
            bits[i] = float(-lp[r, :n - 1].gather(1, tgt[:, None]).double().sum()) / math.log(2)
            corr[i] = int((lg[r, :n - 1].argmax(-1) == tgt).sum())
        rows = [r for r, i in enumerate(bi) if i in first300]
        if rows:                                            # raw file layout, everything charged (id 198 is "\n")
            xc = torch.full((len(rows), ml + 4), BOS, dtype=torch.long)
            for q, r in enumerate(rows):
                sq = [BOS, 198] + ids[bi[r]] + [198, BOS]
                xc[q, :len(sq)] = torch.tensor(sq)
            lpc = torch.log_softmax(model(input_ids=xc).logits, -1)
            for q, r in enumerate(rows):
                i = bi[r]; n = len(ids[i])
                sq = torch.tensor([BOS, 198] + ids[i] + [198, BOS])
                l = lpc[q, :n + 3].gather(1, sq[1:, None])[:, 0].double() / -math.log(2)     # l[j] = bits of sq[j+1]
                chk["stories"] += 1; chk["tok2"] += n - 1; chk["raw_first"] += float(l[1]); chk["raw_2on"] += float(l[2:n + 1].sum())
                chk["raw_end"] += float(l[n + 1] + l[n + 2]); chk["plain_2on"] += bits[i]; chk["nbytes"] += len(stories[i].encode("utf-8"))
        if b % 50 == 0:
            print(b, len(batches), round(time.time() - t0), "s", flush=True)
ntok = np.array([len(x) for x in ids]); nbytes = np.array([len(s.encode("utf-8")) for s in stories])
json.dump({"model": repo, "gpt2_tokens": ntok.tolist(), "bits_tokens_2on": bits.tolist(), "correct_tokens_2on": corr.tolist(),
           "utf8_bytes": nbytes.tolist()}, open(os.path.join(ROOT, "data", "p0", f"dense_{MODEL}_perstory.json"), "w"))


def grp(u):
    u = np.asarray(u, dtype=np.int64)
    if len(u) == 0:
        return {"stories": 0}
    sc = int((ntok[u] - 1).sum())
    return {"stories": int(len(u)), "utf8_bytes": int(nbytes[u].sum()), "content_tokens": int(ntok[u].sum()),
            "bytes_per_content_token": float(nbytes[u].sum() / ntok[u].sum()), "tokens_scored": sc,
            "bits_per_byte_excl_first_token": float(bits[u].sum() / nbytes[u].sum()),
            "bits_per_token_scored": float(bits[u].sum() / sc), "top1_acc_scored": float(corr[u].sum() / sc)}


R["definition"] = ("bits of tokens 2.. of every story (context = the story so far, no leading token) / UTF-8 bytes of ALL "
                   "text of the stories of the group; first token and end-of-story marker not charged (w7's convention)")
R["clean"] = {"all": grp([e["union"] for e in E["clean"]]),
              "strict_flag0": grp([e["union"] for e in E["clean"] if not e["neardup_flag"]]),
              "neardup_flag1": grp([e["union"] for e in E["clean"] if e["neardup_flag"]])}
R["old"] = {"all": grp([e["union"] for e in E["old"]]),
            "in_train": grp([e["union"] for e in E["old"] if e["group"] != "not_in_train"]),
            "not_in_train": grp([e["union"] for e in E["old"] if e["group"] == "not_in_train"])}
for g in ("index", "gradient", "straddle", "unused"):
    R["old"]["in_train_copy_in_" + g] = grp([e["union"] for e in E["old"] if e["group"] == g])
R["convention_check_first300_clean"] = {
    "stories": chk["stories"], "utf8_bytes": chk["nbytes"],
    "bits_per_byte_excl_first_token": chk["plain_2on"] / max(chk["nbytes"], 1),
    "raw_layout": "<|endoftext|>\\n story \\n<|endoftext|> (the layout of the training text file)",
    "raw_layout_bits_per_token_2on": chk["raw_2on"] / max(chk["tok2"], 1),
    "plain_bits_per_token_2on": chk["plain_2on"] / max(chk["tok2"], 1),
    "raw_layout_mean_bits_first_token": chk["raw_first"] / max(chk["stories"], 1),
    "raw_layout_mean_bits_newline_plus_endoftext_after_story": chk["raw_end"] / max(chk["stories"], 1),
    "raw_layout_bits_per_byte_everything_charged": (chk["raw_first"] + chk["raw_2on"] + chk["raw_end"]) / max(chk["nbytes"], 1)}
R["eval_seconds"] = time.time() - t0
json.dump(R, open(os.path.join(ROOT, "results", f"exp06clean_dense_{MODEL}.json"), "w"), indent=1)
print(json.dumps({k: R[k] for k in ("clean", "old", "convention_check_first300_clean", "eval_seconds")}, indent=1), flush=True)
