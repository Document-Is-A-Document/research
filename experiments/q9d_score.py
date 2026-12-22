"""q9d: how plausible does a strong published model find each sampled continuation? (worker q9, step 3a)

  python experiments/q9d_score.py SCORER [samples=results/q9_samples.jsonl which=prompts out=...]     SCORER: 28M | 33M
In : results/q9_prompts.json, the samples file (rows: model, prompt_id, temperature, text, ended)
Out: results/q9_scores_<SCORER>.jsonl   one row per sample: bits of the continuation under the scorer, its bytes, and
                                        (for samples that ended) the bits the scorer charges for ending the story there

Scoring. text = prompt + continuation, the continuation first in canonical form (q9_common.canon: the form of the
TinyStories .txt files, whatever the source wrote) and then converted to the form of the dataset's parquet files
(q9_common.published_form: blank line between paragraphs, typographic characters as cp1252 mojibake), which is what
the published models were trained on and write themselves (q9h: the .txt form costs them 0.02-0.03 bits/byte for
reasons that have nothing to do with the text). GPT-2 tokens, no leading token, context = the story so far (w7's
convention).
  bits        = sum of -log2 P over the tokens that start at or after the end of the prompt
  bytes       = UTF-8 bytes of the canonical continuation (single newlines), so bits/byte is comparable across sources
  end_bits    = -log2 P("\\n") - log2 P(<|endoftext|> | ... "\\n") after the last token, for samples that ended
  bits_first75 / bits_after75 (+ bytes): the same split at the 75th GPT-2 token of the continuation. Our tiny models see
                at most 128 tokens; their window slides when prompt + continuation reach 128 of their tokens, so the
                second part is where a loss of the story's beginning would show.
A token that straddles the prompt boundary (possible only if the continuation starts with punctuation that merges
with the final full stop) is charged in full and flagged.
"""
import json, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from q9h_dense_layout_check import score_texts  # noqa: E402
from q9_common import canon, demojibake, load_prompts, published_form  # noqa: E402

if __name__ == "__main__":
    SCORER = sys.argv[1]
    A = dict(samples="results/q9_samples.jsonl", which="prompts", out="")     # which/out: dry runs on the debugging prompts
    for kv in sys.argv[2:]:
        k, v = kv.split("=", 1); A[k] = v
    torch.set_num_threads(1)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    cache = os.path.join(ROOT, "models", "hf")
    tok = AutoTokenizer.from_pretrained("EleutherAI/gpt-neo-125M", cache_dir=cache)
    model = AutoModelForCausalLM.from_pretrained(f"roneneldan/TinyStories-{SCORER}", cache_dir=cache).eval()
    EOS, NL = tok.eos_token_id, tok("\n", add_special_tokens=False)["input_ids"]
    HALF = 75                                                # GPT-2 tokens: the continuation is also scored in two parts
    assert NL == [198]
    P = load_prompts(A["which"])
    rows = [json.loads(l) for l in open(os.path.join(ROOT, A["samples"]))]
    t0 = time.time()
    ids_list, meta = [], []
    for r in rows:
        prompt = P[r["prompt_id"]]["prompt"]
        cont = canon(r["text"])
        assert published_form(prompt) == prompt             # prompts are ASCII without newlines
        full = prompt + published_form(cont)
        enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
        ids, offs = enc["input_ids"], enc["offset_mapping"]
        k = next((j for j, (s, e) in enumerate(offs) if e > len(prompt)), len(ids))       # first continuation token
        straddle = k < len(ids) and offs[k][0] < len(prompt)
        n_text = len(ids)
        if r["ended"]:
            ids = ids + [198, EOS]
        ids_list.append(ids)
        ks = min(k + HALF, n_text)                           # first token of the second part of the continuation
        cut = offs[ks][0] if ks < n_text else len(full)
        nb_a = len(demojibake(full[len(prompt):max(cut, len(prompt))]).replace("\n\n", "\n").encode("utf-8"))
        meta.append((k, n_text, straddle, len(cont.encode("utf-8")), ks, nb_a))
    bits = score_texts(model, ids_list)
    out_path = os.path.join(ROOT, A["out"]) if A["out"] else os.path.join(ROOT, "results", f"q9_scores_{SCORER}.jsonl")
    with open(out_path, "w") as f:
        for r, b, (k, n_text, straddle, nb, ks, nb_a) in zip(rows, bits, meta):
            assert k >= 1
            o = {"model": r["model"], "prompt_id": r["prompt_id"], "temperature": r["temperature"], "scorer": SCORER,
                 "bits": float(b[k - 1:n_text - 1].sum()), "n_tokens": int(n_text - k), "bytes": int(nb), "ended": bool(r["ended"]),
                 "end_bits": float(b[n_text - 1:].sum()) if r["ended"] else None, "straddle": bool(straddle),
                 "bits_first75": float(b[k - 1:ks - 1].sum()), "bytes_first75": int(nb_a),
                 "bits_after75": float(b[ks - 1:n_text - 1].sum()), "bytes_after75": int(nb - nb_a)}
            f.write(json.dumps(o) + "\n")
    print(SCORER, len(rows), "samples scored", round(time.time() - t0), "s ->", out_path, flush=True)
