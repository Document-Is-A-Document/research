"""q9h: does the paragraph layout of the evaluation text cost the published TinyStories models bits? (worker q9)

Found while sampling: the published models write a blank line between paragraphs ("\\n\\n", one GPT-2 token, id 628),
while TinyStories-train.txt / TinyStories-valid.txt (the files w7's evaluation set and our training stream come
from) separate paragraphs with a single "\\n" (id 198), the token the published models use before <|endoftext|>.
This script re-scores w7's evaluation stories with the published models in both layouts, with w7's convention
(experiments/06b: each story on its own, no leading token, tokens 2.. charged, sum divided by the UTF-8 bytes of
ALL story text IN THE ORIGINAL LAYOUT, so the two numbers are code lengths for the same text):
    orig    the stories as in the file (must reproduce results/exp06_dense_<MODEL>_eval.json)
    double  every run of newlines inside a story replaced by "\\n\\n"
    parquet the same stories as they are in the dataset's parquet files (data/validation-*.parquet of
            roneneldan/TinyStories, what datasets.load_dataset returns and presumably what the models were trained
            on): blank lines between paragraphs AND, in the 5% of stories that have typographic quotes, their cp1252
            mojibake (e.g. "â€œ" where the .txt file has a real left double quote). Same stories, same order (checked).
It also reports where the difference sits: bits on the newline tokens and on the token after each newline.

  python experiments/q9h_dense_layout_check.py MODEL [max_stories=0] [machine=...] [layouts=orig,double,parquet]
Out: results/q9_layout_check_<MODEL>.json  (layouts already in the file are kept and not recomputed unless force=1,
     so the script can be re-launched after an interruption)
"""
import json, math, os, re, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def score_texts(model, ids_list, max_positions=2048):
    """bits (-log2 P) of every token 2.. of every sequence, context = the sequence so far. Returns a list of
    float64 arrays (len(ids) - 1 each). Length-sorted batches of <= max_positions padded positions, right padding."""
    out = [None] * len(ids_list)
    order = np.argsort([len(x) for x in ids_list])
    batches, cur = [], []
    for i in order:
        if cur and (len(cur) + 1) * len(ids_list[i]) > max_positions:
            batches.append(cur); cur = []
        cur.append(int(i))
    if cur:
        batches.append(cur)
    with torch.no_grad():
        for bi in batches:
            ml = max(len(ids_list[i]) for i in bi)
            x = torch.zeros((len(bi), ml), dtype=torch.long)
            for r, i in enumerate(bi):
                x[r, :len(ids_list[i])] = torch.tensor(ids_list[i])
            lp = torch.log_softmax(model(input_ids=x).logits, -1)
            for r, i in enumerate(bi):
                n = len(ids_list[i])
                if n < 2:
                    out[i] = np.zeros(0); continue
                tgt = torch.tensor(ids_list[i][1:])
                out[i] = (-lp[r, :n - 1].gather(1, tgt[:, None])[:, 0].double() / math.log(2)).numpy()
    return out


if __name__ == "__main__":
    MODEL = sys.argv[1]
    A = dict(max_stories=0, machine="unlabelled", layouts="orig,double,parquet", force=0)
    for kv in sys.argv[2:]:
        k, v = kv.split("=", 1); A[k] = int(v) if isinstance(A[k], int) else v
    torch.set_num_threads(1)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    cache = os.path.join(ROOT, "models", "hf")
    tok = AutoTokenizer.from_pretrained("EleutherAI/gpt-neo-125M", cache_dir=cache)
    model = AutoModelForCausalLM.from_pretrained(f"roneneldan/TinyStories-{MODEL}", cache_dir=cache).eval()
    stories = json.load(open(os.path.join(ROOT, "data", "tinystories", "eval_stories.json")))
    if A["max_stories"]:
        stories = stories[:A["max_stories"]]
    nbytes = sum(len(s.encode("utf-8")) for s in stories)
    NL = {198, 628}                                        # "\n", "\n\n"
    R = {"model": f"roneneldan/TinyStories-{MODEL}", "machine": A["machine"], "stories": len(stories), "utf8_bytes_original_layout": nbytes,
         "convention": "w7 (06b): tokens 2.. of each story charged, no leading token, bits / UTF-8 bytes of all story text in the original layout",
         "layouts": {}}
    ref_path = os.path.join(ROOT, "results", f"exp06_dense_{MODEL}_eval.json")
    if os.path.exists(ref_path) and not A["max_stories"]:
        R["w7_reference_bits_per_byte"] = json.load(open(ref_path))["bits_per_byte_excl_first_token"]
    suffix = f"_first{A['max_stories']}" if A["max_stories"] else ""
    out_path = os.path.join(ROOT, "results", f"q9_layout_check_{MODEL}{suffix}.json")
    if os.path.exists(out_path):
        R["layouts"] = json.load(open(out_path))["layouts"]
    texts = {"orig": lambda: stories, "double": lambda: [re.sub(r"\n+", "\n\n", s) for s in stories]}

    def parquet_texts():
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download
        fp = hf_hub_download("roneneldan/TinyStories", "data/validation-00000-of-00001-869c898b519ad725.parquet", repo_type="dataset",
                             local_dir=os.path.join(ROOT, "data", "tinystories_parquet"))
        pv = [t.strip() for t in pq.read_table(fp).column("text").to_pylist()][:len(stories)]
        flat = lambda t: re.sub(r"\s+", " ", t)
        same = sum(flat(a) == flat(b) for a, b in zip(pv, stories))
        assert all(flat(a) == flat(b) for a, b in zip(pv, stories) if b.isascii()), "parquet and .txt stories are not aligned"
        R["parquet_stories_identical_to_txt_up_to_white_space"] = int(same)
        R["parquet_stories_with_other_characters"] = int(len(stories) - same)
        return pv
    texts["parquet"] = parquet_texts
    for name in A["layouts"].split(","):
        if name in R["layouts"] and not A["force"]:
            print(MODEL, name, "already in", out_path, flush=True)
            continue
        t0 = time.time()
        ids = [tok(t, add_special_tokens=False)["input_ids"] for t in texts[name]()]
        bits = score_texts(model, ids)
        tot = sum(float(b.sum()) for b in bits); ntok = sum(len(b) for b in bits)
        nl_bits = nl_n = after_bits = after_n = 0.0
        for x, b in zip(ids, bits):
            x = np.asarray(x)
            is_nl = np.isin(x[1:], list(NL))               # the charged tokens that are newline tokens
            nl_bits += float(b[is_nl].sum()); nl_n += int(is_nl.sum())
            aft = np.isin(x[:-1], list(NL)) & ~is_nl       # charged tokens whose previous token is a newline token
            after_bits += float(b[aft].sum()); after_n += int(aft.sum())
        R["layouts"][name] = {"bits_per_byte": tot / nbytes, "tokens_scored": int(ntok), "bits_per_token": tot / ntok,
                              "newline_tokens": int(nl_n), "mean_bits_newline_token": nl_bits / max(nl_n, 1),
                              "mean_bits_token_after_newline": after_bits / max(after_n, 1),
                              "bits_per_byte_from_newline_tokens": nl_bits / nbytes,
                              "bits_per_byte_from_tokens_after_newline": after_bits / nbytes,
                              "bits_per_byte_all_other_tokens": (tot - nl_bits - after_bits) / nbytes,
                              "seconds": time.time() - t0}
        print(MODEL, name, R["layouts"][name], flush=True)
        json.dump(R, open(out_path, "w"), indent=1)
    for other in ("double", "parquet"):
        if "orig" in R["layouts"] and other in R["layouts"]:
            R[f"bits_per_byte_orig_minus_{other}"] = R["layouts"]["orig"]["bits_per_byte"] - R["layouts"][other]["bits_per_byte"]
    json.dump(R, open(out_path, "w"), indent=1)
    print(json.dumps(R, indent=1))
