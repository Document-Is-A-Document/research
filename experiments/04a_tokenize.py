"""EXP-04a: tokenise WikiText-103 (raw) with a BPE tokenizer -> data/tok/wt103_<name>_<split>.npy (uint16).

  python experiments/04a_tokenize.py gpt2      (downloads openai-community/gpt2 tokenizer.json, public)
  python experiments/04a_tokenize.py smol      (uses models/SmolLM2-135M-Instruct/tokenizer.json)
Also writes results/exp04a_tokenize_<name>.json with token and UTF-8 byte counts (for bits/byte).
"""
import glob, json, os, sys, time
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
name = sys.argv[1] if len(sys.argv) > 1 else "gpt2"
if name == "gpt2":
    from huggingface_hub import hf_hub_download
    path = hf_hub_download("openai-community/gpt2", "tokenizer.json", local_dir=os.path.join(ROOT, "models", "gpt2-tokenizer"))
else:
    path = os.path.join(ROOT, "models", "SmolLM2-135M-Instruct", "tokenizer.json")
tk = Tokenizer.from_file(path)
os.makedirs(os.path.join(ROOT, "data", "tok"), exist_ok=True)
info = {"tokenizer": name, "vocab": tk.get_vocab_size(), "splits": {}}
for split in ("test", "validation", "train"):
    t0 = time.time()
    files = sorted(glob.glob(os.path.join(ROOT, "data", "wikitext", "wikitext-103-raw-v1", f"{split}-*.parquet")))
    lines = []
    for f in files:
        lines += pq.read_table(f).column("text").to_pylist()
    nbytes = sum(len(l.encode("utf-8")) for l in lines)
    out, CH = [], 20000
    for i in range(0, len(lines), CH):
        text = "".join(lines[i:i + CH])          # lines keep their own newlines; the stream is the raw file
        # encode per chunk of lines; chunk boundaries fall on line ends so BPE merges are unaffected
        enc = tk.encode_batch([l for l in lines[i:i + CH] if l], add_special_tokens=False)
        for e in enc:
            out.append(np.asarray(e.ids, dtype=np.uint16))
    arr = np.concatenate(out)
    np.save(os.path.join(ROOT, "data", "tok", f"wt103_{name}_{split}.npy"), arr)
    info["splits"][split] = {"tokens": int(len(arr)), "utf8_bytes": int(nbytes), "lines": len(lines),
                             "bytes_per_token": nbytes / len(arr), "seconds": round(time.time() - t0, 1)}
    print(split, info["splits"][split], flush=True)
json.dump(info, open(os.path.join(ROOT, "results", f"exp04a_tokenize_{name}.json"), "w"), indent=1)
