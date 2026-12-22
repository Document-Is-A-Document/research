"""EXP-04d: train a small byte-level BPE (default 8192 tokens) on WikiText-103 train and tokenise all
splits -> data/tok/wt103_bpe8k_<split>.npy. A small vocabulary keeps the output layer from dominating
the cost of the tiny CPU-trained models in 04e. Deterministic (tokenizers BPE trainer, fixed input order).
"""
import glob, json, os, sys, time
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V = int(sys.argv[1]) if len(sys.argv) > 1 else 8192
name = f"bpe{V // 1024}k"


def lines(split):
    out = []
    for f in sorted(glob.glob(os.path.join(ROOT, "data", "wikitext", "wikitext-103-raw-v1", f"{split}-*.parquet"))):
        out += pq.read_table(f).column("text").to_pylist()
    return out


t0 = time.time()
tk = Tokenizer(models.BPE())
tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tk.decoder = decoders.ByteLevel()
train_lines = lines("train")
tk.train_from_iterator(train_lines, trainers.BpeTrainer(vocab_size=V, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                                        show_progress=False))
os.makedirs(os.path.join(ROOT, "data", "tok"), exist_ok=True)
tk.save(os.path.join(ROOT, "data", "tok", f"{name}_tokenizer.json"))
print("trained", round(time.time() - t0), "s", flush=True)
info = {"tokenizer": name, "vocab": tk.get_vocab_size(), "splits": {}}
for split in ("test", "validation", "train"):
    ls = train_lines if split == "train" else lines(split)
    nbytes = sum(len(l.encode("utf-8")) for l in ls)
    out = []
    for i in range(0, len(ls), 20000):
        for e in tk.encode_batch([l for l in ls[i:i + 20000] if l], add_special_tokens=False):
            out.append(np.asarray(e.ids, dtype=np.uint16))
    arr = np.concatenate(out)
    np.save(os.path.join(ROOT, "data", "tok", f"wt103_{name}_{split}.npy"), arr)
    info["splits"][split] = {"tokens": int(len(arr)), "utf8_bytes": int(nbytes), "bytes_per_token": nbytes / len(arr)}
    print(split, info["splits"][split], flush=True)
json.dump(info, open(os.path.join(ROOT, "results", f"exp04a_tokenize_{name}.json"), "w"), indent=1)
