"""EXP-06a: TinyStories data for the matched-quality comparison (worker w7).

In : data/tinystories/TinyStories-train.txt, TinyStories-valid.txt (ORIGINAL TinyStories, HF dataset
     roneneldan/TinyStories; stories separated by a line "<|endoftext|>").
Out: data/tinystories/eval_stories.json   fixed evaluation set: the first whole stories of the validation file
                                          until >= 1.5e6 UTF-8 bytes of story text (each story stripped)
     data/tok/ts_bpe8k_tokenizer.json     8,192-token byte-level BPE (as 04d) trained on the first SAMPLE_MB of
                                          the train file, with "<|endoftext|>" as one special token (the separator)
     data/tok/ts_bpe8k_train.npy          uint16 stream:  story SEP story SEP ...   (train file order)
     data/tok/ts_bpe8k_eval.npy           uint16 stream:  SEP story SEP story SEP ... (the evaluation stories)
     results/exp06_tinystories_data.json  byte and token counts
  python experiments/06a_tinystories_data.py [sample_mb=300]
"""
import json, os, sys, time
import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "data", "tinystories")
SEP = "<|endoftext|>"
V = 8192
SAMPLE_MB = int(sys.argv[1]) if len(sys.argv) > 1 else 300
EVAL_BYTES = 1_500_000


def stories(path, chunk=1 << 26, limit_bytes=None):
    """yield stripped, non-empty stories of a TinyStories text file."""
    rem, read = "", 0
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        while True:
            buf = f.read(chunk)
            if not buf:
                break
            read += len(buf)
            parts = (rem + buf).split(SEP)
            rem = parts.pop()
            for p in parts:
                p = p.strip()
                if p:
                    yield p
            if limit_bytes and read >= limit_bytes:
                return
    rem = rem.strip()
    if rem:
        yield rem


t0 = time.time()
info = {"source": "roneneldan/TinyStories (original): TinyStories-train.txt / TinyStories-valid.txt",
        "train_file_bytes": os.path.getsize(os.path.join(D, "TinyStories-train.txt")),
        "valid_file_bytes": os.path.getsize(os.path.join(D, "TinyStories-valid.txt")), "vocab": V}
# ---- fixed evaluation set ----------------------------------------------------------------------------------
ev, nb = [], 0
for s in stories(os.path.join(D, "TinyStories-valid.txt")):
    ev.append(s); nb += len(s.encode("utf-8"))
    if nb >= EVAL_BYTES:
        break
json.dump(ev, open(os.path.join(D, "eval_stories.json"), "w"))
info["eval"] = {"stories": len(ev), "utf8_bytes_story_text": nb,
                "definition": "first whole stories of TinyStories-valid.txt (split on <|endoftext|>, each stripped of "
                              "surrounding whitespace) until the story text reaches 1.5e6 UTF-8 bytes; separators and "
                              "the whitespace around them are not counted as bytes"}
print("eval", info["eval"]["stories"], nb, flush=True)

# ---- tokenizer ---------------------------------------------------------------------------------------------
tk = Tokenizer(models.BPE())
tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tk.decoder = decoders.ByteLevel()
sample = list(stories(os.path.join(D, "TinyStories-train.txt"), limit_bytes=SAMPLE_MB << 20))
tk.train_from_iterator(sample, trainers.BpeTrainer(vocab_size=V, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                                   special_tokens=[SEP], show_progress=False))
os.makedirs(os.path.join(ROOT, "data", "tok"), exist_ok=True)
tk.save(os.path.join(ROOT, "data", "tok", "ts_bpe8k_tokenizer.json"))
sep_id = tk.token_to_id(SEP)
info.update(tokenizer_sample_stories=len(sample), tokenizer_sample_mb=SAMPLE_MB, sep_id=sep_id, vocab=tk.get_vocab_size())
del sample
print("tokenizer trained", round(time.time() - t0), "s; sep id", sep_id, flush=True)


def encode(it, lead_sep):
    out, nbytes, nst, batch = [np.array([sep_id], dtype=np.uint16)] if lead_sep else [], 0, 0, []

    def flush():
        for e in tk.encode_batch(batch, add_special_tokens=False):
            out.append(np.asarray(e.ids + [sep_id], dtype=np.uint16))
    for s in it:
        batch.append(s); nbytes += len(s.encode("utf-8")); nst += 1
        if len(batch) == 20000:
            flush(); batch = []
            if nst % 200000 == 0:
                print(nst, "stories", round(time.time() - t0), "s", flush=True)
    if batch:
        flush()
    return np.concatenate(out), nbytes, nst


arr, nbytes, nst = encode(ev, True)
np.save(os.path.join(ROOT, "data", "tok", "ts_bpe8k_eval.npy"), arr)
info["eval"].update(tokens_incl_separators=int(len(arr)), content_tokens=int(len(arr) - 1 - nst),
                    bytes_per_content_token=nbytes / (len(arr) - 1 - nst))
print("eval tokens", len(arr), flush=True)
arr, nbytes, nst = encode(stories(os.path.join(D, "TinyStories-train.txt")), False)
np.save(os.path.join(ROOT, "data", "tok", "ts_bpe8k_train.npy"), arr)
info["train"] = {"stories": nst, "utf8_bytes_story_text": nbytes, "tokens_incl_separators": int(len(arr)),
                 "bytes_per_content_token": nbytes / (len(arr) - nst)}
info["seconds"] = time.time() - t0
print("train", info["train"], flush=True)
json.dump(info, open(os.path.join(ROOT, "results", "exp06_tinystories_data.json"), "w"), indent=1)
