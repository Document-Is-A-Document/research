"""EXP-06h: TinyStories in the tokenization of the published TinyStories models (GPT-2 BPE), with the ids
compacted to the tokens that actually occur in the train file ("gpt2c"). Needed for anything that must share
tokens with the published models: distillation from them, and using a tiny model as a draft model for them.

In : data/tinystories/TinyStories-train.txt, TinyStories-valid.txt, data/tinystories/eval_stories.json (from 06a)
Out: data/tok/ts_gpt2c_train.npy   uint16: story SEP story SEP ...      (compact ids; SEP = compact id 0)
     data/tok/ts_gpt2c_eval.npy    uint16: SEP story SEP ... SEP        (the same evaluation stories as 06a)
     data/tok/ts_gpt2c_map.npy     int32 [Vc]: compact id -> GPT-2 id   (map[0] = 50256 = <|endoftext|>)
     results/exp06h_tinystories_gpt2tok.json
Eval tokens that never occur in the train file map to compact id 1 (UNK; counted and reported).
Layout note (worker w7 measured it): the published models expect "story\n<|endoftext|>\nstory"; here the stream is
story SEP story with stories stripped, i.e. the "\n" around the separator are dropped. Scripts that feed the
published models must re-insert them.
"""
import json, os, sys, time
import numpy as np
from tokenizers import Tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
D = os.path.join(ROOT, "data", "tinystories")
SEP = "<|endoftext|>"
from huggingface_hub import hf_hub_download
tk = Tokenizer.from_file(hf_hub_download("openai-community/gpt2", "tokenizer.json", local_dir=os.path.join(ROOT, "models", "gpt2-tokenizer")))
EOT = tk.token_to_id(SEP)


def stories(path, chunk=1 << 26):
    rem = ""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        while True:
            buf = f.read(chunk)
            if not buf:
                break
            parts = (rem + buf).split(SEP)
            rem = parts.pop()
            for p in parts:
                p = p.strip()
                if p:
                    yield p
    rem = rem.strip()
    if rem:
        yield rem


def encode(it, lead_sep):
    out, nst, nbytes, batch = ([np.array([EOT], dtype=np.int32)] if lead_sep else []), 0, 0, []

    def flush():
        for e in tk.encode_batch(batch, add_special_tokens=False):
            out.append(np.asarray(e.ids + [EOT], dtype=np.int32))
    for s in it:
        batch.append(s); nst += 1; nbytes += len(s.encode("utf-8"))
        if len(batch) == 20000:
            flush(); batch = []
    if batch:
        flush()
    return np.concatenate(out), nst, nbytes


t0 = time.time()
tr, nst, nb = encode(stories(os.path.join(D, "TinyStories-train.txt")), False)
print("train tokens", len(tr), round(time.time() - t0), "s", flush=True)
cnt = np.bincount(tr, minlength=tk.get_vocab_size())
used = np.flatnonzero(cnt)
used = used[used != EOT]
# compact ids: 0 = SEP, 1 = UNK, then used tokens by descending frequency
order = used[np.argsort(-cnt[used], kind="stable")]
cmap = np.concatenate([[EOT, -1], order]).astype(np.int32)
inv = np.full(tk.get_vocab_size(), 1, dtype=np.int64)
inv[cmap[2:]] = np.arange(2, len(cmap)); inv[EOT] = 0
assert len(cmap) < 65536
os.makedirs(os.path.join(ROOT, "data", "tok"), exist_ok=True)
np.save(os.path.join(ROOT, "data", "tok", "ts_gpt2c_train.npy"), inv[tr].astype(np.uint16))
np.save(os.path.join(ROOT, "data", "tok", "ts_gpt2c_map.npy"), cmap)
ev_st = json.load(open(os.path.join(D, "eval_stories.json")))
ev, est, eb = encode(ev_st, True)
evc = inv[ev]
np.save(os.path.join(ROOT, "data", "tok", "ts_gpt2c_eval.npy"), evc.astype(np.uint16))
c_sorted = np.sort(cnt[order])[::-1]
info = {"tokenizer": "GPT-2 BPE, ids compacted to tokens occurring in TinyStories-train.txt", "gpt2_vocab": tk.get_vocab_size(),
        "compact_vocab": int(len(cmap)), "sep_compact_id": 0, "unk_compact_id": 1,
        "train": {"stories": nst, "utf8_bytes_story_text": nb, "tokens_incl_separators": int(len(tr)),
                  "bytes_per_content_token": nb / (len(tr) - nst)},
        "eval": {"stories": est, "utf8_bytes_story_text": eb, "tokens_incl_separators": int(len(ev)),
                 "unk_tokens": int((evc == 1).sum())},
        "tokens_covering_99.9pct_of_train": int(np.searchsorted(np.cumsum(c_sorted) / c_sorted.sum(), 0.999) + 1),
        "tokens_covering_99.99pct_of_train": int(np.searchsorted(np.cumsum(c_sorted) / c_sorted.sum(), 0.9999) + 1),
        "seconds": time.time() - t0}
print(info)
json.dump(info, open(os.path.join(ROOT, "results", "exp06h_tinystories_gpt2tok.json"), "w"), indent=1)
