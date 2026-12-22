"""Shared helpers of the large-vocabulary experiments (worker q2): tokenizer metadata, token streams, cached tables."""
import json, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TOK = os.path.join(ROOT, "data", "tok")
IDX = os.path.join(ROOT, "data", "idx")


def meta(name):
    return json.load(open(os.path.join(ROOT, "results", f"expq2_tok_{name}.json"), encoding="utf-8"))


def stream(name, part, mmap=False):
    """part: 'index' | 'grad' | 'eval'."""
    return np.load(os.path.join(TOK, f"q2_{name}_{part}.npy"), mmap_mode="r" if mmap else None)


def toklen(name):
    return np.load(os.path.join(TOK, f"q2_{name}_toklen.npy"))


def index_dir(name, order):
    return os.path.join(IDX, f"q2_{name}_o{order}")


def tail_dir(name):
    return os.path.join(IDX, f"q2_{name}_tail")


def decoder(name):
    """function: list of token ids of tokenizer `name` -> text (exact inverse of the tokenisation)."""
    from tokenizers import Tokenizer
    M = meta(name)
    tk = Tokenizer.from_file(os.path.join(TOK, f"q2_{name}_tokenizer.json"))
    if M["kind"] != "phrase":
        return lambda ids: tk.decode([int(i) for i in ids], skip_special_tokens=False)
    import phrase_tok as pt
    ref = Tokenizer.from_file(os.path.join(TOK, "ts_bpe8k_tokenizer.json"))

    def dec(ids):
        base = [int(j) for i in ids for j in pt.str_to_ids(tk.id_to_token(int(i)))]
        return ref.decode(base, skip_special_tokens=False)
    return dec
