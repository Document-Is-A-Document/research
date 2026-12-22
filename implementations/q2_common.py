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


def kn_dir(name, order):
    return os.path.join(IDX, f"q2_{name}_kn{order}")


def tail_dir(name, K=129):
    """bigram tail table with a per-context top list of length K (K >= m + 1); K = 129 is the default table of q2b."""
    return os.path.join(IDX, f"q2_{name}_tail" + ("" if int(K) == 129 else f"K{int(K)}"))


def ensure_tail(name, K=129):
    """build the tail table with top-list length K from the index text if it is not cached yet; returns its directory."""
    path = tail_dir(name, K)
    if not os.path.exists(os.path.join(path, "top.npy")):
        import bigvocab as bv
        bv.save_tail(path, bv.build_tail_table_sparse(stream(name, "index"), meta(name)["vocab"], int(K)))
    return path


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


def _byte_level_table():
    """GPT-2 byte-level alphabet: character -> byte value (the inverse of the ByteLevel pre-tokenizer's mapping)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) + list(range(ord("\xae"), ord("\xff") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def token_bytes(name):
    """the UTF-8 bytes of every token id (b"" for the separator)."""
    from tokenizers import Tokenizer
    M = meta(name)
    tab = _byte_level_table()
    conv = lambda s: bytes(tab[c] for c in s)
    tk = Tokenizer.from_file(os.path.join(TOK, f"q2_{name}_tokenizer.json"))
    if M["kind"] != "phrase":
        out = [conv(tk.id_to_token(i)) for i in range(M["vocab"])]
    else:
        import phrase_tok as pt
        ref = Tokenizer.from_file(os.path.join(TOK, "ts_bpe8k_tokenizer.json"))
        rb = [conv(ref.id_to_token(i)) if i != M["sep_id"] else b"" for i in range(ref.get_vocab_size())]
        out = [b"".join(rb[j] for j in pt.str_to_ids(tk.id_to_token(i))) for i in range(M["vocab"])]
    out[M["sep_id"]] = b""
    assert [len(b) for b in out] == toklen(name).tolist()
    return out
