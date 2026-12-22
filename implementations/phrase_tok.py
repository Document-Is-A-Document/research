"""Phrase-level BPE on top of an existing tokenizer (worker q2): continue BPE merging ACROSS word boundaries.

The base tokenizer (the reference 8,192-token byte-level BPE) never merges across a word boundary. Here every base
token is treated as one symbol and ordinary BPE is run on the base-token stream, inside sentence-sized pieces (a piece
ends after a run of base tokens that contain . ! ? or a newline). A merged token is therefore a sequence of whole base
tokens: whole words and frequent multi-word chunks (" there was a", "Once upon a time,"). Properties:
  * ids 0 .. V_base-1 are the base tokens themselves (same ids); ids >= V_base are merges, in training order;
  * the tokenisation is a coarsening of the base tokenisation, so it covers exactly the same bytes (lossless);
  * BPE training is greedy, so the tokenizer with K merges is the first K merges of a longer run (truncate()).
Implementation: Hugging Face `tokenizers` BPE with one Unicode character per base token (code point BASE + id).
"""
import json
import numpy as np
from tokenizers import Tokenizer, Regex, models, pre_tokenizers, trainers

BASE = 0x4E00            # 0x4E00 + 8191 = 0x6DFF: contiguous, valid, no surrogates, no whitespace


def ids_to_str(ids):
    """base token ids -> string with one character per token."""
    return (np.asarray(ids, dtype=np.uint32) + np.uint32(BASE)).astype("<u4").tobytes().decode("utf-32-le")


def str_to_ids(s):
    return np.frombuffer(s.encode("utf-32-le"), dtype="<u4").astype(np.int64) - BASE


def sentence_end_ids(base_tokenizer, skip=()):
    """base tokens after which a piece may end: those whose byte-level string contains . ! ? or a newline."""
    out = []
    for i in range(base_tokenizer.get_vocab_size()):
        if i in skip:
            continue
        s = base_tokenizer.id_to_token(i)
        if any(c in s for c in ".!?\u010a"):              # \u010a is the byte-level symbol of "\n"
            out.append(i)
    return out


def _regex_class(ids):
    return "[" + "".join(chr(BASE + i) for i in ids) + "]+"


def new_tokenizer(end_ids):
    tk = Tokenizer(models.BPE())
    tk.pre_tokenizer = pre_tokenizers.Split(Regex(_regex_class(end_ids)), behavior="merged_with_previous")
    return tk


def train(story_strings, v_base, vocab_size, end_ids, min_frequency=0):
    """story_strings: iterable of ids_to_str(story). Returns a tokenizer whose ids < v_base are the base tokens."""
    tk = new_tokenizer(end_ids)
    tk.train_from_iterator(story_strings, trainers.BpeTrainer(
        vocab_size=int(vocab_size), min_frequency=int(min_frequency), show_progress=False,
        initial_alphabet=[chr(BASE + i) for i in range(v_base)], special_tokens=[]))
    for i in (0, 1, v_base // 2, v_base - 1):
        assert tk.id_to_token(i) == chr(BASE + i), "base ids are not preserved"
    return tk


def truncate(tok_json_path, vocab_size, out_path):
    """the tokenizer made of the first (vocab_size - alphabet) merges of a trained BPE tokenizer file."""
    J = json.load(open(tok_json_path, encoding="utf-8"))
    vocab = J["model"]["vocab"]
    n_keep = int(vocab_size)
    assert n_keep <= len(vocab)
    n_merge_all = len(J["model"]["merges"])
    n_drop = len(vocab) - n_keep
    J["model"]["vocab"] = {t: i for t, i in vocab.items() if i < n_keep}
    J["model"]["merges"] = J["model"]["merges"][:n_merge_all - n_drop]
    json.dump(J, open(out_path, "w", encoding="utf-8"), ensure_ascii=False)
    return Tokenizer.from_file(out_path)


def expansions(tk, v_base):
    """for every token id: its base-token ids (as a list of arrays) and the number of base tokens."""
    V = tk.get_vocab_size()
    exp = [str_to_ids(tk.id_to_token(i)) for i in range(V)]
    for i in range(v_base):
        assert len(exp[i]) == 1 and exp[i][0] == i
    return exp


def token_byte_lengths(tk, base_toklen):
    return np.array([int(base_toklen[e].sum()) for e in expansions(tk, len(base_toklen))], dtype=np.int32)


def encode_stream(tk, base_stream, sep_id, dtype, batch=20000, progress=None):
    """Re-tokenise a base-token stream (stories separated by sep_id; partial stories at either end are fine).
    Separators are kept as they are; everything between two separators is encoded as one string."""
    base_stream = np.asarray(base_stream)
    seps = np.flatnonzero(base_stream == sep_id)
    bounds = np.concatenate([[-1], seps, [len(base_stream)]])
    out, strs, tails = [], [], []

    def flush():
        for e, has_sep in zip(tk.encode_batch(strs, add_special_tokens=False), tails):
            out.append(np.asarray(e.ids + ([sep_id] if has_sep else []), dtype=dtype))
    for j in range(len(bounds) - 1):
        a, b = bounds[j] + 1, bounds[j + 1]
        has_sep = b < len(base_stream)
        if b > a or has_sep:
            strs.append(ids_to_str(base_stream[a:b])); tails.append(has_sep)
        if len(strs) == batch:
            flush(); strs, tails = [], []
            if progress:
                progress(j)
    if strs:
        flush()
    return np.concatenate(out) if out else np.zeros(0, dtype=dtype)
