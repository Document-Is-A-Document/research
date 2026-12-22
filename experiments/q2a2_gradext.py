"""EXP-q2a2 (worker q2): a larger gradient text for the longer-budget runs: the text of reference tokens
[2e8, 4e8) of the train stream (the standard gradient text is [2e8, 2.6e8); the index text [0, 2e8) is untouched,
so index and gradient data stay disjoint). Only for the reference tokenizer and the phrase tokenizers, whose
streams are computed from the reference stream.

  python experiments/q2a2_gradext.py NAME          Out: data/tok/q2_<NAME>_gradext.npy, results/expq2_gradext_<NAME>.json
"""
import json, os, sys, time
import numpy as np
from tokenizers import Tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import phrase_tok as pt  # noqa: E402
import q2_common as qc  # noqa: E402

NAME = sys.argv[1]
A, B = 200_000_000, 400_000_000
M = qc.meta(NAME)
assert M["kind"] in ("ref", "phrase")
t0 = time.time()
tr = np.load(os.path.join(qc.TOK, "ts_bpe8k_train.npy"), mmap_mode="r")
ref = np.ascontiguousarray(tr[A:B])
if M["kind"] == "ref":
    out = ref
else:
    tk = Tokenizer.from_file(os.path.join(qc.TOK, f"q2_{NAME}_tokenizer.json"))
    out = pt.encode_stream(tk, ref, M["sep_id"], np.uint16 if M["vocab"] <= 65536 else np.uint32)
toklen = qc.toklen(NAME).astype(np.int64)
nb = int(toklen[out].sum())
assert nb == int(qc.toklen("w8k").astype(np.int64)[ref].sum())
np.save(os.path.join(qc.TOK, f"q2_{NAME}_gradext.npy"), out)
R = {"name": NAME, "reference_token_range": [A, B], "tokens_incl_separators": int(len(out)), "utf8_bytes_story_text": nb,
     "separators": int((out == M["sep_id"]).sum()), "seconds": time.time() - t0}
print(R)
json.dump(R, open(os.path.join(ROOT, "results", f"expq2_gradext_{NAME}.json"), "w"), indent=1)
