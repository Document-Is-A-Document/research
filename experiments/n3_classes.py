"""Worker n3: word classes for the non-neural class-context control (exchange algorithm, implementations/word_classes.py).
The classes are fitted on the bigram counts of GRADIENT-SPLIT text only (train[0.8 n:]), like the neural code books.
  python experiments/n3_classes.py C=256 sweeps=12      -> data/n3/cls_C256.npy, results/n3_classes_C256.json
"""
import json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from n3_common import DN3, GRAD_FROM, V, load_tokens  # noqa: E402
from word_classes import exchange_classes  # noqa: E402

A = dict(C=256, sweeps=12)
for kv in sys.argv[1:]:
    k, v = kv.split("=", 1)
    A[k] = int(float(v))
os.makedirs(DN3, exist_ok=True)
train = load_tokens()[0]
g = train[int(len(train) * GRAD_FROM):]
t0 = time.time()
cls, hist = exchange_classes(g, V, A["C"], A["sweeps"], verbose=True)
np.save(os.path.join(DN3, f"cls_C{A['C']}.npy"), cls)
sizes = np.bincount(cls, minlength=A["C"])
tk = __import__("tokenizers").Tokenizer.from_file(os.path.join(ROOT, "data", "tok", "bpe8k_tokenizer.json"))
freq = np.bincount(g.astype(np.int64), minlength=V)
examples = []
for c in np.argsort(-np.bincount(cls, weights=freq, minlength=A["C"]))[:12]:
    mem = np.flatnonzero(cls == c)
    mem = mem[np.argsort(-freq[mem])][:12]
    examples.append({"class": int(c), "size": int(sizes[c]), "tokens": [tk.decode([int(w)]) for w in mem]})
R = {"C": A["C"], "sweeps_run": len(hist) - 1, "objective": hist, "fitted_on": "gradient split train[0.8n:]", "tokens": int(len(g)),
     "class_size_min_median_max": [int(sizes.min()), float(np.median(sizes)), int(sizes.max())], "seconds": time.time() - t0,
     "nats_per_token_gain_over_init": (hist[-1] - hist[0]) / len(g), "examples_most_frequent_classes": examples}
json.dump(R, open(os.path.join(ROOT, "results", f"n3_classes_C{A['C']}.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in R.items() if k != "objective"}, indent=1)[:3000])
