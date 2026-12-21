"""EXP-04b: count-based n-gram tier on WikiText-103 — held-out bits/token vs corpus size and order.

  python experiments/04b_ngram_scaling.py [gpt2|smol]
In : data/tok/wt103_<tok>_{train,validation,test}.npy  (from 04a)
Out: results/exp04b_ngram_scaling_<tok>.json
Quality numbers (bits/token, bits/byte, perplexity) are hardware-independent. Build seconds are
whatever machine this ran on (labelled in the output) and are not target-hardware measurements.
"""
import json, os, sys, time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
from ngram import KneserNey  # noqa: E402

name = sys.argv[1] if len(sys.argv) > 1 else "gpt2"
machine = sys.argv[2] if len(sys.argv) > 2 else "unlabelled"
info = json.load(open(os.path.join(ROOT, "results", f"exp04a_tokenize_{name}.json")))
V = info["vocab"]
ld = lambda s: np.load(os.path.join(ROOT, "data", "tok", f"wt103_{name}_{s}.npy"))
train, valid, test = ld("train"), ld("validation"), ld("test")
MAXO = 6
out_path = os.path.join(ROOT, "results", f"exp04b_ngram_scaling_{name}.json")
R = {"tokenizer": name, "vocab": V, "train_tokens": int(len(train)), "machine": machine,
     "bytes_per_token_test": info["splits"]["test"]["bytes_per_token"],
     "method": "interpolated Kneser-Ney, one discount per level D=n1/(n1+2n2); first MAXO-1 tokens of each split skipped",
     "runs": []}
sizes = [10 ** 6, 3 * 10 ** 6, 10 ** 7, 3 * 10 ** 7, len(train)]
for size in sizes:
    sub = train[:size]
    for order in range(1, MAXO + 1):
        if order == 6 and size > 5 * 10 ** 7:
            continue                      # order 6 on the full corpus exceeded the 15 GB memory limit of the cloud box
        t0 = time.time()
        kn = KneserNey(sub, order, V)
        tb = time.time() - t0
        row = {"train_tokens": int(size), "order": order, "build_seconds": round(tb, 1), "table_bytes": int(kn.nbytes()),
               "n_grams": {str(k): int(v) for k, v in kn.n_grams().items()}, "discounts": {str(k): v for k, v in kn.D.items()}}
        for sname, arr in (("valid", valid), ("test", test)):
            pos = np.arange(MAXO - 1, len(arr))
            lp, hit = kn.logprob(arr, pos)
            bits = float(-lp.mean() / np.log(2))
            row[sname] = {"bits_per_token": bits, "perplexity": float(2 ** bits),
                          "bits_per_byte": bits / info["splits"]["test" if sname == "test" else "validation"]["bytes_per_token"],
                          "frac_hit_top_order": float((hit == order).mean()),
                          "hit_order_hist": np.bincount(hit, minlength=order + 1).tolist()}
        R["runs"].append(row)
        print(size, order, round(row["test"]["bits_per_token"], 4), round(row["test"]["perplexity"], 1),
              f"{row['table_bytes'] / 1e6:.0f}MB", f"{tb:.0f}s", flush=True)
        del kn
        json.dump(R, open(out_path, "w"), indent=1)
print("done")
