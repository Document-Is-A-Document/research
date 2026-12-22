"""Worker b1, step 1 diagnosis: what a post-hoc lookup conversion does to a trained DENSE two-level model, product
by product and layer by layer, WITHOUT retraining. Everything is measured on the development slice of the train
stream (never the evaluation set).

  python experiments/b1_posthoc_diag.py NAME [ckpt=data/ckpt/b1_NAME.pt] [Cs=16,32,64] [dev_n=40000] [calib=8] [threads=1]
In : results/b1_NAME.json (args), the checkpoint          Out: results/b1_posthoc_diag_NAME.json

For every C (codebooks of a d-wide input; 16 prototypes each; the 4d-wide input of f2 gets Ch = C and, as a second
setting, Ch = 4C so that its sub-vectors are as small as those of the d-wide inputs):
  * prototypes = k-means centres of the actual layer inputs of the dense model on training windows;
  * per product: relative squared error of the quantised INPUT |x - q(x)|^2 / |x|^2 and of the product's OUTPUT
    |W x - W q(x)|^2 / |W x|^2 (what the table rows sum to, against the dense product);
  * development bits/token with ONE product of ONE layer in lookup form (which products tolerate it);
  * cumulative: products switched to lookup form one after the other in forward order (how the error compounds);
  * feed-forward block only, attention projections only, everything; the same with prototypes fitted sequentially
    (each quantiser calibrated on inputs produced with the earlier ones already quantising).
"""
import json, math, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tinystories_common as tc  # noqa: E402
import b1_common as bc  # noqa: E402
import lookup_lm as ll  # noqa: E402
from escape_lm import Head  # noqa: E402

NAME = sys.argv[1]
A = dict(ckpt="", Cs="16,32,64", dev_n="40000", calib="8", threads="1", out="")
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    A[k] = v
torch.set_num_threads(int(A["threads"]))
meta = json.load(open(os.path.join(ROOT, "results", f"b1_{NAME}.json")))
a = meta["args"]
d, L, T, m = int(a["d"]), int(a["L"]), int(a["T"]), int(a["m"])
inf = tc.info()
V = inf["vocab"]
IDX = bc.shared_index(int(a["n_index"]), V)
train = bc.grad_slice(int(a["n_index"]), int(a["n_grad"]))
DEV = bc.dev_stream(int(a["dev_at"]), int(A["dev_n"]))
ckpt = A["ckpt"] or os.path.join(ROOT, "data", "ckpt", f"b1_{NAME}.pt")
sd = torch.load(ckpt, map_location="cpu")
cg = torch.Generator().manual_seed(1234)
cb = []
for _ in range(int(A["calib"])):
    ix = torch.randint(0, len(train) - T - 1, (64,), generator=cg)
    cb.append(torch.from_numpy(np.stack([train[i:i + T] for i in ix.tolist()]).astype(np.int64)))


def bits(model):
    lp, _ = bc.score_stream(model, DEV, T)
    return float(-lp.mean() / math.log(2))


R = {"name": NAME, "checkpoint": os.path.relpath(ckpt, ROOT), "tokens_trained": meta["curve"][-1]["tokens"] if meta.get("curve") else None,
     "dev_tokens": int(A["dev_n"]), "calibration_positions": int(A["calib"]) * 64 * T, "settings": {}}
out_path = os.path.join(ROOT, "results", f"b1_posthoc_diag_{A['out'] or NAME}.json")
t0 = time.time()
dense_bits = None
for C in [int(c) for c in A["Cs"].split(",")]:
    for Ch in (C, 4 * C):
        torch.manual_seed(0)
        model = Head(V, d, L, T, m, IDX, 0, bool(int(a["prior"])))
        ll.convert(model.lm, ll.parse_spec("ff+att", C=C, Ch=Ch))
        res = model.load_state_dict(sd, strict=False)
        assert not res.unexpected_keys
        model.eval()
        Q = ll.quantisers(model)
        S = {"C": C, "Ch_f2": Ch, "bits_per_dimension": {"d_wide_inputs": 4.0 * C / d, "f2_input": 4.0 * Ch / (4 * d)}}
        S["kmeans_input_rel_sq_err"] = ll.fit_prototypes(model, model.lm.hidden, cb, n_keep=60000, iters=25)
        # input and output error of every product on one calibration batch (dense inputs)
        for _, q in Q:
            q.bypass, q.collect, q.collect_n = True, [], 10 ** 9
        with torch.no_grad():
            model.lm.hidden(cb[0])
        S["products"] = {}
        for n, q in Q:
            X = torch.cat(q.collect); q.collect = None
            l = int(n.split("blocks.")[1].split(".")[0]); prod = n.rsplit("pq_", 1)[1]
            lin = getattr(model.lm.blocks[l], prod)
            with torch.no_grad():
                Xq = q.lookup(q.codes(X)).reshape(X.shape)
                Y, Yq = X @ lin.weight.t(), Xq @ lin.weight.t()
                S["products"][n] = {"input_rel_sq_err": float(((X - Xq) ** 2).sum() / (X ** 2).sum()),
                                    "output_rel_sq_err": float(((Y - Yq) ** 2).sum() / (Y ** 2).sum()),
                                    "input_rms": float((X ** 2).mean().sqrt()), "sub_vector_dim": q.s, "codebooks": q.C}
        if dense_bits is None:
            dense_bits = bits(model)                                   # every quantiser bypassed = the dense model
            R["dense_dev_bits_per_token"] = dense_bits

        def run(active):
            for n, q in Q:
                q.bypass = n not in active
            return bits(model) - dense_bits

        names = [n for n, _ in Q]
        S["delta_bits_one_product_alone"] = {n: run({n}) for n in names}
        S["delta_bits_cumulative_forward_order"] = {n: run(set(names[:i + 1])) for i, n in enumerate(names)}
        grp = {"feed_forward_only": [n for n in names if "pq_f" in n], "attention_projections_only": [n for n in names if "pq_f" not in n],
               "f1_only": [n for n in names if n.endswith("pq_f1")], "f2_only": [n for n in names if n.endswith("pq_f2")],
               "qkv_only": [n for n in names if n.endswith("pq_qkv")], "o_only": [n for n in names if n.endswith("pq_o")],
               "layer0_only": [n for n in names if ".blocks.0." in n], "layer1_only": [n for n in names if ".blocks.1." in n],
               "everything": names}
        S["delta_bits_groups"] = {g: run(set(v)) for g, v in grp.items()}
        # sequential calibration of the feed-forward quantisers only, and of everything
        ffq = [(n, q) for n, q in Q if "pq_f" in n]
        for _, q in Q:
            q.bypass = True
        gen = torch.Generator().manual_seed(0)
        for n, q in ffq:
            q.collect, q.collect_n = [], 60000 // len(cb)
            with torch.no_grad():
                for x in cb:
                    model.lm.hidden(x)
            q.kmeans(torch.cat(q.collect), iters=25, gen=gen); q.collect = None
            q.bypass = False
        S["delta_bits_feed_forward_only_sequential_calibration"] = bits(model) - dense_bits
        ll.fit_prototypes(model, model.lm.hidden, cb, n_keep=60000, iters=25, sequential=True)
        S["delta_bits_everything_sequential_calibration"] = run(set(names))
        R["settings"][f"C{C}_Ch{Ch}"] = S
        R["seconds"] = time.time() - t0
        json.dump(R, open(out_path, "w"), indent=1)
        print(f"C={C} Ch={Ch}", "dense", round(dense_bits, 4), {k: round(v, 4) for k, v in S["delta_bits_groups"].items()},
              "seq ff", round(S["delta_bits_feed_forward_only_sequential_calibration"], 4),
              "seq all", round(S["delta_bits_everything_sequential_calibration"], 4), round(time.time() - t0), "s", flush=True)
