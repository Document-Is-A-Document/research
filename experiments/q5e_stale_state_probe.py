"""Task q5, a probe (no threads, not built into the decoder): could a predictor that sees CONTEXT beat the index order?

  python experiments/q5e_stale_state_probe.py NAME [windows=1500]
Out: results/q5_stale_state_probe_NAME.json

When a thread at position t has to guess the token after t, the final hidden state of an EARLIER position is known
(the last committed one), and so are the tokens since. Probe: a linear map, fitted by least squares on
teacher-forced windows of the GRADIENT split (not evaluation text),
    [h_final(t - lag), E[tok_(t-lag+1)], ..., E[tok_t], 1]  ->  h_final(t),          lag = 1, 2, 3,
then the model's own head on the predicted state ranks the 64 candidates of position t. Measured on the greedy
continuations of the timing protocol (200 distinct prompts x 100 tokens; prompt sets clean = headline, strict,
memorised as in q5a_hit_rates.py: evaluation stories that are / are not verbatim in the train file): how often the first / second guess is the model's
exact greedy token, against the index order. Cost if it were used (not measured in a decoder): a d x (lag+1)d
matrix-vector product plus 64 dot products per guess, i.e. as much as a quarter of a d=128 one-layer step.
"""
import json, os, sys, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tiny_infer as ti  # noqa: E402
import tiny_infer_fast as tf  # noqa: E402
import tinystories_common as tc  # noqa: E402

NAME = sys.argv[1]
NW = int(next((a.split("=")[1] for a in sys.argv[2:] if a.startswith("windows=")), 1500))
torch.set_num_threads(1)
meta = json.load(open(os.path.join(ROOT, "results", f"exp06_ts_{NAME}.json")))
W, heads, ew, eb, a, off = ti.load_escape(torch.load(os.path.join(ROOT, "data", "ckpt", f"ts_{NAME}.pt"), map_location="cpu"))
m = int(meta["args"]["m"])
ev = tc.load_eval().astype(np.int64)
IDX = tc.cached_index(int(meta["index_tokens"]), W[0].shape[0])
FW = tf.prepare(W); E = tf.prepare_index_escape(*IDX); SC = tf.prepare_screen(FW[0])
HD = (ew, np.float32(eb), np.float32(a), off)
emb = FW[0]; V, d = emb.shape
SEP = tc.info()["sep_id"]
_, grad = tc.load_train(int(meta["index_tokens"]), NW * 1900 + 200)
grad = grad.astype(np.int64)
LAGS = (1, 2, 3)
t0 = time.time()
Xs = {l: [] for l in LAGS}; Ys = {l: [] for l in LAGS}
for w in range(NW):
    seq = grad[w * 1900:w * 1900 + 116]
    H = tf.hidden_states_fast(seq, *FW, heads)             # H[t] = final state after token t
    for lag in LAGS:
        ts = np.arange(16, 115)
        feats = [H[ts - lag]] + [emb[seq[ts - j]] for j in range(lag)]
        Xs[lag].append(np.concatenate(feats + [np.ones((len(ts), 1), dtype=np.float32)], axis=1)); Ys[lag].append(H[ts])
R = {"name": NAME, "d": int(d), "L": int(W[4].shape[0]), "fit_windows": NW, "fit_positions": NW * 99, "lags": {},
     "note": "counts only (hardware-independent); linear least-squares probe, not a trained predictor and not in the decoder"}
Wm = {}
for lag in LAGS:
    X = np.concatenate(Xs[lag]).astype(np.float64); Y = np.concatenate(Ys[lag]).astype(np.float64)
    Wm[lag] = np.linalg.lstsq(X, Y, rcond=None)[0]
    res = Y - X @ Wm[lag]
    R["lags"][str(lag)] = {"inputs": int(X.shape[1]), "explained_variance_of_the_state_on_fit_data": float(1 - res.var() / Y.var())}
import spec_sim as ss  # noqa: E402
flags = json.load(open(os.path.join(ROOT, "results", "tinystories_eval_v1_flags.json")))
SETS, _, SET_INFO = ss.eval_story_sets(ev, SEP, flags, 16)
R["prompt_sets"] = SET_INFO
stamp = np.full(V, -1, dtype=np.int64)
cand = np.zeros(m, dtype=np.int64); feat = np.zeros(m, dtype=np.float32); lev = np.zeros(m, dtype=np.int64)
keys = ["index_order"] + [f"lag{l}" for l in LAGS] + ["true_state_head_only"]
sid = 0


def probe(starts):
    global sid
    hit = {k: 0 for k in keys}; hit2 = {k: 0 for k in keys}
    n = 0
    for s in starts:
        out = tf.generate_escape_fast(ev[s:s + 16], 100, m, 0, *FW, heads, *HD, *E, *SC)[0]
        H = tf.hidden_states_fast(out[:-1], *FW, heads)
        for t in range(15, len(out) - 1):
            sid += 1                                           # the short-list builder needs an id it has not seen
            tf._cands_fast(out, t, m, *E, stamp, sid, cand, feat, lev)
            prior = HD[2] * feat + off[lev]

            def top2(h):
                o = np.argsort(-(emb[cand] @ h + prior), kind="stable")[:2]
                return cand[o[0]], cand[o[1]]
            g = {"index_order": (cand[0], cand[1]), "true_state_head_only": top2(H[t])}
            for lag in LAGS:
                x = np.concatenate([H[t - lag]] + [emb[out[t - j]] for j in range(lag)] + [np.ones(1, dtype=np.float32)]).astype(np.float64)
                g[f"lag{lag}"] = top2((x @ Wm[lag]).astype(np.float32))
            n += 1
            for k, (g0, g1) in g.items():
                hit[k] += int(g0 == out[t + 1]); hit2[k] += int(g1 == out[t + 1])
    q = {k: hit[k] / n for k in keys}
    return {"sequences": len(starts), "positions": n, "first_guess_right": q, "second_guess_right": {k: hit2[k] / n for k in keys},
            "chain4_positions_per_cycle_if_independent": {
                "index_order": 1 + q["index_order"] + q["index_order"] ** 2 + q["index_order"] ** 3,
                "lag1_then_lag2_then_lag3": 1 + q["lag1"] + q["lag1"] * q["lag2"] + q["lag1"] * q["lag2"] * q["lag3"]}}


R["by_set"] = {k: probe(SETS[k][:200]) for k in ("clean", "strict", "memorised")}
R["headline_set"] = "clean"
R.update(R["by_set"]["clean"])
R["seconds"] = time.time() - t0
print(json.dumps({k: {x: v[x] for x in ("positions", "first_guess_right", "chain4_positions_per_cycle_if_independent")} for k, v in R["by_set"].items()}, indent=1))
json.dump(R, open(os.path.join(ROOT, "results", f"q5_stale_state_probe_{NAME}.json"), "w"), indent=1)
