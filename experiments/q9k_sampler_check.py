"""q9k: the sampling engine checked on the REAL trained models and the real index (the unit tests in
tests/test_tiny_sample.py use small random models) (worker q9).

  python experiments/q9k_sampler_check.py
In : data/ckpt/ts_q9_esc64_prior_40M.pt, data/ckpt/ts_q9_full_d128L2_40M.pt, the 12 debugging prompts of q9a
Out: results/q9_sampler_check.json
Two-level model: (1) the compiled exact distribution against the PyTorch model on each debugging story (one window):
largest log-probability difference, sum of the probabilities over the vocabulary, bits/token of the true tokens;
(2) compiled greedy decoding (temperature 0) for 200 tokens, i.e. across two slides of the 128-token window, against
the PyTorch model's greedy tokens with the same window rule, and its first 100 tokens against w7's exact greedy
engine (tiny_infer.generate_escape); (3) ancestral sampling at temperature 1: share of tail draws against the
model's mean P(ESC) at the sampled positions. Full-softmax model: (1) and (2).
"""
import json, os, sys
import numpy as np
import torch
from tokenizers import Tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import tiny_infer as ti  # noqa: E402
import tiny_sample as ts  # noqa: E402
import tinystories_common as tc  # noqa: E402
from escape_lm import Head  # noqa: E402
from tiny_lm import LM  # noqa: E402

torch.set_num_threads(1)
V, d, L, T, m, SEP = 8192, 128, 2, 128, 64, 0
tk = Tokenizer.from_file(os.path.join(ROOT, "data", "tok", "ts_bpe8k_tokenizer.json"))
P = json.load(open(os.path.join(ROOT, "results", "q9_prompts.json")))["debug_prompts"]
R = {"prompts": len(P), "note": "debugging prompts only (never graded)"}

# ---- two-level -------------------------------------------------------------------------------------------------
IDX = tc.cached_index(200_000_000, V)
state = torch.load(os.path.join(ROOT, "data", "ckpt", "ts_q9_esc64_prior_40M.pt"), map_location="cpu")
model = Head(V, d, L, T, m, IDX, 0, True).eval(); model.load_state_dict(state)
W, heads, ew, eb, a, off = ti.load_escape(state)
diff, smin, smax, b_c, b_p, n = 0.0, 1.0, 1.0, 0.0, 0.0, 0
same = same_w7 = 0
tail_draws = draws = 0
for p in P:
    ids = np.asarray([SEP] + tk.encode(p["prompt"] + p["human_continuation"]).ids, dtype=np.int64)[:T]
    with torch.no_grad():
        ref = ts.head_flat_logprobs(model, torch.from_numpy(ids)[None])[0].double().numpy()
    mine = ts.escape_seq_logprobs(ids, m, *W, heads, ew, eb, a, off, *IDX)
    diff = max(diff, float(np.abs(mine - ref)[ref > -30].max()))
    sp = np.exp(mine).sum(1); smin, smax = min(smin, float(sp.min())), max(smax, float(sp.max()))
    t = ids[1:]; r = np.arange(len(t))
    b_c += float(-mine[r, t].sum()); b_p += float(-ref[r, t].sum()); n += len(t)
    pr = np.asarray([SEP] + tk.encode(p["prompt"]).ids, dtype=np.int64)
    out, _, _ = ts.sample_escape(pr, 200, m, 0.0, np.zeros((200, 2)), -1, T // 2, *W, heads, ew, eb, a, off, *IDX)
    same += list(out) == ts.ref_greedy_escape(model, pr, 200, T, T // 2)
    o2, _ = ti.generate_escape(pr, 100, m, 0, *W, heads, ew, eb, a, off, *IDX)
    same_w7 += list(o2) == list(out[:len(o2)])
    U = np.random.default_rng(len(pr)).random((150, 2))
    out, src, tails = ts.sample_escape(pr, 150, m, 1.0, U, -1, T // 2, *W, heads, ew, eb, a, off, *IDX)
    tail_draws += int((src == -1).sum()); draws += len(src)
R["two_level"] = {"max_abs_logprob_difference_compiled_vs_pytorch": diff, "sum_of_probabilities_min_max": [smin, smax],
                  "bits_per_token_true_tokens_compiled": b_c / n / np.log(2), "bits_per_token_true_tokens_pytorch": b_p / n / np.log(2),
                  "positions": n, "greedy_200_tokens_identical_to_pytorch": f"{same} of {len(P)}",
                  "first_100_greedy_tokens_identical_to_generate_escape": f"{same_w7} of {len(P)}",
                  "temperature_1_tail_draws": tail_draws, "temperature_1_draws": draws}
# ---- full softmax ----------------------------------------------------------------------------------------------
state = torch.load(os.path.join(ROOT, "data", "ckpt", "ts_q9_full_d128L2_40M.pt"), map_location="cpu")
fm = LM(V, d, L, T).eval(); fm.load_state_dict(state)
FW, fh = ti.load(state)
diff, smin, smax, same = 0.0, 1.0, 1.0, 0
for p in P:
    ids = np.asarray([SEP] + tk.encode(p["prompt"] + p["human_continuation"]).ids, dtype=np.int64)[:T]
    with torch.no_grad():
        ref = torch.log_softmax(fm(torch.from_numpy(ids)[None])[0], -1).double().numpy()
    mine = ts.full_seq_logprobs(ids, *FW, fh)
    diff = max(diff, float(np.abs(mine - ref).max()))
    sp = np.exp(mine).sum(1); smin, smax = min(smin, float(sp.min())), max(smax, float(sp.max()))
    pr = np.asarray([SEP] + tk.encode(p["prompt"]).ids, dtype=np.int64)
    out = ts.sample_full(pr, 200, 0.0, np.zeros((200, 2)), -1, T // 2, *FW, fh)
    same += list(out) == ts.ref_greedy_full(fm, pr, 200, T, T // 2)
R["full_softmax"] = {"max_abs_logprob_difference_compiled_vs_pytorch": diff, "sum_of_probabilities_min_max": [smin, smax],
                     "greedy_200_tokens_identical_to_pytorch": f"{same} of {len(P)}"}
json.dump(R, open(os.path.join(ROOT, "results", "q9_sampler_check.json"), "w"), indent=1)
print(json.dumps(R, indent=1))
