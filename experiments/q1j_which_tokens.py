"""Q1j (worker q1): which tokens does the gate send to the core? A description of one operating point of a curve.

  python experiments/q1j_which_tokens.py NAME GATE TARGET_FRACTION      e.g.  g_isEM mlptok 0.25
In : data/q1/<NAME>_eval.npz, data/q1/<NAME>_gates.npz, results/q1_curve_<NAME>.json (threshold of that point)
Out: results/q1_which_<NAME>_<GATE>_<FRACTION>.json
On the CLEAN evaluation stories: share of tokens sent to the core by the order of the longest matched count context,
by the cheap head's top probability, by position in the story, for the first token of a word / of a sentence, and
the current tokens with the highest and lowest share (tokens seen at least 300 times).
"""
import json, os, sys
import numpy as np
from tokenizers import Tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import gated_tools as gt  # noqa: E402
import tinystories_common as tc  # noqa: E402

NAME, GATE, FRAC = sys.argv[1], sys.argv[2], float(sys.argv[3])
SEP = tc.info()["sep_id"]
E = dict(np.load(os.path.join(ROOT, "data", "q1", f"{NAME}_eval.npz")))
curve = json.load(open(os.path.join(ROOT, "results", f"q1_curve_{NAME}.json")))
row = [r for r in curve["gates"][GATE] if abs(r["target_frac"] - FRAC) < 1e-9][0]
th = row["threshold_on_score"]
if GATE == "top":
    gate = gt.Gate("top", -th)
else:
    z = np.load(os.path.join(ROOT, "data", "q1", f"{NAME}_gates.npz"))
    net = {k: z[f"{GATE}__{k}"] for k in ("W1", "b1", "w2", "b2", "mu", "sd", "tokbias")}
    net["b2"] = float(net["b2"]); net["tokbias"] = None if net["tokbias"].size == 0 else net["tokbias"]
    gate = gt.Gate("net", th, net)
g = gate.decide(gate.scores(E))
clean = gt.eval_subsets(E, SEP)["clean"][0]
story = np.cumsum(E["x"] == SEP) - 1
start = np.r_[0, np.flatnonzero(E["x"] == SEP)[1:]] if False else None
pos_in_story = np.arange(len(story)) - np.maximum.accumulate(np.where(E["x"] == SEP, np.arange(len(story)), 0))
tk = Tokenizer.from_file(os.path.join(ROOT, "data", "tok", "ts_bpe8k_tokenizer.json"))
vocab = [tk.id_to_token(i) for i in range(tk.get_vocab_size())]
y, x = E["y"].astype(np.int64), E["x"].astype(np.int64)
word_start = np.array([v is not None and v.startswith("Ġ") for v in vocab])          # the PREDICTED token starts a new word
after_stop = np.array([v in (".", "!", "?", ".\"", "!\"", "?\"", "Ċ", "ĊĊ") for v in vocab])
sh = lambda m: {"share_of_tokens": float((m & clean).sum() / clean.sum()), "sent_to_core": float(g[m & clean].mean()) if (m & clean).any() else None,
                "mean_gain_of_core_bits": float(((E["lp"][m & clean, 1] - E["lp"][m & clean, 0]) / np.log(2)).mean()) if (m & clean).any() else None}
R = {"name": NAME, "gate": GATE, "target_frac": FRAC, "frac_full_clean": float(g[clean].mean()),
     "by_longest_matched_context_order": {str(k): sh(E["lev0"] == k) for k in range(4)},
     "by_cheap_top_probability": {f"{lo:.1f}-{hi:.1f}": sh((np.exp(E["lp1"][:, 0]) >= lo) & (np.exp(E["lp1"][:, 0]) < hi)) for lo, hi in zip(np.arange(0, 1, 0.1), np.arange(0.1, 1.05, 0.1))},
     "by_position_in_story": {f"{lo}-{hi}": sh((pos_in_story >= lo) & (pos_in_story < hi)) for lo, hi in ((0, 4), (4, 16), (16, 64), (64, 128), (128, 100000))},
     "current_token_ends_a_sentence": sh(after_stop[x]), "target_starts_a_word": sh(word_start[y]), "target_continues_a_word": sh(~word_start[y] & (y != SEP)),
     "target_in_shortlist": sh(E["in_sl"]), "target_not_in_shortlist": sh(~E["in_sl"])}
cnt = np.bincount(x[clean], minlength=len(vocab)); full = np.bincount(x[clean], weights=g[clean].astype(float), minlength=len(vocab))
ok = cnt >= 300
rate = np.where(ok, full / np.maximum(cnt, 1), np.nan)
order = np.argsort(rate[ok]); ids = np.flatnonzero(ok)[order]
fmt = lambda i: {"token": vocab[i], "count": int(cnt[i]), "sent_to_core": float(rate[i])}
R["current_tokens_most_often_sent_to_core"] = [fmt(i) for i in ids[::-1][:25]]
R["current_tokens_least_often_sent_to_core"] = [fmt(i) for i in ids[:25]]
json.dump(R, open(os.path.join(ROOT, "results", f"q1_which_{NAME}_{GATE}_{FRAC}.json"), "w"), indent=1, ensure_ascii=False)
for k in ("by_longest_matched_context_order", "by_cheap_top_probability", "by_position_in_story"):
    print(k, {kk: (round(v["share_of_tokens"], 3), None if v["sent_to_core"] is None else round(v["sent_to_core"], 3), None if v["mean_gain_of_core_bits"] is None else round(v["mean_gain_of_core_bits"], 3)) for kk, v in R[k].items()})
for k in ("current_token_ends_a_sentence", "target_starts_a_word", "target_continues_a_word", "target_in_shortlist", "target_not_in_shortlist"):
    print(k, {kk: round(v, 3) for kk, v in R[k].items()})
print("most:", [(d["token"], round(d["sent_to_core"], 2)) for d in R["current_tokens_most_often_sent_to_core"][:15]])
print("least:", [(d["token"], round(d["sent_to_core"], 2)) for d in R["current_tokens_least_often_sent_to_core"][:15]])
