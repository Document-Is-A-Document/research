"""EXP-08b: where is the large model's advantage? Per-token comparison of the published TinyStories models on the
clean evaluation stories (inputs: data/gap/ts_<MODEL>.npz from 08a_gap_score.py; all models share the GPT-2
tokenisation, so every scored token is the same token for every model).

  python experiments/08b_gap_analysis.py            -> results/exp08b_gap_analysis.json

For each pair (small S, large B):
  1. concentration of the gap g_t = log2 P_B(x_t) - log2 P_S(x_t): share of tokens holding half / 80% / all of the net gap
  2. gating: bits/byte if B is used on a fraction f of the tokens and S elsewhere, tokens chosen by
       oracle (largest g: needs the answer, a ceiling), S's entropy, S's top-1 probability, random
     (per-token switching assumes both models have read the whole context; it measures how many of B's OUTPUTS are
      needed, not how much of B's computation)
  3. greedy agreement of S with B (top-1), B's choice inside S's top-k, by S confidence
  4. draft-and-verify proxy on teacher-forced text: tokens per B pass if S drafts k tokens (runs of agreement)
  5. the gap by position in the story and by token type
Hardware-independent. Teacher-forced on human-written (GPT-generated) stories, not on B's own greedy output.
"""
import json, math, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LN2 = math.log(2)
MODELS = [m for m in ("1M", "3M", "8M", "28M", "33M") if os.path.exists(os.path.join(ROOT, "data", "gap", f"ts_{m}.npz"))]
D = {m: dict(np.load(os.path.join(ROOT, "data", "gap", f"ts_{m}.npz"))) for m in MODELS}
tgt, story = D[MODELS[0]]["tgt"], D[MODELS[0]]["story"]
for m in MODELS:
    assert np.array_equal(D[m]["tgt"], tgt) and np.array_equal(D[m]["story"], story)
stories = json.load(open(os.path.join(ROOT, "data", "tinystories", "eval_stories.json")))
NBYTES = sum(len(s.encode("utf-8")) for s in stories)
N = len(tgt)
pos = np.zeros(N, dtype=np.int64)                      # index of the scored token inside its story (first scored token = 1)
start = np.r_[0, np.flatnonzero(np.diff(story)) + 1]
for a, b in zip(start, np.r_[start[1:], N]):
    pos[a:b] = np.arange(1, b - a + 1)
bits = {m: -D[m]["lp"].astype(np.float64) / LN2 for m in MODELS}
R = {"stories": len(stories), "utf8_bytes": NBYTES, "tokens_scored": int(N), "models": {}, "pairs": {}}
for m in MODELS:
    R["models"][m] = {"bits_per_byte": bits[m].sum() / NBYTES, "bits_per_token": bits[m].mean(),
                      "top1_acc": float((D[m]["top"][:, 0] == tgt).mean()), "mean_entropy_bits": float(D[m]["ent"].mean() / LN2)}

from transformers import AutoTokenizer  # noqa: E402
tok = AutoTokenizer.from_pretrained("EleutherAI/gpt-neo-125M", cache_dir=os.path.join(ROOT, "models", "hf"))
pieces = tok.convert_ids_to_tokens(list(range(tok.vocab_size)))
is_wordstart = np.array([p.startswith("Ġ") and len(p) > 1 and p[1].isalpha() for p in pieces])
is_cont = np.array([(not p.startswith("Ġ")) and len(p) > 0 and p[0].isalpha() for p in pieces])
is_cap = np.array([p.startswith("Ġ") and len(p) > 1 and p[1].isupper() for p in pieces])
ttype = np.where(is_cap[tgt], 0, np.where(is_wordstart[tgt], 1, np.where(is_cont[tgt], 2, 3)))
TNAMES = ["capitalised word start", "other word start", "word continuation", "punctuation / other"]
FR = [0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7]


def spec(agree, k):                                    # tokens per large-model pass, drafts of k tokens, per story
    passes = tokens = 0
    for a, b in zip(start, np.r_[start[1:], N]):
        ag = agree[a:b]; n = len(ag); t = 0
        while t < n:
            j = 0
            while j < k and t + j < n and ag[t + j]:
                j += 1
            t += j + 1; passes += 1; tokens += min(j + 1, n - (t - j - 1))
    return tokens / passes


def pair(S, B):
    bs, bb = bits[S], bits[B]
    g = bs - bb                                        # > 0: the large model is better on this token
    G = g.sum()
    o = np.argsort(-g); cg = np.cumsum(g[o])
    P = {"bits_per_byte_small": bs.sum() / NBYTES, "bits_per_byte_large": bb.sum() / NBYTES, "gap_bits_per_byte": G / NBYTES,
         "share_tokens_large_better": float((g > 0).mean()),
         "share_tokens_holding_half_of_net_gap": float((np.searchsorted(cg, 0.5 * G) + 1) / N),
         "share_tokens_holding_80pct_of_net_gap": float((np.searchsorted(cg, 0.8 * G) + 1) / N),
         "share_tokens_holding_all_of_net_gap": float((np.searchsorted(cg, G) + 1) / N),
         "oracle_best_mix_bits_per_byte": float(np.minimum(bs, bb).sum() / NBYTES)}
    ent = D[S]["ent"].astype(np.float64); p1 = D[S]["ptop"][:, 0].astype(np.float64)
    rng = np.random.default_rng(0)
    orders = {"oracle": o, "small_model_entropy": np.argsort(-ent, kind="stable"), "small_model_top1_prob": np.argsort(p1, kind="stable"),
              "random": rng.permutation(N)}
    P["gating"] = {}
    for name, od in orders.items():
        c = np.cumsum(g[od]); rows = {}
        for f in FR:
            n = int(round(f * N)); mix = (bs.sum() - c[n - 1]) / NBYTES
            rows[str(f)] = {"bits_per_byte": mix, "share_of_gap_closed": c[n - 1] / G}
        P["gating"][name] = rows
    # how many of the large model's outputs are needed to stay within x of it
    c = np.cumsum(g[orders["small_model_entropy"]])
    for x in (0.01, 0.02, 0.05):
        need = np.searchsorted(c, G - x * NBYTES) + 1
        P[f"entropy_gate_fraction_for_within_{x}_bits_per_byte_of_large"] = float(min(need, N) / N)
    tS, tB = D[S]["top"], D[B]["top"]
    agree = tS[:, 0] == tB[:, 0]
    P["greedy_agreement_top1"] = float(agree.mean())
    for k in (2, 4, 8):
        P[f"large_choice_in_small_top{k}"] = float((tS[:, :k] == tB[:, :1]).any(1).mean())
    P["agreement_by_small_top1_prob"] = {}
    for lo, hi in ((0, .3), (.3, .5), (.5, .7), (.7, .9), (.9, .99), (.99, 1.01)):
        mk = (p1 >= lo) & (p1 < hi)
        P["agreement_by_small_top1_prob"][f"{lo}-{hi}"] = {"share_of_tokens": float(mk.mean()), "agreement": float(agree[mk].mean()) if mk.any() else None,
                                                           "gap_bits_per_token": float(g[mk].mean()) if mk.any() else None,
                                                           "share_of_net_gap": float(g[mk].sum() / G) if mk.any() else None}
    P["tokens_per_large_pass_draft_k"] = {str(k): spec(agree, k) for k in (2, 4, 8, 16, 32)}
    for kk in (2, 4):
        P[f"tokens_per_large_pass_draft_16_if_large_choice_in_small_top{kk}_counts (tree ceiling)"] = spec((tS[:, :kk] == tB[:, :1]).any(1), 16)
    P["gap_by_position_in_story"] = {}
    for lo, hi in ((1, 8), (8, 32), (32, 96), (96, 192), (192, 10 ** 6)):
        mk = (pos >= lo) & (pos < hi)
        P["gap_by_position_in_story"][f"{lo}-{hi}"] = {"share_of_tokens": float(mk.mean()), "bits_per_token_small": float(bs[mk].mean()),
                                                      "bits_per_token_large": float(bb[mk].mean()), "gap_bits_per_token": float(g[mk].mean()),
                                                      "share_of_net_gap": float(g[mk].sum() / G)}
    P["gap_by_token_type"] = {}
    for i, nm in enumerate(TNAMES):
        mk = ttype == i
        P["gap_by_token_type"][nm] = {"share_of_tokens": float(mk.mean()), "bits_per_token_small": float(bs[mk].mean()),
                                      "bits_per_token_large": float(bb[mk].mean()), "gap_bits_per_token": float(g[mk].mean()),
                                      "share_of_net_gap": float(g[mk].sum() / G), "greedy_agreement": float(agree[mk].mean())}
    return P


for S, B in (("1M", "28M"), ("3M", "28M"), ("8M", "28M"), ("8M", "33M"), ("1M", "8M"), ("1M", "3M"), ("28M", "33M")):
    if S in D and B in D:
        R["pairs"][f"{S}->{B}"] = pair(S, B)
json.dump(R, open(os.path.join(ROOT, "results", "exp08b_gap_analysis.json"), "w"), indent=1)
for k, P in R["pairs"].items():
    print(f"\n== {k}: {P['bits_per_byte_small']:.4f} -> {P['bits_per_byte_large']:.4f} bits/byte; large better on {P['share_tokens_large_better']:.1%} of tokens;"
          f" half of the gap in {P['share_tokens_holding_half_of_net_gap']:.1%}, 80% in {P['share_tokens_holding_80pct_of_net_gap']:.1%}, all in {P['share_tokens_holding_all_of_net_gap']:.1%};"
          f" best per-token mix {P['oracle_best_mix_bits_per_byte']:.4f}")
    for name in ("oracle", "small_model_entropy", "small_model_top1_prob", "random"):
        print(f"  gate {name:22s}", " ".join(f"f={f}:{P['gating'][name][str(f)]['share_of_gap_closed']:.2f}" for f in FR))
    print("  entropy gate fraction for within 0.01/0.02/0.05 b/byte:", [round(P[f'entropy_gate_fraction_for_within_{x}_bits_per_byte_of_large'], 3) for x in (0.01, 0.02, 0.05)])
    print(f"  agreement {P['greedy_agreement_top1']:.3f}; in top2/4/8 {P['large_choice_in_small_top2']:.3f} {P['large_choice_in_small_top4']:.3f} {P['large_choice_in_small_top8']:.3f};"
          f" tokens/pass k=2..32 {[round(v, 2) for v in P['tokens_per_large_pass_draft_k'].values()]}")
    print("  by small top-1 prob:", {k2: (round(v['share_of_tokens'], 3), round(v['agreement'], 3), round(v['share_of_net_gap'], 3)) for k2, v in P['agreement_by_small_top1_prob'].items()})
    print("  by position:", {k2: (round(v['share_of_tokens'], 3), round(v['gap_bits_per_token'], 3)) for k2, v in P['gap_by_position_in_story'].items()})
    print("  by type:", {k2: (round(v['share_of_tokens'], 3), round(v['gap_bits_per_token'], 3), round(v['share_of_net_gap'], 3)) for k2, v in P['gap_by_token_type'].items()})
