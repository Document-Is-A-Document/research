"""q9p: where in the continuation do the samples lose plausibility? (worker q9; explanatory measurement)

Every continuation is scored by TinyStories-28M exactly as in q9d (canonical text converted to the published form,
GPT-2 tokens, context = the story so far), but the bits are kept per token, so that two questions can be answered:
 1. position curve: mean bits per GPT-2 token of the continuation in bins of 25 tokens (0-24, 25-49, ..., 125-149);
 2. the window slide of our models: our models see at most 128 of their own tokens; when separator + prompt +
    continuation reach 128 tokens the oldest 64 are dropped, i.e. the prompt and the start of the story leave the
    context after 127 - (prompt tokens) new tokens (about 114). For every sample that is long enough, the bits per
    token in the 20 GPT-2 tokens before that point are compared with the 20 tokens after it. The published models
    keep the whole story in context; their samples (and the reference continuations) are cut at the SAME text
    position (computed from our tokenizer) and serve as the control for an ordinary position effect.
Out: results/q9_position_<SCORER>.json (per source and prompt group), results/q9_position_<SCORER>_per_sample.jsonl
  python experiments/q9p_position.py [scorer=28M] [samples=results/q9_samples.jsonl]
"""
import json, os, sys, time
import numpy as np
import torch
from tokenizers import Tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from q9h_dense_layout_check import score_texts  # noqa: E402
from q9_common import MODELS, TEMPS, canon, load_prompts, published_form  # noqa: E402

BIN, NBINS, WIN, T_WINDOW, B = 25, 6, 20, 128, 2000


def published_with_map(s):
    """published_form(s) and, for every character of it, the index of the character of s it comes from."""
    out, cmap = [], []
    for i, ch in enumerate(s):
        piece = published_form(ch)
        out.append(piece); cmap.extend([i] * len(piece))
    pub = "".join(out)
    assert pub == published_form(s)
    return pub, cmap


def ci(x):
    return [float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5))]


if __name__ == "__main__":
    A = dict(scorer="28M", samples="results/q9_samples.jsonl")
    for kv in sys.argv[1:]:
        k, v = kv.split("=", 1); A[k] = v
    torch.set_num_threads(1)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    cache = os.path.join(ROOT, "models", "hf")
    tok = AutoTokenizer.from_pretrained("EleutherAI/gpt-neo-125M", cache_dir=cache)
    model = AutoModelForCausalLM.from_pretrained(f"roneneldan/TinyStories-{A['scorer']}", cache_dir=cache).eval()
    bpe = Tokenizer.from_file(os.path.join(ROOT, "data", "tok", "ts_bpe8k_tokenizer.json"))
    P = load_prompts("prompts")
    flags = {r["prompt_id"]: r for r in json.load(open(os.path.join(ROOT, "results", "q9_prompt_flags.json")))["prompts"]}
    rows = [json.loads(l) for l in open(os.path.join(ROOT, A["samples"]))]
    t0 = time.time()
    ids_list, meta = [], []
    for r in rows:
        prompt = P[r["prompt_id"]]["prompt"]
        cont = canon(r["text"])
        pub, cmap = published_with_map(prompt + cont)
        enc = tok(pub, add_special_tokens=False, return_offsets_mapping=True)
        ids, offs = enc["input_ids"], enc["offset_mapping"]
        k = next((j for j, (s, e) in enumerate(offs) if e > len(prompt)), len(ids))      # first continuation token
        e8 = bpe.encode(prompt + cont, add_special_tokens=False)
        k8 = next((j for j, (s, _) in enumerate(e8.offsets) if s >= len(prompt)), len(e8.ids))
        g = T_WINDOW - 1 - k8                               # index of the first continuation token generated after the slide
        slide_char = e8.offsets[k8 + g][0] if k8 + g < len(e8.ids) else None             # in the canonical text
        slide_tok = None
        if slide_char is not None:
            slide_tok = next((j for j in range(k, len(ids)) if cmap[offs[j][0]] >= slide_char), None)
        ids_list.append(ids); meta.append((k, len(ids), slide_tok))
    bits = score_texts(model, ids_list)
    per = []
    for r, b, (k, n, st) in zip(rows, bits, meta):
        cb = b[k - 1:n - 1]                                 # bits of the continuation tokens
        e = {"model": r["model"], "temperature": r["temperature"], "prompt_id": r["prompt_id"], "tokens": int(len(cb)),
             "bin_bits": [float(cb[i * BIN:(i + 1) * BIN].sum()) for i in range(NBINS)],
             "bin_tokens": [int(len(cb[i * BIN:(i + 1) * BIN])) for i in range(NBINS)], "slide_token": None}
        if st is not None and st - k >= WIN and n - st >= WIN:
            s = st - k
            e.update(slide_token=int(s), before_bits=float(cb[s - WIN:s].sum()), after_bits=float(cb[s:s + WIN].sum()))
        per.append(e)
    with open(os.path.join(ROOT, "results", f"q9_position_{A['scorer']}_per_sample.jsonl"), "w") as f:
        for e in per:
            f.write(json.dumps(e) + "\n")
    groups = {"all": lambda f: True, "clean": lambda f: f["dup"] == 0, "memorised": lambda f: f["dup"] == 1}
    srcs = [(m, t) for t in TEMPS for m in MODELS] + [("human", None)]
    OUT = {"scorer": f"roneneldan/TinyStories-{A['scorer']}", "bin_gpt2_tokens": BIN, "window_before_after_slide_gpt2_tokens": WIN,
           "note": "bits per GPT-2 token of the continuation under the scorer; slide = the text position at which a 128-token "
                   "window of our 8k-BPE models drops the prompt (our models: where it happened; other sources: control)",
           "machine": "cloud CPU child container (4 vCPU, 15 GB, no GPU), not target hardware", "groups": {}}
    rng = np.random.default_rng(0)
    for gname, pred in groups.items():
        pids = sorted(p for p in P if pred(flags[p]))
        ix = {p: i for i, p in enumerate(pids)}
        boot = rng.integers(0, len(pids), (B, len(pids)))
        G = {"prompts": len(pids), "sources": {}}
        for (m, t) in srcs:
            bb, bt = np.zeros((len(pids), NBINS)), np.zeros((len(pids), NBINS))
            sb, sa, sn = np.zeros(len(pids)), np.zeros(len(pids)), np.zeros(len(pids))
            for e in per:
                if e["model"] == m and e["temperature"] == t and e["prompt_id"] in ix:
                    i = ix[e["prompt_id"]]
                    bb[i], bt[i] = e["bin_bits"], e["bin_tokens"]
                    if e["slide_token"] is not None:
                        sb[i], sa[i], sn[i] = e["before_bits"], e["after_bits"], 1
            S = {"bits_per_token_by_bin": [float(bb[:, j].sum() / max(bt[:, j].sum(), 1)) for j in range(NBINS)],
                 "bits_per_token_by_bin_ci95": [ci(bb[boot, j].sum(1) / np.maximum(bt[boot, j].sum(1), 1)) for j in range(NBINS)],
                 "tokens_by_bin": [int(x) for x in bt.sum(0)], "samples_reaching_the_slide": int(sn.sum())}
            if sn.sum() >= 5:
                nb = np.maximum(sn[boot].sum(1), 1) * WIN
                S.update(bits_per_token_20_before_slide=float(sb.sum() / (sn.sum() * WIN)),
                         bits_per_token_20_after_slide=float(sa.sum() / (sn.sum() * WIN)),
                         after_minus_before=float((sa.sum() - sb.sum()) / (sn.sum() * WIN)),
                         after_minus_before_ci95=ci((sa[boot].sum(1) - sb[boot].sum(1)) / nb))
            G["sources"][f"{m}|{t}"] = S
        OUT["groups"][gname] = G
    OUT["seconds"] = round(time.time() - t0, 1)
    json.dump(OUT, open(os.path.join(ROOT, "results", f"q9_position_{A['scorer']}.json"), "w"), indent=1)
    for gname in ("clean",):
        print("---", gname)
        for k, S in OUT["groups"][gname]["sources"].items():
            print(f"{k:22s} " + " ".join(f"{x:.2f}" for x in S["bits_per_token_by_bin"]) +
                  (f"   slide: before {S['bits_per_token_20_before_slide']:.2f} after {S['bits_per_token_20_after_slide']:.2f} "
                   f"diff {S['after_minus_before']:+.2f} [{S['after_minus_before_ci95'][0]:+.2f}, {S['after_minus_before_ci95'][1]:+.2f}] "
                   f"n={S['samples_reaching_the_slide']}" if "after_minus_before" in S else ""))
