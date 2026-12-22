"""q9a: the prompts of the sample-quality audit (worker q9).

200 story prompts = the first sentence of 200 validation stories OUTSIDE w7's evaluation set (the evaluation set is
the first 1,891 stories of TinyStories-valid.txt; candidates are stories 1,891 ..).
Rule for one story (fixed before any sample was drawn):
  * the prompt ends at the first full stop that ends a sentence: a "." that is not followed by another "." (so an
    ellipsis is cut after its last dot), that does not follow one of the abbreviations Mr Mrs Ms Dr St Jr, and that is
    followed by white space, the end of the story, or a closing quotation mark and then white space (the quotation
    mark then belongs to the prompt);
  * if the prompt has fewer than 8 tokens in either tokenizer (GPT-2 BPE of the published models, our 8,192-token
    BPE) it is extended to the next such full stop;
  * a story is eligible if such a prompt exists with at most MAX_PROMPT tokens (both tokenizers), the prompt's
    tokens are a prefix of the story's tokens in both tokenizers, the human continuation has at least MIN_CONT GPT-2
    tokens, and the story has no U+FFFD (undecodable bytes in the file).
200 of the eligible stories are drawn at random (seed SEED), 60 of those for blind grading (seed SEED+1), and 12
further eligible stories as debugging prompts that are never graded (seed SEED+2).
The human continuation is cut at 150 GPT-2 tokens, as the model continuations are cut at 150 of their own tokens.

Out: results/q9_prompts.json
  python experiments/q9a_prompts.py
"""
import json, os, sys
import numpy as np
from tokenizers import Tokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEP = "<|endoftext|>"
SEED, N_PROMPTS, N_GRADED, N_DEBUG = 20261222, 200, 60, 12
MIN_TOK, MAX_PROMPT, MIN_CONT, N_NEW = 8, 48, 30, 150
ABBR = ("Mr", "Mrs", "Ms", "Dr", "St", "Jr")
CLOSERS = "\"'\u201d\u2019"


def read_stories(path):
    txt = open(path, "r", encoding="utf-8", errors="replace").read()
    return [p for p in (q.strip() for q in txt.split(SEP)) if p]


def sentence_ends(s):
    """character offsets just after each sentence-ending full stop (see the module docstring)."""
    out = []
    for i, ch in enumerate(s):
        if ch != ".":
            continue
        if i + 1 < len(s) and s[i + 1] == ".":
            continue
        j = i - 1
        while j >= 0 and s[j].isalpha():
            j -= 1
        if s[j + 1:i] in ABBR:
            continue
        cut = i + 1
        if cut < len(s) and s[cut] in CLOSERS and (cut + 1 == len(s) or s[cut + 1].isspace()):
            cut += 1
        if cut == len(s) or s[cut].isspace():
            out.append(cut)
    return out


if __name__ == "__main__":
    from transformers import AutoTokenizer
    gpt2 = AutoTokenizer.from_pretrained("EleutherAI/gpt-neo-125M", cache_dir=os.path.join(ROOT, "models", "hf"))
    bpe = Tokenizer.from_file(os.path.join(ROOT, "data", "tok", "ts_bpe8k_tokenizer.json"))
    g_ids = lambda t: gpt2(t, add_special_tokens=False)["input_ids"]
    b_ids = lambda t: bpe.encode(t, add_special_tokens=False).ids
    stories = read_stories(os.path.join(ROOT, "data", "tinystories", "TinyStories-valid.txt"))
    ev = json.load(open(os.path.join(ROOT, "data", "tinystories", "eval_stories.json")))
    assert stories[:len(ev)] == ev, "the evaluation set is not the head of the validation file"
    why = {"no_sentence_end": 0, "prompt_too_long": 0, "not_a_token_prefix": 0, "continuation_too_short": 0, "undecodable": 0}
    elig = []
    for si in range(len(ev), len(stories)):
        s = stories[si]
        if "\ufffd" in s:
            why["undecodable"] += 1; continue
        ends = sentence_ends(s)
        if not ends:
            why["no_sentence_end"] += 1; continue
        sg, sb = g_ids(s), b_ids(s)
        cut = None
        for c in ends:
            pg, pb = g_ids(s[:c]), b_ids(s[:c])
            if len(pg) >= MIN_TOK and len(pb) >= MIN_TOK:
                cut = c
                break
        if cut is None:
            why["no_sentence_end"] += 1; continue
        if len(pg) > MAX_PROMPT or len(pb) > MAX_PROMPT:
            why["prompt_too_long"] += 1; continue
        if sg[:len(pg)] != pg or sb[:len(pb)] != pb:
            why["not_a_token_prefix"] += 1; continue
        if len(sg) - len(pg) < MIN_CONT or not s[cut:].strip():
            why["continuation_too_short"] += 1; continue
        n_h = min(len(sg) - len(pg), N_NEW)
        full = gpt2.decode(sg[:len(pg) + n_h], clean_up_tokenization_spaces=False)
        while not s.startswith(full):                   # the cut fell inside a multi-byte character: back off
            n_h -= 1
            full = gpt2.decode(sg[:len(pg) + n_h], clean_up_tokenization_spaces=False)
        assert full.startswith(s[:cut]) and n_h >= min(len(sg) - len(pg), N_NEW) - 3
        elig.append({"story_index": si, "prompt": s[:cut], "human_continuation": full[cut:].rstrip(),
                     "human_ended": len(sg) - len(pg) <= N_NEW, "human_tokens_gpt2_uncut": len(sg) - len(pg),
                     "human_tokens_gpt2": n_h,
                     "prompt_tokens_gpt2": len(pg), "prompt_tokens_bpe8k": len(pb)})
    rng = np.random.default_rng(SEED)
    pick = np.sort(rng.choice(len(elig), N_PROMPTS, replace=False))
    graded = set(np.random.default_rng(SEED + 1).choice(N_PROMPTS, N_GRADED, replace=False).tolist())
    rest = np.setdiff1d(np.arange(len(elig)), pick)
    dbg = np.sort(np.random.default_rng(SEED + 2).choice(rest, N_DEBUG, replace=False))
    prompts = []
    for pid, e in enumerate(pick):
        prompts.append(dict(prompt_id=pid, graded=pid in graded, **elig[int(e)]))
    out = {"source": "TinyStories-valid.txt, stories with index >= %d (outside w7's evaluation set)" % len(ev),
           "rule": __doc__.split("Rule for one story")[1].split("Out:")[0].strip(),
           "seed": SEED, "validation_stories": len(stories), "evaluation_stories": len(ev),
           "candidate_stories": len(stories) - len(ev), "eligible_stories": len(elig), "ineligible": why,
           "min_prompt_tokens": MIN_TOK, "max_prompt_tokens": MAX_PROMPT, "min_human_continuation_tokens": MIN_CONT,
           "max_new_tokens": N_NEW, "n_prompts": N_PROMPTS, "n_graded": N_GRADED,
           "prompt_tokens_gpt2_mean": float(np.mean([p["prompt_tokens_gpt2"] for p in prompts])),
           "prompt_tokens_bpe8k_mean": float(np.mean([p["prompt_tokens_bpe8k"] for p in prompts])),
           "prompts_extended_past_first_full_stop": int(sum(sentence_ends(p["prompt"])[0] != len(p["prompt"]) for p in prompts)),
           "human_ended_within_150": int(sum(p["human_ended"] for p in prompts)),
           "prompts": prompts,
           "debug_prompts": [dict(prompt_id=-1 - i, **elig[int(e)]) for i, e in enumerate(dbg)]}
    json.dump(out, open(os.path.join(ROOT, "results", "q9_prompts.json"), "w"), indent=1, ensure_ascii=False)
    print({k: v for k, v in out.items() if k not in ("prompts", "debug_prompts", "rule")})
