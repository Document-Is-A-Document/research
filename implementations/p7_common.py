"""Shared helpers for task p7 (the tiny two-level model as a free draft model for the published TinyStories models).

Token spaces
  GPT-2 ids      what the published targets read and write (50,257 ids; EOT = 50256 = "<|endoftext|>", NL = 198 = "\\n")
  compact ids    experiments/06h_tinystories_gpt2tok.py: ids of the GPT-2 tokens that occur in TinyStories-train.txt,
                 0 = SEP (= EOT), 1 = UNK, 2.. by descending train frequency (data/tok/ts_gpt2c_map.npy)
  tiny ids       compact ids cut to the VT most frequent (ids >= VT become UNK = 1); the tiny drafter's vocabulary
Layout
  target (raw file layout, measured by w7):  EOT NL story NL EOT NL story ...
  compact stream (06h):                      story SEP story SEP ...          (the NL around the separator are dropped)
  So a drafter that proposes SEP is proposing "NL EOT" in the target's layout: end_adapter() makes that substitution.
Prompt sets: stories of TinyStories-valid.txt AFTER worker w7's evaluation set (its first 1,891 stories), each with at
least PROMPT GPT-2 tokens: "test" = the first 300 of them, "dev" = the next 300 (used only to choose policy parameters),
"extra" = 200 further prompts from clean stories (see _extra_clean_prompts; added after the contamination notice).
"""
import json, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EOT, NL = 50256, 198
PROMPT, MAX_NEW = 16, 128
W7_EVAL_STORIES = 1891
N_SET = 300
SEPTXT = "<|endoftext|>"
TARGETS = ("28M", "8M", "3M")


def gpt2_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained("EleutherAI/gpt-neo-125M", cache_dir=os.path.join(ROOT, "models", "hf"))


def load_target(name):
    from transformers import AutoModelForCausalLM
    return AutoModelForCausalLM.from_pretrained(f"roneneldan/TinyStories-{name}", cache_dir=os.path.join(ROOT, "models", "hf")).eval()


def valid_stories():
    """stripped, non-empty stories of the validation file, in file order (same splitting as 06a)."""
    txt = open(os.path.join(ROOT, "data", "tinystories", "TinyStories-valid.txt"), encoding="utf-8", errors="replace").read()
    return [s.strip() for s in txt.split(SEPTXT) if s.strip()]


def prompt_sets(tok=None):
    """{'test': [...], 'dev': [...]}, each a list of dicts {story: index in the validation file, prompt: 16 GPT-2 ids,
    human: the GPT-2 ids of the rest of the story}. Cached in data/p7/prompt_sets.json."""
    p = os.path.join(ROOT, "data", "p7", "prompt_sets.json")
    if os.path.exists(p):
        sets = json.load(open(p))
        fl = os.path.join(ROOT, "results", "p7_prompt_flags.json")
        if "extra" not in sets and os.path.exists(fl):
            sets["extra"] = _extra_clean_prompts(json.load(open(fl)), tok or gpt2_tokenizer())
            json.dump(sets, open(p, "w"))
        return sets
    tok = tok or gpt2_tokenizer()
    st = valid_stories()
    w7 = json.load(open(os.path.join(ROOT, "data", "tinystories", "eval_stories.json")))
    assert st[:len(w7)] == w7 and len(w7) == W7_EVAL_STORIES, "w7's evaluation set is not the first 1,891 validation stories"
    items = []
    for i in range(W7_EVAL_STORIES, len(st)):
        ids = tok(st[i], add_special_tokens=False)["input_ids"]
        if len(ids) >= PROMPT:
            items.append({"story": i, "prompt": ids[:PROMPT], "human": ids[PROMPT:]})
        if len(items) == 2 * N_SET:
            break
    sets = {"test": items[:N_SET], "dev": items[N_SET:]}
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(sets, open(p, "w"))
    return sets


EXTRA_START, EXTRA_PER_RUN, EXTRA_N = 2491, 50, 200


def _extra_clean_prompts(flags, tok):
    """Set "extra": 200 more prompts from CLEAN validation stories (not verbatim in the raw train file), added after the
    contamination notice because only 100 of the 300 test prompts are clean. Rule: walk the validation file from story
    2,491 (the first story after the dev set); in every maximal run of consecutive clean stories take the first 50 with
    at least 16 tokens; stop at 200. (The file consists of blocks of clean and of duplicated stories; taking 50 per
    block spreads the prompts over four blocks.)"""
    st = valid_stories()
    dup = dict(zip(flags["all_valid"]["index"], flags["all_valid"]["dup"]))
    items, taken, prev_clean = [], 0, False
    for i in range(EXTRA_START, max(dup) + 1):
        clean = dup[i] == 0
        if clean and not prev_clean:
            taken = 0
        prev_clean = clean
        if not clean or taken >= EXTRA_PER_RUN:
            continue
        ids = tok(st[i], add_special_tokens=False)["input_ids"]
        if len(ids) >= PROMPT:
            items.append({"story": i, "prompt": ids[:PROMPT], "human": ids[PROMPT:]})
            taken += 1
        if len(items) == EXTRA_N:
            break
    return items


# ---- compact / tiny token spaces ---------------------------------------------------------------------------------
def compact_maps():
    """(cmap: compact id -> GPT-2 id (cmap[1] = -1), inv: GPT-2 id -> compact id (unseen tokens -> 1))."""
    cmap = np.load(os.path.join(ROOT, "data", "tok", "ts_gpt2c_map.npy")).astype(np.int64)
    inv = np.full(50257, 1, dtype=np.int64)
    inv[cmap[2:]] = np.arange(2, len(cmap))
    inv[EOT] = 0
    return cmap, inv


def to_tiny(c, VT):
    """compact ids -> tiny ids (ids >= VT -> UNK)."""
    c = np.asarray(c, dtype=np.int64)
    return np.where(c < VT, c, 1)


def end_adapter(draft, nl_c):
    """A draft in compact ids that reaches SEP (0) becomes '... NL EOT' in the target's layout (and stops there)."""
    draft = [int(x) for x in draft]
    if 0 in draft:
        i = draft.index(0)
        if i > 0 and draft[i - 1] == nl_c:          # the drafter already wrote the NL itself
            return draft[:i + 1]
        return draft[:i] + [nl_c, 0]
    return draft


def bootstrap_ratio(num, den, n_boot=1000, seed=0):
    """95% bootstrap interval over prompts of sum(num) / sum(den)."""
    num, den = np.asarray(num, dtype=np.float64), np.asarray(den, dtype=np.float64)
    rng = np.random.default_rng(seed)
    ix = rng.integers(0, len(num), (n_boot, len(num)))
    r = num[ix].sum(1) / den[ix].sum(1)
    return [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]


def to_file_layout(doc, ended, nl_c, VT):
    """compact ids of prompt + target output in the TARGET's layout (paragraph break NL NL, a finished story ends with
    NL EOT, EOT = compact id 0) -> the file layout the tiny model is trained in (one NL, SEP = 0 right after the story);
    ids >= VT become UNK. The same mapping as p7_replay.Layout.to_D, plus the closing SEP."""
    out, pending = [], False
    n = len(doc)
    for i, c in enumerate(doc):
        c = int(c)
        if c == nl_c:
            if pending:
                pending = False
                continue
            if ended and i == n - 2:                 # the NL of the closing "NL EOT"
                continue
            out.append(c); pending = True
        elif c == 0:
            out.append(0)
        else:
            out.append(c if c < VT else 1); pending = False
    return out
