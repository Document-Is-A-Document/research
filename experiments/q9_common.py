"""Shared helpers of the sample-quality audit (worker q9)."""
import json, os, re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# display / file order of the sources, and their labels in results/q9_samples.jsonl
MODELS = ["two_level_40M", "full_softmax_40M", "ts1M", "ts3M", "ts8M", "ts33M"]
NAMES = {"two_level_40M": "Ours, two-level (d=128, L=2, m=64, 40M tokens)", "full_softmax_40M": "Ours, full softmax (same core, 40M tokens)",
         "ts1M": "TinyStories-1M", "ts3M": "TinyStories-3M", "ts8M": "TinyStories-8M", "ts33M": "TinyStories-33M", "human": "Human continuation"}
TEMPS = [1.0, 0.7]


# The TinyStories dataset exists in two forms (found by worker q9, see results/worker_q9_notes.md):
#   .txt files (TinyStories-train.txt / -valid.txt; w7's evaluation set, our training stream, the audit's prompts and
#              reference continuations): one "\n" between paragraphs, typographic quotes as real Unicode characters;
#   parquet files (what datasets.load_dataset returns; the published models write this form): a blank line ("\n\n")
#              between paragraphs, and every non-ASCII character as cp1252 mojibake of its UTF-8 bytes, with the bytes
#              cp1252 leaves undefined dropped (so a right double quote, E2 80 9D, is the two characters "â€").
# Everything shown to a grader or measured on text uses the .txt form ("canonical"); text given to a published model
# for scoring is converted to the parquet form.
_CP1252_UNDEFINED = (0x81, 0x8d, 0x8f, 0x90, 0x9d)
_CP = {bytes([b]).decode("cp1252"): b for b in range(0x80, 0x100) if b not in _CP1252_UNDEFINED}


def demojibake(s):
    """parquet-form characters -> real Unicode: "â€" + third byte -> U+20xx, "â€" alone -> right double quote,
    "Ã" + byte -> U+00C0..U+00FF. Text without these sequences is returned unchanged."""
    if "\u00e2" not in s and "\u00c3" not in s:
        return s
    out, i = [], 0
    while i < len(s):
        c = s[i]
        if c == "\u00e2" and s[i + 1:i + 2] == "\u20ac":
            b3 = _CP.get(s[i + 2:i + 3])
            if b3 is not None and 0x80 <= b3 <= 0xBF:
                out.append(bytes([0xE2, 0x80, b3]).decode("utf-8")); i += 3
            else:
                out.append("\u201d"); i += 2
            continue
        if c == "\u00c3":
            b2 = _CP.get(s[i + 1:i + 2])
            if b2 is not None and 0x80 <= b2 <= 0xBF:
                out.append(bytes([0xC3, b2]).decode("utf-8")); i += 2
                continue
        out.append(c); i += 1
    return "".join(out)


def published_form(s):
    """canonical text -> the form of the dataset's parquet files (the published models' own form)."""
    out = []
    for ch in s:
        if ord(ch) < 128:
            out.append(ch)
        else:
            out.extend(bytes([b]).decode("cp1252") for b in ch.encode("utf-8") if b not in _CP1252_UNDEFINED)
    return "".join(out).replace("\n", "\n\n")


def canon(text):
    """Canonical form of a continuation, whatever its source: parquet-form mojibake turned back into the characters
    it stands for, every white-space run that contains a newline turned into a single newline, trailing white space
    removed. Leading white space is kept (it separates the continuation from the prompt)."""
    return re.sub(r"[ \t\r\f\v]*\n\s*", "\n", demojibake(text)).rstrip()


def load_prompts(which="prompts"):
    d = json.load(open(os.path.join(ROOT, "results", "q9_prompts.json")))
    return {p["prompt_id"]: p for p in d[which]}


def words(text):
    """lower-cased word tokens (letters, digits, apostrophes); punctuation dropped."""
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower().replace("\u2019", "'"))


def cells():
    """(model, temperature) pairs in display order; the human continuation has temperature None."""
    return [(m, t) for t in TEMPS for m in MODELS] + [("human", None)]
