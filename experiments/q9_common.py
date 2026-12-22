"""Shared helpers of the sample-quality audit (worker q9)."""
import json, os, re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# display / file order of the sources, and their labels in results/q9_samples.jsonl
MODELS = ["two_level_40M", "full_softmax_40M", "ts1M", "ts3M", "ts8M", "ts33M"]
NAMES = {"two_level_40M": "Ours, two-level (d=128, L=2, m=64, 40M tokens)", "full_softmax_40M": "Ours, full softmax (same core, 40M tokens)",
         "ts1M": "TinyStories-1M", "ts3M": "TinyStories-3M", "ts8M": "TinyStories-8M", "ts33M": "TinyStories-33M", "human": "Human continuation"}
TEMPS = [1.0, 0.7]


def canon(text):
    """Canonical layout of a continuation: every white-space run that contains a newline becomes a single newline
    (the published models write "\\n\\n" between paragraphs, the TinyStories .txt files and our models "\\n"),
    trailing white space removed. Leading white space is kept (it separates the continuation from the prompt)."""
    return re.sub(r"[ \t\r\f\v]*\n\s*", "\n", text).rstrip()


def load_prompts(which="prompts"):
    d = json.load(open(os.path.join(ROOT, "results", "q9_prompts.json")))
    return {p["prompt_id"]: p for p in d[which]}


def words(text):
    """lower-cased word tokens (letters, digits, apostrophes); punctuation dropped."""
    return re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text.lower())


def cells():
    """(model, temperature) pairs in display order; the human continuation has temperature None."""
    return [(m, t) for t in TEMPS for m in MODELS] + [("human", None)]
