"""Task x1: what the generated tokens are. Automatic checks of the test outputs of every workload (the quality of the
model's edits is NOT the subject of the task; this tells the reader what kind of text the tokens-per-pass numbers
were measured on). No model-written code is executed.

  code workloads   one fenced code block? does it parse (ast)? is it identical to the input file (no edit made)?
                   line similarity (difflib ratio) to the input file and to the dataset's reference answer; exact
                   match with the reference; share of output tokens that are in the longest common subsequence with
                   the input file ("copied share", tokens)
  wikifix          word-level similarity to the corrupted input and to the clean paragraph; share of the injected
                   errors that are gone = 1 - d(output, clean) / d(input, clean), d = word edit operations (difflib)
  all              outputs that end with EOS, outputs that hit 512 tokens, outputs in which some 16-token block occurs
                   4 times or more (a sign of a degenerate loop)

  python experiments/x1g_quality.py [model_name] [sample=3]
Out: results/x1_quality.json ; prints `sample` outputs per workload for reading.
"""
import ast, difflib, gzip, json, os, re, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
name = sys.argv[1] if len(sys.argv) > 1 and "=" not in sys.argv[1] else "Qwen2.5-Coder-0.5B-Instruct"
OPT = dict(sample="3")
OPT.update(dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a))
from transformers import AutoTokenizer  # noqa: E402
tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, "models", name))
P = json.load(open(os.path.join(ROOT, "data", "x1", "prompts.json")))["workloads"]
FENCE = re.compile(r"```(?:python|py)?\n(.*?)(?:```|\Z)", re.S)      # an output cut at 512 tokens has no closing fence


def parses(code):
    try:
        ast.parse(code)
        return True
    except Exception:
        return False


def ratio(a, b):
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def ndiff_ops(a, b):
    return sum(max(i2 - i1, j2 - j1) for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if tag != "equal")


def lcs_share(src, out):
    m = difflib.SequenceMatcher(None, src, out, autojunk=False)
    return sum(b.size for b in m.get_matching_blocks()) / max(1, len(out))


def repeated_block(g, n=16, times=4):
    """a block of n tokens that occurs at least `times` times: a sign of a degenerate loop"""
    seen = {}
    for i in range(len(g) - n + 1):
        t = tuple(g[i:i + n])
        seen[t] = seen.get(t, 0) + 1
        if seen[t] >= times:
            return True
    return False


R = {"model": name, "workloads": {}}
for w in ("canitedit", "hefix", "wikifix", "hesynth"):
    path = os.path.join(ROOT, "results", f"exp03_gen_{name}_x1-{w}.json.gz")
    if not os.path.exists(path):
        continue
    G = json.load(gzip.open(path, "rt"))
    rows, shown = [], 0
    for t in G["test"]:
        it = P[w]["test"][t["index"]]
        g = t["gen"]; ended = g[-1] == G["eos"]
        text = tok.decode(g[:-1] if ended else g)
        r = {"tokens": len(g), "ended_with_eos": ended, "hit_max_new": (not ended) and len(g) >= G["max_new"], "a_16_token_block_occurs_4_times": repeated_block(g)}
        if w in ("canitedit", "hefix", "hesynth"):
            blocks = FENCE.findall(text)
            code = blocks[0] if blocks else text
            r.update(one_fenced_block=len(blocks) == 1, has_fenced_block=len(blocks) >= 1, parses=parses(code),
                     text_outside_code_chars=max(0, len(text) - sum(len(b) for b in blocks) - 13 * len(blocks)),
                     line_similarity_to_reference=ratio(code.strip().splitlines(), it["ref"].strip().splitlines()),
                     exact_match_with_reference=code.strip() == it["ref"].strip())
            if w != "hesynth":
                src = it["user"].split("## File\n```python\n", 1)[1].rsplit("\n```\n\n## Instruction", 1)[0]
                r.update(identical_to_input=code.strip() == src.strip(),
                         line_similarity_to_input=ratio(code.strip().splitlines(), src.strip().splitlines()),
                         copied_share_of_output_tokens=lcs_share(tok(src, add_special_tokens=False)["input_ids"], g))
            else:
                fn = it["user"].split("`")[1].split("(")[0]
                r.update(defines_the_function=bool(re.search(r"def\s+" + re.escape(fn) + r"\s*\(", code)),
                         copied_share_of_output_tokens=lcs_share(t["prompt"], g))
        else:
            src = it["user"].split("\n\n", 1)[1]
            a, b, c = src.split(" "), text.strip().split(" "), it["ref"].split(" ")
            d_in, d_out = ndiff_ops(a, c), ndiff_ops(b, c)
            r.update(word_similarity_to_input=ratio(b, a), word_similarity_to_clean=ratio(b, c), identical_to_input=text.strip() == src.strip(),
                     exact_match_with_reference=text.strip() == it["ref"].strip(), word_edits_input_to_clean=d_in, word_edits_output_to_clean=d_out,
                     copied_share_of_output_tokens=lcs_share(tok(src, add_special_tokens=False)["input_ids"], g))
        rows.append(r)
        if shown < int(OPT["sample"]):
            shown += 1
            print("=" * 20, w, it["row"], {k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()})
            print(text[:1500])
    if not rows:
        continue
    S = {"prompts": len(rows)}
    for k in rows[0]:
        v = np.array([float(r[k]) for r in rows])
        S[k] = {"mean": float(v.mean()), "median": float(np.median(v))} if k in ("tokens", "text_outside_code_chars") or "similarity" in k or "share" in k or "word_edits" in k else int(v.sum())
    if w == "wikifix":
        S["share_of_injected_errors_gone"] = 1 - sum(r["word_edits_output_to_clean"] for r in rows) / sum(r["word_edits_input_to_clean"] for r in rows)
        S["outputs_closer_to_clean_than_input_was"] = int(sum(r["word_edits_output_to_clean"] < r["word_edits_input_to_clean"] for r in rows))
    R["workloads"][w] = S
    print(w, json.dumps(S)[:1500], flush=True)
json.dump(R, open(os.path.join(ROOT, "results", "x1_quality.json"), "w"), indent=1)
