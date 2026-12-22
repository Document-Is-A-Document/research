"""q9i: markdown tables of the sample-quality audit, generated from the results files so that no number in the
notes is typed by hand (worker q9).

  python experiments/q9i_tables.py            -> results/q9_tables.md
Reads whatever exists of: results/q9_measures.json, results/q9_grades_summary.json, results/q9_grades2_summary.json,
results/q9_grader_agreement.json, results/q9_measures_truncated.json, results/q9_layout_check_<M>.json,
results/exp06_ts_q9_*.json, results/exp06_summary.json (w7's reference numbers).
"""
import json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from q9_common import MODELS, NAMES, TEMPS, cells  # noqa: E402

R = os.path.join(ROOT, "results")


def load(name):
    p = os.path.join(R, name)
    return json.load(open(p)) if os.path.exists(p) else None


def mc(e, nd=2):
    """mean [ci] of a {"mean"/"value", "ci95"} entry."""
    if e is None:
        return "—"
    v = e.get("mean", e.get("value"))
    return f"{v:.{nd}f} [{e['ci95'][0]:.{nd}f}, {e['ci95'][1]:.{nd}f}]"


def pct(e, nd=0):
    v = e.get("mean", e.get("value"))
    return f"{100 * v:.{nd}f}% [{100 * e['ci95'][0]:.{nd}f}, {100 * e['ci95'][1]:.{nd}f}]"


def label(m, t):
    return NAMES.get(m, m) if t is None else f"{NAMES.get(m, m)}, T={t}"


out = []
w = out.append
meas, gr, gr2, agree = load("q9_measures.json"), load("q9_grades_summary.json"), load("q9_grades2_summary.json"), load("q9_grader_agreement.json")
trunc = load("q9_measures_truncated.json")
w7 = load("exp06_summary.json")

# ---- reference bits/byte -----------------------------------------------------------------------------------
ref = {}
for m in ("1M", "3M", "8M", "28M", "33M"):
    e = load(f"exp06_dense_{m}_eval.json")
    lc = load(f"q9_layout_check_{m}.json")
    ref[f"ts{m}"] = {"w7": e["bits_per_byte_excl_first_token"] if e else None,
                     "orig": lc["layouts"]["orig"]["bits_per_byte"] if lc else None,
                     "double": lc["layouts"]["double"]["bits_per_byte"] if lc else None}
ours = {"two_level_40M": load("exp06_ts_q9_esc64_prior_40M.json"), "full_softmax_40M": load("exp06_ts_q9_full_d128L2_40M.json")}
for k, e in ours.items():
    if e and "eval" in e:
        ref[k] = {"w7": None, "orig": e["eval"]["bits_per_byte_excl_first_token"], "double": None}

if any(v.get("double") is not None for v in ref.values()):
    w("### Table L. Paragraph layout and the published models' bits/byte (w7's evaluation set, w7's convention)\n")
    w("| Model | w7's table | re-scored here, layout of the .txt files (single newline) | models' own layout (blank line between paragraphs) | difference | bits per newline token: single / blank-line layout | bits of the first token after a break: single / blank-line |")
    w("|---|---|---|---|---|---|---|")
    for m in ("1M", "3M", "8M", "28M", "33M"):
        lc = load(f"q9_layout_check_{m}.json")
        if not lc:
            continue
        o, d = lc["layouts"]["orig"], lc["layouts"]["double"]
        w(f"| TinyStories-{m} | {ref['ts' + m]['w7']:.3f} | {o['bits_per_byte']:.4f} | {d['bits_per_byte']:.4f} | {o['bits_per_byte'] - d['bits_per_byte']:+.4f} | "
          f"{o['mean_bits_newline_token']:.2f} / {d['mean_bits_newline_token']:.2f} | {o['mean_bits_token_after_newline']:.2f} / {d['mean_bits_token_after_newline']:.2f} |")
    w("")

# ---- headline table -------------------------------------------------------------------------------------------
if meas:
    S = meas["sources"]
    w("### Table 1. Bits/byte next to what the samples look like\n")
    w("Bits/byte: on w7's evaluation set (published models: w7's table, and in their own paragraph layout from Table L; ours: this session's retrained models). "
      "Plausibility: bits/byte that TinyStories-28M assigns to the 200 sampled continuations (lower = more plausible to a strong model; pooled, 95% bootstrap interval). "
      "Grade: blind overall grade, mean of grammar, prompt consistency and plot coherence, 1-5, 60 prompts.\n")
    w("| Model | bits/byte (reference) | bits/byte (own layout) | plausibility T=1.0 | plausibility T=0.7 | blind grade T=1.0 | blind grade T=0.7 |")
    w("|---|---|---|---|---|---|---|")
    for m in MODELS:
        r = ref.get(m, {})
        b1 = f"{r['w7']:.3f}" if r.get("w7") is not None else (f"{r['orig']:.3f}" if r.get("orig") is not None else "—")
        b2 = f"{r['double']:.3f}" if r.get("double") is not None else ("same" if m in ours else "—")
        g = lambda t: mc(gr["sources"][f"{m}|{t}"]["overall"]) if gr else "pending"
        w(f"| {NAMES[m]} | {b1} | {b2} | {mc(S[f'{m}|1.0']['bits_per_byte_28M']['pooled'], 3)} | {mc(S[f'{m}|0.7']['bits_per_byte_28M']['pooled'], 3)} | {g(1.0)} | {g(0.7)} |")
    h = S["human|None"]
    w(f"| {NAMES['human']} (the validation story itself) | — | — | {mc(h['bits_per_byte_28M']['pooled'], 3)} | (same text) | {mc(gr['sources']['human|None']['overall']) if gr else 'pending'} | (same text) |")
    w("")

# ---- grades ---------------------------------------------------------------------------------------------------
for name, G in (("grader 1 (this session)", gr), ("grader 2 (fresh instances, rubric + one batch each)", gr2)):
    if not G:
        continue
    tag = "2" if G is gr else "2b"
    w(f"### Table {tag}. Blind grades, {name}: means with 95% bootstrap intervals over the 60 prompts\n")
    w("| Source | grammar | prompt consistency | plot coherence | overall | empty |")
    w("|---|---|---|---|---|---|")
    for m, t in cells():
        e = G["sources"][f"{m}|{t}"]
        w(f"| {label(m, t)} | {mc(e['G'])} | {mc(e['C'])} | {mc(e['P'])} | {mc(e['overall'])} | {e['empty_continuations']} |")
    w("")
    tag = "3" if G is gr else "3b"
    w(f"### Table {tag}. Two-level model against each other source, same prompt and temperature, {name}\n")
    w("Win = higher G + C + P. Win rate counts a tie as half. Difference = two-level minus the other, overall grade.\n")
    w("| Two-level vs | T | wins / ties / losses | win rate [95%] | sign test p | mean difference [95%] |")
    w("|---|---|---|---|---|---|")
    for k, e in G["two_level_vs"].items():
        m, t = k.split("|")
        w(f"| {NAMES[m]} | {t} | {e['wins']} / {e['ties']} / {e['losses']} | {e['win_rate_ties_half']:.2f} [{e['win_rate_ci95'][0]:.2f}, {e['win_rate_ci95'][1]:.2f}] | "
          f"{e['sign_test_p']:.3f} | {e['mean_difference_overall']:+.2f} [{e['mean_difference_overall_ci95'][0]:+.2f}, {e['mean_difference_overall_ci95'][1]:+.2f}] |")
    w("")
if agree:
    w("### Table 3c. Agreement between the two graders (780 items)\n")
    w("| Criterion | Pearson | Spearman | exact agreement | within one point | quadratic-weighted kappa | mean grader 1 | mean grader 2 |")
    w("|---|---|---|---|---|---|---|---|")
    for k, e in agree["criteria"].items():
        ex = f"{100 * e['exact_agreement']:.0f}%" if "exact_agreement" in e else "—"
        w1 = f"{100 * e['within_one']:.0f}%" if "within_one" in e else "—"
        kp = f"{e['quadratic_weighted_kappa']:.2f}" if "quadratic_weighted_kappa" in e else "—"
        w(f"| {k} | {e['pearson']:.2f} | {e['spearman']:.2f} | {ex} | {w1} | {kp} | {e['mean_grader1']:.2f} | {e['mean_grader2']:.2f} |")
    w(f"\nCorrelation of the 13 per-source mean grades between the graders: Pearson {agree['pearson_of_source_means']:.3f}, Spearman {agree['spearman_of_source_means']:.3f}.\n")


# ---- automatic measures -------------------------------------------------------------------------------------
def auto_tables(M, tag, title):
    S = M["sources"]
    keys = list(S)
    lab = lambda k: label(k.split("|")[0], None if k.endswith("|None") else float(k.split("|")[1]))
    w(f"### Table {tag}a. {title}: plausibility under strong published models (bits/byte of the continuations; 200 prompts)\n")
    w("| Source | under 28M, pooled [95%] | under 28M, mean of per-sample ratios | first 75 tokens (28M) | after token 75 (28M) | under 33M, pooled | bits charged for the ending (28M; mean / median over ended samples) |")
    w("|---|---|---|---|---|---|---|")
    for k in keys:
        a, b = S[k]["bits_per_byte_28M"], S[k].get("bits_per_byte_33M")
        eb = f"{a['end_bits_mean_over_ended']:.1f} / {a['end_bits_median_over_ended']:.1f}" if a["end_bits_mean_over_ended"] is not None else "—"
        w(f"| {lab(k)} | {mc(a['pooled'], 3)} | {mc(a['per_sample_mean'], 3)} | {a['pooled_first_75_gpt2_tokens']['value']:.3f} | {a['pooled_after_75_gpt2_tokens']['value']:.3f} | "
          f"{mc(b['pooled'], 3) if b else '—'} | {eb} |")
    w("")
    w(f"### Table {tag}b. {title}: diversity, loops, length\n")
    w("| Source | distinct-2 (per sample) | distinct-3 (per sample) | distinct-2 / -3 pooled | repeated 4-gram share | samples with a 4-gram 3 times (loop) | samples with any repeated 4-gram | own tokens before the end marker | ended within 150 | GPT-2 tokens | words |")
    w("|---|---|---|---|---|---|---|---|---|---|---|")
    for k in keys:
        s = S[k]
        w(f"| {lab(k)} | {mc(s['distinct2_per_sample'], 3)} | {mc(s['distinct3_per_sample'], 3)} | {s['distinct2_pooled']:.3f} / {s['distinct3_pooled']:.3f} | {mc(s['repeat4_per_sample'], 3)} | "
          f"{pct(s['frac_samples_4gram_loop_3x'])} | {pct(s['frac_samples_any_repeated_4gram'])} | {mc(s['own_tokens_before_end'], 1)} | {pct(s['frac_ended_within_limit'])} | "
          f"{s['gpt2_tokens']['mean']:.1f} | {s['words']['mean']:.1f} |")
    w("")
    orders = sorted(int(x[4:-11]) for x in S[keys[0]] if x.startswith("copy") and x.endswith("_per_sample"))
    w(f"### Table {tag}c. {title}: copying from the index (share of the continuation's n-grams of our 8,192-token BPE found verbatim in the first 200M train tokens; mean over samples) and non-words\n")
    w("| Source | " + " | ".join(f"n = {n}" for n in orders) + " | non-word rate (pooled) | samples with a non-word |")
    w("|---|" + "---|" * (len(orders) + 2))
    for k in keys:
        s = S[k]
        w(f"| {lab(k)} | " + " | ".join(mc(s[f"copy{n}_per_sample"], 3) if n == 4 else f"{s[f'copy{n}_per_sample']['mean']:.3f}" for n in orders) +
          f" | {100 * s['nonword_rate_pooled']['value']:.2f}% [{100 * s['nonword_rate_pooled']['ci95'][0]:.2f}, {100 * s['nonword_rate_pooled']['ci95'][1]:.2f}] | {pct(s['frac_samples_with_a_nonword'])} |")
    w("")
    for k in keys:
        if "two_level_token_sources" in S[k]:
            t = S[k]["two_level_token_sources"]
            w(f"Two-level sampler, {lab(k)}: {100 * t['context_3_tokens']:.1f}% of the sampled tokens were head candidates found under a 3-token context, "
              f"{100 * t['context_2_tokens']:.1f}% under 2 tokens, {100 * t['context_1_token']:.1f}% under 1 token, {100 * t['unigram_fill']:.2f}% unigram fill, "
              f"**{100 * t['tail_after_escape']:.1f}% from the tail** after ESCAPE ({t['sampled_tokens_incl_end_marker']} tokens; tail products per token {t['tail_products_per_token']:.3f}).\n")


if meas:
    auto_tables(meas, "4", "Automatic measures")
if trunc:
    auto_tables(trunc, "5", "Appendix, truncated samplers (not the models' own distributions)")
open(os.path.join(R, "q9_tables.md"), "w").write("\n".join(out) + "\n")
print("\n".join(out))
