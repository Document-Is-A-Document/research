"""q9i: markdown tables of the sample-quality audit, generated from the results files so that no table number in
the notes is typed by hand (worker q9).

  python experiments/q9i_tables.py            -> results/q9_tables.md, results/q9_clean_eval_summary.json
Prompt groups after the data-contamination notice (results/q9_prompt_flags.json): clean = the prompt's validation
story is not in the raw train file (headline); strict = clean and no train story shares its first 120 normalised
characters; memorised = the story is verbatim in the raw train file.
Reads: results/q9_prompt_flags.json, q9_clean_eval_*.json (q9n), q9_layout_check_<M>.json (q9h),
q9_grades_summary.json, q9_grades2_summary.json, q9_grader_agreement.json (q9g, q9j), q9_measures_groups.json,
q9_measures_truncated_groups.json (q9o), q9_memorisation.json, q9_memorisation_greedy.json (q9m),
q9_position_28M.json (q9p), q9_correlations.json (q9q), q9_grades_truncated_summary.json (q9r),
exp06_ts_q9_*.json (06d), exp06_dense_<M>_eval.json (w7). Sections whose inputs are missing are skipped.
"""
import json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from q9_common import MODELS, NAMES, TEMPS, cells  # noqa: E402

R = os.path.join(ROOT, "results")
DENSE = ("1M", "3M", "8M", "28M", "33M")
TINY = {"two_level_40M": "q9_esc64_prior_40M", "full_softmax_40M": "q9_full_d128L2_40M"}
SHORT = {"two_level_40M": "Ours, two-level", "full_softmax_40M": "Ours, full softmax", "ts1M": "TinyStories-1M", "ts3M": "TinyStories-3M",
         "ts8M": "TinyStories-8M", "ts28M": "TinyStories-28M", "ts33M": "TinyStories-33M", "human": "Reference continuation (the validation story)",
         "two_level_40M_headonly": "Ours, two-level, head-only sampler", "ts1M_top64": "TinyStories-1M, top-64", "ts3M_top64": "TinyStories-3M, top-64"}


def load(name):
    p = os.path.join(R, name)
    return json.load(open(p)) if os.path.exists(p) else None


def mc(e, nd=2):
    """mean [ci] of a {"mean"/"value", "ci95"} entry."""
    if e is None:
        return "-"
    v = e.get("mean", e.get("value"))
    return f"{v:.{nd}f} [{e['ci95'][0]:.{nd}f}, {e['ci95'][1]:.{nd}f}]"


def pct(e, nd=0):
    v = e.get("mean", e.get("value"))
    return f"{100 * v:.{nd}f}% [{100 * e['ci95'][0]:.{nd}f}, {100 * e['ci95'][1]:.{nd}f}]"


def label(k):
    m, t = k.split("|")
    return SHORT.get(m, m) if t == "None" else f"{SHORT.get(m, m)}, T={t}"


out = []
w = out.append
flags = load("q9_prompt_flags.json")
gr, gr2, agree = load("q9_grades_summary.json"), load("q9_grades2_summary.json"), load("q9_grader_agreement.json")
mg, mgt = load("q9_measures_groups.json"), load("q9_measures_truncated_groups.json")
mem, memg = load("q9_memorisation.json"), load("q9_memorisation_greedy.json")
ce = {k: load(f"q9_clean_eval_{v}.json") for k, v in TINY.items()}
ce.update({f"ts{m}": load(f"q9_clean_eval_ts{m}.json") for m in DENSE})
GROUPS_EVAL = ("all", "clean", "strict", "in_train", "in_train_copy_in_index", "in_train_no_copy_in_index")

# ---- Table 0: the prompt groups ---------------------------------------------------------------------------------
if flags:
    w("### Table 0. Stories that are verbatim in the raw train file (rule of 06a1 on main-io9rgj), and the prompt groups\n")
    w("| Set | stories / prompts | clean (not in train) | of which strict | in train (\"memorised\") | of which with a copy inside the index slice (train tokens 0-200M) |")
    w("|---|---|---|---|---|---|")
    for name, k in (("All validation stories", "validation_all"), ("w7's evaluation set (first 1,891 stories)", "evaluation_set_first_1891"),
                    ("Prompt candidates (the stories after the evaluation set)", "prompt_candidates_after_evaluation_set")):
        c = flags[k]
        extra = "-"
        if k == "evaluation_set_first_1891":
            f = flags["evaluation_set_flags"]
            extra = str(sum(a and b for a, b in zip(f["dup"], f["copy_whole_in_index"])))
        w(f"| {name} | {c['stories']:,} | {c['clean']:,} ({100 * c['clean'] / c['stories']:.1f}%) | {c['strict']:,} | {c['dup']:,} ({100 * c['dup'] / c['stories']:.1f}%) | {extra} |")
    for name, k in (("The 200 prompts of the audit", "prompts_200"), ("The 60 blind-graded prompts", "prompts_graded_60")):
        c = flags[k]
        w(f"| {name} | {c['prompts']} | {c['clean']} | {c['strict']} | {c['memorised']} | {c['memorised_with_a_copy_whole_in_index']} |")
    w(f"\nRaw train file: {flags['train_stories']:,} stories, of which {flags['train_stories_repeating_an_earlier_one']:,} repeat an earlier train story; "
      f"{flags['train_tokens']:,} tokens; the index slice holds {flags['train_stories_whole_in_index_slice']:,} whole stories.\n")

# ---- Table 2: bits/byte on the evaluation set by group ----------------------------------------------------------
have_ce = [k for k in list(TINY) + [f"ts{m}" for m in DENSE] if ce.get(k)]
if have_ce:
    def grp(k, layout="orig"):
        e = ce[k]
        return e["groups"] if "groups" in e else e["layouts"][layout]["groups"]

    def story_bits(k, layout="orig"):
        e = ce[k]
        return np.array(e["per_story_bits_tokens_2_on"] if "groups" in e else e["layouts"][layout]["per_story_bits_tokens_2_on"])

    w("### Table 2. Bits/byte on w7's evaluation set, split by whether the story is in the raw train file\n")
    w("Convention unchanged (bits of story tokens 2.. / UTF-8 bytes of the story text), restricted to the stories of each group. "
      "Published models: scored in the layout of the .txt files (single newline; w7's and p0's convention) and, second line, with a blank line "
      "between paragraphs, the layout they write themselves (bytes always those of the .txt layout).\n")
    w("| Model | all 1,891 stories (CONTAMINATED) | **clean** (1,289) | **strict** (1,133) | in train (602) | in train, copy in the index slice (502) | in train, no copy in the index slice (100) |")
    w("|---|---|---|---|---|---|---|")
    for k in have_ce:
        g = grp(k)
        w(f"| {SHORT[k]}" + (" (.txt layout)" if k.startswith("ts") else "") + " | " + " | ".join(
            (f"**{g[x]['bits_per_byte']:.4f}**" if x in ("clean", "strict") else f"{g[x]['bits_per_byte']:.4f}") for x in GROUPS_EVAL) + " |")
        if k.startswith("ts") and "double" in ce[k].get("layouts", {}):
            g = grp(k, "double")
            w(f"| {SHORT[k]} (blank-line layout) | " + " | ".join(f"{g[x]['bits_per_byte']:.4f}" for x in GROUPS_EVAL) + " |")
    w("")
    # paired differences with bootstrap over stories
    fl = flags["evaluation_set_flags"]
    nb = np.array(fl["bytes"], float)
    dup, near, inx = (np.array(fl[x], bool) for x in ("dup", "near", "copy_whole_in_index"))
    masks = {"clean": ~dup, "strict": ~dup & ~near, "in train, copy in the index slice": dup & inx, "in train, no copy in the index slice": dup & ~inx}
    rng = np.random.default_rng(0)
    pairs = [("two_level_40M", "full_softmax_40M", "orig"), ("two_level_40M", "ts1M", "orig"), ("two_level_40M", "ts1M", "double"),
             ("two_level_40M", "ts3M", "orig"), ("full_softmax_40M", "ts1M", "orig"), ("full_softmax_40M", "ts1M", "double")]
    pairs = [p for p in pairs if ce.get(p[0]) and ce.get(p[1]) and (p[2] == "orig" or p[2] in ce[p[1]].get("layouts", {}))]
    summ = {"note": "bits/byte differences (first minus second; negative = the first model needs fewer bits), paired over the "
                    "stories of each group, 95% bootstrap interval over stories (2,000 resamples)", "differences": {}}
    if pairs:
        w("Differences in bits/byte (first minus second; negative = the first needs fewer bits), 95% bootstrap interval over the stories of the group:\n")
        w("| Difference | " + " | ".join(masks) + " |")
        w("|---|" + "---|" * len(masks))
        for a, b, lay in pairs:
            xa, xb = story_bits(a), story_bits(b, lay)
            cellsx = []
            for gname, m in masks.items():
                idx = np.nonzero(m)[0]
                boot = idx[rng.integers(0, len(idx), (2000, len(idx)))]
                d = (xa[idx].sum() - xb[idx].sum()) / nb[idx].sum()
                db = (xa[boot].sum(1) - xb[boot].sum(1)) / nb[boot].sum(1)
                lo, hi = np.percentile(db, 2.5), np.percentile(db, 97.5)
                cellsx.append(f"{d:+.4f} [{lo:+.4f}, {hi:+.4f}]")
                summ["differences"].setdefault(f"{a} - {b} ({lay} layout)", {})[gname] = {"value": float(d), "ci95": [float(lo), float(hi)]}
            w(f"| {SHORT[a]} - {SHORT[b]}" + (" (blank-line layout)" if lay == "double" else "") + " | " + " | ".join(cellsx) + " |")
        w("")
    summ["bits_per_byte"] = {k: ({"groups": grp(k)} if not k.startswith("ts") else
                                 {lay: {"groups": v["groups"]} for lay, v in ce[k]["layouts"].items()}) for k in have_ce}
    json.dump(summ, open(os.path.join(R, "q9_clean_eval_summary.json"), "w"), indent=1)

# ---- Table L: layout ----------------------------------------------------------------------------------------------
lcs = {m: load(f"q9_layout_check_{m}.json") for m in DENSE}
if any(lcs.values()):
    w("### Table L. Paragraph layout and the published models' bits/byte (all 1,891 stories of w7's evaluation set, w7's convention)\n")
    w("| Model | w7's table | re-scored, .txt layout (single newline) | blank line between paragraphs | the dataset's parquet form | .txt minus blank-line | bits per newline token: .txt / blank-line | bits of the first token after a paragraph break: .txt / blank-line |")
    w("|---|---|---|---|---|---|---|---|")
    for m in DENSE:
        lc = lcs[m]
        if not lc:
            continue
        o, d, p = lc["layouts"]["orig"], lc["layouts"].get("double"), lc["layouts"].get("parquet")
        w(f"| TinyStories-{m} | {lc.get('w7_reference_bits_per_byte', float('nan')):.4f} | {o['bits_per_byte']:.4f} | {d['bits_per_byte']:.4f} | "
          f"{p['bits_per_byte']:.4f} | {o['bits_per_byte'] - d['bits_per_byte']:+.4f} | {o['mean_bits_newline_token']:.2f} / {d['mean_bits_newline_token']:.2f} | "
          f"{o['mean_bits_token_after_newline']:.2f} / {d['mean_bits_token_after_newline']:.2f} |")
    w("")

# ---- Table 1: bits/byte next to sample quality (clean data) -------------------------------------------------------
if gr and mg and have_ce:
    S = mg["groups"]["clean"]["sources"]
    G1, G2 = gr["groups"]["clean"]["sources"], (gr2["groups"]["clean"]["sources"] if gr2 else None)
    w("### Table 1. Bits/byte next to what the model generates (clean data only)\n")
    w(f"Bits/byte: clean / strict evaluation stories of Table 2 (.txt layout; in brackets the published models in their own blank-line layout, clean stories). "
      f"Grades: blind overall grade (mean of grammar, prompt consistency, plot coherence; 1-5), {gr['groups']['clean']['prompts']} graded prompts from clean stories, "
      f"grader 1 with 95% bootstrap interval, grader 2 after the slash. Plausibility: bits/byte that TinyStories-28M (the strongest published model on the clean stories, "
      f"and not one of the sampled models) assigns to the continuations of the {mg['groups']['clean']['prompts']} clean prompts (pooled; lower = more plausible).\n")
    w("| Model | bits/byte, clean | bits/byte, strict | blind grade, T=1.0 | blind grade, T=0.7 | plausibility of samples, T=1.0 | plausibility, T=0.7 | non-words, T=1.0 | samples with a 4-gram loop, T=0.7 |")
    w("|---|---|---|---|---|---|---|---|---|")
    for m in MODELS:
        if not ce.get(m):
            continue
        g = ce[m]["groups"] if "groups" in ce[m] else ce[m]["layouts"]["orig"]["groups"]
        b = f"{g['clean']['bits_per_byte']:.3f}"
        if m.startswith("ts") and "double" in ce[m]["layouts"]:
            b += f" ({ce[m]['layouts']['double']['groups']['clean']['bits_per_byte']:.3f})"
        gg = lambda t: mc(G1[f"{m}|{t}"]["overall"]) + (f" / {G2[f'{m}|{t}']['overall']['mean']:.2f}" if G2 else "")
        w(f"| {SHORT[m]} | {b} | {g['strict']['bits_per_byte']:.3f} | {gg(1.0)} | {gg(0.7)} | {mc(S[f'{m}|1.0']['bits_per_byte_28M']['pooled'], 3)} | "
          f"{mc(S[f'{m}|0.7']['bits_per_byte_28M']['pooled'], 3)} | {100 * S[f'{m}|1.0']['nonword_rate_pooled']['value']:.2f}% | {pct(S[f'{m}|0.7']['frac_samples_4gram_loop_3x'])} |")
    h = S["human|None"]
    w(f"| {SHORT['human']} | - | - | {mc(G1['human|None']['overall'])}" + (f" / {G2['human|None']['overall']['mean']:.2f}" if G2 else "") +
      f" | (same text) | {mc(h['bits_per_byte_28M']['pooled'], 3)} | (same text) | {100 * h['nonword_rate_pooled']['value']:.2f}% | {pct(h['frac_samples_4gram_loop_3x'])} |")
    w("")

# ---- Tables 3, 4: grades -------------------------------------------------------------------------------------------
GL = {"clean": "prompts from CLEAN stories (headline)", "strict": "prompts from strictly clean stories", "memorised": "prompts from stories that are in the train file (\"memorised\")",
      "all": "all graded prompts (clean and memorised mixed)"}


def gsum(G, g):
    return G if g == "all" else G["groups"].get(g)


if gr:
    for g in ("clean", "memorised"):
        for name, G in (("grader 1 (this session)", gr), ("grader 2 (fresh instances)", gr2)):
            O = gsum(G, g) if G else None
            if not O:
                continue
            w(f"### Table 3 ({g}, {name}). Blind grades, {GL[g]}: {O['prompts']} prompts, means with 95% bootstrap intervals over prompts\n")
            w("| Source | grammar | prompt consistency | plot coherence | overall | empty continuations |")
            w("|---|---|---|---|---|---|")
            for m, t in cells():
                e = O["sources"][f"{m}|{t}"]
                w(f"| {label(f'{m}|{t}')} | {mc(e['G'])} | {mc(e['C'])} | {mc(e['P'])} | {mc(e['overall'])} | {e['empty_continuations']} |")
            w("")
    w("### Table 3 (compact). Overall blind grade by prompt group, grader 1 / grader 2\n")
    gs = [g for g in ("clean", "strict", "memorised", "all") if gsum(gr, g)]
    w("| Source | " + " | ".join(f"{g} ({gsum(gr, g)['prompts']} prompts)" for g in gs) + " |")
    w("|---|" + "---|" * len(gs))
    for m, t in cells():
        k = f"{m}|{t}"
        w(f"| {label(k)} | " + " | ".join(f"{gsum(gr, g)['sources'][k]['overall']['mean']:.2f}" + (f" / {gsum(gr2, g)['sources'][k]['overall']['mean']:.2f}" if gr2 else "") for g in gs) + " |")
    w("")
    for g in ("clean", "memorised"):
        for name, G in (("grader 1", gr), ("grader 2", gr2)):
            O = gsum(G, g) if G else None
            if not O:
                continue
            w(f"### Table 4 ({g}, {name}). Two-level model against each other source, same prompt and temperature, {GL[g]} ({O['prompts']} prompts)\n")
            w("Win = higher G + C + P; a tie counts half in the win rate. Difference = two-level minus the other, overall grade (1-5). \"both\" pools the two temperatures (bootstrap over prompts).\n")
            w("| Two-level vs | T | wins / ties / losses | win rate [95%] | sign test p | mean difference [95%] |")
            w("|---|---|---|---|---|---|")
            for k, e in O["two_level_vs"].items():
                m, t = k.split("|")
                w(f"| {SHORT[m]} | {t} | {e['wins']} / {e['ties']} / {e['losses']} | {e['win_rate_ties_half']:.2f} [{e['win_rate_ci95'][0]:.2f}, {e['win_rate_ci95'][1]:.2f}] | "
                  f"{e['sign_test_p']:.3f} | {e['mean_difference_overall']:+.2f} [{e['mean_difference_overall_ci95'][0]:+.2f}, {e['mean_difference_overall_ci95'][1]:+.2f}] |")
            w("")
    w("### Table 4 (compact). Win rate of the two-level model against TinyStories-1M and -3M by prompt group (ties half; 95% bootstrap interval), grader 1 / grader 2\n")
    w("| Against | T | " + " | ".join(f"{g} ({gsum(gr, g)['prompts']})" for g in gs) + " |")
    w("|---|---|" + "---|" * len(gs))
    for m in ("ts1M", "ts3M", "full_softmax_40M"):
        for t in ("1.0", "0.7", "both"):
            row = []
            for g in gs:
                e = gsum(gr, g)["two_level_vs"][f"{m}|{t}"]
                s = f"{e['win_rate_ties_half']:.2f} [{e['win_rate_ci95'][0]:.2f}, {e['win_rate_ci95'][1]:.2f}]"
                if gr2:
                    e2 = gsum(gr2, g)["two_level_vs"][f"{m}|{t}"]
                    s += f" / {e2['win_rate_ties_half']:.2f} [{e2['win_rate_ci95'][0]:.2f}, {e2['win_rate_ci95'][1]:.2f}]"
                row.append(s)
            w(f"| {SHORT[m]} | {t} | " + " | ".join(row) + " |")
    w("")
if agree:
    w("### Table 5. Agreement between the two graders (780 items)\n")
    w("| Criterion | Pearson | Spearman | exact agreement | within one point | quadratic-weighted kappa | mean grader 1 | mean grader 2 |")
    w("|---|---|---|---|---|---|---|---|")
    for k, e in agree["criteria"].items():
        ex = f"{100 * e['exact_agreement']:.0f}%" if "exact_agreement" in e else "-"
        w1 = f"{100 * e['within_one']:.1f}%" if "within_one" in e else "-"
        kp = f"{e['quadratic_weighted_kappa']:.2f}" if "quadratic_weighted_kappa" in e else "-"
        w(f"| {k} | {e['pearson']:.2f} | {e['spearman']:.2f} | {ex} | {w1} | {kp} | {e['mean_grader1']:.2f} | {e['mean_grader2']:.2f} |")
    w(f"\nCorrelation of the 13 per-source mean grades between the graders: Pearson {agree['pearson_of_source_means']:.3f}, Spearman {agree['spearman_of_source_means']:.3f}.")
    if "by_batches" in agree:
        a, b = agree["by_batches"]["batches_01_11"], agree["by_batches"]["batches_12_15"]
        w(f"Batches 12-15 ({b['items']} items; neither grader could have seen the other's grades): exact agreement G {100 * b['G']['exact_agreement']:.0f}%, C {100 * b['C']['exact_agreement']:.0f}%, "
          f"P {100 * b['P']['exact_agreement']:.0f}%; kappa {b['G']['quadratic_weighted_kappa']:.2f} / {b['C']['quadratic_weighted_kappa']:.2f} / {b['P']['quadratic_weighted_kappa']:.2f}. "
          f"Batches 1-11 ({a['items']} items): {100 * a['G']['exact_agreement']:.0f}%, {100 * a['C']['exact_agreement']:.0f}%, {100 * a['P']['exact_agreement']:.0f}%; "
          f"kappa {a['G']['quadratic_weighted_kappa']:.2f} / {a['C']['quadratic_weighted_kappa']:.2f} / {a['P']['quadratic_weighted_kappa']:.2f}.")
    w("")


# ---- Table 6: automatic measures per group ------------------------------------------------------------------------
def auto_tables(M, g, tag, title):
    S = M["groups"][g]["sources"]
    keys = list(S)
    n = M["groups"][g]["prompts"]
    w(f"### Table {tag}a ({g}). {title}: plausibility under strong published models (bits/byte of the continuations; {n} prompts)\n")
    w("| Source | under 28M, pooled [95%] | under 28M, mean of per-sample ratios | first 75 tokens (28M) | after token 75 (28M) | under 33M, pooled | bits charged for the ending (28M; mean / median over ended samples) |")
    w("|---|---|---|---|---|---|---|")
    for k in keys:
        a, b = S[k]["bits_per_byte_28M"], S[k].get("bits_per_byte_33M")
        eb = f"{a['end_bits_mean_over_ended']:.1f} / {a['end_bits_median_over_ended']:.1f}" if a["end_bits_mean_over_ended"] is not None else "-"
        w(f"| {label(k)} | {mc(a['pooled'], 3)} | {mc(a['per_sample_mean'], 3)} | {a['pooled_first_75_gpt2_tokens']['value']:.3f} | {a['pooled_after_75_gpt2_tokens']['value']:.3f} | "
          f"{mc(b['pooled'], 3) if b else '-'} | {eb} |")
    w("")
    w(f"### Table {tag}b ({g}). {title}: diversity, loops, length ({n} prompts)\n")
    w("| Source | distinct-2 (per sample) | distinct-3 (per sample) | distinct-2 / -3 pooled | repeated 4-gram share | samples with a 4-gram 3 times (loop) | samples with any repeated 4-gram | own tokens before the end marker | ended within 150 tokens | GPT-2 tokens | words |")
    w("|---|---|---|---|---|---|---|---|---|---|---|")
    for k in keys:
        s = S[k]
        w(f"| {label(k)} | {mc(s['distinct2_per_sample'], 3)} | {mc(s['distinct3_per_sample'], 3)} | {s['distinct2_pooled']:.3f} / {s['distinct3_pooled']:.3f} | {mc(s['repeat4_per_sample'], 3)} | "
          f"{pct(s['frac_samples_4gram_loop_3x'])} | {pct(s['frac_samples_any_repeated_4gram'])} | {mc(s['own_tokens_before_end'], 1)} | {pct(s['frac_ended_within_limit'])} | "
          f"{s['gpt2_tokens']['mean']:.1f} | {s['words']['mean']:.1f} |")
    w("")
    orders = sorted(int(x[4:-11]) for x in S[keys[0]] if x.startswith("copy") and x.endswith("_per_sample"))
    w(f"### Table {tag}c ({g}). {title}: share of the continuation's n-grams (8,192-token BPE) found verbatim in the index slice (first 200M train tokens; mean over samples), and non-words ({n} prompts)\n")
    w("| Source | " + " | ".join(f"n = {o}" for o in orders) + " | non-word rate (pooled) | samples with a non-word |")
    w("|---|" + "---|" * (len(orders) + 2))
    for k in keys:
        s = S[k]
        w(f"| {label(k)} | " + " | ".join(mc(s[f"copy{o}_per_sample"], 3) if o in (4, 16) else f"{s[f'copy{o}_per_sample']['mean']:.3f}" for o in orders) +
          f" | {100 * s['nonword_rate_pooled']['value']:.2f}% [{100 * s['nonword_rate_pooled']['ci95'][0]:.2f}, {100 * s['nonword_rate_pooled']['ci95'][1]:.2f}] | {pct(s['frac_samples_with_a_nonword'])} |")
    w("")
    for k in keys:
        if "two_level_token_sources" in S[k]:
            t = S[k]["two_level_token_sources"]
            w(f"Two-level sampler, {label(k)}: {100 * t['context_3_tokens']:.1f}% of the sampled tokens were head candidates found under a 3-token context, "
              f"{100 * t['context_2_tokens']:.1f}% under 2 tokens, {100 * t['context_1_token']:.1f}% under 1 token, {100 * t['unigram_fill']:.2f}% unigram fill, "
              f"**{100 * t['tail_after_escape']:.1f}% from the tail** after ESCAPE ({t['sampled_tokens_incl_end_marker']} tokens; tail products per token {t['tail_products_per_token']:.3f}).\n")


if mg:
    auto_tables(mg, "clean", "6", "Automatic measures, prompts from CLEAN stories (headline)")
    auto_tables(mg, "memorised", "6", "Automatic measures, prompts from stories that are in the train file (\"memorised\")")


# ---- Table 6d / 8d: paired differences in plausibility ------------------------------------------------------------------
def paired_table(per_file, prs, tag, title):
    psf = os.path.join(R, per_file)
    if not (os.path.exists(psf) and flags):
        return
    per = [json.loads(l) for l in open(psf)]
    fl_p = {r["prompt_id"]: r for r in flags["prompts"]}
    w(f"### Table {tag}. {title}: bits/byte under TinyStories-28M, first source minus second, same prompts (pooled over the group; 95% bootstrap interval over prompts; negative = the first is more plausible)\n")
    grp_p = {"clean": lambda f: f["dup"] == 0, "memorised": lambda f: f["dup"] == 1}
    w("| Difference | T | " + " | ".join(f"{g} prompts" for g in grp_p) + " | clean, first 75 tokens | clean, after token 75 |")
    w("|---|---|" + "---|" * (len(grp_p) + 2))
    rngp = np.random.default_rng(0)
    for a_, b_ in prs:
        for t in TEMPS:
            cellsp = []
            for g, pred in list(grp_p.items()) + [("clean_f75", grp_p["clean"]), ("clean_a75", grp_p["clean"])]:
                pids = sorted({e["prompt_id"] for e in per if pred(fl_p[e["prompt_id"]])})
                ixp = {p_: i for i, p_ in enumerate(pids)}
                kb, kn = (("bits_first75_28M", "bytes_first75") if g == "clean_f75" else ("bits_after75_28M", "bytes_after75") if g == "clean_a75" else ("bits_28M", "bytes"))
                arr = {}
                for m_ in (a_, b_):
                    x = np.zeros((len(pids), 2))
                    for e in per:
                        if e["model"] == m_ and e["temperature"] == t and e["prompt_id"] in ixp:
                            x[ixp[e["prompt_id"]]] = [e[kb], e[kn]]
                    arr[m_] = x
                bootp = rngp.integers(0, len(pids), (2000, len(pids)))
                f_ = lambda x, idx=None: (x[:, 0].sum() / x[:, 1].sum()) if idx is None else (x[idx, 0].sum(1) / x[idx, 1].sum(1))
                d = f_(arr[a_]) - f_(arr[b_])
                db = f_(arr[a_], bootp) - f_(arr[b_], bootp)
                cellsp.append(f"{d:+.3f} [{np.percentile(db, 2.5):+.3f}, {np.percentile(db, 97.5):+.3f}]")
            w(f"| {SHORT[a_]} - {SHORT[b_]} | {t} | " + " | ".join(cellsp) + " |")
    w("")


paired_table("q9_measures_per_sample.jsonl",
             [("two_level_40M", "full_softmax_40M"), ("two_level_40M", "ts1M"), ("full_softmax_40M", "ts1M"), ("two_level_40M", "ts3M")],
             "6d", "Paired differences in plausibility")

# ---- Table 7: reproduction of training text -----------------------------------------------------------------------
def mem_table(M, title):
    gs = [g for g in ("clean", "memorised", "memorised_copy_in_index", "memorised_only_outside_index") if g in M["groups"]]
    for meas_name, head in (("overlap_train", "longest run of continuation tokens that occurs verbatim anywhere in the raw train stream"),
                            ("follow_train", "number of leading continuation tokens for which prompt + continuation is verbatim in the train stream"),
                            ("source_prefix", "number of leading continuation tokens equal to the prompt's own validation story")):
        w(f"### Table 7 ({title}; {meas_name}). {head}\n")
        w("Tokens of the 8,192-token BPE. Cell: mean [95% bootstrap interval over prompts]; median / 90th percentile / maximum; share of samples with at least 32 tokens.\n")
        w("| Source | " + " | ".join(f"{g} ({M['groups'][g]['prompts']} prompts)" for g in gs) + " |")
        w("|---|" + "---|" * len(gs))
        for k in M["groups"][gs[0]]["sources"]:
            row = []
            for g in gs:
                e = M["groups"][g]["sources"][k][meas_name]
                row.append(f"{e['mean']:.1f} [{e['mean_ci95'][0]:.1f}, {e['mean_ci95'][1]:.1f}]; {e['median']:.0f} / {e['p90']:.0f} / {e['max']}; {100 * e['fraction_ge_32']:.0f}%")
            w(f"| {label(k)} | " + " | ".join(row) + " |")
        w("")
    w(f"### Table 7 ({title}; index slice). The same inside the index slice only (train tokens 0-200M): mean longest overlap / mean follow length\n")
    w("| Source | " + " | ".join(f"{g}" for g in gs) + " |")
    w("|---|" + "---|" * len(gs))
    for k in M["groups"][gs[0]]["sources"]:
        w(f"| {label(k)} | " + " | ".join(f"{M['groups'][g]['sources'][k]['overlap_index']['mean']:.1f} / {M['groups'][g]['sources'][k]['follow_index']['mean']:.1f}" for g in gs) + " |")
    w("")


if mem:
    mem_table(mem, "sampled continuations")
if memg:
    mem_table(memg, "greedy continuations, temperature 0")

if mgt:
    auto_tables(mgt, "clean", "8", "Appendix, truncated samplers (NOT the models' own distributions), prompts from clean stories")
    paired_table("q9_measures_truncated_per_sample.jsonl", [("two_level_40M_headonly", "ts1M_top64"), ("two_level_40M_headonly", "ts3M_top64")],
                 "8d", "Appendix, truncated samplers, paired differences in plausibility")

# ---- Table 8e: blind grades of the truncated samplers (fresh instances only) ---------------------------------------
gt = load("q9_grades_truncated_summary.json")
if gt:
    for g in ("clean", "memorised"):
        O = gt["groups"][g]
        w(f"### Table 8e ({g}). Appendix, truncated samplers: blind grades by fresh model instances only (same rubric and procedure; separate batches from the audit proper), {O['prompts']} prompts\n")
        w("| Source | grammar | prompt consistency | plot coherence | overall | empty continuations |")
        w("|---|---|---|---|---|---|")
        for k, e in O["sources"].items():
            w(f"| {label(k)} | {mc(e['G'])} | {mc(e['C'])} | {mc(e['P'])} | {mc(e['overall'])} | {e['empty_continuations']} |")
        w("")
        w("| Head-only two-level sampler vs | T | wins / ties / losses | win rate [95%] | sign test p | mean difference [95%] |")
        w("|---|---|---|---|---|---|")
        for k, e in O["head_only_two_level_vs"].items():
            m, t = k.split("|")
            w(f"| {SHORT[m]} | {t} | {e['wins']} / {e['ties']} / {e['losses']} | {e['win_rate_ties_half']:.2f} [{e['win_rate_ci95'][0]:.2f}, {e['win_rate_ci95'][1]:.2f}] | "
              f"{e['sign_test_p']:.3f} | {e['mean_difference_overall']:+.2f} [{e['mean_difference_overall_ci95'][0]:+.2f}, {e['mean_difference_overall_ci95'][1]:+.2f}] |")
        w("")

# ---- Table 9: plausibility by position ----------------------------------------------------------------------------
pos = load("q9_position_28M.json")
if pos:
    for g in ("clean", "memorised"):
        G = pos["groups"][g]
        nb, bw = len(next(iter(G["sources"].values()))["bits_per_token_by_bin"]), pos["bin_gpt2_tokens"]
        w(f"### Table 9 ({g}). Where the samples lose plausibility: bits per GPT-2 token under TinyStories-28M by position in the continuation ({G['prompts']} prompts)\n")
        w("Last three columns: the 20 tokens before and after the text position at which our models' 128-token window drops the prompt "
          "(about 114 new tokens; our models: where it happened; the other sources: the same text position, as control), samples long enough only.\n")
        w("| Source | " + " | ".join(f"tokens {i * bw}-{(i + 1) * bw - 1}" for i in range(nb)) + " | 20 before the slide | 20 after | after minus before [95%] (samples) |")
        w("|---|" + "---|" * (nb + 3))
        for k, S in G["sources"].items():
            sl = (f"{S['bits_per_token_20_before_slide']:.2f} | {S['bits_per_token_20_after_slide']:.2f} | {S['after_minus_before']:+.2f} "
                  f"[{S['after_minus_before_ci95'][0]:+.2f}, {S['after_minus_before_ci95'][1]:+.2f}] ({S['samples_reaching_the_slide']})") if "after_minus_before" in S else "- | - | -"
            w(f"| {label(k)} | " + " | ".join(f"{x:.2f}" for x in S["bits_per_token_by_bin"]) + f" | {sl} |")
        w("")

# ---- Table 10: correlations -----------------------------------------------------------------------------------------
cor = load("q9_correlations.json")
if cor:
    w("### Table 10. Do the automatic plausibility measure and the blind grades agree? Spearman correlation between a sample's bits/byte under TinyStories-28M and its overall blind grade (graded model samples, 60 prompts)\n")
    ks = list(cor["graders"]["grader1"]["plausibility_vs_overall_grade"])
    w("| Samples | n | grader 1 | grader 2 |")
    w("|---|---|---|---|")
    for k in ks:
        e1, e2 = cor["graders"]["grader1"]["plausibility_vs_overall_grade"][k], cor["graders"]["grader2"]["plausibility_vs_overall_grade"][k]
        m = k.split(",")[0]
        w(f"| {SHORT.get(m, m)}{k[len(m):]} | {e1['n']} | {e1['spearman']:+.2f} | {e2['spearman']:+.2f} |")
    w("")
    for t in ("T=1.0", "T=0.7"):
        e1, e2 = cor["graders"]["grader1"]["two_level"][t], cor["graders"]["grader2"]["two_level"][t]
        w(f"Two-level model, {t} ({e1['n']} graded samples): mean share of tokens drawn from the tail {100 * e1['mean_share_of_tokens_from_the_tail']:.1f}%; "
          f"Spearman of that share with the overall grade {e1['spearman_tail_share_vs_overall']:+.2f} (grader 2: {e2['spearman_tail_share_vs_overall']:+.2f}), "
          f"with the grammar grade {e1['spearman_tail_share_vs_grammar']:+.2f} ({e2['spearman_tail_share_vs_grammar']:+.2f}).\n")

open(os.path.join(R, "q9_tables.md"), "w").write("\n".join(out) + "\n")
print(f"{len(out)} lines -> results/q9_tables.md")
# the notes end with a copy of the tables: everything after the marker line is replaced
notes, MARK = os.path.join(R, "worker_q9_notes.md"), "<!-- TABLES: everything below this line is generated by experiments/q9i_tables.py -->"
if os.path.exists(notes):
    txt = open(notes).read()
    if MARK in txt:
        open(notes, "w").write(txt[:txt.index(MARK)] + MARK + "\n\n" + "\n".join(out) + "\n")
        print("tables copied into results/worker_q9_notes.md")
