"""Worker v1, item 3 (AN5): markdown tables from results/v1_an5_gap_<NAME>.json (made by experiments/v1_an5_gap.py).

  python experiments/v1_an5_report.py [NAME=v1_esc64_prior]
Prints: the chain (one table), the slices under both protocols, loss by position in the window and in the story,
index coverage. No new numbers are computed here except differences and ratios of numbers in the JSON.
"""
import json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAME = sys.argv[1] if len(sys.argv) > 1 else "v1_esc64_prior"
R = json.load(open(os.path.join(ROOT, "results", f"v1_an5_gap_{NAME}.json")))
E, T = R["evaluation_protocol"], R.get("training_protocol", {})
OV = R.get("verbatim_overlap_with_index_slice", {})
f3 = lambda x: "—" if x is None else f"{x:.3f}"
pc = lambda x: "—" if x is None else f"{100 * x:.1f}%"

if "chain_bits_per_token" in R:
    print("| Quantity | bits/token | change to the next row | what changes |")
    print("|---|---|---|---|")
    ch, df = R["chain_bits_per_token"], R["chain_differences"]
    for i, c in enumerate(ch):
        d = df[i] if i < len(df) else None
        print(f"| {c['quantity']} | {c['bits_per_token']:.3f} | " + (f"{-d['difference']:+.3f} | {d['what_changes']} |" if d else "| |"))
    print(f"\ngap A - H = {R['gap_running_training_loss_minus_evaluation_loss_bits']:+.3f} bits/token\n")

rows = [("(a) evaluation stories", E.get("a_evaluation_stories"), "a_evaluation_stories"),
        ("(a) evaluation stories, strict subset", E.get("a_evaluation_stories_strict"), None),
        ("(b) held-out train text right after the gradient slice", E.get("b_heldout_train_right_after_gradient_slice"), "b_heldout_train_right_after_gradient_slice"),
        ("(b) held-out train text, end of the stream", E.get("b_heldout_train_end_of_stream"), "b_heldout_train_end_of_stream"),
        ("(c) gradient slice, first part", E.get("c_gradient_slice_first_part"), "c_gradient_slice_first_part"),
        ("(c) gradient slice, last part", E.get("c_gradient_slice_last_part"), "c_gradient_slice_last_part"),
        ("control: a part of the index slice", E.get("x_index_slice_part"), "x_index_slice_part")]
for nm in ("c_gradient_slice_first_part", "c_gradient_slice_last_part"):
    if nm in E:
        rows.append((f"    {nm[2:].replace('_', ' ')}: tokens charged in training", E[nm]["tokens_charged_in_training"], None))
        rows.append((f"    {nm[2:].replace('_', ' ')}: tokens never charged in training", E[nm]["tokens_never_charged_in_training"], None))
tp_rows = []
for nm, lab in (("d_windows_of_the_last_training_batches", "(d) windows of the last training batches"),
                ("fresh_windows_gradient_slice", "fresh random windows, gradient slice"),
                ("fresh_windows_heldout_train_after_gradient_slice", "fresh random windows, held-out train text"),
                ("fresh_windows_evaluation_stream", "fresh random windows, evaluation stories")):
    if nm in T:
        for part, pl in (("all_positions", "all positions"), ("positions_0_63", "positions 0-63"), ("positions_64_127", "positions 64-127")):
            tp_rows.append((f"{lab}, {pl}", T[nm][part], None))


def table(title, rows):
    print(f"**{title}**\n")
    print("| Tokens scored | Protocol / slice | Count | bits/token ± s.e. | first tokens of stories: share, bits | end-of-story separators: share, bits | rest | true token in the list | 3-token context in the index | mean P(ESC) | top-1 | inside 32-token spans of the index slice |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for lab, r, ovk in rows:
        if not r or not r.get("tokens"):
            continue
        ov = pc(OV[ovk]["share_inside_32_token_spans_verbatim_in_index_slice"]) if ovk and ovk in OV else ""
        print(f"| | {lab} | {r['tokens']:,} | {r['bits_per_token']:.3f} ± {r['standard_error']:.3f} | {pc(r['first_token_of_story']['share'])}, {f3(r['first_token_of_story']['mean_bits'])} | "
              f"{pc(r['end_of_story_separators']['share'])}, {f3(r['end_of_story_separators']['mean_bits'])} | {r['bits_per_token_without_first_tokens_and_separators']:.3f} | "
              f"{pc(r['true_token_in_list'])} | {pc(r['three_token_context_found_in_index'])} | {r['mean_p_escape']:.3f} | {pc(r['top1'])} | {ov} |")
    print()


table("Evaluation protocol (every charged token has at least 65 tokens of context in its window)", rows)
table("Training protocol (random 128-token windows)", tp_rows)

print("**bits/token by position in the window** (training protocol)\n")
keys = list(next(iter(T.values()))["all_positions"]["by_window_position"]) if T else []
print("| Windows | " + " | ".join(keys) + " |")
print("|---|" + "---|" * len(keys))
for nm, lab in (("d_windows_of_the_last_training_batches", "last training batches, final model"), ("fresh_windows_gradient_slice", "fresh, gradient slice"),
                ("fresh_windows_heldout_train_after_gradient_slice", "fresh, held-out train"), ("fresh_windows_evaluation_stream", "fresh, evaluation stories")):
    if nm in T:
        b = T[nm]["all_positions"]["by_window_position"]
        print(f"| {lab} | " + " | ".join(f3(b[k]["bits"]) for k in keys) + " |")
print()
print("**bits/token by number of tokens of the current story visible in the window** (share of charged tokens, bits)\n")
vk = ["1-1", "2-8", "9-32", "33-64", "65-128"]
print("| Slice / protocol | " + " | ".join(vk) + " |")
print("|---|" + "---|" * len(vk))
for lab, r in [("evaluation stories, evaluation protocol", E.get("a_evaluation_stories")), ("held-out train, evaluation protocol", E.get("b_heldout_train_right_after_gradient_slice")),
               ("last training batches, all positions", T.get("d_windows_of_the_last_training_batches", {}).get("all_positions")),
               ("last training batches, positions 0-63", T.get("d_windows_of_the_last_training_batches", {}).get("positions_0_63")),
               ("last training batches, positions 64-127", T.get("d_windows_of_the_last_training_batches", {}).get("positions_64_127")),
               ("fresh windows of the evaluation stories, all positions", T.get("fresh_windows_evaluation_stream", {}).get("all_positions"))]:
    if r:
        b = r["by_visible_tokens_of_current_story"]
        print(f"| {lab} | " + " | ".join((f"{pc(b[k]['share'])}, {f3(b[k]['bits'])}" if k in b else "—") for k in vk) + " |")
print()
print("training record:", json.dumps({k: v for k, v in R["training_record"].items() if not isinstance(v, list)}, indent=1))
for k in ("check_against_06d", "regularisation", "cross_check_evaluation_stories_under_training_protocol", "evaluation_set_bits_per_byte_excl_first_token_all_stories",
          "evaluation_set_bits_per_byte_excl_first_token_strict_stories", "evaluation_set_stories_all_strict", "verbatim_overlap_with_index_slice", "seconds"):
    if k in R:
        print(k, json.dumps(R[k]))
