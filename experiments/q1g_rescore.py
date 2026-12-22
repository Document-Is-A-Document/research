"""Q1g (worker q1): add the CLEAN and STRICT evaluation numbers (data contamination notice of experiments/tasks/COMMON.md)
to the results of runs that were scored before the notice, from their saved per-position score dumps (no re-scoring,
no retraining).

  python experiments/q1g_rescore.py [NAME ...]        (default: every results/q1_<NAME>.json with a dump and no eval_clean)
In : results/q1_<NAME>.json, data/q1/<NAME>_eval.npz, results/tinystories_eval_v1_flags.json
Out: results/q1_<NAME>.json gets "eval_clean", "eval_strict" (same fields as "eval") and "eval_note"; "eval" is unchanged.
For models whose exits depend on the gate pattern the dump was made with one pattern (see "eval_dump_pattern"); their
clean numbers per threshold come from q1b_curves.py.
"""
import glob, json, os, sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "implementations"))
import gated_tools as gt  # noqa: E402
import tinystories_common as tc  # noqa: E402

names = sys.argv[1:] or sorted(os.path.basename(p)[3:-5] for p in glob.glob(os.path.join(ROOT, "results", "q1_*.json")))
SEP = tc.info()["sep_id"]
for n in names:
    p = os.path.join(ROOT, "results", f"q1_{n}.json"); dp = os.path.join(ROOT, "data", "q1", f"{n}_eval.npz")
    if not os.path.exists(p) or not os.path.exists(dp):
        continue
    R = json.load(open(p))
    if "eval" not in R or "args" not in R or R["args"].get("data", "ts") != "ts" or ("eval_clean" in R and not sys.argv[1:]):
        continue
    S = dict(np.load(dp))
    R["eval_note"] = gt.SUBSET_NOTE["all"]
    for sub_name, (mask, nb) in gt.eval_subsets(S, SEP).items():
        if sub_name != "all":
            R[f"eval_{sub_name}"] = gt.run_summary(gt.sub(S, mask), R["exit_names"], SEP, nb)
            R[f"eval_{sub_name}"]["note"] = gt.SUBSET_NOTE[sub_name]
    R["eval_clean_added_by"] = "experiments/q1g_rescore.py from the saved score dump"
    json.dump(R, open(p, "w"), indent=1)
    en = R["exit_names"]
    print(n, " | ".join(f"{e}: all {R['eval'][e]['bits_per_byte_excl_first_token']:.4f} (contaminated)  clean {R['eval_clean'][e]['bits_per_byte_excl_first_token']:.4f}"
                        f"  strict {R['eval_strict'][e]['bits_per_byte_excl_first_token']:.4f}  top-1 clean {100 * R['eval_clean'][e]['top1_acc_exact_greedy_content']:.1f}%"
                        f"  tail clean {100 * R['eval_clean'][e]['frac_positions_greedy_needs_tail']:.1f}%" for e in en), flush=True)
