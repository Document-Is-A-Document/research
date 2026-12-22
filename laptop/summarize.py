"""Laptop kit, last step: one page with the key numbers of every finished step (worker r2).

  python laptop/summarize.py tag=laptop machine=LABEL
Out: results/<tag>_summary.md and results/<tag>_summary.json. Only numbers found in this machine's result files are
written; a step that has not run is listed as "not run". No number is computed here except ratios of two numbers
from the same file.
"""
import os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kit  # noqa: E402

ROOT = kit.ROOT
opt = kit.parse_kv(sys.argv[1:])
tag, machine = opt.get("tag", "laptop"), opt.get("machine", "unlabelled")
ld = lambda name: kit.read_json(os.path.join(ROOT, "results", name))
J = {"machine": machine, "written_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "sections": {}}
L = [f"# Results of the laptop kit ({tag})", "", f"Machine label: `{machine}`", "",
     f"Written {J['written_utc']} UTC by `laptop/summarize.py` from the result files named in each section. "
     "Every file carries its own machine label; a section says \"not run\" when its file is missing.", ""]
f1 = lambda x: "-" if x is None else f"{x:,.1f}"
f3 = lambda x: "-" if x is None else f"{x:.3f}"

# ---- environment --------------------------------------------------------------------------------------------------
e = ld(f"{tag}_env_check.json")
L += ["## Environment", ""]
if e:
    f = e["facts"]
    L += [f"- {f.get('cpu')}; {f.get('cores_physical')} cores / {f.get('cores_logical')} threads; RAM {f.get('ram_total_gb')} GB; GPU {f.get('gpu')} "
          f"({f.get('gpu_vram_free_gb')} GB free of {f.get('gpu_vram_total_gb')}); power plan {f.get('power_plan')}; battery {f.get('battery')}",
          f"- python {f.get('python')}, torch {f.get('torch')}, transformers {f.get('transformers')}, numpy {f.get('numpy')}, numba {f.get('numba')}",
          f"- unit tests: {e.get('unit_tests', {}).get('summary')}; check {'OK' if e.get('ok') else 'FOUND PROBLEMS: ' + '; '.join(e.get('problems', []))}"]
    L += [f"- warning: {w}" for w in e.get("warnings", [])]
    J["sections"]["env_check"] = {"ok": e.get("ok"), "unit_tests": e.get("unit_tests", {}).get("summary")}
else:
    L += ["not run"]
L += [""]

# ---- EXP-03c ------------------------------------------------------------------------------------------------------
L += ["## EXP-03c: lossless speculative decoding (wall-clock on this machine)", ""]
for m in ("SmolLM2-135M-Instruct", "SmolLM2-360M-Instruct"):
    for dev, sfx in (("GPU", "gpu"), ("GPU, own reference", "gpu_ownref"), ("CPU", "cpu")):
        name = f"{tag}_exp03c_{m}_{sfx}.json"
        r = ld(name)
        if not r:
            if sfx != "gpu_ownref":
                L += [f"**{m}, {dev}**: not run (`results/{name}`)", ""]
            continue
        g = r["configs"]["greedy"]
        if "alpha_by_k" not in r:
            L += [f"**{m}, {dev}: INCOMPLETE** (`results/{name}` has no `alpha_by_k`: the run did not finish; the rows below are what it had written)", ""]
        if r.get("cuda_memory_nearly_full"):
            L += [f"**WARNING ({m}, {dev}): the GPU had less than 0.25 GB free at the end of this run "
                  f"({r.get('cuda_free_gb_end', float('nan')):.2f} GB). On Windows a full GPU spills into shared system memory and slows down "
                  "without an error: treat these timings as suspect.**", ""]
        L += [f"**{m}, {dev}** (`results/{name}`; {r['n_test']} prompts, {g['tokens']} tokens; threads {r.get('threads')}; reference generated on: "
              f"{(r.get('reference_generated_on') or {}).get('test')})", "",
              f"Plain greedy: {g['tok_per_s']:.1f} tok/s; prompts differing from the reference: {g['prompts_differing_from_reference']} of {r['n_test']}"
              + (f"; greedy repeated at the end: {r['configs']['greedy_repeat_at_end']['tok_per_s']:.1f} tok/s" if "greedy_repeat_at_end" in r["configs"] else ""), "",
              "| k | draft source | tokens/pass | tok/s | speed-up vs greedy | differ from reference | differ from this run's greedy |", "|---|---|---|---|---|---|---|"]
        rows = {}
        for k, cfgs in r.get("by_k", {}).items():
            for cn, c in cfgs.items():
                L += [f"| {k} | {cn} | {c['tokens_per_pass']:.3f} | {c['tok_per_s']:.1f} | {c['wall_clock_speedup_vs_greedy_same_machine']:.3f} | "
                      f"{c['prompts_differing_from_reference']} | {c.get('prompts_differing_from_same_run_greedy', '-')} |"]
                rows[f"k={k} {cn}"] = {"tokens_per_pass": c["tokens_per_pass"], "speedup": c["wall_clock_speedup_vs_greedy_same_machine"]}
        al = r.get("alpha_by_k", {})
        L += ["", "alpha (marginal cost of one verified position / one-token pass) by k: " + ", ".join(f"{k}: {v:.3f}" for k, v in al.items()),
              "pass seconds by k: " + ", ".join(f"{k}: {v * 1000:.1f} ms" for k, v in r.get("pass_seconds_by_k", {}).items()), ""]
        J["sections"][f"exp03c_{m}_{sfx}"] = {"greedy_tok_per_s": g["tok_per_s"], "rows": rows, "alpha_by_k": al, "machine": r.get("machine")}

# ---- WikiText two-level model -------------------------------------------------------------------------------------
L += ["## WikiText-103: two-level model, one CPU thread", ""]
t = ld(f"exp04g_{tag}_esc64_prior.json")
tk_ = ld(f"{tag}_exp04a_tokenize_bpe8k.json")
if tk_ and tk_.get("identical_to_committed_reference") is False:
    L += [f"**WARNING: the WikiText tokenisation made on this machine differs from the committed reference (`results/{tag}_exp04a_tokenize_bpe8k.json`). "
          "Models here were trained and timed on this machine's token streams; their bits/byte use the reference's bytes per token.**", ""]
if t and "test" in t:
    L += [f"Model `{tag}_esc64_prior` (`results/exp04g_{tag}_esc64_prior.json`): trained on {t.get('device', 'cpu')} for {t['args']['tokens']:.3g} tokens in "
          f"{t.get('train_seconds', 0) / 60:.1f} min; test {t['test']['bits_per_token']:.3f} bits/token, top-1 {100 * t['test']['top1_acc_exact_greedy']:.1f}%"
          + ("; **GPU memory nearly full at the end**" if t.get("cuda_memory_nearly_full") else ""), ""]
else:
    L += [f"training: not run (`results/exp04g_{tag}_esc64_prior.json`)", ""]
a1 = ld(f"{tag}_a1_timing_one_session.json")
L += ["### Like for like: full softmax against two-level, same core, same vocabulary (a1's harness, audit finding 3)", ""]
if a1:
    th = a1.get("threads", {})
    L += [f"`results/{tag}_a1_timing_one_session.json`: {a1['protocol']['rounds']} interleaved rounds, {a1['protocol']['decisions_per_timing']} decisions per timing; "
          f"single thread verified: {th.get('verdict_single_thread')} (process CPU / wall {th.get('process_cpu_over_wall', float('nan')):.3f}, "
          f"affinity {th.get('cpu_affinity_during_timing')}, system-wide busy CPUs {th.get('system_busy_cpus_over_timed_section', float('nan')):.2f})", "",
          "| decoder | tok/s best | tok/s median |", "|---|---|---|"]
    for k, v in a1["configs"].items():
        L += [f"| {k} | {v['tokens_per_s_best']:,.0f} | {v['tokens_per_s_median']:,.0f} |"]
    L += ["", "| ratio | protocol | median over median | per-round median (min-max) |", "|---|---|---|---|"]
    for proto, rr in a1.get("ratios_tokens_per_s", {}).items():
        for k, v in rr.items():
            if isinstance(v, dict) and "median_over_median" in v:
                L += [f"| {k} | {proto} | {v['median_over_median']:.3f} | {v.get('per_round_median', float('nan')):.3f} ({v.get('per_round_min', float('nan')):.2f}-{v.get('per_round_max', float('nan')):.2f}) |"]
    L += [""]
    J["sections"]["a1_timing_one_session"] = {"ratios_tokens_per_s": a1.get("ratios_tokens_per_s"), "single_thread": th.get("verdict_single_thread")}
else:
    L += [f"`results/{tag}_a1_timing_one_session.json`: not run", ""]
for name in (f"{tag}_exp05e_fast_engine.json", f"{tag}_exp05e_with_full_softmax.json"):
    r = ld(name)
    if not r:
        L += [f"`results/{name}`: not run" + (" (it is only the fallback of a1's harness)" if "with_full" in name else ""), ""]
        continue
    L += [f"`results/{name}` ({r['sequences']} prompts x {r['new_tokens']} new tokens, best of {r['reps']}; process CPU/wall "
          f"{r.get('process_cpu_seconds_over_wall_seconds', float('nan')):.2f}):", "",
          "| model | mode | reference engine tok/s | fast engine tok/s | same tokens |", "|---|---|---|---|---|"]
    for mn, row in r["models"].items():
        for mode, v in row.items():
            if isinstance(v, dict) and "fast_engine" in v:
                L += [f"| {mn} | {mode} | {v['reference_engine']['tok_per_s_best']:,.0f} | {v['fast_engine']['tok_per_s_best']:,.0f} | {v['identical_tokens_between_engines']} |"]
    L += [""]
    J["sections"][name] = {mn: {mode: {"reference": v["reference_engine"]["tok_per_s_best"], "fast": v["fast_engine"]["tok_per_s_best"]}
                                for mode, v in row.items() if isinstance(v, dict) and "fast_engine" in v} for mn, row in r["models"].items()}

# ---- TinyStories --------------------------------------------------------------------------------------------------
L += ["## TinyStories (de-duplicated data): our model, the same core with a full softmax, the published 1M / 3M models; one session, one CPU thread", ""]
dd = ld(f"{tag}_exp06a0_tinystories_dedup.json")
if dd:
    L += [f"De-duplication (`results/{tag}_exp06a0_tinystories_dedup.json`): {dd['train']['duplicate_stories_removed']:,} of {dd['train']['stories_in']:,} train stories removed, "
          f"{dd['valid']['removed_because_in_train']:,} of {dd['valid']['stories_in']:,} validation stories removed; identical to the committed reference: {dd.get('identical_to_committed_reference')}", ""]
else:
    L += ["De-duplication: not run", ""]
tk_ = ld(f"{tag}_exp06_tinystories_data.json")
if tk_ and tk_.get("identical_to_committed_reference") is False:
    L += [f"**WARNING: the TinyStories data or tokenisation on this machine differs from the committed reference (`results/{tag}_exp06_tinystories_data.json`): "
          "the evaluation set or token streams are not the cloud's, so bits/byte here are not comparable with the cloud numbers.**", ""]
r = ld(f"{tag}_exp06_same_session.json")
if r:
    o = r["ours"]
    if r.get("data") and not r["data"].get("clean_marker_present"):
        L += ["**WARNING: this timing was made on the RAW TinyStories files (no de-duplication marker): contaminated data, M20.1.**", ""]
    if r.get("full_softmax_same_core"):
        fo = r["full_softmax_same_core"]
        L += [f"Same core with a full softmax (`{fo['name']}`): {fo['eval_bits_per_byte_excl_first_token']} bits/byte (trained on: {fo['trained_on']})", ""]
    L += [f"`results/{tag}_exp06_same_session.json`; our model `{o['name']}`: {o['eval_bits_per_byte_excl_first_token']} bits/byte "
          f"(trained on: {o['trained_on']}); {r['sequences']} prompts, {r['rounds']} interleaved rounds; process CPU/wall {r['process_cpu_seconds_over_wall_seconds']:.2f}", "",
          "| config | bytes/s best | bytes/s median | tokens/s best |", "|---|---|---|---|"]
    for k, v in r["configs"].items():
        L += [f"| {k} | {v['bytes_per_s_best']:,.0f} | {v['bytes_per_s_median']:,.0f} | {v['new_tokens_per_s_best']:,.0f} |"]
    L += ["", "Published models' quality (bits/byte, hardware-independent, from the cloud evaluation): "
          + ", ".join(f"{m}: {p.get('eval_bits_per_byte_excl_first_token')}" for m, p in r.get("published", {}).items()), "",
          "| ratio of bytes/s | best | median |", "|---|---|---|"]
    for k in r["ratios_bytes_per_s"]["best"]:
        L += [f"| {k} | {r['ratios_bytes_per_s']['best'][k]:.2f} | {r['ratios_bytes_per_s']['median'][k]:.2f} |"]
    L += ["", "Checks: " + "; ".join(f"{k}: {v}" for k, v in r["checks"].items()), ""]
    J["sections"]["exp06_same_session"] = {"configs": {k: v["bytes_per_s_best"] for k, v in r["configs"].items()}, "ratios_best": r["ratios_bytes_per_s"]["best"]}
else:
    L += ["not run", ""]

p0t = ld(f"exp06clean_timing_{tag}_run.json")
L += ["### p0's harness: teacher-forced over identical bytes (TF) and free-running (FR)", ""]
if p0t:
    L += [f"`results/exp06clean_timing_{tag}_run.json`: {p0t.get('rounds')} rounds; cores busy system-wide during the rounds: {p0t.get('cores_busy_during_rounds_system_wide', float('nan')):.2f} "
          "(1.0 = this process alone)", "", "| config | workload | tok/s median | bytes/s median | bytes/s best | multiply-adds per byte |", "|---|---|---|---|---|---|"]
    for k, v in p0t["configs"].items():
        L += [f"| {k.replace('|', ' / ')} | {v['workload']} | {v['tokens_per_s_median']:,.0f} | {v['bytes_per_s_median']:,.0f} | {v['bytes_per_s_best']:,.0f} | {v['madds_per_byte']:,.0f} |"]
    L += [""]
    J["sections"]["p0_timing"] = {k: {"workload": v["workload"], "bytes_per_s_median": v["bytes_per_s_median"], "tokens_per_s_median": v["tokens_per_s_median"]} for k, v in p0t["configs"].items()}
else:
    L += [f"`results/exp06clean_timing_{tag}_run.json`: not run", ""]

# ---- hardware calibration -----------------------------------------------------------------------------------------
L += ["## Hardware calibration (M0 again)", ""]
h, h0 = ld(f"{tag}_hardware_calibration.json"), ld("hardware_calibration.json")
if h:
    L += [f"`results/{tag}_hardware_calibration.json` ({h.get('date')}) next to the committed `results/hardware_calibration.json` ({(h0 or {}).get('date')}, "
          f"platform {(h0 or {}).get('platform')}):", "", "| quantity | this run | committed M0 file | ratio |", "|---|---|---|---|"]
    for k, v in h.items():
        if isinstance(v, float):
            b = (h0 or {}).get(k)
            L += [f"| {k} | {v:,.3f} | {'-' if not isinstance(b, float) else format(b, ',.3f')} | {'-' if not isinstance(b, float) or not b else format(v / b, '.2f')} |"]
    L += [""]
    J["sections"]["hardware_calibration"] = {k: v for k, v in h.items() if isinstance(v, float)}
else:
    L += ["not run", ""]

# ---- llama.cpp ----------------------------------------------------------------------------------------------------
L += ["## llama.cpp baseline", ""]
r = ld(f"{tag}_llama_cpp.json")
if r and r.get("skipped"):
    L += ["skipped: " + r["skipped"], ""]
elif r:
    for m, row in r["runs"].items():
        if "error" in row:
            L += [f"- {m}: FAILED {row['error']}"]
            continue
        for ngl, v in row["by_gpu_layers"].items():
            L += [f"- {m}, {row['gguf']}, gpu_layers={ngl}: " + (v["skipped"] if "skipped" in v else
                  f"{v['tok_per_s']:.1f} tok/s ({row['threads']} threads); identical to the fp32 reference on {v['prompts_identical_to_fp32_reference']} of {row['n_test']} prompts")]
    L += [""]
    J["sections"]["llama_cpp"] = r["runs"]
else:
    L += ["not run", ""]

# ---- manifest -----------------------------------------------------------------------------------------------------
man = ld(f"{tag}_run_manifest.json")
if man:
    L += ["## Steps (from the run manifest)", "", "| step | status | minutes | note |", "|---|---|---|---|"]
    for name, rec in man.get("steps", {}).items():
        L += [f"| {name} | {rec.get('status')} | {f1(rec.get('seconds', 0) / 60) if rec.get('seconds') is not None else '-'} | {(rec.get('note') or '').replace('|', '/')} |"]
    L += [""]
os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
with open(os.path.join(ROOT, "results", f"{tag}_summary.md"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(L) + "\n")
kit.write_json_atomic(os.path.join(ROOT, "results", f"{tag}_summary.json"), J)
print("\n".join(L))
