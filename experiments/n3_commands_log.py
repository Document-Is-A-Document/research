"""Worker n3: write results/n3_commands.md, the exact commands the two job queues ran with their start / end times
(from logs/n3_qA.log and logs/n3_qB.log, which are not in git), plus the commands run by hand before the queues existed."""
import os, re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
out = ["# Worker n3: exact commands and wall-clock (UTC, 2026-12-22/23; cloud CPU child container, not target hardware)", "",
       "Two job queues (`experiments/n3_queue.sh`), each running one job at a time with 2 threads (4 threads in total).", "",
       "## Before the queues", "", "```",
       "python3 -m venv .venv && uv pip install --python .venv/bin/python numpy numba scipy tokenizers transformers huggingface_hub pyarrow zstandard psutil pytest safetensors torch",
       "snapshot_download('Salesforce/wikitext', allow_patterns=['wikitext-103-raw-v1/*'])   # 4 s",
       ".venv/bin/python experiments/04d_bpe8k.py                                            # 8k BPE + token streams, ~2 min",
       ".venv/bin/python -m pytest tests -q                                                  # 94 passed",
       "OMP_NUM_THREADS=2 ... experiments/04g_escape_softmax.py n3_esc64_prior d=128 L=2 m=64 prior=1 mem_in=0 tokens=2e7 seed=0 index_frac=0.8   # 3,560 s (2 threads, machine shared)",
       "OMP_NUM_THREADS=2 ... experiments/04e_core_memory.py n3_d128L2_dense_grad20 d=128 L=2 mem_in=0 mem_out=0 tokens=2e7 seed=0 train_from=0.8 kn=0 sl=0   # 2,632 s",
       ".venv/bin/python experiments/n3_build_literal_index.py 0.8                            # 101 s, peak RSS 7.4 GB",
       ".venv/bin/python experiments/n3_overlap_report.py                                    # ~4 min",
       ".venv/bin/python experiments/n3_classes.py C=256 sweeps=12   (also C=64, C=1024)      # 54 s / 7 s / ~13 min",
       "experiments/n3_pilot_controls.sh 0.8 \"\" \"t-2,t0\" \"t-1\" \"t-2,t-1\"                     # model-free pilot, validation only",
       "```", ""]
for q in ("A", "B"):
    f = os.path.join(ROOT, "logs", f"n3_q{q}.log")
    if not os.path.exists(f):
        continue
    out += [f"## Queue {q}", "", "| start | end | command |", "|---|---|---|"]
    start = {}
    for line in open(f, errors="replace"):
        m = re.match(r"=== \[(\d\d:\d\d:\d\d)\] start job (\d+): (.*)", line)
        if m:
            start[m.group(2)] = (m.group(1), m.group(3).strip())
        m = re.match(r"=== \[(\d\d:\d\d:\d\d)\] end job (\d+)", line)
        if m and m.group(2) in start:
            s, c = start.pop(m.group(2))
            out.append(f"| {s} | {m.group(1)} | `{c.replace('|', chr(92) + '|')}` |")
    for k, (s, c) in start.items():
        out.append(f"| {s} | (running) | `{c.replace('|', chr(92) + '|')}` |")
    out.append("")
open(os.path.join(ROOT, "results", "n3_commands.md"), "w").write("\n".join(out) + "\n")
print("written", len(out), "lines")
