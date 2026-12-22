"""EXP-10l (worker p10): paste the generated tables (10j) between the TABLES markers of results/worker_p10_notes.md."""
import os, subprocess, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
py = sys.executable
out = subprocess.run([py, os.path.join(ROOT, "experiments", "10j_tables.py"), "t576", "SmolLM2-135M-Instruct", "all", "t576,b256,mlp576,t576h,t576all"],
                     capture_output=True, text=True, check=True).stdout
p360 = os.path.join(ROOT, "results", "exp10d_policies_SmolLM2-360M-Instruct_t960.json")
if os.path.exists(p360):
    out += "\n\n# Tables for SmolLM2-360M-Instruct (head `t960`)\n\n" + subprocess.run(
        [py, os.path.join(ROOT, "experiments", "10j_tables.py"), "t960", "SmolLM2-360M-Instruct", "all", "t960"], capture_output=True, text=True, check=True).stdout
p = os.path.join(ROOT, "results", "worker_p10_notes.md")
s = open(p).read()
a, b = s.index("<!-- TABLES START -->"), s.index("<!-- TABLES END -->")
open(p, "w").write(s[:a] + "<!-- TABLES START -->\n" + out + "\n" + s[b:])
print("tables written,", len(out), "characters")
