"""Laptop kit, step 1: environment check (worker r2).

  python laptop/env_check.py out=results/laptop_env_check.json machine=LABEL [tests=1] [models_root=DIR] [tests_root=DIR]

Checks: package imports and versions, CUDA and free VRAM with a small GPU computation, numba (a compiled BLAS
product and a parallel loop, in a subprocess; if the default threading layer fails, the 'workqueue' layer is tried
and recommended to the runner), the model and data files the later steps need, free disk space and memory, power
state, and the unit tests (python -m pytest tests -q). Exit code 1 if a critical check fails; the runner continues.
"""
import json, os, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kit  # noqa: E402

ROOT = kit.ROOT
opt = kit.parse_kv(sys.argv[1:])
out_path = os.path.join(ROOT, opt.get("out", os.path.join("results", "env_check.json")))
models_root = opt.get("models_root", ROOT)          # the quick sandbox points this at the real repository
tests_root = opt.get("tests_root", ROOT)            # ... and this: the unit tests run in the real repository (some
#                                                     tests read files that the sandbox does not have); they write nothing there
R = {"machine": opt.get("machine", "unlabelled"), "date_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "problems": [], "warnings": []}
facts = kit.machine_facts()
R["facts"] = facts
R["is_target_laptop"] = kit.is_target(facts)

# ---- imports -----------------------------------------------------------------------------------------------------
need = ("torch", "numpy", "numba", "scipy", "transformers", "tokenizers", "huggingface_hub", "pyarrow", "psutil")
nice = ("zstandard", "pytest")              # no step of the kit depends on these
for m in need:
    if not facts.get(m):
        R["problems"].append(f"cannot import {m}: {facts.get('import_errors', {}).get(m)}")
for m in nice:
    if not facts.get(m):
        R["warnings"].append(f"cannot import {m} (no step needs it" + ("; the unit tests are skipped)" if m == "pytest" else ")"))
print("versions:", {m: facts.get(m) for m in need + nice + ("safetensors", "llama_cpp")}, flush=True)

# ---- GPU ---------------------------------------------------------------------------------------------------------
R["cuda"] = {"available": bool(facts.get("cuda_available"))}
if facts.get("cuda_available"):
    try:
        import torch
        a = torch.randn(1024, 1024, device="cuda")
        s = float((a @ a).float().abs().mean().item())
        free, total = torch.cuda.mem_get_info()
        R["cuda"].update(name=torch.cuda.get_device_name(0), vram_total_gb=total / 1e9, vram_free_gb=free / 1e9,
                         matmul_ok=bool(s == s), cuda_version=torch.version.cuda)
        if free < 2.0e9:
            R["warnings"].append(f"only {free / 1e9:.2f} GB of GPU memory free: the 360M model in fp32 needs about 1.6 GB; close GPU applications")
        del a
    except Exception as e:
        R["cuda"]["error"] = repr(e)
        R["problems"].append(f"CUDA is reported available but a GPU computation failed: {e!r}")
else:
    R["warnings"].append("no CUDA: GPU steps will be skipped or will fall back to the CPU")
print("cuda:", R["cuda"], flush=True)

# ---- numba: compiled BLAS product + parallel loop, in a subprocess ----------------------------------------------
NUMBA_TEST = r"""
import numpy as np, numba
from numba import njit, prange
@njit(cache=False)
def f(W, x):
    return np.dot(W, x)
@njit(parallel=True, cache=False)
def g(n):
    s = 0.0
    for i in prange(n):
        s += i * 0.5
    return s
W = np.ones((8, 4), dtype=np.float32); x = np.ones(4, dtype=np.float32)
assert f(W, x).sum() == 32.0
assert g(1000) == 249750.0
print("NUMBA_OK", numba.threading_layer(), numba.get_num_threads())
"""
R["numba"] = {"ok": False, "threading_layer_env": None}
for layer in (None, "workqueue"):
    env = dict(os.environ)
    if layer:
        env["NUMBA_THREADING_LAYER"] = layer
    try:
        r = subprocess.run([sys.executable, "-c", NUMBA_TEST], capture_output=True, text=True, timeout=600, env=env, errors="replace")
        okline = [l for l in r.stdout.splitlines() if l.startswith("NUMBA_OK")]
    except Exception as e:
        r, okline = None, []
        R["numba"]["error"] = repr(e)
    if okline:
        R["numba"].update(ok=True, threading_layer=okline[0].split()[1], threads=int(okline[0].split()[2]), threading_layer_env=layer)
        R["numba"].pop("error", None)
        break
    if r is not None:
        R["numba"]["error"] = (r.stderr or r.stdout)[-600:]
if not R["numba"]["ok"]:
    R["problems"].append("numba cannot compile/run the test functions: " + str(R["numba"].get("error"))[-300:])
elif R["numba"]["threading_layer_env"]:
    R["warnings"].append("numba's default threading layer failed; the runner will set NUMBA_THREADING_LAYER=workqueue")
print("numba:", R["numba"], flush=True)

# ---- files the steps need ---------------------------------------------------------------------------------------
files = {"models/SmolLM2-135M-Instruct/model.safetensors": "EXP-03c (135M)", "models/SmolLM2-360M-Instruct/model.safetensors": "EXP-03c (360M)"}
local = {"results/exp03_gen_SmolLM2-135M-Instruct.json.gz": "EXP-03c reference outputs (git)",
         "results/exp03_gen_SmolLM2-360M-Instruct.json.gz": "EXP-03c reference outputs (git)",
         "data/wikitext/wikitext-103-raw-v1": "WikiText-103 parquet files (04d)"}
R["files"] = {}
for base, table in ((models_root, files), (ROOT, local)):
    for rel, what in table.items():
        ok = os.path.exists(os.path.join(base, rel))
        R["files"][rel] = ok
        if not ok:
            R["warnings"].append(f"missing {rel} ({what}); run experiments/00_download_assets.py")
du = shutil.disk_usage(ROOT)
R["disk_free_gb"] = du.free / 1e9
if du.free < 15e9:
    R["warnings"].append(f"only {du.free / 1e9:.1f} GB free on the disk; the full run writes about 12 GB (TinyStories text and tokens, indexes, a 4 GB SSD test file)")
if facts.get("ram_available_gb") is not None and facts["ram_available_gb"] < 12:
    R["warnings"].append(f"only {facts['ram_available_gb']} GB of RAM available; the 200M-token index build peaks near 9 GB: close other applications")
if facts.get("battery") and not facts["battery"]["on_ac_power"]:
    R["warnings"].append("running on battery: timings will be lower than on AC power; plug the laptop in")
if facts.get("power_plan"):
    print("power plan:", facts["power_plan"], flush=True)

# ---- unit tests -------------------------------------------------------------------------------------------------
if int(opt.get("tests", 1)) and facts.get("pytest"):
    env = dict(os.environ, OMP_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
    if R["numba"].get("threading_layer_env"):
        env["NUMBA_THREADING_LAYER"] = R["numba"]["threading_layer_env"]
    t0 = time.time()
    r = subprocess.run([sys.executable, "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider"], cwd=tests_root, env=env, capture_output=True, text=True, errors="replace")
    tail = (r.stdout or "").strip().splitlines()[-1:] or [""]
    R["unit_tests"] = {"exit_code": r.returncode, "summary": tail[0], "seconds": time.time() - t0}
    print(r.stdout[-6000:], r.stderr[-2000:], flush=True)
    if r.returncode != 0:
        R["problems"].append(f"unit tests failed (exit code {r.returncode}): {tail[0]}")
else:
    R["unit_tests"] = {"skipped": True}

R["ok"] = not R["problems"]
kit.write_json_atomic(out_path, R)
print("\nENVIRONMENT CHECK:", "OK" if R["ok"] else "PROBLEMS")
for p in R["problems"]:
    print("  PROBLEM:", p)
for w in R["warnings"]:
    print("  warning:", w)
sys.exit(0 if R["ok"] else 1)
