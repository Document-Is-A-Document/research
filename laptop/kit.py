"""Shared helpers of the laptop kit (worker r2): machine facts, the machine label, small file utilities.
Standard library only (psutil is used when it is installed), so that run_all.py starts even in a broken environment.
"""
import json, os, platform, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARGET_CPU = "i5-10300H"
TARGET_GPU = "GTX 1650 Ti"
TARGET_PREFIX = "TARGET LAPTOP"
OTHER_PREFIX = "NOT TARGET HARDWARE"


def run_text(cmd, timeout=20):
    """stdout of a small command, or None if it cannot be run."""
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, errors="replace")
        return r.stdout.strip() if r.returncode == 0 else None
    except Exception:
        return None


def cpu_brand():
    """the CPU's marketing name ('Intel(R) Core(TM) i5-10300H CPU @ 2.50GHz'); platform.processor() does not give it on Windows."""
    try:
        if os.name == "nt":
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
        if os.path.exists("/proc/cpuinfo"):
            with open("/proc/cpuinfo", encoding="utf-8", errors="replace") as f:
                for line in f:
                    if line.lower().startswith("model name"):
                        return line.split(":", 1)[1].strip()
        out = run_text(["sysctl", "-n", "machdep.cpu.brand_string"])
        if out:
            return out
    except Exception:
        pass
    return platform.processor() or "unknown CPU"


def power_plan():
    """active Windows power plan, e.g. 'Balanced'; None where it cannot be read."""
    if os.name != "nt":
        return None
    out = run_text(["powercfg", "/getactivescheme"])
    if not out:
        return None
    return out[out.find("(") + 1:out.rfind(")")] if "(" in out and ")" in out else out


def battery():
    try:
        import psutil
        b = psutil.sensors_battery()
        return None if b is None else {"percent": b.percent, "on_ac_power": bool(b.power_plugged)}
    except Exception:
        return None


def memory():
    try:
        import psutil
        v = psutil.virtual_memory()
        return {"ram_total_gb": round(v.total / 1e9, 2), "ram_available_gb": round(v.available / 1e9, 2),
                "cores_physical": psutil.cpu_count(logical=False), "cores_logical": psutil.cpu_count(logical=True)}
    except Exception:
        return {"ram_total_gb": None, "ram_available_gb": None, "cores_physical": None, "cores_logical": os.cpu_count()}


PROBE = r"""
import json, sys
out = {"python": sys.version.split()[0], "executable": sys.executable}
for m in ("numpy", "numba", "scipy", "transformers", "tokenizers", "huggingface_hub", "pyarrow", "zstandard", "psutil", "safetensors", "pytest", "llama_cpp"):
    try:
        out[m] = getattr(__import__(m), "__version__", "imported")
    except Exception as e:
        out[m] = None
        out.setdefault("import_errors", {})[m] = repr(e)[:300]
try:
    import torch
    out["torch"] = torch.__version__
    out["torch_threads"] = torch.get_num_threads()
    out["cuda_available"] = bool(torch.cuda.is_available())
    if out["cuda_available"]:
        out["gpu"] = torch.cuda.get_device_name(0)
        free, total = torch.cuda.mem_get_info()
        out["gpu_vram_total_gb"] = round(total / 1e9, 3)
        out["gpu_vram_free_gb"] = round(free / 1e9, 3)
        out["cuda_version"] = torch.version.cuda
except Exception as e:
    out["torch"] = None
    out["cuda_available"] = False
    out.setdefault("import_errors", {})["torch"] = repr(e)[:300]
print("PROBE" + json.dumps(out))
"""


def probe_python(python=None):
    """package versions and CUDA facts of the interpreter that will run the steps (in a subprocess: importing torch
    in run_all.py itself would be slow, and a broken install must not take the runner down)."""
    err = None
    for attempt in range(2):                # a cold start (virus scan of torch's DLLs) can be slow once; try twice
        try:
            r = subprocess.run([python or sys.executable, "-c", PROBE], capture_output=True, text=True, timeout=600, errors="replace")
            for line in r.stdout.splitlines():
                if line.startswith("PROBE"):
                    return json.loads(line[5:])
            err = (r.stderr or r.stdout)[-500:]
        except Exception as e:
            err = repr(e)
        time.sleep(3)
    return {"probe_error": err, "cuda_available": False, "torch": None}


def machine_facts(python=None):
    f = {"time_utc": time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()), "platform": platform.platform(), "os": platform.system(),
         "processor": platform.processor(), "cpu": cpu_brand(), "power_plan": power_plan(), "battery": battery(),
         "git_commit": run_text(["git", "-C", ROOT, "rev-parse", "HEAD"]), "nvidia_smi": gpu_sample() is not None}
    f.update(memory())
    f.update(probe_python(python))
    return f


def is_target(f):
    """True when this is the owner's laptop (Core i5-10300H with a GTX 1650 Ti)."""
    cpu_ok = TARGET_CPU.lower() in (f.get("cpu") or "").lower()
    # the laptop's platform.processor() string as recorded in results/hardware_calibration.json, with its GPU
    alt = (f.get("processor") or "").startswith("Intel64 Family 6 Model 165 Stepping 2") and TARGET_GPU.lower() in (f.get("gpu") or "").lower()
    return bool(cpu_ok or alt)


def base_label(f, target=None, quick=False):
    """the label every result file carries. Starts with TARGET LAPTOP only on the laptop (or with --target)."""
    target = is_target(f) if target is None else target
    gpu = f.get("gpu") if f.get("cuda_available") else "no CUDA GPU"
    core = f"{f.get('cpu')}, {f.get('cores_logical')} logical CPUs, {gpu}; {f.get('os')}; torch {f.get('torch')}"
    label = (f"{TARGET_PREFIX} ({core})" if target else f"{OTHER_PREFIX} ({core})")
    return label + ("; QUICK SMOKE RUN, NOT A MEASUREMENT" if quick else "")


def gpu_sample():
    """one nvidia-smi reading {power_w, util_pct, mem_used_mb, temp_c} (None values where the driver reports N/A);
    None if nvidia-smi is not there."""
    out = run_text(["nvidia-smi", "--query-gpu=power.draw,utilization.gpu,memory.used,temperature.gpu", "--format=csv,noheader,nounits"], timeout=10)
    if not out:
        return None
    vals = []
    for x in out.splitlines()[0].split(","):
        try:
            vals.append(float(x.strip()))
        except ValueError:
            vals.append(None)
    vals += [None] * (4 - len(vals))
    return dict(zip(("power_w", "util_pct", "mem_used_mb", "temp_c"), vals[:4]))


def replace_retry(src, dst, seconds=30.0):
    """os.replace that waits out a short lock on Windows (virus scanner, search indexer, sync client)."""
    t0 = time.time()
    while True:
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if time.time() - t0 > seconds:
                raise
            time.sleep(0.5)


def remove_retry(path, seconds=30.0):
    """os.remove with the same patience; a missing file is fine."""
    t0 = time.time()
    while os.path.exists(path):
        try:
            os.remove(path)
            return
        except PermissionError:
            if time.time() - t0 > seconds:
                raise
            time.sleep(0.5)


def write_json_atomic(path, obj):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1)
    replace_retry(tmp, path)


def read_json(path):
    """parsed JSON (also .json.gz), or None when the file is missing or not complete JSON."""
    try:
        if path.endswith(".gz"):
            import gzip
            with gzip.open(path, "rt", encoding="utf-8") as fh:
                return json.load(fh)
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


def parse_kv(argv):
    """key=value arguments -> dict (helper scripts of the kit)."""
    return dict(a.split("=", 1) for a in argv if "=" in a)
