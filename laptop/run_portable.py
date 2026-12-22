"""Laptop kit: run one of the project's scripts unchanged on a system that lacks a few POSIX-only functions
(Windows). Worker r2.

  python laptop/run_portable.py experiments/p0_timing.py ARGS...

It adds the missing functions and then runs the script as if it had been started directly (same __file__, same
sys.argv). On Linux nothing is added, so the script behaves exactly as when run on its own.
  os.getloadavg   Windows has no load average: returns (None, None, None), which the scripts only store
  resource        the Unix-only module: a stand-in whose getrusage(RUSAGE_SELF).ru_maxrss is the peak working set
"""
import os, runpy, sys

if not hasattr(os, "getloadavg"):
    os.getloadavg = lambda: (None, None, None)
try:
    import resource  # noqa: F401
except ImportError:                                 # Windows: a stand-in with the one call the scripts make
    import types

    def _getrusage(who=0):
        try:
            import psutil
            peak_kb = psutil.Process().memory_info().peak_wset / 1024.0      # ru_maxrss is in kilobytes on Linux
        except Exception:
            peak_kb = 0.0
        return types.SimpleNamespace(ru_maxrss=peak_kb)

    _m = types.ModuleType("resource")
    _m.RUSAGE_SELF, _m.getrusage = 0, _getrusage
    sys.modules["resource"] = _m

if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: run_portable.py SCRIPT [ARGS...]")
    script = os.path.abspath(sys.argv[1])
    sys.argv = [script] + sys.argv[2:]
    runpy.run_path(script, run_name="__main__")
