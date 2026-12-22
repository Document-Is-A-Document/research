"""Laptop kit: run one of the project's scripts unchanged on a system that lacks a few POSIX-only functions
(Windows). Worker r2.

  python laptop/run_portable.py experiments/p0_timing.py ARGS...

It adds the missing functions and then runs the script as if it had been started directly (same __file__, same
sys.argv). On Linux nothing is added, so the script behaves exactly as when run on its own.
  os.getloadavg   Windows has no load average: returns (None, None, None), which the scripts only store
"""
import os, runpy, sys

if not hasattr(os, "getloadavg"):
    os.getloadavg = lambda: (None, None, None)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: run_portable.py SCRIPT [ARGS...]")
    script = os.path.abspath(sys.argv[1])
    sys.argv = [script] + sys.argv[2:]
    runpy.run_path(script, run_name="__main__")
