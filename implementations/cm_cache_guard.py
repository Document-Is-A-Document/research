"""Guard against stale numba caches (worker n7).

numba's on-disk cache (cache=True) is keyed on the source file of the compiled function only. A cached function that
CALLS a function of another module keeps the old callee compiled in when only the callee's file changes. That
happened here: a fix in cm_head.py did not reach the cached trainer and reference decoder of cm_train.py / cm_infer.py
(see results/worker_n7_notes.md). guard() is called at import time by every module that compiles calls into another
module: it deletes this module's cache files when any dependency's source is newer than them.
"""
import glob, os


def guard(module_file, deps):
    d = os.path.dirname(os.path.abspath(module_file))
    name = os.path.splitext(os.path.basename(module_file))[0]
    newest = max(os.path.getmtime(os.path.join(d, f)) for f in list(deps) + [os.path.basename(module_file)])
    files = glob.glob(os.path.join(d, "__pycache__", name + ".*.nbi")) + glob.glob(os.path.join(d, "__pycache__", name + ".*.nbc"))
    if any(os.path.getmtime(f) < newest for f in files):
        for f in files:
            try:
                os.remove(f)
            except OSError:
                pass
