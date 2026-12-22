#!/usr/bin/env python3
"""Freeze the implementation of a substantial result under discoveries/<name>/ (RESEARCH_DIRECTIVE.md section XVII:
preserve the original implementation and an isolated working version before further modification).

  python3 implementations/freeze_discovery.py freeze NAME path [path ...]   copy the files, write MANIFEST.json
  python3 implementations/freeze_discovery.py verify [NAME]                 check the frozen copies against their
                                                                            manifest and report drift of the live files

Layout: files keep their repository-relative paths inside the folder (implementations/, experiments/, tests/), so
the frozen scripts find the frozen modules. Test files are stored as tests/frozen_<name>.py: with that name pytest
does not collect them together with the live tests (same module names would collide); run them explicitly, e.g.
  .venv/bin/python -m pytest discoveries/NAME/tests/frozen_test_x.py -q
`freeze` refuses to overwrite an existing folder: a frozen copy is never edited; a later version of a result gets a
new folder name. The README.md of each folder (environment, exact commands, what stands) is written by hand.
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DISC = os.path.join(ROOT, "discoveries")


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def git(*a):
    return subprocess.run(["git", "-C", ROOT] + list(a), capture_output=True, text=True).stdout.strip()


def frozen_name(rel):
    d, b = os.path.split(rel)
    return os.path.join(d, "frozen_" + b) if d == "tests" and b.startswith("test_") else rel


def freeze(name, paths):
    dst = os.path.join(DISC, name)
    if os.path.exists(os.path.join(dst, "MANIFEST.json")):
        raise SystemExit(f"{dst} is already frozen; choose a new name for a new version")
    files = []
    for rel in paths:
        src = os.path.join(ROOT, rel)
        if git("status", "--porcelain", "--", rel):
            raise SystemExit(f"{rel} has uncommitted changes; commit it before freezing")
        out = os.path.join(dst, frozen_name(rel))
        os.makedirs(os.path.dirname(out), exist_ok=True)
        shutil.copyfile(src, out)
        hist = git("log", "--format=%h %ad %s", "--date=format:%Y-%m-%d %H:%M", "--", rel).splitlines()
        files.append({"source": rel, "frozen_as": frozen_name(rel), "sha256": sha(out), "bytes": os.path.getsize(out),
                      "last_commit": hist[0].split()[0] if hist else None, "history": hist})
    man = {"name": name, "frozen_from_commit": git("rev-parse", "--short", "HEAD"),
           "frozen_at_utc": git("log", "-1", "--format=%cd", "--date=format:%Y-%m-%d %H:%M"),
           "note": "byte-identical copies of the files at that commit; `history` lists every commit that touched each file, so the version that first produced a result can be recovered with `git show <commit>:<path>`",
           "files": files}
    with open(os.path.join(dst, "MANIFEST.json"), "w", encoding="utf-8") as f:
        json.dump(man, f, indent=1)
        f.write("\n")
    print(f"froze {len(files)} files -> {dst}")


def verify(name=None):
    """Return a list of problems (frozen copy altered); also print which live files have moved on since."""
    bad = []
    names = [name] if name else sorted(d for d in os.listdir(DISC) if os.path.exists(os.path.join(DISC, d, "MANIFEST.json")))
    for n in names:
        man = json.load(open(os.path.join(DISC, n, "MANIFEST.json"), encoding="utf-8"))
        drift = []
        for f in man["files"]:
            p = os.path.join(DISC, n, f["frozen_as"])
            if not os.path.exists(p) or sha(p) != f["sha256"]:
                bad.append(f"{n}/{f['frozen_as']}: frozen copy missing or altered")
            live = os.path.join(ROOT, f["source"])
            if not os.path.exists(live) or sha(live) != f["sha256"]:
                drift.append(f["source"])
        print(f"{n}: {len(man['files'])} files, frozen from {man['frozen_from_commit']}; "
              + (f"live files changed since: {', '.join(drift)}" if drift else "live files identical"))
    return bad


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "freeze":
        freeze(sys.argv[2], sys.argv[3:])
    elif len(sys.argv) >= 2 and sys.argv[1] == "verify":
        problems = verify(sys.argv[2] if len(sys.argv) > 2 else None)
        if problems:
            raise SystemExit("\n".join(problems))
    else:
        raise SystemExit(__doc__)
