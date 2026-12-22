#!/usr/bin/env python3
"""Check that every quoted passage in a markdown report occurs in a retrieved text (worker r3, 2026-12-22).

Usage: PA_ROOT=/tmp/pa python3 -I quotecheck.py FILE.md [min_chars] [extra_dir ...]
For every passage between double quotes (straight or typographic) of at least min_chars characters
(default 24), look for it in: the extracted paper texts $PA_ROOT/txt/*.txt, any other text file under
$PA_ROOT/out/, the cached abstract records $PA_ROOT/cache/abs_*.json and s2_*.json, and every file in
the extra directories. Comparison is on letters and digits only, lower case, so line breaks, hyphenation,
ligatures and typographic marks do not matter. A quotation with an ellipsis is checked piece by piece.

A "NOT FOUND" line is a candidate for a manual look, not an error: the report may put its own words, the
wording of the file under review, or a web-search summary between quotes. What the script establishes is
the other direction: every passage it reports as found is verbatim in a retrieved source.
"""
import sys, os, re, glob, json, unicodedata

ROOT = os.environ.get("PA_ROOT", "/tmp/pa")


def norm(s):
    s = unicodedata.normalize("NFKD", s).lower()
    return re.sub(r"[^a-z0-9]", "", s)


def main():
    path = sys.argv[1]
    minc = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2].isdigit() else 24
    extra = [a for a in sys.argv[2:] if not a.isdigit()]
    md = open(path, encoding="utf-8").read()
    quotes = re.findall(r"[\"\u201c]([^\"\u201c\u201d\n]{%d,}?)[\"\u201d]" % minc, md)
    files = glob.glob(os.path.join(ROOT, "txt", "*.txt")) + glob.glob(os.path.join(ROOT, "out", "*"))
    for d in extra:
        files += glob.glob(os.path.join(d, "*"))
    corp = []
    for p in files:
        if not os.path.isfile(p):
            continue
        try:
            t = open(p, encoding="utf-8", errors="replace").read()
        except Exception:
            continue
        corp.append((os.path.basename(p), norm(t.replace("\\~", "~").replace("\\n", " "))))
    for p in glob.glob(os.path.join(ROOT, "cache", "abs_*.json")) + glob.glob(os.path.join(ROOT, "cache", "s2_*.json")):
        try:
            r = json.load(open(p))
        except Exception:
            continue
        corp.append((os.path.basename(p), norm((r.get("title") or "") + " " + (r.get("abstract") or ""))))
    ok = bad = 0
    for q in quotes:
        pieces = [x for x in re.split(r"\s*(?:\.\.\.|\u2026|\[\.\.\.\])\s*", q) if len(norm(x)) >= 12]
        if not pieces:
            continue
        if all(any(norm(pc) in v for _, v in corp) for pc in pieces):
            ok += 1
        else:
            bad += 1
            print("NOT FOUND: \"%s\"" % q[:200])
    print("%s: %d quoted passages found verbatim in a retrieved text, %d not found" % (os.path.basename(path), ok, bad))


if __name__ == "__main__":
    main()
