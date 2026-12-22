#!/usr/bin/env python3
"""Mechanical check of a section draft against the retrieval cache.

For every arXiv id mentioned in the section: is there a cached record (abs_<id>.json)
with a non-empty abstract, and does the title written next to the id in the section
match the cached title? For every bold title without an arXiv id: is there a cached
Semantic Scholar / publisher record with a matching title?

Usage: verify.py FILE.md   (flags are candidates for a manual look, not errors: a line that cites several
IDs by short name will be flagged although every ID is correct)
"""
import sys, os, re, json, glob, difflib

ROOT = os.environ.get("PA_ROOT", "/tmp/pa")   # scratch directory: cache/, logs/, papers/, txt/ (never inside the repository)
CACHE = os.path.join(ROOT, "cache")


def norm(s):
    return re.sub(r"[^a-z0-9 ]", " ", (s or "").lower()).split()


def sim(a, b):
    a, b = " ".join(norm(a)), " ".join(norm(b))
    if not a or not b:
        return 0.0
    if a in b or b in a:
        return 1.0
    return difflib.SequenceMatcher(None, a, b).ratio()


def load():
    recs = []
    for p in glob.glob(os.path.join(CACHE, "abs_*.json")) + glob.glob(os.path.join(CACHE, "s2_*.json")):
        try:
            r = json.load(open(p))
        except Exception:
            continue
        r["_file"] = os.path.basename(p)
        recs.append(r)
    metas = []
    for p in glob.glob(os.path.join(CACHE, "meta_*.json")):
        try:
            r = json.load(open(p))
        except Exception:
            continue
        m = r.get("meta", {})
        t = (m.get("citation_title") or m.get("og:title") or [""])[0]
        ab = (m.get("citation_abstract") or m.get("description") or m.get("og:description") or [""])[0]
        metas.append({"title": t, "abstract": ab, "_file": os.path.basename(p), "url": r.get("url")})
    return recs, metas


def main():
    path = sys.argv[1]
    text = open(path).read()
    recs, metas = load()
    by_arxiv = {}
    for r in recs:
        if r.get("arxiv"):
            k = r["arxiv"]
            if k not in by_arxiv or (r.get("abstract") and not by_arxiv[k].get("abstract")):
                by_arxiv[k] = r
    ids = sorted(set(re.findall(r"(?<![\d.])(\d{4}\.\d{4,5})(?:v\d+)?(?![\d])", text)))
    print("== %s: %d distinct arXiv ids" % (os.path.basename(path), len(ids)))
    bad = 0
    for i in ids:
        r = by_arxiv.get(i)
        # context: the line(s) where the id occurs
        lines = [l for l in text.split("\n") if i in l]
        tagU = all(("[U]" in l or "[S]" in l) for l in lines)
        if not r:
            print("  %s  NOT IN CACHE%s   | %s" % (i, " (all mentions tagged U/S)" if tagU else "  <-- CHECK", lines[0][:110]))
            bad += 0 if tagU else 1
            continue
        if not r.get("abstract"):
            print("  %s  cached WITHOUT abstract%s | %s" % (i, " (tagged U/S)" if tagU else "  <-- CHECK", r.get("title")))
            bad += 0 if tagU else 1
            continue
        # title check: does the cached title (or a long part of it) occur near the id?
        t = r.get("title") or ""
        best = 0.0
        for l in lines:
            # bold spans and the whole line
            cands = re.findall(r"\*\*(.+?)\*\*", l) + re.findall(r"\"(.+?)\"", l) + re.findall(r"“(.+?)”", l)
            for c in cands:
                best = max(best, sim(c, t))
            tw = norm(t)
            lw = set(norm(l))
            if tw:
                best = max(best, 0.99 * sum(1 for w in tw if w in lw) / len(tw) if len(tw) >= 3 else 0)
        flag = "" if best >= 0.6 else "  <-- title near id does not match cache (%.2f)" % best
        if flag:
            bad += 1
            print("  %s  %s%s\n        cached: %s\n        line:   %s" % (i, "ok-abs", flag, t, lines[0][:160]))
    # bold titles at entry starts without an arXiv id on the same line
    for l in text.split("\n"):
        m = re.match(r"\s*(?:- )?\*\*(.{12,}?)\*\*\s*[—-]", l)
        if not m:
            continue
        if re.search(r"\d{4}\.\d{4,5}", l):
            continue
        title = m.group(1)
        best, bf = 0.0, None
        for r in recs + metas:
            s = sim(title, r.get("title"))
            if s > best:
                best, bf = s, r
        tag = re.findall(r"\[(V-body|V|S|U)[^\]]*\]", l)
        if best >= 0.8 and bf and bf.get("abstract"):
            continue
        st = "no cached record" if best < 0.8 else "cached record has no abstract"
        ok = tag and all(x in ("S", "U") for x in tag)
        print("  non-arXiv entry: %s -> %s (best %.2f) tags=%s%s" % (title[:80], st, best, tag, "" if ok else "  <-- CHECK"))
        bad += 0 if ok else 1
    print("== flagged: %d" % bad)


if __name__ == "__main__":
    main()
