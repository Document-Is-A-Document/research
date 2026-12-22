#!/usr/bin/env python3
"""Prior-art search helper used for results/prior_art_round2.md (worker r1, 2026-12-22).

Stdlib only; PDF text extraction is in pdftext.py. Scratch data goes to $PA_ROOT (default /tmp/pa).

All network requests go through a cross-process per-host rate limiter (flock),
so several agents can use the tool at once without hammering a host.
Every search is appended to logs/queries.jsonl with its idea tag.

Usage:
  pa.py --idea N s2  "query words" [--limit 20] [--year 2015-2026]
  pa.py --idea N ax  "query words" [--size 25] [--recent]
  pa.py --idea N abs 2307.05908 [more ids...]
  pa.py --idea N s2paper ARXIV:2307.05908          (S2 record: abstract, venue, counts)
  pa.py --idea N s2cit  ARXIV:2307.05908 [--limit 100]   (papers citing it)
  pa.py --idea N s2ref  ARXIV:2307.05908 [--limit 100]   (its references)
  pa.py --idea N meta https://aclanthology.org/P17-2091/  (citation_* meta tags of a page)
  pa.py --idea N get  URL OUTFILE                   (plain download, rate limited)
  pa.py --idea N s2rec ARXIV:2307.05908 [--limit 30]      (S2 "similar papers")
  pa.py --idea N pat  "google patents query" [--limit 10]
  pa.py --idea N note "query text" --kind web --n 8        (log a WebSearch you ran)
"""
import sys, os, json, time, re, html, fcntl, argparse, subprocess, urllib.parse, hashlib

ROOT = os.environ.get("PA_ROOT", "/tmp/pa")   # scratch directory: cache/, logs/, papers/, txt/ (never inside the repository)
CACHE = os.path.join(ROOT, "cache")
LOGS = os.path.join(ROOT, "logs")
os.makedirs(CACHE, exist_ok=True)
os.makedirs(LOGS, exist_ok=True)

MIN_INTERVAL = {"api.semanticscholar.org": 4.0, "arxiv.org": 3.1}
DEFAULT_INTERVAL = 1.5


def throttle(host):
    """Block until this process may issue a request to host (cross-process)."""
    path = os.path.join(CACHE, "rate_" + host.replace(".", "_") + ".lock")
    iv = MIN_INTERVAL.get(host, DEFAULT_INTERVAL)
    with open(path, "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        s = f.read().strip()
        last = float(s) if s else 0.0
        wait = last + iv - time.time()
        if wait > 0:
            time.sleep(wait)
        f.seek(0)
        f.truncate()
        f.write(str(time.time()))
        f.flush()
        fcntl.flock(f, fcntl.LOCK_UN)


def penalize(host, secs):
    """After a 429: make every process wait at least secs before the next request to host."""
    path = os.path.join(CACHE, "rate_" + host.replace(".", "_") + ".lock")
    with open(path, "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        s = f.read().strip()
        last = float(s) if s else 0.0
        iv = MIN_INTERVAL.get(host, DEFAULT_INTERVAL)
        tgt = time.time() + secs - iv
        if tgt > last:
            f.seek(0)
            f.truncate()
            f.write(str(tgt))
            f.flush()
        fcntl.flock(f, fcntl.LOCK_UN)


def curl(url, out=None, tries=6):
    host = urllib.parse.urlparse(url).netloc
    delay = 6.0
    for k in range(tries):
        throttle(host)
        cmd = ["curl", "-sS", "-L", "--max-time", "90", "-A", "prior-art-sweep/0.1",
               "-w", "\n%{http_code}", url]
        if out:
            cmd = ["curl", "-sS", "-L", "--max-time", "180", "-A", "prior-art-sweep/0.1",
                   "-o", out, "-w", "%{http_code}", url]
        r = subprocess.run(cmd, capture_output=True)
        txt = r.stdout.decode("utf-8", "replace")
        if out:
            code = txt.strip()[-3:]
            body = ""
        else:
            body, _, code = txt.rpartition("\n")
        if code == "200":
            return body, 200
        if code in ("429", "503", "502", "504", "000"):
            if host == "api.semanticscholar.org":
                penalize(host, 12.0 + 6.0 * k)   # global back-off shared by all processes
                time.sleep(1.0)
            else:
                time.sleep(delay)
                delay = min(delay * 1.7, 60)
            continue
        return body, int(code) if code.isdigit() else 0
    return "", 429


def log(idea, kind, query, n):
    with open(os.path.join(LOGS, "queries.jsonl"), "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.write(json.dumps({"t": time.strftime("%H:%M:%S", time.gmtime()), "idea": idea,
                            "kind": kind, "q": query, "n": n}) + "\n")
        fcntl.flock(f, fcntl.LOCK_UN)


def clean(s):
    s = re.sub(r"<[^>]+>", "", s)
    return re.sub(r"\s+", " ", html.unescape(s)).strip()


def save_abs(rec):
    if rec.get("arxiv"):
        p = os.path.join(CACHE, "abs_" + rec["arxiv"].replace("/", "_") + ".json")
        if not os.path.exists(p) or rec.get("abstract"):
            json.dump(rec, open(p, "w"))


S2F = "title,year,venue,authors,externalIds,abstract,citationCount,publicationDate"


def fmt_s2(p, full=False):
    ext = p.get("externalIds") or {}
    au = [a.get("name", "") for a in (p.get("authors") or [])]
    aus = ", ".join(au[:4]) + (" et al." if len(au) > 4 else "")
    ident = ("arXiv:" + ext["ArXiv"]) if ext.get("ArXiv") else (("ACL:" + ext["ACL"]) if ext.get("ACL") else (("DOI:" + ext["DOI"]) if ext.get("DOI") else ("S2:" + str(p.get("paperId")))))
    ab = p.get("abstract") or ""
    if not full and len(ab) > 300:
        ab = ab[:300] + "..."
    rec = {"arxiv": ext.get("ArXiv"), "title": p.get("title"), "authors": au, "year": p.get("year"),
           "venue": p.get("venue"), "abstract": p.get("abstract"), "source": "s2", "ids": ext}
    if ext.get("ArXiv") and p.get("abstract"):
        save_abs(rec)
    if p.get("paperId"):
        sp = os.path.join(CACHE, "s2_" + str(p["paperId"]) + ".json")
        if not os.path.exists(sp) or p.get("abstract"):
            json.dump(rec, open(sp, "w"))
    return "- [%s] %s | %s | %s | %s | cites=%s\n    %s" % (
        p.get("year"), p.get("title"), aus, p.get("venue") or "", ident, p.get("citationCount"), ab or "(no abstract in S2)")


def cmd_s2(a):
    q = urllib.parse.quote(a.query)
    url = "https://api.semanticscholar.org/graph/v1/paper/search?query=%s&fields=%s&limit=%d" % (q, S2F, a.limit)
    if a.year:
        url += "&year=" + a.year
    body, code = curl(url)
    if code != 200:
        print("S2 search failed, http", code)
        log(a.idea, "s2-fail", a.query, 0)
        return
    d = json.loads(body)
    data = d.get("data") or []
    log(a.idea, "s2", a.query + ((" year=" + a.year) if a.year else ""), len(data))
    print("S2 search: %r total=%s shown=%d" % (a.query, d.get("total"), len(data)))
    for p in data:
        print(fmt_s2(p))


def cmd_s2paper(a):
    url = "https://api.semanticscholar.org/graph/v1/paper/%s?fields=%s,referenceCount" % (urllib.parse.quote(a.query), S2F)
    body, code = curl(url)
    if code != 200:
        print("S2 paper failed, http", code, body[:200])
        return
    p = json.loads(body)
    log(a.idea, "s2paper", a.query, 1)
    print(fmt_s2(p, full=True))


def cmd_s2edge(a, kind):
    url = "https://api.semanticscholar.org/graph/v1/paper/%s/%s?fields=%s&limit=%d" % (
        urllib.parse.quote(a.query), kind, S2F, a.limit)
    body, code = curl(url)
    if code != 200:
        print("S2 %s failed, http" % kind, code, body[:200])
        log(a.idea, "s2%s-fail" % kind, a.query, 0)
        return
    d = json.loads(body)
    key = "citingPaper" if kind == "citations" else "citedPaper"
    data = [x.get(key) for x in (d.get("data") or []) if x.get(key)]
    log(a.idea, "s2" + kind, a.query, len(data))
    print("S2 %s of %s: %d shown" % (kind, a.query, len(data)))
    flt = a.filter.lower().split("|") if a.filter else None
    for p in data:
        if not p.get("title"):
            continue
        if flt:
            hay = ((p.get("title") or "") + " " + (p.get("abstract") or "")).lower()
            if not any(w in hay for w in flt):
                continue
        print(fmt_s2(p))


def cmd_ax(a):
    q = urllib.parse.quote_plus(a.query)
    psize = 25 if a.size <= 25 else (50 if a.size <= 50 else 100)
    url = "https://arxiv.org/search/?query=%s&searchtype=all&abstracts=show&size=%d" % (q, psize)
    if a.recent:
        url += "&order=-announced_date_first"
    body, code = curl(url)
    if code != 200:
        print("arXiv search failed, http", code)
        log(a.idea, "ax-fail", a.query, 0)
        return
    items = body.split('<li class="arxiv-result">')[1:][:a.size]
    m = re.search(r"Showing [^<]*of ([\d,]+) results", body)
    log(a.idea, "ax", a.query + (" (recent first)" if a.recent else ""), len(items))
    print("arXiv search: %r total=%s shown=%d" % (a.query, m.group(1) if m else "?", len(items)))
    for it in items:
        mid = re.search(r"arxiv.org/abs/([^\"]+)\"", it)
        t = re.search(r'<p class="title is-5 mathjax">(.*?)</p>', it, re.S)
        au = re.search(r'<p class="authors">(.*?)</p>', it, re.S)
        ab = re.search(r'<span class="abstract-full has-text-grey-dark mathjax"[^>]*>(.*?)<a class="is-size-7"', it, re.S)
        dt = re.search(r"Submitted</span>\s*([^;<]+);", it)
        aid = mid.group(1) if mid else "?"
        title = clean(t.group(1)) if t else "?"
        authors = clean(au.group(1)).replace("Authors:", "").strip() if au else ""
        abstract = clean(ab.group(1)) if ab else ""
        date = clean(dt.group(1)) if dt else ""
        save_abs({"arxiv": re.sub(r"v\d+$", "", aid), "title": title, "authors": [x.strip() for x in authors.split(",")],
                  "date": date, "abstract": abstract, "source": "arxiv-search"})
        short = abstract if a.full or len(abstract) <= 300 else abstract[:300] + "..."
        print("- [%s] %s | %s | arXiv:%s\n    %s" % (date, title, authors[:120], aid, short))


def cmd_abs(a):
    for aid in a.ids:
        aid = aid.replace("arXiv:", "").strip()
        body, code = curl("https://arxiv.org/abs/" + aid)
        if code != 200:
            print("abs %s failed, http %s" % (aid, code))
            continue
        def metas(name):
            return [html.unescape(x) for x in re.findall(r'<meta name="%s" content="([^"]*)"' % name, body)]
        title = (metas("citation_title") or ["?"])[0]
        authors = metas("citation_author")
        date = (metas("citation_date") or ["?"])[0]
        abstract = (metas("citation_abstract") or [""])[0]
        com = re.search(r'<td class="tablecell comments mathjax">(.*?)</td>', body, re.S)
        jr = re.search(r'<td class="tablecell jref">(.*?)</td>', body, re.S)
        rec = {"arxiv": re.sub(r"v\d+$", "", aid), "title": title, "authors": authors, "date": date,
               "abstract": re.sub(r"\s+", " ", abstract), "comments": clean(com.group(1)) if com else "",
               "journal_ref": clean(jr.group(1)) if jr else "", "source": "arxiv-abs"}
        save_abs(rec)
        log(a.idea, "abs", aid, 1)
        print("== arXiv:%s | %s | %s | first submitted %s\n   comments: %s | journal-ref: %s\n   ABSTRACT: %s\n" % (
            aid, title, "; ".join(authors[:8]) + (" et al." if len(authors) > 8 else ""), date,
            rec["comments"], rec["journal_ref"], rec["abstract"]))


def cmd_meta(a):
    body, code = curl(a.query)
    if code != 200:
        print("fetch failed, http", code)
        return
    out = {}
    for k, v in re.findall(r'<meta (?:name|property)="((?:citation_|og:|description|dc\.)[^"]*)" content="([^"]*)"', body, re.I):
        out.setdefault(k, []).append(html.unescape(v))
    h = hashlib.md5(a.query.encode()).hexdigest()[:10]
    json.dump({"url": a.query, "meta": out}, open(os.path.join(CACHE, "meta_" + h + ".json"), "w"))
    log(a.idea, "meta", a.query, 1)
    for k, v in out.items():
        print(k, "=", " ; ".join(v)[:3000])
    if not out:
        print(clean(body)[:3000])


def cmd_pat(a):
    inner = "q=" + urllib.parse.quote_plus(a.query) + "&oq=" + urllib.parse.quote_plus(a.query)
    url = "https://patents.google.com/xhr/query?url=" + urllib.parse.quote(inner, safe="") + "&exp="
    body, code = curl(url)
    if code != 200:
        print("patent search failed, http", code)
        log(a.idea, "pat-fail", a.query, 0)
        return
    d = json.loads(body)
    res = []
    for cl in d.get("results", {}).get("cluster", []):
        for r in cl.get("result", []):
            res.append(r.get("patent", {}))
    log(a.idea, "pat", a.query, len(res))
    print("Google Patents: %r total=%s shown=%d" % (a.query, d.get("results", {}).get("total_num_results"), len(res)))
    for p in res[:a.limit]:
        print("- %s | %s | %s | priority %s | %s\n    %s" % (p.get("publication_number"), clean(p.get("title") or ""),
              p.get("assignee"), p.get("priority_date"), p.get("inventor"), clean(p.get("snippet") or "")[:300]))


def cmd_s2rec(a):
    url = "https://api.semanticscholar.org/recommendations/v1/papers/forpaper/%s?fields=%s&limit=%d" % (
        urllib.parse.quote(a.query), S2F, a.limit)
    body, code = curl(url)
    if code != 200:
        print("S2 recommendations failed, http", code, body[:200])
        return
    data = json.loads(body).get("recommendedPapers") or []
    log(a.idea, "s2rec", a.query, len(data))
    print("S2 recommendations for %s: %d shown" % (a.query, len(data)))
    for p in data:
        print(fmt_s2(p))


def cmd_note(a):
    log(a.idea, a.kind, a.query, a.n)
    print("logged")


def cmd_get(a):
    _, code = curl(a.query, out=a.out)
    log(a.idea, "get", a.query, 1 if code == 200 else 0)
    print("http", code, "->", a.out, os.path.getsize(a.out) if os.path.exists(a.out) else 0, "bytes")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--idea", default="0")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("s2"); p.add_argument("query"); p.add_argument("--limit", type=int, default=20); p.add_argument("--year", default="")
    p = sub.add_parser("s2paper"); p.add_argument("query")
    for k in ("s2cit", "s2ref"):
        p = sub.add_parser(k); p.add_argument("query"); p.add_argument("--limit", type=int, default=100); p.add_argument("--filter", default="")
    p = sub.add_parser("ax"); p.add_argument("query"); p.add_argument("--size", type=int, default=25); p.add_argument("--recent", action="store_true"); p.add_argument("--full", action="store_true")
    p = sub.add_parser("abs"); p.add_argument("ids", nargs="+")
    p = sub.add_parser("meta"); p.add_argument("query")
    p = sub.add_parser("get"); p.add_argument("query"); p.add_argument("out")
    p = sub.add_parser("pat"); p.add_argument("query"); p.add_argument("--limit", type=int, default=10)
    p = sub.add_parser("s2rec"); p.add_argument("query"); p.add_argument("--limit", type=int, default=30)
    p = sub.add_parser("note"); p.add_argument("query"); p.add_argument("--kind", default="web"); p.add_argument("--n", type=int, default=0)
    a = ap.parse_args()
    {"s2": cmd_s2, "s2paper": cmd_s2paper, "s2cit": lambda x: cmd_s2edge(x, "citations"),
     "s2ref": lambda x: cmd_s2edge(x, "references"), "ax": cmd_ax, "abs": cmd_abs,
     "meta": cmd_meta, "get": cmd_get, "pat": cmd_pat, "s2rec": cmd_s2rec, "note": cmd_note}[a.cmd](a)


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:
        pass
