#!/usr/bin/env python3
"""Turn the helper's query log ($PA_ROOT/logs/queries.jsonl, written by pa.py) into a markdown listing.

Usage: python3 -I queries_md.py "Title of the listing" > results/<name>_queries.md
One section per idea tag; inside it the searches (kind, query, number of results), then the records
and PDFs retrieved. A search that returned nothing is listed with n = 0.
"""
import sys, os, json, collections

ROOT = os.environ.get("PA_ROOT", "/tmp/pa")
KIND = {"ax": "arXiv listing search", "ax-fail": "arXiv listing search (failed)", "s2": "Semantic Scholar keyword search",
        "s2-fail": "Semantic Scholar keyword search (refused, HTTP 429)", "s2citations": "Semantic Scholar: papers citing",
        "s2references": "Semantic Scholar: references of", "s2citations-fail": "Semantic Scholar: citing papers (refused)",
        "s2references-fail": "Semantic Scholar: references (refused)", "s2rec": "Semantic Scholar: similar papers",
        "s2paper": "Semantic Scholar record", "web": "web search", "pat": "Google Patents", "pat-fail": "Google Patents (failed)",
        "abs": "arXiv abstract page", "meta": "publisher page", "get": "download"}
SEARCH = ("ax", "ax-fail", "s2", "s2-fail", "s2citations", "s2references", "s2citations-fail", "s2references-fail",
          "s2rec", "web", "pat", "pat-fail")


def main():
    title = sys.argv[1] if len(sys.argv) > 1 else "Query log"
    rows = [json.loads(l) for l in open(os.path.join(ROOT, "logs", "queries.jsonl")) if l.strip()]
    by = collections.OrderedDict()
    for r in rows:
        by.setdefault(r["idea"], []).append(r)
    print("# %s\n" % title)
    print("Generated from the helper's log by `experiments/prior_art_tools/queries_md.py`. Times are UTC. "
          "`n` is the number of results shown (arXiv listing search requires every term to match, so many "
          "queries return 0). Downloads of PDFs are logged under the tag `pdf` whichever idea asked for them.\n")
    print("| Tag | Searches sent | with results | arXiv searches (with results) | Semantic Scholar keyword (answered / refused) | "
          "citation walks | web | patents | abstract pages and records | downloads |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    tot = collections.Counter()
    for idea, rs in by.items():
        c = collections.Counter()
        for r in rs:
            k = r["kind"]
            if k in SEARCH:
                c["sent"] += 1
                if r.get("n", 0) > 0:
                    c["hit"] += 1
            if k == "ax":
                c["ax"] += 1
                c["axhit"] += 1 if r.get("n", 0) > 0 else 0
            if k == "ax-fail":
                c["ax"] += 1
            if k == "s2":
                c["s2ok"] += 1
            if k == "s2-fail":
                c["s2no"] += 1
            if k in ("s2citations", "s2references", "s2rec"):
                c["walk"] += 1
            if k == "web":
                c["web"] += 1
            if k == "pat":
                c["pat"] += 1
            if k in ("abs", "meta", "s2paper"):
                c["rec"] += 1
            if k == "get":
                c["get"] += 1
        tot.update(c)
        print("| %s | %d | %d | %d (%d) | %d / %d | %d | %d | %d | %d | %d |" % (
            idea, c["sent"], c["hit"], c["ax"], c["axhit"], c["s2ok"], c["s2no"], c["walk"], c["web"], c["pat"], c["rec"], c["get"]))
    c = tot
    print("| **all** | %d | %d | %d (%d) | %d / %d | %d | %d | %d | %d | %d |\n" % (
        c["sent"], c["hit"], c["ax"], c["axhit"], c["s2ok"], c["s2no"], c["walk"], c["web"], c["pat"], c["rec"], c["get"]))
    for idea, rs in by.items():
        print("## %s\n" % idea)
        se = [r for r in rs if r["kind"] in SEARCH]
        if se:
            print("Searches:\n")
            for r in se:
                print("- %s | %s | `%s` | n = %s" % (r["t"], KIND.get(r["kind"], r["kind"]), r["q"].replace("|", "/").replace("`", "'"), r.get("n")))
            print()
        rec = [r["q"] for r in rs if r["kind"] in ("abs", "s2paper", "meta")]
        if rec:
            print("Records retrieved (%d): %s\n" % (len(rec), ", ".join("`%s`" % x for x in rec)))
        gets = [r for r in rs if r["kind"] == "get"]
        if gets:
            print("Downloads (%d; ok = HTTP 200):\n" % len(gets))
            for r in gets:
                print("- %s | %s | %s" % (r["t"], r["q"], "ok" if r.get("n") else "failed"))
            print()


if __name__ == "__main__":
    main()
