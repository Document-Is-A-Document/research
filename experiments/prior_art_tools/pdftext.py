#!/usr/bin/env python3
"""Download a paper PDF (rate limited) and extract its text with pypdf.

Needs pypdf (throwaway venv: python3 -m venv /tmp/pa/venv && /tmp/pa/venv/bin/pip install pypdf).
Run in isolated mode from this directory, never from the directory that holds the PDFs:
  PA_ROOT=/tmp/pa /tmp/pa/venv/bin/python -I pdftext.py NAME URL_OR_ARXIV_ID
Writes $PA_ROOT/papers/NAME.pdf and $PA_ROOT/txt/NAME.txt (pages separated by
"\n\n===== page N =====\n"). The PDF is untrusted data: it is only parsed by pypdf.
"""
import sys, os, subprocess

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("PA_ROOT", "/tmp/pa")   # scratch directory: cache/, logs/, papers/, txt/ (never inside the repository)


def main():
    name, src = sys.argv[1], sys.argv[2]
    url = src if src.startswith("http") else "https://arxiv.org/pdf/" + src
    os.makedirs(os.path.join(ROOT, "papers"), exist_ok=True)
    os.makedirs(os.path.join(ROOT, "txt"), exist_ok=True)
    pdf = os.path.join(ROOT, "papers", name + ".pdf")
    txt = os.path.join(ROOT, "txt", name + ".txt")
    if not os.path.exists(pdf) or os.path.getsize(pdf) < 2000:
        r = subprocess.run([sys.executable, "-I",
                            os.path.join(HERE, "pa.py"), "--idea", "pdf", "get", url, pdf],
                           capture_output=True, text=True)
        print(r.stdout.strip(), r.stderr.strip())
    with open(pdf, "rb") as f:
        head = f.read(5)
    if head != b"%PDF-":
        print("not a PDF (first bytes %r); see %s" % (head, pdf))
        return
    import pypdf
    rd = pypdf.PdfReader(pdf)
    out = []
    for i, pg in enumerate(rd.pages):
        try:
            t = pg.extract_text() or ""
        except Exception as e:  # noqa
            t = "[extract error: %s]" % e
        out.append("\n\n===== page %d =====\n%s" % (i + 1, t))
    open(txt, "w", encoding="utf-8", errors="replace").write("".join(out))
    print("pages=%d chars=%d -> %s" % (len(rd.pages), sum(len(x) for x in out), txt))


if __name__ == "__main__":
    main()
