#!/usr/bin/env python3
"""
Step 34: docs/REPORT.md -> docs/REPORT.pdf.

    pip install markdown                    # once; any Python, it is not needed by the pipeline
    python scripts/34_report_pdf.py
    python scripts/34_report_pdf.py --browser "C:/Program Files/Google/Chrome/Application/chrome.exe"

Turns the Markdown into one HTML page (tables, figures) and lets Chrome or Edge print it to an A4
PDF, without opening a window. The figures are read from the paths written in the report. Nothing
is trained or scored (seconds).
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

PIPE = Path(__file__).resolve().parent.parent
DOCS = PIPE / "docs"
BROWSERS = [
    "C:/Program Files/Google/Chrome/Application/chrome.exe",
    "C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
    "C:/Program Files/Microsoft/Edge/Application/msedge.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "google-chrome", "chromium", "chromium-browser", "msedge",
]

CSS = """
@page { size: A4; margin: 14mm 16mm 15mm 16mm;
        @bottom-center { content: counter(page) " / " counter(pages); font: 8pt "Segoe UI", Arial, sans-serif; color: #52514e; } }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { font: 10pt/1.42 "Segoe UI", Arial, Helvetica, sans-serif; color: #0b0b0b; margin: 0; }
h1 { font-size: 18pt; line-height: 1.2; margin: 0 0 4pt; }
h2 { font-size: 13pt; margin: 11pt 0 4pt; padding-top: 6pt; border-top: 1px solid #c9c8c3; break-after: avoid; }
p { margin: 0 0 6pt; }
ul, ol { margin: 0 0 6pt; padding-left: 16pt; }
li { margin: 0 0 2.5pt; }
li > ul, li > ol { margin-top: 2.5pt; }
blockquote { margin: 5pt 0 7pt; padding: 5pt 10pt; background: #f1f0ec; border-left: 3px solid #257de0; }
blockquote p { margin: 0; }
code { font: 8.4pt Consolas, "DejaVu Sans Mono", monospace; overflow-wrap: anywhere; }
table { border-collapse: collapse; width: 100%; margin: 5pt 0 4pt; font-size: 8.5pt; line-height: 1.3; break-inside: avoid; }
table.long { break-inside: auto; }
thead { display: table-header-group; }
code.nw, span.nw { white-space: nowrap; }
h2 + p, p:has(+ table) { break-after: avoid; }
th, td { border: 1px solid #c9c8c3; padding: 2.5pt 4.5pt; vertical-align: top; text-align: left; }
th { background: #f1f0ec; font-weight: 600; }
td code, th code { font-size: 7.6pt; }
img { display: block; max-width: 94%; margin: 5pt auto 2pt; break-inside: avoid; }
img[src*="fig1"], img[src*="fig3"], img[src*="fig6"] { max-width: 90%; }
p:has(> img) { margin: 0; break-after: avoid; }
p:has(> img) + p > em:only-child, table + p > em:only-child { font-size: 8.5pt; color: #52514e; }
tr { break-inside: avoid; }
"""


def find_browser(given):
    for b in ([given] if given else []) + [os.environ.get("REPORT_BROWSER", "")] + BROWSERS:
        if b and (Path(b).exists() or shutil.which(b)):
            return b if Path(b).exists() else shutil.which(b)
    raise SystemExit("no Chrome or Edge found; give one with --browser")


def polish(body):
    """Small print fixes on the HTML: nothing is added to or taken from the text."""
    # a pair of scores "0.9617 / 0.9641" stays on one line
    body = re.sub(r"(\d\.\d{3,4}) / (\d\.\d{3,4})", "\\1&nbsp;/&nbsp;\\2", body)
    # a short name in code stays on one line; a long path may break after "/" or "_vs_"
    def code(m):
        t = m.group(1)
        if "/" not in t and len(t) <= 26:
            return f'<code class="nw">{t}</code>'
        return "<code>" + t.replace("/", "/<wbr>").replace("_vs_", "_vs_<wbr>").replace("__", "__<wbr>") + "</code>"
    body = re.sub(r"<code>([^<]*)</code>", code, body)
    # in a table cell, "donors / acceptors" differences go on two lines
    def cell(m):
        t = re.sub(r"([+−-]\d\.\d{4} \([+−-]?\d\.\d{4} to [+−-]?\d\.\d{4}\))", r'<span class="nw">\1</span>', m.group(0))
        return re.sub(r"</span> / (?=<span)", "</span> /<br>", t)
    body = re.sub(r"<td[^>]*>.*?</td>", cell, body, flags=re.S)
    # a table of more than 12 rows may go over a page break (its header is repeated)
    def table(m):
        return m.group(0).replace("<table>", '<table class="long">') if m.group(0).count("<tr>") > 13 else m.group(0)
    return re.sub(r"<table>.*?</table>", table, body, flags=re.S)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", default=str(DOCS / "REPORT.md"))
    ap.add_argument("--out", default=str(DOCS / "REPORT.pdf"))
    ap.add_argument("--browser", help="path of chrome or msedge")
    a = ap.parse_args()
    try:
        import markdown
    except ImportError:
        raise SystemExit("this step needs the 'markdown' package: pip install markdown")

    src, out = Path(a.src).resolve(), Path(a.out).resolve()
    text = src.read_text(encoding="utf-8")
    body = markdown.markdown(text, extensions=["tables", "sane_lists"])
    body = polish(body)
    title = text.splitlines()[0].lstrip("# ").strip()
    html = (f'<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>{title}</title>'
            f"<style>{CSS}</style></head><body>{body}</body></html>")
    tmp = src.with_name("_report_print.html")           # next to the report, so its figure paths hold
    tmp.write_text(html, encoding="utf-8")
    try:
        cmd = [find_browser(a.browser), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
               f"--print-to-pdf={out}", tmp.as_uri()]
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if r.returncode or not out.exists():
            sys.exit(f"the browser could not print the PDF:\n{r.stderr[-800:]}")
    finally:
        tmp.unlink(missing_ok=True)
    print(f"wrote {out} ({out.stat().st_size / 1024:,.0f} KB)")


if __name__ == "__main__":
    main()
