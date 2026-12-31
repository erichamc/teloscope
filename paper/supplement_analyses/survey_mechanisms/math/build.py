# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Assemble the supplementary text on the mathematics of the survey mechanisms.

Reads math/intro.md, math/00_simulator.md and one named Markdown file per task (main-figure order), numbers the
sections, typesets the mathematics with the KaTeX copy in the vendor folder, and writes a
self-contained HTML reading copy and, through headless Chrome, a PDF.

    python math/build.py            # every section that exists
    python math/build.py --require-all
"""
import argparse
import base64
import html
import json
import os
from pathlib import Path
import re
import subprocess
import shutil
from tempfile import TemporaryDirectory
import sys

from markdown_it import MarkdownIt

HERE = Path(__file__).resolve().parent
FIGURE = HERE.parent
sys.path.insert(0, str(FIGURE))
from atlas import ENDPOINTS, FAMILY, task_slug  # noqa: E402

VENDOR = HERE / "vendor"
CHROME = os.environ.get("CHROME") or shutil.which("google-chrome") or shutil.which("chromium") or "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
OUTPUT = FIGURE / "survey_mechanisms_math"
TITLE = "Supplementary Text: mathematical treatment of the survey mechanisms"

STYLE = """
@page { size: A4; margin: 22mm 21mm 22mm 21mm; }
html { font-family: Helvetica, Arial, sans-serif; font-size: 10pt; line-height: 1.42; color: #17191b; }
body { max-width: 168mm; margin: 0 auto; }
h1.title { font-size: 19pt; font-weight: 400; margin: 0 0 4mm; }
h1 { font-size: 15pt; font-weight: 400; margin: 9mm 0 2mm; break-after: avoid; }
h1.task { break-before: page; border-top: 2pt solid var(--family); padding-top: 3mm; }
h2 { font-size: 11pt; font-weight: 700; margin: 5.5mm 0 1.2mm; break-after: avoid; }
h3 { font-size: 10pt; font-weight: 700; margin: 4mm 0 1mm; break-after: avoid; }
p { margin: 0 0 2.6mm; text-align: left; orphans: 3; widows: 3; }
.family { font-size: 9pt; color: var(--family-text); margin: 0 0 1mm; }
.contents { columns: 2; font-size: 9pt; margin: 3mm 0 6mm; padding: 0; list-style: none; }
.contents li { margin: 0 0 .8mm; break-inside: avoid; }
.contents a { color: inherit; text-decoration: none; }
table { border-collapse: collapse; font-size: 8.6pt; margin: 2mm 0 4mm; break-inside: avoid; }
th, td { padding: 1mm 2.4mm; border-bottom: .4pt solid #c9cdd0; text-align: left; vertical-align: top; }
th { border-bottom: .8pt solid #555; font-weight: 700; }
td[style*="right"], th[style*="right"] { text-align: right; }
code { font-family: Menlo, monospace; font-size: 8.4pt; }
.display { margin: 2.2mm 0 3mm; overflow-x: auto; break-inside: avoid; }
.katex { font-size: 1.04em; }
ul, ol { margin: 0 0 2.6mm 5mm; padding: 0; }
li { margin: 0 0 1mm; }
a { color: #175b80; }
"""

SCRIPT = """
for (const node of document.querySelectorAll('[data-tex]')) {
  try { katex.render(node.dataset.tex, node, {displayMode: node.classList.contains('display'), throwOnError: true, strict: false}); }
  catch (error) { node.textContent = node.dataset.tex; node.style.color = '#b00020'; node.dataset.failed = error.message; }
}
document.title = document.querySelectorAll('[data-failed]').length + ' math errors';
window.mathFailures = [...document.querySelectorAll('[data-failed]')].map(n => n.dataset.tex + ' :: ' + n.dataset.failed);
"""


def typeset(text):
    """Markdown to HTML, with $...$ and $$...$$ set aside for KaTeX."""
    stash = []

    def keep(match, display):
        stash.append((match.group(1).strip(), display))
        return f"MATHTOKEN{len(stash) - 1}END"

    text = re.sub(r"\$\$(.+?)\$\$", lambda m: keep(m, True), text, flags=re.S)
    text = re.sub(r"(?<![\\$])\$(?!\s)(.+?)(?<![\\\s])\$", lambda m: keep(m, False), text, flags=re.S)
    body = MarkdownIt("commonmark").enable("table").render(text)

    def restore(match):
        tex, display = stash[int(match.group(1))]
        tag, kind = ("div", "display") if display else ("span", "inline")
        return f'<{tag} class="{kind}" data-tex="{html.escape(tex, quote=True)}"></{tag}>'

    body = re.sub(r"<p>\s*MATHTOKEN(\d+)END\s*</p>", restore, body)
    return re.sub(r"MATHTOKEN(\d+)END", restore, body)


def section(path, number, family=None):
    """One numbered section. Its first heading becomes the section title."""
    text = path.read_text()
    title = re.match(r"#\s+(.+)", text).group(1).strip()
    body = typeset(text.split("\n", 1)[1])
    # Local links point into the repository and have no target in the reading copy.
    body = re.sub(r'<a href="(?!https?:)[^"]*">(.*?)</a>', r"\1", body, flags=re.S)
    anchor = f"s{number}"
    head = f'<h1 id="{anchor}">{number}. {html.escape(title)}</h1>'
    if family:
        head = (f'<h1 class="task" id="{anchor}" style="--family:{family["color"]}">{number}. {html.escape(title)}</h1>'
                f'<p class="family" style="--family-text:{family["text_color"]}">{html.escape(family["name"])}</p>')
    return anchor, f"{number}. {title}", head + body


def fonts(css):
    """Embed the KaTeX fonts so the reading copy is one file."""
    def embed(match):
        data = base64.b64encode((VENDOR/"fonts"/match.group(1)).read_bytes()).decode()
        return f"url(data:font/woff2;base64,{data}) format('woff2')"
    css = re.sub(r"url\(fonts/([\w-]+\.woff2)\)\s*format\(['\"]woff2['\"]\)", embed, css)
    return re.sub(r",\s*url\(fonts/[\w-]+\.(?:woff|ttf)\)\s*format\(['\"](?:woff|truetype)['\"]\)", "", css)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-all", action="store_true", help="Fail if any task section is missing")
    parser.add_argument("--no-pdf", action="store_true")
    args = parser.parse_args()
    parts = [("intro", HERE/"intro.md", None), ("simulator", HERE/"00_simulator.md", None)]
    missing = []
    for case in ENDPOINTS:
        path = HERE/f"{task_slug(case)}.md"
        if path.exists():
            parts.append((case, path, FAMILY[case]))
        else:
            missing.append(case)
    if missing and args.require_all:
        raise SystemExit(f"Missing sections: {missing}")
    intro = (HERE/"intro.md").read_text()
    lead = typeset(intro.split("\n", 1)[1])
    sections, contents = [], []
    for number, (name, path, family) in enumerate(parts[1:], 1):
        anchor, label, body = section(path, number, family)
        sections.append(body)
        contents.append(f'<li><a href="#{anchor}">{html.escape(label)}</a></li>')
    katex = (VENDOR / "katex.min.js").read_text().replace("</script", "<\\/script")
    page = (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{html.escape(TITLE)}</title>'
            f"<style>{fonts((VENDOR/'katex.min.css').read_text())}</style><style>{STYLE}</style></head><body>"
            f'<h1 class="title">{html.escape(TITLE)}</h1>'
            f'<h1 style="margin-top:2mm">{html.escape(re.match(r"#\s+(.+)", intro).group(1))}</h1>{lead}'
            f'<ul class="contents">{"".join(contents)}</ul>{"".join(sections)}'
            f"<script>{katex}</script>"
            f"<script>{SCRIPT}</script></body></html>")
    OUTPUT.with_suffix(".html").write_text(page)
    print("wrote", OUTPUT.with_suffix(".html"), "sections:", len(sections), "missing:", missing)
    if args.no_pdf:
        return
    with TemporaryDirectory() as profile:
        print_pdf(profile)


def print_pdf(profile):
    common = [str(CHROME), "--headless=new", "--disable-gpu", "--disable-background-networking",
              "--no-first-run", f"--user-data-dir={profile}", "--virtual-time-budget=20000"]
    url = OUTPUT.with_suffix(".html").as_uri()
    # A failed formula is printed in red with its source. Count them before printing the PDF.
    dom = subprocess.run([*common, "--dump-dom", url], capture_output=True, text=True, check=True).stdout
    failed = re.findall(r'data-failed="([^"]*)"[^>]*>([^<]*)<|data-tex="([^"]*)"[^>]*data-failed="([^"]*)"', dom)
    count = dom.count("data-failed=")
    if count:
        for tex, message in re.findall(r'data-tex="([^"]*)"[^>]*data-failed="([^"]*)"', dom)[:20]:
            print("MATH ERROR:", html.unescape(message)[:120], "|", html.unescape(tex)[:100])
        raise SystemExit(f"{count} formulas failed to typeset")
    subprocess.run([*common, "--no-pdf-header-footer", f"--print-to-pdf={OUTPUT.with_suffix('.pdf')}", url],
                   capture_output=True, text=True, check=True)
    print("wrote", OUTPUT.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
