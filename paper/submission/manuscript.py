# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""The manuscript in the HHMI preprint design, and the files that join it with the other parts.

This module is run through build.py, which passes itself in as `kit`, so that the Chrome and pypdf steps are the ones
that build the Extended Data and the Supplementary Information.

The text is in text/manuscript.json: the main text, the legends of the main figures and of Extended Data Figs. 1-5, and
the Methods with their tables. A paragraph is ["p", style, text], where style is "h2", "h3", "bullet", "center" or "", and
the text carries <b>, <i>, <sup>, <sub>, <br> and <a>. A table is ["table", rows], each row a list of cell texts. The page
design follows the HHMI preprint template: US Letter, Arial headings in teal, Book Antiqua text, a running title over a
rule, and the colored band on the first page.

Figures 1-5 are placed as vector artwork, centered on one width and at one scale (100%), so that their type has the same
size on the page. Figure 5 is narrower than the others and keeps its own width.
"""
from collections import Counter
import html
import json
import math
from pathlib import Path
import re

from PIL import Image
from pypdf import PdfReader, PdfWriter
from pypdf.annotations import Link
from pypdf.generic import ArrayObject, DecodedStreamObject, DictionaryObject, NameObject, NumberObject
import pypdfium2 as pdfium

HERE = Path(__file__).resolve().parent
TEXT = HERE / "text"
PAPER = HERE.parent
MAIN_FIGURES = {n: PAPER / "main_figures" / f"figure{n}" / f"figure{n}.pdf" for n in (1, 2, 3, 4, 5)}
BAND = HERE / "template" / "first_page_band.png"
BAND_BOX = (0.95, 0.0, 24.65, 684.95)          # left, top, width, height of the band on the first page
WORD_FONTS = Path("/Applications/Microsoft Word.app/Contents/Resources/DFonts")

PAGE_W, PAGE_H = 612.0, 792.0                  # US Letter, as in the template
TOP, SIDE, BOTTOM = 72.0, 64.8, 54.0
COLUMN = PAGE_W - 2 * SIDE
BODY_H = PAGE_H - TOP - BOTTOM
FIGURE_WIDTH = 540.0                           # every main figure is centered on this width
FIGURE_SCALE = 1.0                             # and placed at this scale, so 7 pt type stays 7 pt
LEGEND_SIZE, LEGEND_LEADING = 8.0, 10.4         # as in the Extended Data, so that Figures 1-3 and 5 share a page with their legends
MIN_PAGE_MARGIN = 18.0                         # a figure wider than the text column keeps this much paper

TAG = re.compile(r"<[^>]+>")
BOLD = re.compile(r"<b>([^<]+)</b>")
TEX = re.compile(r"\\[a-zA-Z]+")
SECTIONS = {"Results": "Results", "Discussion": "Discussion", "Acknowledgements": "Acknowledgements",
            "Acknowledgments": "Acknowledgements", "Author contributions": "Author contributions",
            "Funding": "Funding", "Conflicts of interest": "Conflicts of interest",
            "Competing interests": "Competing interests", "Data and code availability": "Data and code availability",
            "AI use declaration": "AI use declaration", "Supplementary information": "Supplementary information",
            "References": "References"}
AVAILABILITY = ("Code availability", "Data availability")      # of the Methods, set under "Data and code availability"
DROPPED = ("<b>Main text:</b>", "<b>Tables</b>")      # labels in the text that the template does not use


def plain(text):
    return html.unescape(TAG.sub("", text))


def squeeze(text):
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------------------------------------- text

MAIN, FIGS, EXTENDED, METHODS = "Main text", "Figure legends", "Extended Data legends", "Methods"
CITED = re.compile(r"<sup>([\d,–\s]+)</sup>")
MARKS = re.compile(r"MATHTOKEN|\.invalid")               # marks of the build that must not reach the page


def contents():
    """The sections of the manuscript, each a list of paragraphs and tables."""
    text = json.loads((TEXT / "manuscript.json").read_text())
    return {name: text[name] for name in (MAIN, FIGS, EXTENDED, METHODS)}


def each_text(elements):
    """Every text of a section as (paragraph number, holder, slot)."""
    for k, element in enumerate(elements, 1):
        if element[0] == "p":
            yield k, element, 2
        else:
            for row in element[1]:
                for slot in range(len(row)):
                    yield k, row, slot


def split_title(inner, rest):
    """A panel letter that the title of a legend ends with belongs to the text after it."""
    inner = inner.strip()
    panel = re.match(r"(.*[.?!]) ([A-Z](?:–[A-Z])?)$", inner, re.S)
    return (panel.group(1), f"<b>{panel.group(2)}</b>{rest}") if panel else (inner, rest)


def supplementary_legends(text):
    """Title and text of the legends of Extended Data Figs. 1-5."""
    legends = {}
    for kind, style, legend in text[EXTENDED]:
        number, inner, rest = re.fullmatch(r"<b>Extended Data Fig\. (\d+)\. (.+?)</b>(.*)", legend, re.S).groups()
        inner, rest = split_title(inner, rest)
        legends[int(number)] = (inner, typeset(squeeze(rest)))
    assert sorted(legends) == [1, 2, 3, 4, 5], f"supplementary legends found for {sorted(legends)}"
    return legends


# ---------------------------------------------------------------------------------------------- typography

SUPERSCRIPT = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789−+")
SUBSCRIPT = str.maketrans("₀₁₂₃₄₅₆₇₈₉₋₊", "0123456789−+")


def typeset(text):
    """Subscripts and superscripts that are written as characters or with an underscore become real ones."""
    text = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+", lambda m: f"<sup>{m.group(0).translate(SUPERSCRIPT)}</sup>", text)
    text = re.sub(r"[₀₁₂₃₄₅₆₇₈₉₋₊]+", lambda m: f"<sub>{m.group(0).translate(SUBSCRIPT)}</sub>", text)
    text = re.sub(r"<i>([A-Za-z]+)_([A-Za-z0-9]{1,2})</i>", r"<i>\1<sub>\2</sub></i>", text)       # an index
    text = re.sub(r"<i>([A-Za-z]+)_([A-Za-z0-9]{3,})</i>", r"<i>\1</i><sub>\2</sub>", text)         # a word
    text = re.sub(r"(</[ib]>)_<i>([A-Za-z0-9]+)</i>", r"\1<sub><i>\2</i></sub>", text)
    text = re.sub(r"(</[ib]>)_([A-Za-z0-9]+)", r"\1<sub>\2</sub>", text)
    assert not re.search(r"</[ib]>_|<i>\w+_\w+</i>", text), f"a subscript was not understood: {text[:120]}"
    return text


def anchor(key, label):
    return f'<a class="x" href="https://ref.invalid/{key}">{label}</a>'


LETTER = r"[A-Z](?![a-z])"


def linked(text):
    """Citations of figures, notes and tables become links (resolved when the PDFs are written)."""
    text = re.sub(rf"Extended Data Figs?\. (\d+)(?:{LETTER}(?:–{LETTER})?)?", lambda m: anchor(f"ed{m.group(1)}", m.group(0)), text)
    text = re.sub(r"Supplementary Notes? (\d+)(?:\.(\d+))?",
                  lambda m: anchor(f"note-{m.group(1)}" + (f"-{m.group(2)}" if m.group(2) else ""), m.group(0)), text)
    text = re.sub(r"Supplementary Table (\d)", lambda m: anchor(f"st{m.group(1)}", m.group(0)), text)
    return re.sub(rf"(?<!Data )(?<![\w.])Figs?\. (\d)(?![\d.])(?:{LETTER}(?:–{LETTER})?)?", lambda m: anchor(f"fig{m.group(1)}", m.group(0)), text)


def web(text):
    """Written addresses become links. A link on words keeps its address and is underlined, since the page does not show it."""
    return re.sub(r'<a href="([^"]*)">(.*?)</a>|https?://[^\s<]*[^\s<.,;:)]',
                  lambda m: (f'<a class="x web" href="{m.group(1)}">{m.group(2)}</a>' if m.group(1)
                             else f'<a class="x" href="{m.group(0)}">{m.group(0)}</a>'), text)


def numbered(text):
    """Each number of a citation becomes a link to its entry in the reference list; of a range, the two numbers printed."""
    return re.sub(r'<sup class="cited">(.*?)</sup>',
                  lambda m: f"<sup>{re.sub(r'[0-9]+', lambda n: anchor(f'ref{n.group(0)}', n.group(0)), m.group(1))}</sup>", text)


def prepare(text):
    # A citation is in raised type and an exponent is a character, so citations are marked before typeset().
    return numbered(linked(web(typeset(CITED.sub(r'<sup class="cited">\1</sup>', text)))))


# ---------------------------------------------------------------------------------------------- structure

def main_text(elements, used):
    """Front matter, abstract, sections and references of the main text."""
    rows = [(k, e[2]) for k, e in enumerate(elements, 1) if e[0] == "p"]
    assert len(rows) == len(elements), "the main text holds a table"
    used.update((MAIN, k) for k, text in rows)
    title = BOLD.fullmatch(rows[0][1])
    assert title, f"the first paragraph is not the title: {rows[0][1][:80]}"
    out = {"title": title.group(1).strip(), "authors": rows[1][1], "affiliations": [], "notes": [], "correspondence": None,
           "front": [], "back": [], "references": [], "empty": []}
    at = 2
    while True:
        text = rows[at][1]
        if re.match(r"<sup>\s*\d", text):
            out["affiliations"].append(text)
        elif text.startswith("<sup>"):
            out["notes"].append(text)
        elif text.startswith("*"):
            out["correspondence"] = text
        else:
            break
        at += 1
    out["abstract"] = rows[at][1]
    assert 80 <= len(plain(out["abstract"]).split()) <= 400 and rows[at + 1][1] == DROPPED[0], \
        f"the abstract was not found where it is expected (¶{rows[at][0]})"
    section, head, target = None, None, out["front"]
    for number, text in rows[at + 2:]:
        name = BOLD.fullmatch(text)
        label = SECTIONS.get(name.group(1).strip().rstrip(":")) if name else None
        if label:
            if target and target[-1][0] == "h1":
                out["empty"].append(target.pop()[1])
            assert head is None, f"a heading has no text under it before ¶{number}"
            section = label
            if label not in ("Results", "Discussion"):
                target = out["back"]
            if label != "References":
                target.append(("h1", label))
        elif section == "References":
            entry = re.match(r"(\d+)\.\s+(.*)", text, re.S)
            assert entry and int(entry.group(1)) == len(out["references"]) + 1, f"reference out of order at ¶{number}"
            out["references"].append(entry.group(2))
        elif name:
            assert section == "Results", f"a bold line outside the Results at ¶{number}: {text[:60]}"
            head = name.group(1).strip()
        else:
            if head:        # the template sets the summary of a Results section in bold at the start of its text
                text = f"<b>{head}{'' if head[-1] in '.?!' else '.'}</b> {text}"
                head = None
            target.append(("p", text))
    if out["back"] and out["back"][-1][0] == "h1":
        out["empty"].append(out["back"].pop()[1])
    assert head is None and out["references"], "the main text ends in a heading, or has no references"
    return out


def figure_legends(elements, used):
    """Title and text of the legends of Figures 1-5."""
    groups = []
    for k, element in enumerate(elements, 1):
        assert element[0] == "p", "a table among the figure legends"
        text = element[2]
        if text.startswith("<b>Figure "):
            groups.append([])
        assert groups, f"text before the first legend: {text[:60]}"
        groups[-1].append(text)
        used.add((FIGS, k))
    legends = {}
    for group in groups:
        lead = re.match(r"<b>Figure (\d)\. (.+?)</b>(.*)$", group[0], re.S)
        assert lead, f"a legend does not start with its figure number: {group[0][:60]}"
        inner, rest = split_title(lead.group(2), lead.group(3))
        if inner[-1] not in ".?!":
            inner += "."
        legends[int(lead.group(1))] = (inner, squeeze(" ".join([rest, *group[1:]])))
    assert sorted(legends) == sorted(MAIN_FIGURES), f"legends found for Figures {sorted(legends)}"
    return legends


def methods(elements, used):
    """Body of the Methods, the availability statements, the tables, and the references listed after them."""
    out = {"body": [], "availability": [], "tables": [], "promoted": [], "table_parts": set(), "references": []}
    target, in_tables = out["body"], False
    for k, element in enumerate(elements, 1):
        if element[0] == "table":
            assert in_tables and out["tables"] and out["tables"][-1]["rows"] is None, f"a table without a heading at ¶{k}"
            out["tables"][-1]["rows"] = element[1]
            used.add((METHODS, k))
            out["table_parts"].add((METHODS, k))
            continue
        style, text = element[1], element[2]
        used.add((METHODS, k))
        name = squeeze(plain(text))
        table = re.fullmatch(r"(Supplementary Table \d)\. (.+)", name) if style == "h3" else None
        entry = re.match(r"(\d+)\.\s+(.*)", text, re.S) if out["tables"] and out["tables"][-1]["rows"] else None
        if entry:                                            # a reference, in the list that follows the tables
            out["references"].append((int(entry.group(1)), entry.group(2)))
        elif table:
            in_tables = True
            out["tables"].append({"label": table.group(1), "title": table.group(2), "notes": [], "rows": None})
            out["table_parts"].add((METHODS, k))
        elif text == DROPPED[1]:
            in_tables = True
        elif in_tables:
            assert out["tables"] and out["tables"][-1]["rows"] is None, f"text after the tables at ¶{k}: {text[:60]}"
            out["tables"][-1]["notes"].append(text)
            out["table_parts"].add((METHODS, k))
        elif style == "h2":
            target = out["availability"] if name in AVAILABILITY else out["body"]
            target.append(("h2", name))
        elif style == "h3":
            target.append(("h3", name))
        elif style == "bullet":
            target.append(("li", text))
        elif re.fullmatch(r"<b>[^<]+</b>\)?", text) and len(name) <= 80 and name[-1] not in ".:;,":
            target.append(("h3", name))                      # a heading that is set as a bold line
            out["promoted"].append(name)
        elif TEX.search(text) and "<" not in text:
            target.append(("eq", html.unescape(text)))       # an equation in TeX
        else:
            assert not TEX.search(plain(text)), f"TeX inside a sentence at ¶{k}: {text[:80]}"
            target.append(("p", text))
    assert all(t["rows"] for t in out["tables"]), "a table heading without its table"
    out["references"].sort(key=lambda entry: entry[0])
    return out


# ---------------------------------------------------------------------------------------------- page design

def font_faces():
    faces = {"": ("normal", "normal"), " Bold": ("bold", "normal"), " Italic": ("normal", "italic"),
             " Bold Italic": ("bold", "italic")}
    files = {name: WORD_FONTS / f"Book Antiqua{name}.ttf" for name in faces}
    if not all(path.exists() for path in files.values()):
        return "", "Palatino (Book Antiqua was not found)"
    rules = "".join(f'@font-face {{ font-family: "Book Antiqua"; font-weight: {faces[name][0]}; font-style: {faces[name][1]}; '
                    f'src: url("{path.as_uri()}"); }}\n' for name, path in files.items())
    return rules, "Book Antiqua"


def css(running_title):
    rule = "border-bottom: .5pt solid #058D96; margin-bottom: 12pt;"
    sans = "Arial, Helvetica, sans-serif"
    return font_faces()[0] + f"""
@page {{ size: {PAGE_W}pt {PAGE_H}pt; margin: {TOP}pt {SIDE}pt {BOTTOM}pt;
  @top-right {{ content: "{running_title}"; width: 100%; text-align: right; font: 10pt {sans}; color: #3382A1;
               white-space: nowrap; vertical-align: bottom; padding-bottom: 13pt; {rule} }}
  @bottom-right {{ content: counter(page); font: 10pt {sans}; color: #000; vertical-align: top; padding-top: 7pt; }} }}
@page :first {{ @top-right {{ content: none; border: 0; }} }}
html {{ font: 10pt/1.24 "Book Antiqua", Palatino, "Palatino Linotype", serif; color: #000; }}
body {{ margin: 0; }}
sub, sup {{ line-height: 0; font-size: 70%; }}
a.x {{ color: inherit; text-decoration: none; }}
a.web {{ text-decoration: underline; text-decoration-thickness: 0.5pt; text-underline-offset: 1.5pt; }}
a.mark {{ position: absolute; left: 0; top: 0; width: 1pt; height: 1pt; }}
a.end {{ position: absolute; left: 0; bottom: 0; width: 1pt; height: 1pt; }}
p {{ position: relative; margin: 0 0 6pt; text-align: justify; orphans: 2; widows: 2; }}
h1, h2, h3 {{ position: relative; font-family: {sans}; font-size: 12pt; line-height: 1.2; break-after: avoid; }}
h1 {{ font-weight: bold; color: #058D96; text-transform: uppercase; margin: 18pt 0 6pt; }}
h2 {{ font-weight: bold; color: #058D96; margin: 12pt 0 6pt; }}
h3 {{ font-weight: normal; color: #1F4D78; margin: 9pt 0 4pt; }}
h1 + h2, h2 + h3 {{ margin-top: 6pt; }}
.front p {{ font-family: {sans}; text-align: left; }}
p.title {{ font-size: 18pt; line-height: 1.15; font-weight: bold; color: #038D96; margin: 0 0 9pt; }}
p.authors {{ font-size: 10pt; margin: 0 0 6pt; }}
p.affil {{ font-size: 8pt; color: #666; margin: 0; }}
p.corr {{ font-size: 9pt; color: #333; margin: 3pt 0 10pt; }}
p.abstract {{ font: 9pt/1.3 {sans}; color: #333; text-align: left; }}
.fig {{ margin: 18pt 0 6pt; break-inside: avoid; }}
.fig.tall {{ break-inside: auto; }}
p.lead {{ break-after: avoid; }}
.figure {{ position: relative; break-inside: avoid; break-after: avoid; }}
.figure a.ph {{ position: absolute; left: 0; top: 0; width: 100%; height: 100%; display: block; }}
p.caption {{ font: {LEGEND_SIZE}pt/{LEGEND_LEADING}pt {sans}; color: #333; text-align: left; margin: 6pt 0 0; break-before: avoid; break-inside: avoid; }}
p.caption b.n {{ color: #038D96; }}
p.caption b.t {{ color: #000; }}
ul {{ margin: 0 0 6pt 16pt; padding: 0; }}
li {{ margin: 0 0 2pt; text-align: justify; }}
.display {{ margin: 3pt 0 9pt; text-align: center; break-inside: avoid; }}
.katex {{ font-size: 1.04em; }}
p.ref {{ text-align: left; padding-left: 21pt; text-indent: -21pt; margin: 0 0 3pt; break-inside: avoid; }}
h1 + p.ref, h1 + p.ref + p.ref {{ break-after: avoid; }}
p.ref span.k {{ display: inline-block; width: 21pt; text-indent: 0; }}
.fig.tall p.caption {{ break-before: page; margin-top: 0; }}
"""


def all_references(main, meth):
    """The reference list of the main text, continued by the works that only the Methods cite.

    The Methods list the works they cite after the tables, numbered on from the main text. A work that the
    main text also cites keeps its number there, and is listed once."""
    references, repeated = list(main["references"]), []
    for number, text in meth["references"]:
        if number <= len(main["references"]):
            assert squeeze(plain(text)) == squeeze(plain(main["references"][number - 1])), \
                f"the Methods list gives reference {number} differently from the main text"
            repeated.append(number)
        else:
            assert number == len(references) + 1, f"the Methods references are out of order at {number}"
            references.append(text)
    return references, repeated


def assemble(main, meth):
    """The manuscript as a list of (kind, text) in the order of the template."""
    front = (f'<div class="front"><p class="title">{main["title"]}</p><p class="authors">{main["authors"]}</p>'
             + "".join(f'<p class="affil">{text}</p>' for text in main["affiliations"] + main["notes"])
             + (f'<p class="corr">{main["correspondence"]}</p>' if main["correspondence"] else "") + "</div>")
    flow = [("raw", front), ("h1", "Abstract"), ("abstract", prepare(main["abstract"]))]
    flow += [(kind, text if kind == "h1" else prepare(text)) for kind, text in main["front"]]
    sections = [("Materials and methods", meth["body"])]
    back, current = [], None
    for kind, text in main["back"]:                      # Acknowledgements and the like, where they have text
        if kind == "h1":
            current = []
            back.append((text, current))
        else:
            current.append((kind, text))
    # The availability is stated after the main text and again, in more detail, at the end of the Methods.
    if meth["availability"] and "Data and code availability" not in [title for title, items in back]:
        back.append(("Data and code availability", []))
    for title, items in back:
        if title == "Data and code availability":
            items += meth["availability"]
    sections += back
    for title, items in sections:
        flow.append(("h1", title))
        bullets = []
        for kind, text in items + [("end", "")]:
            if kind == "li":
                bullets.append(f"<li>{prepare(text)}</li>")
                continue
            if bullets:
                flow.append(("raw", f"<ul>{''.join(bullets)}</ul>"))
                bullets = []
            if kind == "eq":
                flow.append(("raw", f'<div class="display" data-tex="{html.escape(text, quote=True)}"></div>'))
            elif kind in ("h2", "h3"):
                flow.append((kind, text))
            elif kind == "p":
                flow.append(("p", prepare(text)))
    flow.append(("h1", "References"))
    flow += [("ref", f'<span class="k">{k}.</span>{web(text)}') for k, text in enumerate(all_references(main, meth)[0], 1)]
    return flow                                          # Supplementary Tables 1-3 are set in the Supplementary Information


def element(index, kind, text):
    start = f'<a class="mark" href="https://mark.invalid/s{index}"></a>'
    if kind in ("h1", "h2", "h3"):
        return f"<{kind}>{start}{text}</{kind}>"
    if kind in ("p", "lead"):
        return f'<p{" class=lead" if kind == "lead" else ""}>{start}{text}<a class="end" href="https://mark.invalid/e{index}"></a></p>'
    if kind == "ref":
        number = re.match(r'<span class="k">(\d+)\.', text).group(1)
        return f'<p class="ref"><a class="mark" href="https://mark.invalid/ref{number}"></a>{text}</p>'
    if kind == "abstract":
        return f'<p class="abstract">{text}</p>'
    return text


def legend_below(height, legend):
    """Height of a figure with its whole legend under it, or None where a page has no room for both. The legend then
    starts the next page."""
    lines = math.ceil(len(plain(" ".join(legend))) / 126)          # of a legend, one column wide
    both = height + 6 + LEGEND_LEADING * lines
    return both if both <= BODY_H else None


def figure_block(kit, n, fig, legend):
    title, body = legend
    tall = "" if legend_below(fig.box[1], legend) else " tall"
    return (f'<div class="fig{tall}">{kit.figure_html(fig)}<p class="caption"><a class="mark" href="https://mark.invalid/cap{n}"></a>'
            f'<b class="n">Figure {n}.</b> <b class="t">| {title}</b> {prepare(body)}'
            f'<a class="end" href="https://mark.invalid/capend{n}"></a></p></div>')


def introduces(flow, index):
    """Whether this is a paragraph before an equation or a list, which stays on the page where that starts."""
    return (flow[index][0] == "p" and index + 1 < len(flow) and flow[index + 1][0] == "raw"
            and flow[index + 1][1].startswith(('<div class="display"', "<ul>")))


def page(kit, flow, chosen, figures, legends, title):
    after = {index: n for n, index in chosen.items()}
    parts = []
    for index, (kind, text) in enumerate(flow):
        if introduces(flow, index) and index not in after:
            kind = "lead"
        parts.append(element(index, kind, text))
        if index in after:
            parts.append(figure_block(kit, after[index], figures[after[index]], legends[after[index]]))
    return kit.document(title, css(title), "".join(parts), mathematics=True)


def main_figure(kit, n):
    """A main figure centered on the common width. The box that the text leaves for it is one column wide."""
    path = MAIN_FIGURES[n]
    assert len(kit.source(path).reader.pages) == 1, f"Figure {n} has more than one page"
    width, height = kit.source(path).size(1)
    assert width <= FIGURE_WIDTH + 0.01, f"Figure {n} is {width:.1f} pt wide, wider than the common {FIGURE_WIDTH:.0f} pt"
    assert FIGURE_WIDTH * FIGURE_SCALE <= PAGE_W - 2 * MIN_PAGE_MARGIN, "the figures do not fit the page at this scale"
    assert height * FIGURE_SCALE <= BODY_H, f"Figure {n} is taller than the page"
    canvas = COLUMN / FIGURE_SCALE
    piece = kit.Piece(path, 1, (0.0, 0.0, width, height), at=((canvas - width) / 2, 0.0))
    return kit.Figure(f"fig{n}", [piece], canvas, height, FIGURE_SCALE)


def type_size(kit, fig):
    """The size of most of the text of a figure as it is placed, in points."""
    piece = fig.pieces[0]
    sizes = Counter()
    for x, y, size, rotation, text in kit.source(piece.path).spans(piece.page):
        sizes[round(size * fig.scale, 1)] += len(text)
    return sizes.most_common(1)[0][0]


def body_y(rect, top=True):
    """Distance of a mark below the top of the text area of its page."""
    return PAGE_H - TOP - (rect[3] if top else rect[1])


def first_citation(flow, n):
    pattern = re.compile(rf"(?<!Data )(?<![\w.])(?:Figs?\.|Figure) ?{n}(?![\d.])")
    for index, (kind, text) in enumerate(flow):
        if kind == "p" and pattern.search(plain(text)):
            return index
    raise AssertionError(f"Figure {n} is not cited in the text")


def place_figures(kit, flow, figures, legends, title):
    """Each figure goes after a paragraph, at or soon after its first citation, where it leaves least blank paper.
    One paragraph further from the citation counts as much as 20 pt of blank paper."""
    stop = next(index for index, (kind, text) in enumerate(flow) if kind == "h1" and text == "Materials and methods")
    chosen, record = {}, {}
    for n in sorted(figures):
        layout = kit.print_pdf(page(kit, flow, chosen, figures, legends, title), f"manuscript_place{n}")
        found, marks = kit.anchors(PdfReader(str(layout)))
        first = max(first_citation(flow, n), chosen[n - 1] + 1 if n - 1 in chosen else 0)
        candidates = [index for index in range(first, stop) if flow[index][0] == "p"][:14]
        height = figures[n].box[1]
        both = legend_below(height, legends[n])

        def blank(index):
            left = BODY_H - body_y(marks[f"e{index}"][1], top=False)    # paper left under this paragraph
            if both:
                return 0.0 if left - 18 >= both or left < 16 else left
            under = left - 18 - height                                   # the legend starts the next page
            return under if under >= 0 else (left if left >= 16 else 0.0) + BODY_H - height

        cost = {index: blank(index) + 20 * rank for rank, index in enumerate(candidates)}
        chosen[n] = min(candidates, key=cost.get)
        record[n] = {"first_citation_block": first_citation(flow, n), "after_block": chosen[n],
                     "blank_expected_pt": round(blank(chosen[n]), 1)}
    return chosen, record


# ---------------------------------------------------------------------------------------------- PDF steps

def reference_links(reader):
    """Citation links that Chrome wrote, as (page index, rectangle, key).

    Chrome writes some of them twice, and adds a sliver at the foot of the page before a line that starts a page."""
    out = []
    for index, sheet in enumerate(reader.pages):
        for annotation in sheet.get("/Annots") or []:
            annotation = annotation.get_object()
            action = annotation.get("/A")
            uri = action.get_object().get("/URI") if action else None
            if uri and uri.startswith("https://ref.invalid/"):
                rect = [float(v) for v in annotation["/Rect"]]
                item = (index, rect, uri.rsplit("/", 1)[1])
                if rect[3] - rect[1] > 2 and item not in out:
                    out.append(item)
    return out


def add_links(kit, writer, pending, targets, offset=0):
    """Turn citations into links to the pages of their targets. A citation without a target here stays text."""
    added = 0
    for index, rect, key in pending:
        if key not in targets:
            continue
        target_page, target_rect = targets[key]
        height = float(writer.pages[target_page].mediabox.height)
        writer.add_annotation(offset + index, Link(rect=rect, target_page_index=target_page, fit=kit.top_of(height, target_rect)))
        added += 1
    return added


def stamp_band(writer):
    """The colored band of the template on the first page."""
    image = Image.open(BAND).convert("RGB")
    stream = DecodedStreamObject()
    stream.set_data(image.tobytes())
    stream.update({NameObject("/Type"): NameObject("/XObject"), NameObject("/Subtype"): NameObject("/Image"),
                   NameObject("/Width"): NumberObject(image.width), NameObject("/Height"): NumberObject(image.height),
                   NameObject("/ColorSpace"): NameObject("/DeviceRGB"), NameObject("/BitsPerComponent"): NumberObject(8)})
    reference = writer._add_object(stream.flate_encode())
    left, top, width, height = BAND_BOX
    draw = DecodedStreamObject()
    draw.set_data(f"q {width:.2f} 0 0 {height:.2f} {left:.2f} {PAGE_H - top - height:.2f} cm /Band Do Q\n".encode())
    first = writer.pages[0]
    contents = first.raw_get("/Contents")
    existing = contents.get_object()
    first[NameObject("/Contents")] = ArrayObject([writer._add_object(draw.flate_encode()),
                                                  *(existing if isinstance(existing, ArrayObject) else [contents])])
    resources = DictionaryObject(first["/Resources"].get_object())
    xobjects = DictionaryObject(resources["/XObject"].get_object()) if "/XObject" in resources else DictionaryObject()
    xobjects[NameObject("/Band")] = reference
    resources[NameObject("/XObject")] = xobjects
    first[NameObject("/Resources")] = resources


def transferred(sections, used, final_html, left_out=(), elsewhere=()):
    """Every paragraph, heading, list item, equation and reference of the text is in the page.

    `elsewhere` names the parts that another file sets (the tables, in the Supplementary Information)."""
    problems = []
    for name, elements in sections.items():
        for k, e in enumerate(elements, 1):
            text = e[2] if e[0] == "p" else "a table"
            if text not in DROPPED and (name, k) not in used and name != EXTENDED:      # these legends are in the Extended Data
                problems.append(f"{name}, paragraph {k} was not used: {plain(text)[:60]}")
    body = final_html.split("</head>", 1)[1].split("<script>", 1)[0]
    shown = squeeze(plain(re.sub(r'data-tex="([^"]*)"', lambda m: ">" + m.group(1) + "<", body.replace("><", "> <"))))
    shown = shown.replace(" ", "")
    for name, elements in sections.items():
        for k, holder, slot in each_text(elements):
            text = holder[slot]
            if not text or text in DROPPED or (name, k) not in used or (name, k) in elsewhere:
                continue
            if BOLD.fullmatch(text) and SECTIONS.get(BOLD.fullmatch(text).group(1).strip()) in left_out:
                continue
            equation = TEX.search(text) and "<" not in text
            wanted = squeeze(plain(html.unescape(text) if equation else typeset(text)))
            wanted = re.sub(r"^Figure \d\. ", "", wanted) if name == FIGS else wanted                 # set as "Figure 1. |"
            wanted = re.sub(r"^\d+\.\s+", "", wanted) if name in (MAIN, METHODS) else wanted         # a reference
            wanted = re.sub(r"^Supplementary Table \d\. ", "", wanted) if name == METHODS else wanted
            key = wanted.replace(" ", "").rstrip(".:")
            if key and key not in shown:
                problems.append(f"{name}, paragraph {k} is not in the page as written: {wanted[:70]}")
    return problems


def citation_numbers(sections, main_count, count):
    """Reference numbers cited in the text: those without a reference, references never cited, numbers above
    the main text's own that the main text cites, and works of the Methods list that the Methods do not cite."""
    def numbers(texts):
        cited = set()
        for text in texts:
            if re.match(r"\d+\.\s", text) or text.startswith("<sup>"):       # a reference or an affiliation
                continue
            for token in re.findall(r"<sup>([\d,–\s]+)</sup>", text):
                for part in token.replace(" ", "").split(","):
                    if part:
                        first, _, last = part.partition("–")
                        cited.update(range(int(first), int(last or first) + 1))
        return cited
    in_main = numbers(element[2] for element in sections[MAIN])
    in_methods = numbers(holder[slot] for _, holder, slot in each_text(sections[METHODS]))
    cited = in_main | in_methods
    return (sorted(n for n in cited if n > count), sorted(set(range(1, count + 1)) - cited),
            sorted(n for n in in_main if n > main_count), sorted(set(range(main_count + 1, count + 1)) - in_methods))


# ---------------------------------------------------------------------------------------------- builds

def build(kit, quality, report):
    sections = contents()
    used = set()
    main = main_text(sections[MAIN], used)
    legends = figure_legends(sections[FIGS], used)
    meth = methods(sections[METHODS], used)
    figures = {n: main_figure(kit, n) for n in MAIN_FIGURES}
    scales = {round(fig.scale, 6) for fig in figures.values()}
    assert len(scales) == 1, f"the main figures are placed at different scales: {scales}"
    sizes = {n: type_size(kit, fig) for n, fig in figures.items()}
    title = main["title"]
    authors = squeeze(plain(re.sub(r"<sup>.*?</sup>", "", main["authors"])))
    flow = assemble(main, meth)
    chosen, placement = place_figures(kit, flow, figures, legends, title)
    final_html = page(kit, flow, chosen, figures, legends, title)
    layout = kit.print_pdf(final_html, "manuscript")
    dom = kit.chrome("--dump-dom", (kit.WORK / "manuscript.html").as_uri())
    formulas, failed = dom.count("data-tex="), dom.count("data-failed=")

    composer = kit.Composer(layout)
    pending = reference_links(composer.reader)
    found, marks = composer.place(list(figures.values()))
    writer = composer.writer
    entries = {key: place for key, place in marks.items() if re.fullmatch(r"ref\d+", key)}
    internal = add_links(kit, writer, pending, found)
    cited = add_links(kit, writer, pending, entries)
    height = lambda index: float(writer.pages[index].mediabox.height)  # noqa: E731
    parent = None
    for index, (kind, text) in enumerate(flow):
        if kind in ("h1", "h2") and f"s{index}" in marks:
            sheet, rect = marks[f"s{index}"]
            item = writer.add_outline_item(title=text, page_number=sheet, parent=parent if kind == "h2" else None,
                                           fit=kit.top_of(height(sheet), rect), is_open=False)
            if kind == "h1":
                parent = item
        if index in chosen.values():
            n = next(k for k, v in chosen.items() if v == index)
            sheet, rect = found[f"fig{n}"]
            writer.add_outline_item(title=f"Figure {n} | {plain(legends[n][0]).rstrip('.')}", page_number=sheet,
                                    parent=parent, fit=kit.top_of(height(sheet), rect))
    converted, kept = composer.jpeg(quality)
    stamp_band(writer)
    target = kit.OUT / "manuscript.pdf"
    composer.write(target, title, authors)

    texts = kit.page_texts(target)
    links, missing = kit.dangling_links(target)
    comparison = kit.compare(target, composer)
    references, repeated = all_references(main, meth)
    without, uncited, early, idle = citation_numbers(sections, len(main["references"]), len(references))
    letters = {n: (kit.panel_letters(fig), kit.legend_letters(legends[n][1])) for n, fig in figures.items()}
    old = [(index, m.group(0)) for index, text in enumerate(texts, 1)
           for m in MARKS.finditer(text)]
    problems = transferred(sections, used, final_html, main["empty"], meth["table_parts"])
    cited_tables = sorted({int(n) for text in texts for n in re.findall(r"Supplementary Tables? (\d+)", squeeze(text))})
    if any(n > len(meth["tables"]) for n in cited_tables):
        problems.append(f"citations of Supplementary Tables that do not exist: {cited_tables}")
    for n in figures:
        first = marks[f"s{first_citation(flow, n)}"][0]
        if not first <= found[f"fig{n}"][0] <= first + 2:
            problems.append(f"Figure {n} is on page {found[f'fig{n}'][0] + 1}, far from its first citation on page {first + 1}")
        if marks[f"cap{n}"][0] - found[f"fig{n}"][0] not in (0, 1):
            problems.append(f"the legend of Figure {n} does not follow it")
        if marks[f"capend{n}"][0] != marks[f"cap{n}"][0]:
            problems.append(f"the legend of Figure {n} runs over two pages")
        sheet, rect = found[f"fig{n}"]
        gap = BODY_H - body_y(marks[f"e{chosen[n]}"][1], top=False) if marks[f"e{chosen[n]}"][0] < sheet else 0.0
        placement[n].update({"page": sheet + 1, "blank_before_pt": round(gap, 1),
                             "legend_page": marks[f"cap{n}"][0] + 1})
    if html.unescape(title) != kit.blocks()["title"]:
        problems.append(f"the title of the manuscript, {title!r}, is not that of text/supplementary_notes.md, {kit.blocks()['title']!r}")
    if failed:
        problems.append(f"{failed} of {formulas} formulas failed to typeset")
    if old:
        problems.append(f"build marks in the text: {old[:6]}")
    if missing:
        problems.append(f"links without a destination: {missing[:6]}")
    if without:
        problems.append(f"citations of references that do not exist: {without}")
    printed = sum(len(re.findall(r"https://ref\.invalid/ref\d", text)) for text in [text for _, text in flow]
                  + [prepare(legends[n][1]) for n in figures])
    if cited != printed or len(entries) != len(references):
        problems.append(f"{printed} reference numbers are cited and {cited} are links, to {len(entries)} of {len(references)} entries")
    if early:
        problems.append(f"the main text cites references that only the Methods list holds: {early}")
    if idle:
        problems.append(f"references of the Methods list that the Methods do not cite: {idle}")
    errors = kit.reference_errors([squeeze(text) for text in texts], kit.References(link=False))
    if errors:
        problems.append(f"citations without a target: {errors}")
    if kit.unembedded_fonts(target):
        problems.append(f"fonts not embedded: {kit.unembedded_fonts(target)}")
    if sorted(comparison, reverse=True)[0][0] > 0.02:
        problems.append(f"ink missing against the source figure: {sorted(comparison, reverse=True)[:2]}")
    notes = []
    if main["empty"]:
        notes.append(f"headings with no text under them, left out: {main['empty']}")
    if uncited:
        notes.append(f"references that the main text does not cite: {uncited}")
    if meth["references"]:
        notes.append(f"references {len(main['references']) + 1}–{len(references)} are cited only in the Methods and follow "
                     "the main text's in one list" + (f"; the Methods also list reference {', '.join(map(str, repeated))} "
                                                      "of the main text, set once" if repeated else ""))
    if meth["promoted"]:
        notes.append(f"bold lines of the Methods set as headings: {meth['promoted']}")
    for n, (shown, named) in letters.items():
        if shown != named:
            notes.append(f"Figure {n} shows panels {shown} and its legend names {named}")
    if len(set(sizes.values())) > 1:
        notes.append(f"most of the text of the main figures is not one size on the page: {sizes}")
    report["manuscript"] = {
        "file": target.name, "pages": len(texts), "megabytes": round(target.stat().st_size / 1e6, 2),
        "text_font": font_faces()[1], "formulas": formulas, "failed_formulas": failed,
        "references": len(references), "main_text_references": len(main["references"]),
        "methods_only_references": len(references) - len(main["references"]),
        "figure_width_pt": FIGURE_WIDTH, "figure_scale": FIGURE_SCALE,
        "figure_source_widths_pt": {n: round(kit.source(MAIN_FIGURES[n]).size(1)[0], 2) for n in figures},
        "figure_type_pt": sizes, "figure_text_below_5pt": {n: kit.small_text(fig) for n, fig in figures.items()},
        "figure_placement": placement, "panel_letters": {n: shown for n, (shown, named) in letters.items()},
        "links_to_figures_and_tables": internal, "links_to_references": cited, "named_links": links, "jpeg_images": converted, "lossless_images": kept,
        "standard_fonts_embedded": composer.embedded_fonts,
        "worst_lost_ink": sorted(comparison, reverse=True)[:4],
        "problems": problems, "notes": notes,
    }
    import word                                           # the same text and figures as a Word file on the template
    if word.MATHML_TO_WORD.exists():
        report["word"] = word.write(kit, main, meth, flow, chosen, legends, dom, sections, used)
    else:
        notes.append("manuscript.docx was not written, because its equations need the stylesheet that Microsoft Word installs")
    return target, pending, {key: found[key] for key in found}, marks


PARTS = {"extended_data": ("Extended Data", r"ed\d+"),       # bookmark of the part and the names of its link targets
         "supplementary_information": ("Supplementary Information", r"note-\d+(?:-\d+)?|st\d+|s\d-\d\d")}


PANELS = rf"(?:\s*{LETTER}(?:–{LETTER})?(?:,\s+{LETTER}(?:–{LETTER})?)*)?"          # panel letters: 1J–M, 2H, I
RANGE = r"(?:\s*[–-]\s*\d[\d.]*\d|\s*[–-]\s*\d|\s+to\s+\d(?:\.\d+)?)?"          # the rest of 7–9 or 3.1 to 3.18
WRITTEN = [         # a citation as a part prints it, and the name of its target
    (re.compile(rf"Extended\s+Data\s+Figs?\.\s+(\d+){RANGE}{PANELS}"), lambda m: f"ed{m[1]}"),
    (re.compile(rf"Supplementary\s+Figs?\.\s+(\d)\.(\d+){RANGE}"), lambda m: f"s{m[1]}-{int(m[2]):02d}"),
    (re.compile(rf"Supplementary\s+Notes?\s+(\d)(?:\.(\d+))?{RANGE}"), lambda m: f"note-{m[1]}" + (f"-{m[2]}" if m[2] else "")),
    (re.compile(rf"Supplementary\s+Tables?\s+(\d){RANGE}"), lambda m: f"st{m[1]}"),
    (re.compile(rf"(?<!Data\s)(?<!Supplementary\s)\bFigs?\.\s+([1-5])(?!\.?\d){RANGE}{PANELS}"), lambda m: f"figure{m[1]}"),
]


def lines_of(rects):
    """One rectangle for each line that the pieces of a citation stand on."""
    lines = []
    for x0, y0, x1, y1 in rects:
        if lines and min(y1, lines[-1][3]) - max(y0, lines[-1][1]) > 0 and x0 >= lines[-1][0]:
            last = lines[-1]
            lines[-1] = [min(x0, last[0]), min(y0, last[1]), max(x1, last[2]), max(y1, last[3])]
        else:
            lines.append([x0, y0, x1, y1])
    return lines


def written_citations(path):
    """Citations in the text of a finished PDF that are not links yet, as (page index, rectangles, key, words).

    The Extended Data and Supplementary Information print a citation of another part as plain text, because each is
    also a file of its own. The words at the start of a legend (“Extended Data Fig. 1 |”) are no citation.
    """
    document, reader = pdfium.PdfDocument(str(path)), PdfReader(str(path))
    for index, sheet in enumerate(reader.pages):
        boxes = [[float(v) for v in a.get_object()["/Rect"]] for a in sheet.get("/Annots") or []
                 if a.get_object().get("/Subtype") == "/Link"]
        page_text = document[index].get_textpage()
        text = page_text.get_text_range()
        for pattern, key in WRITTEN:
            for match in pattern.finditer(text):
                if re.match(r"\s*\|", text[match.end():match.end() + 4]):
                    continue
                start, length = match.start(), match.end() - match.start()
                assert page_text.get_text_range(start, length) == match.group(0), f"{path.name}: positions and text differ"
                rects = lines_of(page_text.get_rect(k) for k in range(page_text.count_rects(start, length)))
                x, y = (rects[0][0] + rects[0][2]) / 2, (rects[0][1] + rects[0][3]) / 2
                if not any(x0 <= x <= x1 and y0 <= y <= y1 for x0, y0, x1, y1 in boxes):
                    yield index, rects, key(match), squeeze(match.group(0))


def joined(kit, manuscript_pdf, figures, pending, report, file, names):
    """The manuscript and the named parts in one file, with the citations between them linked.

    `figures` holds the places of the main figures in the manuscript.
    """
    parts = {name: kit.OUT / f"{name}.pdf" for name in names}
    layouts = {name: kit.WORK / f"{name}_pass2.pdf" for name in parts}
    for name in parts:
        assert parts[name].exists() and layouts[name].exists(), f"{parts[name].name} has not been built"
        assert layouts[name].stat().st_mtime <= parts[name].stat().st_mtime + 120, f"{parts[name].name} is older than its layout"
    writer = PdfWriter()
    writer.append(str(manuscript_pdf), import_outline=True)
    count = {"manuscript": len(writer.pages)}
    for name in parts:
        before = len(writer.pages)
        writer.append(str(parts[name]), outline_item=PARTS[name][0], import_outline=True)
        count[name] = len(writer.pages) - before
    targets = {}
    offset = count["manuscript"]
    for name in parts:
        reader = PdfReader(str(layouts[name]))
        assert len(reader.pages) == count[name], f"{parts[name].name} and its layout differ in length"
        found, marks = kit.anchors(reader)
        for key, (index, rect) in {**marks, **found}.items():
            if re.fullmatch(PARTS[name][1], key):
                targets[key] = (offset + index, rect)
        offset += count[name]
    # The citations that the parts print as plain text: of the main figures, of each other and of themselves.
    places = {f"figure{n}": place for n, place in figures.items()} | targets
    back, outside, offset = Counter(), Counter(), count["manuscript"]
    for name in parts:
        for index, rects, key, words in written_citations(parts[name]):
            if key not in places:
                outside[words] += 1
            elif places[key][0] != offset + index:          # a citation on the page of its own target needs no link
                back[name] += 1
                add_links(kit, writer, [(offset + index, [x0 - 1, y0 - 1, x1 + 1, y1 + 1], key) for x0, y0, x1, y1 in rects], places)
        offset += count[name]
    held = "|".join(PARTS[name][1] for name in parts)
    wanted = sorted({key for _, _, key in pending if re.fullmatch(held, key)})
    absent = [key for key in wanted if key not in targets]
    added = add_links(kit, writer, [item for item in pending if item[2] in targets], targets)
    source = PdfReader(str(manuscript_pdf))
    writer.add_metadata({"/Title": source.metadata.title, "/Author": source.metadata.author,
                         "/Creator": "paper/submission/build.py"})
    target = kit.OUT / f"{file}.pdf"
    with open(target, "wb") as handle:
        writer.write(handle)
    links, missing = kit.dangling_links(target)
    built = PdfReader(str(target))
    problems = []
    if absent:
        problems.append(f"citations whose target is not in the file: {absent}")
    if missing:
        problems.append(f"links without a destination: {missing[:6]}")
    if set(names) == set(PARTS) and outside:
        problems.append(f"citations in the parts whose target is not in the file: {dict(outside)}")
    if kit.unembedded_fonts(target):
        problems.append(f"fonts not embedded: {kit.unembedded_fonts(target)}")
    if len(built.pages) != sum(count.values()):
        problems.append("pages were lost in the merge")
    report[file] = {"file": target.name, "pages": len(built.pages), "megabytes": round(target.stat().st_size / 1e6, 2),
                    "parts": count, "links_into_extended_data_notes_and_tables": added, "named_links": links,
                    "citations_linked_in_the_parts": dict(back), "citations_of_parts_not_in_the_file": dict(outside),
                    "problems": problems, "notes": []}
    return target
