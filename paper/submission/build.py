# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Build the manuscript, the Extended Data and the Supplementary Information as they were submitted.

Build the figures first, then run this script from the root of the repository:

    uv run --locked --group paper python paper/build.py
    uv run --locked --group paper python paper/build.py submission

The script reads the figure PDFs that the builds of the main and supplementary figures have written, and the text in
text/. Headless Chrome lays out the text around empty boxes, and pypdf places the figure pages in those boxes as vector
artwork, crops them, adds the bookmarks and stores the embedded rollout frames as JPEG. Two Chrome passes are needed,
because page numbers and the "legend on the next page" notes are only known after the first. manuscript.py sets the
manuscript, and word.py writes it as a Word file. The parts are then joined in main.pdf and preprint.pdf.

The results go to paper/submission/build, or to the folder of `--out`: extended_data.pdf, supplementary_information.pdf,
manuscript.pdf, manuscript.docx, main.pdf, preprint.pdf, and layout/report.json with the results of the checks.
`--render DIR` also writes one PNG per page. The released files beside this script are not changed.
"""
import argparse
import csv
from dataclasses import dataclass
import html
import importlib.util
import io
import json
import logging
import math
from pathlib import Path
import re
import subprocess
import sys

from fontTools import subset
from fontTools.ttLib import TTCollection
from fontTools.ttLib.tables._c_m_a_p import CmapSubtable
import numpy as np
from PIL import Image
import pypdfium2 as pdfium
from pypdf import PdfReader, PdfWriter
from pypdf.generic import (ArrayObject, DecodedStreamObject, DictionaryObject, Fit, FloatObject, NameObject,
                           NumberObject, StreamObject)

logging.getLogger("fontTools").setLevel(logging.ERROR)   # Helvetica carries tables the subsetter drops

HERE = Path(__file__).resolve().parent
PAPER = HERE.parent
ANALYSES = PAPER / "supplement_analyses"
MECH = ANALYSES / "survey_mechanisms"
CONFIGS = ANALYSES / "s_survey_configs"
ROLLOUTS = ANALYSES / "s_survey_rollouts"
TEXT = HERE / "text"
OUT = HERE / "build"                           # where the results go (--out)
WORK = OUT / "layout"                          # the layout passes and the report

sys.path.insert(0, str(MECH))
from atlas import ENDPOINTS, FAMILY, FIGURE_ROWS, task_slug  # noqa: E402
import comparisons  # noqa: E402

_spec = importlib.util.spec_from_file_location("survey_math_build", MECH / "math" / "build.py")
mathbuild = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mathbuild)
CHROME, VENDOR = mathbuild.CHROME, mathbuild.VENDOR

CASES = list(ENDPOINTS)                       # task k is CASES[k - 1] in all three notes
CARD_ORDER = [case for row in FIGURE_ROWS for case in row if case]   # order of the configuration cards
NAME = {case: ENDPOINTS[case][0] for case in CASES}
NUMBER = {case: k for k, case in enumerate(CASES, 1)}
ED_MECHANISM = {8: "109", 9: "123"}           # tasks whose mechanism figure is also an Extended Data figure

PT_PER_CM = 72 / 2.54
MIN_TYPE = 5.0                                         # smallest label of an Extended Data figure, in printed points
ED_WIDTH, ED_HEIGHT = 18 * PT_PER_CM, 24 * PT_PER_CM   # Nature's limit for an Extended Data figure
SI_MARGIN = 33.0                                       # side margin of the SI, that of the mechanism sheets
SI_WIDTH = 594.96 - 2 * SI_MARGIN                      # Chrome's A4 is 594.96 pt wide
INK = 2.0                                              # pixels per point of the ink maps
LETTER = {"A": 52, "B": 161, "C": 92, "D": 156}        # left bearings of Helvetica Bold, in 1/2048 em
HELVETICA = Path("/System/Library/Fonts/Helvetica.ttc")
STANDARD_FONTS = {"/Helvetica": ("Helvetica", 88), "/Helvetica-Bold": ("Helvetica Bold", 140)}   # full name, stem width

TITLES = {1: "Configurations of the survey tasks", 2: "Rollouts and scores of the survey tasks",
          3: "Mechanisms of the survey tasks"}
TABLES_TITLE = "Symbols, task definitions and training settings"
WORKS_TITLE = "Supplementary References"

FORBIDDEN = [r"Fig\. ?S_", r"S_survey", r"S_[a-z]{3,}", r"\[AUTHORS", r"TODO", r"MATHTOKEN", r"\.invalid",
             r"Supplementary Text", r"\bSection \d", r"last page", r"task pages?", r"\{(?:notes?|figs?|ed):",
             r"(?i)literature\s+(?:design|polic|rule)",
             r"/Users/", r"/home/", r"Dropbox"]   # local paths


# ---------------------------------------------------------------------------------------------- sources

class Source:
    """One source PDF: its pages as vector artwork, as ink maps and as positioned text."""

    def __init__(self, path):
        self.path = Path(path)
        self.reader = PdfReader(str(path))
        self.doc = pdfium.PdfDocument(str(path))
        self._image, self._spans = {}, {}

    def size(self, page):
        box = self.reader.pages[page - 1].mediabox
        assert abs(float(box.left)) < 1e-6 and abs(float(box.bottom)) < 1e-6, (self.path, page)
        return float(box.width), float(box.height)

    def image(self, page):
        if page not in self._image:
            self._image[page] = np.asarray(self.doc[page - 1].render(scale=INK).to_pil().convert("RGB"))
        return self._image[page]

    def ink(self, page, without=()):
        ink = (self.image(page) < 250).any(axis=2)
        for x0, y0, x1, y1 in without:
            ink[int(y0 * INK):int(math.ceil(y1 * INK)), int(x0 * INK):int(math.ceil(x1 * INK))] = False
        return ink

    def ink_box(self, page, within, without=(), pad=1.5):
        """Bounding box of the ink inside `within`, padded, in points from the upper left of the page."""
        x0, y0, x1, y1 = within
        ink = self.ink(page, without)[int(y0 * INK):int(y1 * INK), int(x0 * INK):int(x1 * INK)]
        rows, cols = np.flatnonzero(ink.any(axis=1)), np.flatnonzero(ink.any(axis=0))
        assert len(rows), f"no ink on {self.path.name} page {page} within {within}"
        width, height = self.size(page)
        return (max(0.0, x0 + cols[0] / INK - pad), max(0.0, y0 + rows[0] / INK - pad),
                min(width, x0 + (cols[-1] + 1) / INK + pad), min(height, y0 + (rows[-1] + 1) / INK + pad))

    def edge_ink(self, page, crop):
        """Ink pixels on the edges of a crop that lie inside the page. A clean crop cuts through none."""
        width, height = self.size(page)
        x0, y0, x1, y1 = crop
        ink = self.ink(page)
        px = lambda v, top: min(max(int(round(v * INK)), 0), top - 1)  # noqa: E731
        r0, r1, c0, c1 = px(y0, ink.shape[0]), px(y1, ink.shape[0]), px(x0, ink.shape[1]), px(x1, ink.shape[1])
        count = 0
        if y0 > 0.5:
            count += int(ink[r0, c0:c1].sum())
        if y1 < height - 0.5:
            count += int(ink[r1, c0:c1].sum())
        if x0 > 0.5:
            count += int(ink[r0:r1, c0].sum())
        if x1 < width - 0.5:
            count += int(ink[r0:r1, c1].sum())
        return count

    def spans(self, page):
        """Text of a page as (x, y from the top, size in points, rotation, string)."""
        if page not in self._spans:
            height = self.size(page)[1]
            out = []

            def visit(text, cm, tm, font, size):
                if not text.strip():
                    return
                a, b, c, d, e, f = tm
                A, B, C, D, E, F = cm
                x, y = e * A + f * C + E, e * B + f * D + F
                scale = math.hypot(a * A + b * C, a * B + b * D)
                rotation = math.degrees(math.atan2(a * B + b * D, a * A + b * C))
                out.append((x, height - y, size * scale, round(rotation), text.strip()))

            self.reader.pages[page - 1].extract_text(visitor_text=visit)
            self._spans[page] = out
        return self._spans[page]


_sources = {}


def source(path):
    path = Path(path)
    if path not in _sources:
        assert path.exists(), f"missing source figure: {path}"
        _sources[path] = Source(path)
    return _sources[path]


# ---------------------------------------------------------------------------------------------- figures

@dataclass
class Piece:
    """A rectangle of one source page, placed on the canvas of a figure."""
    path: Path
    page: int
    crop: tuple                      # x0, y0, x1, y1 on the source page, in points from its upper left
    at: tuple = (0.0, 0.0)           # upper left corner of the crop on the canvas
    drop: tuple = ()                 # rectangles whose text is removed (an old page number)


@dataclass
class Figure:
    key: str
    pieces: list
    width: float                     # canvas size in source points
    height: float
    scale: float = 1.0
    letters: tuple = ()              # (letter, left ink edge, baseline) on the canvas, added at 12 pt bold
    sheet: bool = False              # a full A4 sheet on a page without margins
    min_type: float = 0.0            # labels that the reduction brings below this printed size are set at it

    @property
    def box(self):
        return self.width * self.scale, self.height * self.scale


def whole(path, page=1):
    width, height = source(path).size(page)
    return Piece(Path(path), page, (0.0, 0.0, width, height))


def fit(width, height, max_width, max_height=None):
    scale = min(1.0, max_width / width)
    return scale if max_height is None else min(scale, max_height / height)


def single(key, path, page, max_width, max_height=None, crop=None, drop=()):
    piece = whole(path, page) if crop is None else Piece(Path(path), page, crop)
    piece.drop = tuple(drop)
    x0, y0, x1, y1 = piece.crop
    return Figure(key, [piece], x1 - x0, y1 - y0, fit(x1 - x0, y1 - y0, max_width, max_height))


MECH_PDF = MECH / "survey_mechanisms.pdf"
MECH_PAGES = json.loads((MECH / "page_index.json").read_text())
PAGE_NUMBER_ZONE = (540.0, 806.0, 596.0, 842.0)   # where the mechanism sheets print their own page number


def mechanism_pages(key):
    return list(MECH_PAGES[key])


def cut(src, page, top, bottom, above=(), below=()):
    """Crop a sheet between two horizontal cuts, after checking which text falls on each side of them."""
    spans = src.spans(page)
    for words in above:
        assert any(s[4].startswith(words) and s[1] < top for s in spans), (src.path.name, page, words)
    for words in below:
        assert any(s[4].startswith(words) and s[1] > bottom for s in spans), (src.path.name, page, words)
    width = src.size(page)[0]
    return src.ink_box(page, (0, top, width, bottom), without=[PAGE_NUMBER_ZONE])


def extended_data_figures():
    figures = {}
    for n, folder in enumerate(["s_environment", "s_sizecontrol", "s_ratio", "s_spatial_optimization", "s_bud"], 1):
        figures[n] = single(f"ed{n}", ANALYSES / folder / f"{folder}.pdf", 1, ED_WIDTH, ED_HEIGHT)

    # 6: the two overview panels of the configurations, with the seed scores below them as panel C.
    top, scores = whole(CONFIGS / "s_survey_configs.pdf", 1), whole(ROLLOUTS / "s_survey_rollouts.pdf", 1)
    gap = 8.0
    scores.at = (0.0, top.crop[3] + gap)
    height = scores.at[1] + scores.crop[3]
    figures[6] = Figure("ed6", [top, scores], top.crop[2], height, fit(top.crop[2], height, ED_WIDTH, ED_HEIGHT),
                        letters=(("C", 4.3, scores.at[1] + 12.3),))

    # 7 and 10: the overview and literature sheets, without the title, subtitle and explanatory prose.
    mech = source(MECH_PDF)
    (overview,), (literature,) = mechanism_pages("overview"), mechanism_pages("literature")
    crop = cut(mech, overview, 88, 736,
               above=["Reconstructing collective behavior", "The trained neural policy"],
               below=["The symbolic policies reach"])
    figures[7] = single("ed7", MECH_PDF, overview, ED_WIDTH, ED_HEIGHT, crop=crop)
    crop = cut(mech, literature, 82, 770, above=["Published principles and what", "Published principles related to each"],
               below=["The first principle listed"])
    figures[10] = single("ed10", MECH_PDF, literature, ED_WIDTH, ED_HEIGHT, crop=crop)

    # 8 and 9: two task sheets below their title rule. The title goes into the legend.
    for n, case in ED_MECHANISM.items():
        (page,) = mechanism_pages(case)
        crop = cut(mech, page, 52, 842, above=[NAME[case]])
        figures[n] = single(f"ed{n}", MECH_PDF, page, ED_WIDTH, ED_HEIGHT, crop=crop)
    for fig in figures.values():
        fig.min_type = MIN_TYPE
    return figures


def card_path(case):
    return CONFIGS / "panels" / f"s_survey_configs_{chr(ord('C') + CARD_ORDER.index(case))}.pdf"


def rollout_rows():
    """Family page and row of each task on the quantitative pages of the rollout figure."""
    src = source(ROLLOUTS / "s_survey_rollouts.pdf")
    rows = {}
    for page in range(2, len(src.reader.pages) + 1):
        for x, y, size, rotation, text in src.spans(page):
            if abs(x - 5) < 0.6 and rotation == 0 and (y - 44) % 87 < 0.6 and text in NAME.values():
                rows[text] = (page, round((y - 44) / 87))
    assert set(rows) == set(NAME.values()), sorted(set(NAME.values()) - set(rows))
    return rows


def supplementary_figures():
    figures = {}
    # Note 1: one unlettered configuration card per task, all cropped to the same columns.
    boxes = {case: source(card_path(case)).ink_box(1, (0, 0, *source(card_path(case)).size(1))) for case in CASES}
    left, right = min(b[0] for b in boxes.values()), max(b[2] for b in boxes.values())
    for case in CASES:
        crop = (left, boxes[case][1], right, boxes[case][3])
        figures[f"1.{NUMBER[case]}"] = single(f"s1-{NUMBER[case]:02d}", card_path(case), 1, SI_WIDTH, crop=crop)

    # Note 2: the letter line and the task's row of its family page (A-C), then its filmstrip (D).
    rollouts = ROLLOUTS / "s_survey_rollouts.pdf"
    src = source(rollouts)
    rows = rollout_rows()
    films = {}
    for page in range(2, len(src.reader.pages) + 1):
        for x, y, size, rotation, text in src.spans(page):
            if abs(size - 9) < 0.2 and y < 14 and text in NAME.values():
                films[text] = page
    assert set(films) == set(NAME.values()), sorted(set(NAME.values()) - set(films))
    for case in CASES:
        page, row = rows[NAME[case]]
        width, height = src.size(page)
        head = Piece(rollouts, page, (0.0, 14.0, width, 37.0))
        band = Piece(rollouts, page, (0.0, 37.0 + 87 * row, width, min(124.0 + 87 * row, height)), at=(0.0, 23.0))
        baseline = band.at[1] + (band.crop[3] - band.crop[1]) + 10.0
        film_width, film_height = src.size(films[NAME[case]])
        assert abs(film_width - width) < 0.01
        film = Piece(rollouts, films[NAME[case]], (0.0, 17.0, film_width, film_height), at=(0.0, baseline))
        figures[f"2.{NUMBER[case]}"] = Figure(
            f"s2-{NUMBER[case]:02d}", [head, band, film], width, baseline + film_height - 17.0,
            fit(width, 1, SI_WIDTH), letters=(("D", 4.3, baseline),))

    # Note 3: the mechanism sheets at full size, without their own page numbers.
    for case in CASES:
        sheets = []
        for index, page in enumerate(mechanism_pages(case)):
            piece = whole(MECH_PDF, page)
            piece.drop = (PAGE_NUMBER_ZONE,)
            suffix = "" if index == 0 else chr(ord("a") + index)
            sheets.append(Figure(f"s3-{NUMBER[case]:02d}{suffix}", [piece], piece.crop[2], piece.crop[3], sheet=True))
        figures[f"3.{NUMBER[case]}"] = sheets
    return figures


def figure_html(fig):
    width, height = fig.box
    over = ""
    if fig.letters:
        glyphs = "".join(
            f'<text x="{left - 12 * LETTER[letter] / 2048:.2f}" y="{baseline:.2f}">{letter}</text>'
            for letter, left, baseline in fig.letters)
        over = (f'<svg class="over" width="{width:.2f}pt" height="{height:.2f}pt" '
                f'viewBox="0 0 {fig.width:.2f} {fig.height:.2f}">{glyphs}</svg>')
    return (f'<div class="figure" style="width:{width:.2f}pt;height:{height:.2f}pt">'
            f'<a class="ph" href="https://fig.invalid/{fig.key}"></a>{over}</div>')


def mark(key):
    return f'<a class="mark" href="https://mark.invalid/{key}"></a>'


# ---------------------------------------------------------------------------------------------- text

def blocks():
    """Named blocks of text/supplementary_notes.md."""
    text = re.sub(r"<!--.*?-->", "", (TEXT / "supplementary_notes.md").read_text(), flags=re.S)
    parts = re.split(r"(?m)^=== (\w+) ===\n", text)
    return {name: body.strip() for name, body in zip(parts[1::2], parts[2::2])}


def md(text):
    return mathbuild.typeset(text)


def inline(text):
    """One paragraph of Markdown, without the enclosing <p>."""
    out = md(text).strip()
    assert out.startswith("<p>") and out.endswith("</p>") and out.count("<p>") == 1, text[:80]
    return out[3:-4]


def swap(text, old, new, count=1):
    assert text.count(old) == count, f"expected {count} of {old!r}, found {text.count(old)}"
    return text.replace(old, new)


def figure_words(text):
    """Old pointers to 'the page' become pointers to 'the figure'."""
    text = re.sub(r"\bthe task page\b", "the figure", text)
    text = re.sub(r"\bon (the|this) page\b", r"in \1 figure", text)
    return re.sub(r"\b([Tt])h(e|is) page\b", r"\1h\2 figure", text)


def clean(text, where):
    found = re.findall(r"Fig\. ?S_\w*|S_survey\w*|\bpages?\b|Section \d+|\w+\.md\b|Supplementary Text", text)
    assert not found, f"{where}: old pointers left: {sorted(set(found))}"
    return text


LETTERS = r"[A-Z](?:–[A-Z])?(?:(?:, | and )[A-Z](?:–[A-Z])?)*"


def bold_panels(text):
    """'C–H: mean action ...' at the start of a sentence becomes '**C–H**, mean action ...'."""
    return re.sub(rf"(^|(?<=[.)] ))({LETTERS}): ", lambda m: f"{m.group(1)}**{m.group(2)}**, ", text, flags=re.M)


# Sentences of the shared legend on marks that the cell rules of Extended Data Figs. 8 and 9 do not use. Colored arrows
# in Fig. 8 show the direction of a gradient, as its own legend says.
UNUSED_MARKS = (
    "A cluster of marks is a pool of released ligand.",
    "An arrowhead in a ligand's color shows that ligand raising an action and a flat bar in its color shows it lowering "
    "the action.",
    "Shading shows how far a ligand reaches from its source.",
    "A wedge shows the local gradient of a ligand and widens toward higher concentration.",
    "A curve shows the level of a ligand across the tissue.",
    "Dashed arrows show change over time or tissue motion.",
    "Colors of cells and ligands in the drawings differ from the rendering colors of the rollouts, except for the cells "
    "of Immune surveillance, which keep them.",
)


def shared_mechanism_legend(subject):
    text = (MECH / "pages" / "LEGEND.md").read_text().strip()
    lead = "**Task pages of Fig. S_survey_mechanisms.** Each page treats one task and one trained policy."
    assert text.startswith(lead)
    text = f"{subject} treats one task and one trained policy." + text[len(lead):]
    text = swap(text, "as on the last page of the figure", "as in {ed:10}")
    # The Supplementary Information lists these sources in its references.
    text = swap(text, "The first is the principle that the task's literature design implements; the others are the "
                      "closest published relatives of the learned circuit. They are functional analogies to one trained policy.",
                "They are the closest published relatives of the learned circuit and are functional analogies to one "
                "trained policy. Sources are listed in the references of the main text or in the Supplementary "
                "References.")
    return clean(text, "pages/LEGEND.md")


def task_legends():
    """Paragraphs of the legend of each task, from task_legends.md (a task on two sheets has two entries)."""
    text = (MECH / "task_legends.md").read_text()
    parts = re.split(r"(?m)^## (.+?) \(page (\d+)\)\s*$", text)
    out = {}
    for name, page, body in zip(parts[1::3], parts[2::3], parts[3::3]):
        case = next(c for c in CASES if NAME[c] == name)
        assert int(page) in mechanism_pages(case), (name, page)
        out.setdefault(case, []).extend(p.strip() for p in body.strip().split("\n\n") if p.strip())
    assert set(out) == set(CASES)
    return {case: [clean(bold_panels(p), f"task_legends.md {NAME[case]}") for p in paragraphs]
            for case, paragraphs in out.items()}


def derivation(case):
    text = (MECH / "math" / f"{task_slug(case)}.md").read_text()
    title, body = text.split("\n", 1)
    assert title.strip() == f"# {NAME[case]}", (case, title)
    body = swap(body, "Panel letters refer to the task page of Fig. S_survey_mechanisms.",
                f"Panel letters refer to {{fig:3.{NUMBER[case]}}}.")
    body = body.replace("([simulator section](00_simulator.md), §2)", "({note:3.0}, §2)")
    body = body.replace("(Section 1 gives the exact hourly step)", "({note:3.0} gives the exact hourly step)")
    return demote(md(clean(figure_words(body), f"math/{task_slug(case)}.md")))


def demote(body):
    body = re.sub(r"<(/?)h3>", r"<\1h4>", body)
    return re.sub(r"<(/?)h2>", r"<\1h3>", body)


def simulator():
    text = (MECH / "math" / "00_simulator.md").read_text()
    title, body = text.split("\n", 1)
    return title[2:].strip(), demote(md(clean(body, "math/00_simulator.md")))


def introduction():
    text = (MECH / "math" / "intro.md").read_text()
    title, body = text.split("\n", 1)
    body = swap(body, "This text gives the mathematical treatment of the mechanism extracted for each of the 18 "
                "survey tasks. It accompanies the task pages of Fig. S_survey_mechanisms, and panel letters refer "
                "to those pages.",
                "The mathematical treatment in each of Supplementary Notes 3.1 to 3.18 follows one plan, and its "
                "panel letters refer to the figure of the same section.")
    body = swap(body, "Section 1 states these rules", "{note:3.0} states these rules")
    return title[2:].strip(), md(clean(body, "math/intro.md"))


class References:
    """Expands {note:..}, {fig:..}, {figs:..} and {ed:..}, and fails on a reference without a target."""

    def __init__(self, link):
        self.link = link             # internal links, in the Supplementary Information only
        self.notes = {"1", "2", "3"} | {f"3.{k}" for k in range(0, len(CASES) + 1)}
        self.figs = {f"{n}.{k}" for n in (1, 2, 3) for k in range(1, len(CASES) + 1)}
        self.used = []

    def anchor(self, kind, number, label):
        if not self.link:
            return label
        return f'<a class="x" href="#{kind}-{number.replace(".", "-")}">{label}</a>'

    def expand(self, text):
        def one(match):
            kind, value = match.group(1), match.group(2)
            self.used.append(match.group(0))
            if kind == "ed":
                assert value.isdigit() and 1 <= int(value) <= 10, match.group(0)
                return f"Extended Data Fig. {value}"
            if kind == "note":
                assert value in self.notes, match.group(0)
                return self.anchor("note", value, f"Supplementary Note {value}")
            if kind == "fig":
                assert value in self.figs, match.group(0)
                return self.anchor("fig", value, f"Supplementary Fig. {value}")
            first, last = value.split("-")
            if kind == "notes":
                assert first in self.notes and last in self.notes, match.group(0)
                return self.anchor("note", first, f"Supplementary Notes {first}–{last}")
            assert first in self.figs and last in self.figs, match.group(0)
            return self.anchor("fig", first, f"Supplementary Figs. {first}–{last}")

        out = re.sub(r"\{(notes?|figs?|ed):([\d.\-]+)\}", one, text)
        assert not re.search(r"\{(?:notes?|figs?|ed):", out), re.search(r"\{(?:notes?|figs?|ed):[^}]*", out).group(0)
        return out


def words(fragment):
    """Word count of a legend as it is read: inline tags join their neighbors, so <b>A</b>–<b>D</b> is one word."""
    text = re.sub(r"</?(?:p|div|br|li|h\d)\b[^>]*>", " ", fragment)
    return len(html.unescape(re.sub(r"<[^>]+>", "", text)).split())


# ---------------------------------------------------------------------------------------------- pages

FONT = "Helvetica, Arial, sans-serif"

BASE_CSS = f"""
html {{ font-family: {FONT}; color: #000; }}
body {{ margin: 0; }}
.figure {{ position: relative; }}
.figure a.ph {{ position: absolute; left: 0; top: 0; width: 100%; height: 100%; display: block; }}
.figure svg.over {{ position: absolute; left: 0; top: 0; }}
.figure svg.over text {{ font-family: {FONT}; font-weight: bold; font-size: 12px; fill: #000; }}
a.mark {{ position: absolute; left: 0; top: 0; width: 1pt; height: 1pt; }}
.legend {{ position: relative; font-size: 8pt; line-height: 1.32; margin: 8pt 0 0; break-inside: avoid; }}
.legend p {{ margin: 0 0 4pt; }}
sub, sup {{ line-height: 0; }}
"""

ED_CSS = BASE_CSS + """
@page { size: A4; margin: 15mm; }
section.ed { break-before: page; }
section.ed:first-of-type { break-before: auto; }
.figure { margin: 0 auto; }
p.next { font-size: 7.5pt; color: #485963; margin: 6pt 0 0; }
"""

SI_CSS = BASE_CSS + f"""
@page {{ size: A4; margin: 46pt {SI_MARGIN}pt 50pt {SI_MARGIN}pt;
        @bottom-right {{ content: counter(page); font: 7.5pt {FONT}; color: #485963; }} }}
@page :first {{ @bottom-right {{ content: none; }} }}
@page sheet {{ margin: 0; @bottom-right {{ content: none; }} }}
html {{ font-size: 9.5pt; line-height: 1.42; color: #17191b; }}
a.x {{ color: inherit; text-decoration: none; }}
.text {{ max-width: 480pt; }}
h1 {{ position: relative; font-size: 15pt; font-weight: 400; margin: 0 0 10pt; break-before: page; break-after: avoid; }}
h2 {{ position: relative; font-size: 12pt; font-weight: 400; margin: 14pt 0 5pt; break-after: avoid; }}
h2.task {{ break-before: page; border-top: 2pt solid var(--family); padding-top: 7pt; margin-top: 0; }}
h3 {{ font-size: 10pt; font-weight: 700; margin: 12pt 0 3pt; break-after: avoid; }}
h4 {{ font-size: 9.5pt; font-weight: 700; margin: 9pt 0 2pt; break-after: avoid; }}
p {{ margin: 0 0 6.5pt; orphans: 3; widows: 3; }}
.family {{ font-size: 8.5pt; margin: 0 0 6pt; }}
section.cover {{ padding-top: 150pt; }}
section.cover .kind {{ font-size: 11pt; letter-spacing: .04em; text-transform: uppercase; color: #485963; margin: 0 0 14pt; }}
section.cover .title {{ font-size: 21pt; line-height: 1.2; margin: 0 0 16pt; max-width: 430pt; }}
section.cover .authors {{ font-size: 11pt; margin: 0 0 40pt; }}
section.contents {{ break-before: page; }}
section.contents h1 {{ break-before: auto; }}
table.toc {{ border-collapse: collapse; font-size: 9pt; margin: 0 0 14pt; }}
table.toc td, table.toc th {{ padding: 2.2pt 14pt 2.2pt 0; text-align: left; vertical-align: top; border: 0; font-weight: 400; }}
table.toc th {{ color: #485963; font-size: 8pt; border-bottom: .5pt solid #9aa3a8; }}
table.toc td.n, table.toc th.n {{ text-align: right; font-variant-numeric: tabular-nums; }}
table.toc tr.head td {{ padding-top: 8pt; }}
.figpage {{ position: relative; break-before: page; }}
.legend.shared {{ margin-top: 12pt; break-inside: auto; }}
section.sheet {{ page: sheet; position: relative; width: 100%; height: 841pt; overflow: hidden;
                break-before: page; break-after: page; }}
section.sheet .figure {{ position: absolute; left: 0; top: 0; }}
section.sheet .label {{ position: absolute; left: {SI_MARGIN}pt; top: 9pt; font-size: 7.5pt; line-height: 1; color: #485963; }}
section.sheet .number {{ position: absolute; right: {SI_MARGIN}pt; bottom: 18.2pt; font-size: 7.5pt; line-height: 1; color: #485963; }}
table.data, .body table {{ border-collapse: collapse; font-size: 8.4pt; margin: 4pt 0 10pt; break-inside: avoid; }}
.body th, .body td {{ padding: 2.4pt 6.5pt; border-bottom: .4pt solid #c9cdd0; text-align: left; vertical-align: top; }}
.body th {{ border-bottom: .8pt solid #555; font-weight: 700; }}
.body td[style*="right"], .body th[style*="right"] {{ text-align: right; }}
.works p {{ font-size: 8.5pt; line-height: 1.36; margin: 0 0 4pt; padding-left: 14pt; text-indent: -14pt; break-inside: avoid; }}
code {{ font-family: Menlo, monospace; font-size: 8pt; }}
.display {{ margin: 6pt 0 8pt; break-inside: avoid; }}
.katex {{ font-size: 1.04em; }}
ul, ol {{ margin: 0 0 6.5pt 14pt; padding: 0; }}
li {{ margin: 0 0 2.5pt; }}
.st {{ position: relative; margin: 14pt 0 20pt; break-inside: avoid; }}
.st p.caption {{ font-size: 8.5pt; line-height: 1.32; margin: 0 0 5pt; }}
table.st {{ border-collapse: collapse; width: 100%; font-size: 8.2pt; line-height: 1.3; }}
table.st th, table.st td {{ text-align: left; vertical-align: top; padding: 2.5pt 9pt 2.5pt 0; border-bottom: .4pt solid #c9cdd0;
                           font-weight: 400; }}
table.st thead th {{ border-top: .8pt solid #17191b; border-bottom: .8pt solid #17191b; font-weight: 700; }}
table.st tbody tr:last-child td {{ border-bottom: .8pt solid #17191b; }}
"""


def document(title, css, body, mathematics=False):
    head = f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{html.escape(title)}</title>'
    if mathematics:
        head += f"<style>{mathbuild.fonts((VENDOR / 'katex.min.css').read_text())}</style>"
    page = f"{head}<style>{css}</style></head><body>{body}"
    if mathematics:
        script = (VENDOR / "katex.min.js").read_text().replace("</script", "<\\/script")
        page += f"<script>{script}</script><script>{mathbuild.SCRIPT}</script>"
    return page + "</body></html>"


def extended_data_legends(refs):
    """Legends 1-7 and 10 from text/, and 8 and 9 from survey_mechanisms."""
    import manuscript
    text = (TEXT / "extended_data_legends.html").read_text()
    legends = manuscript.supplementary_legends(manuscript.contents())
    for key, title, body in re.findall(r'<section data-fig="ed(\d+)" data-title="([^"]*)">\n(.*?)\n</section>',
                                       text, flags=re.S):
        assert int(key) not in legends, f"two legends for Extended Data Fig. {key}"
        legends[int(key)] = (title, refs.expand(body.strip()))
    entries = task_legends()
    shared = shared_mechanism_legend("The figure")
    for sentence in UNUSED_MARKS:
        shared = swap(shared, sentence + " ", "")
    for n, case in ED_MECHANISM.items():
        k = NUMBER[case]
        body = " ".join([shared, *entries[case],
                         f"The mechanism is derived in {{note:3.{k}}}, where this figure is {{fig:3.{k}}}."])
        legends[n] = (f"Mechanism of the trained policy in the {NAME[case].lower()} task.", refs.expand(inline(body)))
    assert sorted(legends) == list(range(1, 11)), sorted(legends)
    return legends


def extended_data_html(figures, legends, legend_next=()):
    parts = []
    for n in range(1, 11):
        title, body = legends[n]
        note = f'<p class="next">Extended Data Fig. {n}. The legend is on the next page.</p>' if n in legend_next else ""
        parts.append(f'<section class="ed">{figure_html(figures[n])}{note}'
                     f'<div class="legend">{mark(f"legend-ed{n}")}<b>Extended Data Fig. {n} | {title}</b> {body}</div>'
                     f"</section>")
    return document("Extended Data", ED_CSS, "".join(parts))


def measurements(text, figures):
    """The quantity plotted in A of each rollout figure, checked against the label printed on its y axis."""
    src = source(ROLLOUTS / "s_survey_rollouts.pdf")
    rows = rollout_rows()
    out = {}
    for line in text.splitlines():
        name, definition = (part.strip() for part in line.split("|", 1))
        label = definition.split(":", 1)[0]
        page, row = rows[name]
        printed = [s[4] for s in src.spans(page) if s[3] == 90 and s[0] < 40 and 37 + 87 * row <= s[1] < 124 + 87 * row]
        assert printed == [label], f"{name}: the y axis of A reads {printed}, the legend says {label!r}"
        out[name] = definition
    assert set(out) == set(NAME.values())
    return out


def rollout_facts():
    """Per task: the outcome on the right of C, its label, the pictured training seed and the filmstrip hours."""
    selected = {}
    with open(ROLLOUTS / "selected_worlds.csv") as handle:
        for row in csv.DictReader(handle):
            selected.setdefault(row["survey"], row)
    src = source(ROLLOUTS / "s_survey_rollouts.pdf")
    rows = rollout_rows()
    facts = {}
    for case in CASES:
        page, row = rows[NAME[case]]
        labels = [s[4] for s in src.spans(page)
                  if s[3] == 0 and s[0] > 400 and 108 + 87 * row < s[1] < 118 + 87 * row and not re.fullmatch(r"[\d.−-]+", s[4])]
        assert len(labels) == 1, (case, labels)
        film = json.loads((ROLLOUTS / "film_frames" / case / "manifest.json").read_text())
        record = selected[case]
        assert int(record["selected_seed"]) == int(film["training_seed"]), case
        hours = [float(h) for h in film["hours"]]
        steps = {round(b - a, 6) for a, b in zip(hours, hours[1:])}
        assert len(hours) == 9 and len(steps) == 1, (case, hours)
        facts[case] = {"outcome": record["outcome"], "label": labels[0], "seed": int(film["training_seed"]),
                       "step": steps.pop(), "end": hours[-1], "base": record["in_base_series"] == "True"}
    return facts


def card_seeds():
    cards = json.loads((CONFIGS / "inputs.json").read_text())
    assert [card["survey"] for card in cards] == CARD_ORDER
    return {card["survey"]: int(card["seed"]) for card in cards}


def number(value):
    return f"{value:g}"


def supplementary_tables():
    """Supplementary Tables 1-3, from the end of the Methods in text/manuscript.json."""
    import manuscript
    tables = manuscript.methods(manuscript.contents()[manuscript.METHODS], set())["tables"]
    assert [t["label"] for t in tables] == [f"Supplementary Table {k}" for k in range(1, len(tables) + 1)] and tables
    cell = lambda text: re.sub(r"Supplementary Note (\d+(?:\.\d+)?)", r"{note:\1}", manuscript.typeset(text))  # noqa: E731
    return [{"title": t["title"], "notes": [cell(n) for n in t["notes"]], "rows": [[cell(c) for c in row] for row in t["rows"]]}
            for t in tables]


def table_html(k, table):
    head, *body = table["rows"]
    rows = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in body)
    return (f'<div class="st" id="st-{k}">{mark(f"st{k}")}<p class="caption"><b>Supplementary Table {k} | {table["title"]}.</b> '
            f'{" ".join(table["notes"])}</p><table class="st"><thead><tr>{"".join(f"<th>{c}</th>" for c in head)}</tr></thead>'
            f"<tbody>{rows}</tbody></table></div>")


def tables_shown(tables, page_html):
    """Cells and captions of the tables that are not in the page as the manuscript has them."""
    flat = lambda text: re.sub(r"\s+", "", html.unescape(re.sub(r"<[^>]+>", "", text)))  # noqa: E731
    shown = flat(page_html.split("</head>", 1)[1])
    refs = References(link=False)
    return [text for table in tables for text in [table["title"], *table["notes"], *(c for row in table["rows"] for c in row)]
            if flat(refs.expand(text)) not in shown]


def cited_works():
    """Citations of the published principles in the mechanism figures and Extended Data Fig. 10, by author and year."""
    sources = [entry[1] for case, entry in comparisons.PRECEDENTS.items() if case in CASES]
    sources += [cites for case in CASES for statement, cites in comparisons.RELATED[case]]
    return {label for cites in sources for label, link in cites}


def supplementary_references(text):
    """Entries of the works that the figures cite and the reference list of the main text does not hold."""
    import manuscript
    works = dict(line.split(" | ", 1) for line in text.splitlines())
    listed = manuscript.main_text(manuscript.contents()[manuscript.MAIN], set())["references"]
    listed = [html.unescape(re.sub(r"<[^>]+>", "", entry)) for entry in listed]

    def in_main(label):
        """The entry opens with the first author, has the year, and has one, two or more authors as the citation does."""
        names, year = label.rsplit(", ", 1)
        first, *second = names.replace(" et al.", "").split(" & ")
        return [entry for entry in listed if entry.startswith(first + ", ") and entry.endswith(f"({year}).")
                and all(f"& {name}, " in entry for name in second)]

    cited = cited_works()
    assert not (twice := [label for label in cited if len(in_main(label)) > 1]), f"which reference is meant: {twice}"
    absent = {label for label in cited if not in_main(label)}
    assert set(works) == absent, f"no reference: {sorted(absent - set(works))}; not needed: {sorted(set(works) - absent)}"
    return list(works.values())


def supplement_html(figures, refs, pages=None):
    """The Supplementary Information. `pages` maps a mark to its page number, once a first pass has found them."""
    text = blocks()
    page_of = (lambda key: str(pages[key])) if pages else (lambda key: "000")
    legends = task_legends()
    facts = rollout_facts()
    seeds = card_seeds()
    plotted = measurements(text["measurements"], figures)
    for case in CASES:
        assert seeds[case] == facts[case]["seed"], f"{case}: card and filmstrip show different training seeds"
    out = []

    # Title page and contents.
    out.append(f'<section class="cover"><p class="kind">Supplementary Information</p>'
               f'<p class="title">{html.escape(text["title"])}</p><p class="authors">{html.escape(text["authors"])}</p>'
               f'<div class="text"><p>{inline(text["front"])}</p><p>{inline(text["generated"])}</p></div></section>')
    rows = []
    tables = supplementary_tables()
    rows.append(f'<tr class="head"><td colspan="4"><a class="x" href="#tables">Supplementary Tables 1–{len(tables)} | '
                f'{TABLES_TITLE}</a></td><td class="n">{page_of("tables")}</td></tr>')
    for n in (1, 2, 3):
        rows.append(f'<tr class="head"><td colspan="4"><a class="x" href="#note-{n}">Supplementary Note {n} | '
                    f'{TITLES[n]}</a></td><td class="n">{page_of(f"note-{n}")}</td></tr>')
    task_rows = [f'<tr><th>Task</th><th class="n">Configuration</th><th class="n">Rollouts</th>'
                 f'<th class="n">Mechanism</th></tr>',
                 f'<tr><td>The simulated cell and its environment</td><td class="n"></td><td class="n"></td>'
                 f'<td class="n"><a class="x" href="#note-3-0">Note 3.0, p. {page_of("note-3-0")}</a></td></tr>']
    for case in CASES:
        k = NUMBER[case]
        task_rows.append(
            f'<tr><td>{k}. {NAME[case]}</td>'
            f'<td class="n"><a class="x" href="#fig-1-{k}">Fig. 1.{k}, p. {page_of(f"fig-1-{k}")}</a></td>'
            f'<td class="n"><a class="x" href="#fig-2-{k}">Fig. 2.{k}, p. {page_of(f"fig-2-{k}")}</a></td>'
            f'<td class="n"><a class="x" href="#note-3-{k}">Note 3.{k}, p. {page_of(f"note-3-{k}")}</a></td></tr>')
    rows.append(f'<tr class="head"><td colspan="4"><a class="x" href="#references">{WORKS_TITLE}</a></td>'
                f'<td class="n">{page_of("references")}</td></tr>')
    out.append(f'<section class="contents"><h1>Contents</h1><table class="toc">{"".join(rows)}</table>'
               f'<table class="toc">{"".join(task_rows)}</table>'
               f'<div class="text"><p>Each Supplementary Note 3.<i>k</i> contains Supplementary Fig. 3.<i>k</i>, its '
               f"legend and the mathematical treatment of the mechanism.</p></div></section>")

    # Supplementary Tables, which the Methods cite.
    out.append(f'<h1 id="tables">{mark("tables")}Supplementary Tables 1–{len(tables)} | {TABLES_TITLE}</h1>'
               f'<div class="text"><p>{inline(text["tables"])}</p></div>'
               + "".join(table_html(k, table) for k, table in enumerate(tables, 1)))

    def note_head(n):
        return (f'<h1 id="note-{n}">{mark(f"note-{n}")}Supplementary Note {n} | {TITLES[n]}</h1>'
                f'<div class="text"><p>{inline(text[f"note{n}"])}</p></div>')

    # Note 1.
    out.append(note_head(1))
    out.append(f'<div class="legend shared"><b>Supplementary Figs. 1.1–1.{len(CASES)} | Configuration of each survey '
               f'task.</b> {inline(text["legend1"])}</div>')
    for case in CASES:
        k = NUMBER[case]
        legend = (f"<b>Supplementary Fig. 1.{k} | {NAME[case]}: task configuration.</b> Task family, "
                  f"{FAMILY[case]['name'].lower()}. Pictured policy, training seed {seeds[case]}. Rollouts and scores "
                  f"of this task are shown in {{fig:2.{k}}} and its mechanism in {{fig:3.{k}}}.")
        assert not panel_letters(figures[f"1.{k}"]), f"Supplementary Fig. 1.{k} carries a panel letter"
        out.append(f'<div class="figpage" id="fig-1-{k}">{mark(f"fig-1-{k}")}{figure_html(figures[f"1.{k}"])}'
                   f'<div class="legend">{mark(f"legend-1-{k}")}{legend}</div></div>')

    # Note 2.
    out.append(note_head(2))
    out.append(f'<div class="legend shared"><b>Supplementary Figs. 2.1–2.{len(CASES)} | Rollouts and scores of each '
               f'survey task.</b> {inline(text["legend2"])}</div>')
    for case in CASES:
        k, fact = NUMBER[case], facts[case]
        label, definition = plotted[NAME[case]].split(":", 1)
        outcome = fact["outcome"][0].lower() + fact["outcome"][1:]
        parts = [f"**Supplementary Fig. 2.{k} | {NAME[case]}: rollouts and scores.**",
                 f"**A**, ‘{label}’, {definition.strip()[0].lower() + definition.strip()[1:]}",
                 f"**C**, right, ‘{fact['label']}’, {outcome}.",
                 f"**D**, Policy of training seed {fact['seed']}, shown every {number(fact['step'])} h up to "
                 f"{number(fact['end'])} h."]
        if not fact["base"]:
            raise ValueError(f"The pictured policy of {NAME[case]} is not one of the three in A and B")
        if NAME[case] == "Signal relay":
            parts.append(text["relay"])
        parts.append(f"The configuration of this task is given in {{fig:1.{k}}} and its mechanism in {{fig:3.{k}}}.")
        shown, named = panel_letters(figures[f"2.{k}"]), legend_letters(inline(text["legend2"]), inline(" ".join(parts)))
        assert shown == named, f"Supplementary Fig. 2.{k} shows panels {shown} and its legends name {named}"
        out.append(f'<div class="figpage" id="fig-2-{k}">{mark(f"fig-2-{k}")}{figure_html(figures[f"2.{k}"])}'
                   f'<div class="legend">{mark(f"legend-2-{k}")}{inline(" ".join(parts))}</div></div>')

    # Note 3.
    intro_title, intro_body = introduction()
    out.append(note_head(3))
    out.append(f'<div class="text body"><h2>{html.escape(intro_title)}</h2>{intro_body}</div>')
    out.append(f'<div class="legend shared"><b>Supplementary Figs. 3.1–3.{len(CASES)} | Mechanism of each survey task: '
               f'shared legend.</b> {inline(shared_mechanism_legend("Each figure"))}</div>')
    simulator_title, simulator_body = simulator()
    out.append(f'<h2 class="task" id="note-3-0" style="--family:#9aa3a8">{mark("note-3-0")}Supplementary Note 3.0 | '
               f'{html.escape(simulator_title)}</h2><div class="text body">{simulator_body}</div>')
    also = {case: n for n, case in ED_MECHANISM.items()}
    for case in CASES:
        k, family = NUMBER[case], FAMILY[case]
        sheets = figures[f"3.{k}"]
        for index, sheet in enumerate(sheets):
            ids = f' id="note-3-{k}"' if index == 0 else ""
            marks = mark(f"note-3-{k}") + mark(f"fig-3-{k}") if index == 0 else ""
            anchor = f'<div id="fig-3-{k}" style="height:0"></div>' if index == 0 else ""
            label = f"Supplementary Note 3.{k} · Supplementary Fig. 3.{k}" + (", continued" if index else "")
            out.append(f'<section class="sheet"{ids}>{anchor}{marks}{figure_html(sheet)}'
                       f'<div class="label">{label}</div><div class="number">{mark(f"sheet-{sheet.key}")}'
                       f'{page_of(f"sheet-{sheet.key}") if pages else ""}</div></section>')
        paragraphs = list(legends[case])
        tail = (f"Marks and panel types are explained in the shared legend at the start of {{note:3}}.")
        if case in also:
            tail = f"This figure is also {{ed:{also[case]}}}. " + tail
        sheets_note = f" The figure occupies {len(sheets)} pages." if len(sheets) > 1 else ""
        body = "".join(f"<p>{inline(p)}</p>" for p in [*paragraphs, tail])
        shown = "".join(sorted("".join(panel_letters(sheet) for sheet in sheets)))
        named = legend_letters(inline(shared_mechanism_legend("Each figure")), body)
        assert shown == named, f"Supplementary Fig. 3.{k} shows panels {shown} and its legends name {named}"
        out.append(f'<h2 class="task" style="--family:{family["color"]}">Supplementary Note 3.{k} | {NAME[case]}</h2>'
                   f'<p class="family" style="color:{family["text_color"]}">{html.escape(family["name"])}</p>'
                   f'<div class="legend" style="break-inside:auto">{mark(f"legend-3-{k}")}<p><b>Supplementary Fig. 3.{k} | '
                   f"{NAME[case]}: mechanism of the trained policy.</b>{sheets_note}</p>{body}</div>"
                   f'<div class="text body"><h3>Mathematical treatment</h3>{derivation(case)}</div>')
    out.append(f'<h1 id="references">{mark("references")}{WORKS_TITLE}</h1>'
               f'<div class="text"><p>{inline(text["references"])}</p></div><div class="text works">'
               + "".join(f"<p>{inline(entry)}</p>" for entry in supplementary_references(text["works"])) + "</div>")
    page = document("Supplementary Information", SI_CSS, refs.expand("".join(out)), mathematics=True)
    missing = tables_shown(tables, page)
    assert not missing, f"table text that is not in the page as the manuscript has it: {missing[:4]}"
    return page


# ---------------------------------------------------------------------------------------------- Chrome

def chrome(*arguments):
    command = [str(CHROME), "--headless=new", "--disable-gpu", "--no-sandbox", "--virtual-time-budget=30000", *arguments]
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout


def print_pdf(page_html, stem):
    WORK.mkdir(exist_ok=True)
    source_html, target = WORK / f"{stem}.html", WORK / f"{stem}.pdf"
    source_html.write_text(page_html)
    target.unlink(missing_ok=True)
    chrome("--no-pdf-header-footer", f"--print-to-pdf={target}", source_html.as_uri())
    assert target.exists(), f"Chrome wrote no PDF for {stem}"
    return target


def failed_formulas(page_html, stem):
    WORK.mkdir(exist_ok=True)
    path = WORK / f"{stem}.html"
    path.write_text(page_html)
    dom = chrome("--dump-dom", path.as_uri())
    assert dom.count("data-tex=") > 100, "the mathematics was not typeset"
    failures = re.findall(r'data-tex="([^"]*)"[^>]*data-failed="([^"]*)"', dom)
    for tex, message in failures[:20]:
        print("MATH ERROR:", html.unescape(message)[:120], "|", html.unescape(tex)[:100])
    return dom.count("data-failed="), dom.count("data-tex=")


def anchors(reader):
    """Placeholders and marks that Chrome wrote as link annotations: key -> (page index, rectangle)."""
    figures, marks = {}, {}
    for index, page in enumerate(reader.pages):
        for annotation in page.get("/Annots") or []:
            annotation = annotation.get_object()
            uri = (annotation.get("/A") or {}).get("/URI") if annotation.get("/A") else None
            if not uri:
                continue
            rect = [float(v) for v in annotation["/Rect"]]
            if uri.startswith("https://fig.invalid/"):
                key = uri.rsplit("/", 1)[1]
                assert key not in figures, f"figure {key} placed twice"
                figures[key] = (index, rect)
            elif uri.startswith("https://mark.invalid/"):
                marks[uri.rsplit("/", 1)[1]] = (index, rect)
    return figures, marks


# ---------------------------------------------------------------------------------------------- composing

TEXT_BLOCK = re.compile(rb"q\n(\S+) (\S+) (\S+) (\S+) (\S+) (\S+) cm\nBT\n((?:(?!\nBT\n|\nET\n).)*)\nET\nQ\n", re.S)


def hidden(x, y, keep, drop):
    """True if a string that starts at (x, y) is outside every rectangle of `keep` or inside one of `drop`."""
    shown = any(x0 - 2 <= x <= x1 + 2 and y0 - 2 <= y <= y1 + 2 for x0, y0, x1, y1 in keep)
    return not shown or any(x0 <= x <= x1 and y0 <= y <= y1 for x0, y0, x1, y1 in drop)


def strip_text(data, height, keep, drop):
    """Remove the text of a page that a figure does not show (a title that moved to the legend, a page number).

    matplotlib writes each string as `q <matrix> cm BT ... ET Q`, so the matrix gives where the string starts.
    A string is kept if it starts inside a rectangle of `keep` and outside every rectangle of `drop`.
    """
    removed = []

    def one(match):
        x, y = float(match.group(5)), height - float(match.group(6))
        if not hidden(x, y, keep, drop):
            return match.group(0)
        removed.append((x, y))
        return b""

    return TEXT_BLOCK.sub(one, data), removed


def pdf_strings(array):
    """The strings of a TJ array as bytes, and the sum of its numbers (kerning, in thousandths of an em)."""
    out, kern, i = [], 0.0, 0
    escapes = {ord("n"): 10, ord("r"): 13, ord("t"): 9, ord("b"): 8, ord("f"): 12}
    while i < len(array):
        ch = array[i]
        if ch == 0x28:                                   # "(": a string, read to its closing parenthesis
            depth, i, text = 1, i + 1, bytearray()
            while depth:
                ch = array[i]
                if ch == 0x5C:                           # backslash
                    nxt = array[i + 1]
                    if 0x30 <= nxt <= 0x37:
                        digits = bytes(array[i + 1:i + 4]).rstrip(b"89")
                        k = 1
                        while k < 3 and i + 1 + k < len(array) and 0x30 <= array[i + 1 + k] <= 0x37:
                            k += 1
                        text.append(int(bytes(array[i + 1:i + 1 + k]), 8) & 0xFF)
                        i += 1 + k
                        continue
                    if nxt in (10, 13):
                        i += 2
                        continue
                    text.append(escapes.get(nxt, nxt))
                    i += 2
                    continue
                depth += (ch == 0x28) - (ch == 0x29)
                if depth:
                    text.append(ch)
                i += 1
            out.append(bytes(text))
        elif ch in b"+-.0123456789":
            j = i
            while j < len(array) and array[j] in b"+-.0123456789":
                j += 1
            kern += float(array[i:j])
            i = j
        else:
            i += 1
    return out, kern


def glyph_widths(font):
    """Width of each two-byte code of a composite font, in thousandths of an em; None for another kind of font."""
    font = font.get_object()
    if font.get("/Subtype") != "/Type0" or font.get("/Encoding") not in ("/Identity-H",):
        return None
    descendant = font["/DescendantFonts"][0].get_object()
    default, widths, table = float(descendant.get("/DW", 1000)), {}, list(descendant.get("/W", []))
    i = 0
    while i < len(table):
        first, item = int(table[i]), table[i + 1].get_object() if hasattr(table[i + 1], "get_object") else table[i + 1]
        if isinstance(item, list):
            for k, width in enumerate(item):
                widths[first + k] = float(width)
            i += 2
        else:
            for code in range(first, int(item) + 1):
                widths[code] = float(table[i + 2])
            i += 3
    return lambda code: widths.get(code, default)


def raise_small_text(data, fonts, floor, scale):
    """Set at `floor` printed points the labels that a reduction by `scale` brings below it.

    Only strings that the source sets at `floor` or more are changed, so subscripts and superscripts stay as drawn.
    A string keeps its baseline and its center. Returns the new page content and the number of strings changed.
    """
    widths, raised = {}, []

    def one(match):
        a, b, c, d, e, f = (float(match.group(i)) for i in range(1, 7))
        body = match.group(7)
        named = re.findall(rb"/(\S+) ([\d.]+) Tf", body)
        arrays = re.findall(rb"\[(.*)\] TJ", body, flags=re.S)
        if len(named) != 1 or len(arrays) != 1:
            return match.group(0)
        name, size = "/" + named[0][0].decode("latin1"), float(named[0][1])
        printed = size * math.hypot(a, b) * scale
        if size * math.hypot(a, b) < floor - 0.01 or printed >= floor - 0.01:
            return match.group(0)
        if name not in widths:
            widths[name] = glyph_widths(fonts[name]) if name in fonts else None
        if widths[name] is None:
            return match.group(0)
        strings, kern = pdf_strings(arrays[0])
        codes = [int.from_bytes(text[i:i + 2], "big") for text in strings for i in range(0, len(text) - 1, 2)]
        width = (sum(widths[name](code) for code in codes) - kern) / 1000 * size      # of the string, in its own units
        k = floor / printed
        shift = (k - 1) * width / 2
        matrix = (k * a, k * b, k * c, k * d, e - shift * a, f - shift * b)
        raised.append(printed)
        return b"q\n" + " ".join(f"{v:.6f}".rstrip("0").rstrip(".") for v in matrix).encode() + b" cm\nBT\n" + body + b"\nET\nQ\n"

    return TEXT_BLOCK.sub(one, data), len(raised)


def strippable(src, page, data):
    """True if every string that a PDF reader finds on the page is one of the blocks strip_text would see."""
    height = src.size(page)[1]
    starts = {(round(float(m.group(5)), 0), round(height - float(m.group(6)), 0)) for m in TEXT_BLOCK.finditer(data)}
    near = lambda x, y: any((round(x) + dx, round(y) + dy) in starts for dx in (-1, 0, 1) for dy in (-1, 0, 1))  # noqa: E731
    return bool(starts) and all(near(s[0], s[1]) for s in src.spans(page))


class Composer:
    """Places source pages into the boxes that Chrome left empty."""

    def __init__(self, layout_pdf):
        self.reader = PdfReader(str(layout_pdf))
        self.writer = PdfWriter(clone_from=self.reader)
        self.forms = {}
        self.placed = []          # (figure key, piece, page index, rectangle on the page, scale)
        self.removed_text = 0
        self.unstripped = set()
        self.raised_text = {}     # figure key: number of labels set at the smallest type size

    def form(self, piece, keep, fig=None):
        raise_type = bool(fig and fig.min_type and fig.scale < 1)
        key = (piece.path, piece.page, tuple(keep), tuple(piece.drop), fig.key if raise_type else None)
        if key in self.forms:
            return self.forms[key]
        src = source(piece.path)
        page = src.reader.pages[piece.page - 1]
        width, height = src.size(piece.page)
        data = page.get_contents().get_data()
        if any(hidden(s[0], s[1], keep, piece.drop) for s in src.spans(piece.page)):
            if strippable(src, piece.page, data):
                data, removed = strip_text(data, height, keep, piece.drop)
                self.removed_text += len(removed)
            else:
                self.unstripped.add((piece.path.name, piece.page))
        resources = page["/Resources"].get_object()
        if raise_type:
            fonts = resources["/Font"].get_object() if "/Font" in resources else {}
            data, count = raise_small_text(data, fonts, fig.min_type, fig.scale)
            self.raised_text[fig.key] = self.raised_text.get(fig.key, 0) + count
        used = {name.decode("latin1") for name in re.findall(rb"/(\S+)\s+Do\b", data)}
        pruned = DictionaryObject()
        for name in resources:
            if name == "/XObject":
                objects = resources[name].get_object()
                pruned[NameObject(name)] = DictionaryObject(
                    {NameObject(n): objects.raw_get(n) for n in objects if n[1:] in used})
            else:
                pruned[NameObject(name)] = resources.raw_get(name)
        stream = DecodedStreamObject()
        stream.set_data(data)
        stream.update({NameObject("/Type"): NameObject("/XObject"), NameObject("/Subtype"): NameObject("/Form"),
                       NameObject("/BBox"): ArrayObject([FloatObject(0), FloatObject(0), FloatObject(width), FloatObject(height)]),
                       NameObject("/Resources"): pruned})
        clone = stream.flate_encode().clone(self.writer)
        reference = getattr(clone, "indirect_reference", None)
        if reference is None or reference.pdf is not self.writer:
            reference = self.writer._add_object(clone)
        self.forms[key] = reference
        return reference

    def place(self, figures):
        found, marks = anchors(self.reader)
        by_key = {fig.key: fig for fig in figures}
        assert set(found) == set(by_key), (sorted(set(by_key) - set(found)), sorted(set(found) - set(by_key)))
        per_page = {}
        for key, (index, rect) in found.items():
            per_page.setdefault(index, []).append((by_key[key], rect))
        for index, items in per_page.items():
            page = self.writer.pages[index]
            operations, names = [], {}
            for fig, rect in items:
                left, top, scale = rect[0], rect[3], fig.scale
                keeps = {}
                for piece in fig.pieces:
                    keeps.setdefault((piece.path, piece.page), []).append(piece.crop)
                for piece in fig.pieces:
                    reference = self.form(piece, keeps[(piece.path, piece.page)], fig)
                    name = names.setdefault(reference.idnum, f"SrcFig{len(names)}")
                    names[reference.idnum] = name
                    x0, y0, x1, y1 = piece.crop
                    height = source(piece.path).size(piece.page)[1]
                    clip_x, clip_w = left + scale * piece.at[0], scale * (x1 - x0)
                    clip_top = top - scale * piece.at[1]
                    clip_h = scale * (y1 - y0)
                    e = left + scale * (piece.at[0] - x0)
                    f = top - scale * (piece.at[1] + height - y0)
                    operations.append(f"q {clip_x:.3f} {clip_top - clip_h:.3f} {clip_w:.3f} {clip_h:.3f} re W n "
                                      f"{scale:.6f} 0 0 {scale:.6f} {e:.3f} {f:.3f} cm /{name} Do Q")
                    self.placed.append((fig.key, piece, index, (clip_x, clip_top - clip_h, clip_x + clip_w, clip_top), scale))
                    names[f"ref{reference.idnum}"] = reference
            under = DecodedStreamObject()
            under.set_data(("\n".join(operations) + "\n").encode())
            under = self.writer._add_object(under.flate_encode())
            contents = page.raw_get("/Contents")
            existing = contents.get_object()
            page[NameObject("/Contents")] = ArrayObject([under, *(existing if isinstance(existing, ArrayObject) else [contents])])
            resources = DictionaryObject(page["/Resources"].get_object())
            xobjects = DictionaryObject(resources["/XObject"].get_object()) if "/XObject" in resources else DictionaryObject()
            for idnum, name in [(k, v) for k, v in names.items() if isinstance(k, int)]:
                xobjects[NameObject(f"/{name}")] = names[f"ref{idnum}"]
            resources[NameObject("/XObject")] = xobjects
            page[NameObject("/Resources")] = resources
        # The placeholders and marks have done their work.
        for page in self.writer.pages:
            if "/Annots" not in page:
                continue
            kept = ArrayObject()
            for annotation in page["/Annots"]:
                action = annotation.get_object().get("/A")
                uri = action.get_object().get("/URI") if action else None
                if not (uri and ".invalid/" in uri):
                    kept.append(annotation)
            if kept:
                page[NameObject("/Annots")] = kept
            else:
                del page["/Annots"]
        return found, marks

    def jpeg(self, quality):
        """Store the 8-bit RGB images (rollout frames) as JPEG. Other images stay lossless."""
        converted = kept = 0
        for item in self.writer._objects:
            if not isinstance(item, StreamObject) or item.get("/Subtype") != "/Image":
                continue
            filters = item.get("/Filter")
            if isinstance(filters, ArrayObject) and len(filters) == 1:
                filters = filters[0]
            plain = (filters == "/FlateDecode" and item.get("/ColorSpace") == "/DeviceRGB"
                     and item.get("/BitsPerComponent") == 8 and "/SMask" not in item and "/Mask" not in item)
            width, height = int(item["/Width"]), int(item["/Height"])
            raw = item.get_data() if plain else b""
            if not plain or len(raw) != width * height * 3:
                kept += 1
                continue
            buffer = io.BytesIO()
            Image.frombytes("RGB", (width, height), raw).save(buffer, "JPEG", quality=quality, subsampling=0, optimize=True)
            item._data = buffer.getvalue()
            item[NameObject("/Filter")] = NameObject("/DCTDecode")
            item.pop("/DecodeParms", None)
            if hasattr(item, "decoded_self"):
                item.decoded_self = None
            converted += 1
        return converted, kept

    def embed_standard_fonts(self):
        """Embed Helvetica where a source figure names the standard font without carrying it.

        A viewer would otherwise draw that text in a substitute of its own choice. The font keeps its name,
        encoding and metrics, so nothing moves.
        """
        files, count = {}, 0
        for font in fonts(self.writer.pages):
            base = str(font.get("/BaseFont"))
            if font.get("/Subtype") != "/Type1" or "/FontDescriptor" in font or base not in STANDARD_FONTS:
                continue
            assert font.get("/Encoding") == "/WinAnsiEncoding", (base, font.get("/Encoding"))
            if base not in files:
                files[base] = self.helvetica(base)
            widths, descriptor = files[base]
            font.update({NameObject("/Subtype"): NameObject("/TrueType"), NameObject("/FirstChar"): NumberObject(32),
                         NameObject("/LastChar"): NumberObject(255), NameObject("/Widths"): widths,
                         NameObject("/FontDescriptor"): descriptor})
            count += 1
        return count

    def helvetica(self, base):
        name, stem = STANDARD_FONTS[base]
        face = next(f for f in TTCollection(str(HELVETICA)).fonts if f["name"].getDebugName(4) == name)
        assert "glyf" in face and not face["OS/2"].fsType & 0x0002, f"{name} cannot be embedded"
        characters = {code: bytes([code]).decode("cp1252", "ignore") for code in range(32, 256)}
        best = face.getBestCmap()
        subsetter = subset.Subsetter(subset.Options(notdef_outline=True, name_IDs=[1, 2, 4, 6]))
        subsetter.populate(unicodes=[ord(c) for c in characters.values() if c and ord(c) in best])
        subsetter.subset(face)
        best = face.getBestCmap()
        if not any(t.platformID == 3 and t.platEncID == 1 for t in face["cmap"].tables):
            table = CmapSubtable.newSubtable(4)      # the Unicode table that a PDF viewer looks for
            table.platformID, table.platEncID, table.language, table.cmap = 3, 1, 0, dict(best)
            face["cmap"].tables.append(table)
        units = face["head"].unitsPerEm
        scaled = lambda value: FloatObject(round(value * 1000 / units, 1))  # noqa: E731
        widths = ArrayObject(scaled(face["hmtx"][best[ord(c)]][0] if c and ord(c) in best else 0)
                             for c in characters.values())
        buffer = io.BytesIO()
        face.save(buffer)
        program = DecodedStreamObject()
        program.set_data(buffer.getvalue())
        program[NameObject("/Length1")] = NumberObject(len(buffer.getvalue()))
        head, os2 = face["head"], face["OS/2"]
        descriptor = DictionaryObject({
            NameObject("/Type"): NameObject("/FontDescriptor"), NameObject("/FontName"): NameObject(base),
            NameObject("/Flags"): NumberObject(32),
            NameObject("/FontBBox"): ArrayObject(scaled(v) for v in (head.xMin, head.yMin, head.xMax, head.yMax)),
            NameObject("/ItalicAngle"): NumberObject(0), NameObject("/Ascent"): scaled(face["hhea"].ascent),
            NameObject("/Descent"): scaled(face["hhea"].descent),
            NameObject("/CapHeight"): scaled(getattr(os2, "sCapHeight", 0) or 0.717 * units),
            NameObject("/StemV"): NumberObject(stem),
            NameObject("/FontFile2"): self.writer._add_object(program.flate_encode())})
        return widths, self.writer._add_object(descriptor)

    def write(self, path, title, authors):
        self.embedded_fonts = self.embed_standard_fonts() if HELVETICA.exists() else 0
        self.writer.add_metadata({"/Title": title, "/Author": authors, "/Creator": "paper/submission/build.py"})
        self.writer.compress_identical_objects(remove_duplicates=True, remove_unreferenced=True)
        with open(path, "wb") as handle:
            self.writer.write(handle)


def top_of(page_height, rect):
    return Fit.xyz(left=0, top=min(page_height, rect[3] + 6))


# ---------------------------------------------------------------------------------------------- checks

def page_texts(path):
    reader = PdfReader(str(path))
    return [page.extract_text() or "" for page in reader.pages]


def forbidden(texts):
    hits = []
    for index, text in enumerate(texts, 1):
        for pattern in FORBIDDEN:
            for match in re.finditer(pattern, text):
                hits.append((index, match.group(0), text[max(0, match.start() - 40):match.end() + 40].replace("\n", " ")))
    return hits


def dangling_links(path):
    reader = PdfReader(str(path))
    names = set(reader.named_destinations)
    missing, count = [], 0
    for index, page in enumerate(reader.pages, 1):
        for annotation in page.get("/Annots") or []:
            annotation = annotation.get_object()
            destination = annotation.get("/Dest")
            if destination is None and annotation.get("/A") is not None:
                destination = annotation["/A"].get_object().get("/D")
            if isinstance(destination, str):
                count += 1
                if destination not in names:
                    missing.append((index, destination))
    return count, missing


def reference_errors(texts, refs):
    """Every numbered pointer in the printed text must have a target."""
    import manuscript
    errors = []
    joined = "\n".join(texts)
    for match in re.finditer(r"Supplementary Figs?\. (\d+\.\d+)(?:[–-](\d+\.\d+))?", joined):
        errors += [match.group(0) for value in match.groups() if value and value not in refs.figs]
    for match in re.finditer(r"Supplementary Notes? (\d+(?:\.\d+)?)", joined):
        if match.group(1) not in refs.notes:
            errors.append(match.group(0))
    for match in re.finditer(r"Extended Data Figs?\. (\d+)", joined):
        if not 1 <= int(match.group(1)) <= 10:
            errors.append(match.group(0))
    for match in re.finditer(r"(?<![\w.] )(?<!Data )(?<!Supplementary )Figs?\. (\d+)(?![\d.])", joined):
        if int(match.group(1)) not in manuscript.MAIN_FIGURES:
            errors.append(match.group(0))
    return sorted(set(errors))


def fonts(pages):
    """Every font dictionary that the pages use, directly or inside a placed figure."""
    seen, found = set(), []

    def visit(resources):
        resources = resources.get_object()
        for font in (resources.get("/Font") or {}).values():
            font = font.get_object()
            if id(font) not in seen:
                seen.add(id(font))
                found.append(font)
        for item in (resources.get("/XObject") or {}).values():
            item = item.get_object()
            if item.get("/Subtype") == "/Form" and "/Resources" in item and id(item) not in seen:
                seen.add(id(item))
                visit(item["/Resources"])

    for page in pages:
        visit(page["/Resources"])
    return found


def unembedded_fonts(path):
    missing = set()
    for font in fonts(PdfReader(str(path)).pages):
        descriptors = [font.get("/FontDescriptor")]
        for child in font.get("/DescendantFonts") or []:
            descriptors.append(child.get_object().get("/FontDescriptor"))
        if font.get("/Subtype") == "/Type3":
            continue
        if not any(d is not None and any(k in d.get_object() for k in ("/FontFile", "/FontFile2", "/FontFile3"))
                   for d in descriptors):
            missing.add(str(font.get("/BaseFont")))
    return sorted(missing)


def small_text(fig, limit=5.0, raised=False):
    """Text of a figure below `limit` points at its printed size: {size: [number of strings, an example]}.

    With `raised`, the labels that the build sets at the smallest type size (Figure.min_type) are listed instead."""
    sizes = {}
    for piece in fig.pieces:
        for x, y, size, rotation, text in source(piece.path).spans(piece.page):
            printed = round(size * fig.scale, 1)
            lifted = bool(fig.min_type) and size >= fig.min_type - 0.01 and size * fig.scale < fig.min_type - 0.01
            if lifted != raised:
                continue
            if (raised or printed < limit - 0.04) and not hidden(x, y, [piece.crop], piece.drop):
                entry = sizes.setdefault(printed, [0, text])
                entry[0] += 1
    return dict(sorted(sizes.items()))


def panel_letters(fig):
    """Panel letters printed in a figure: single capitals of 11.5 pt or more, and the letters the build adds."""
    found = [letter for letter, _, _ in fig.letters]
    for piece in fig.pieces:
        for x, y, size, rotation, text in source(piece.path).spans(piece.page):
            if re.fullmatch(r"[A-Z]", text) and size >= 11.5 and not hidden(x, y, [piece.crop], piece.drop):
                found.append(text)
    return "".join(sorted(found))


def legend_letters(*fragments):
    """Panel letters that a legend names in bold: 'A', 'C–H', 'A, B' or 'I and J'."""
    found = set()
    for fragment in fragments:
        fragment = re.sub(r"</(?:b|strong)>(–|, | and )<(?:b|strong)>", r"\1", fragment)
        for token in re.findall(r"<(?:b|strong)>([^<]*)</(?:b|strong)>", fragment):
            if re.fullmatch(LETTERS, token.strip()):
                for part in re.split(r", | and ", token.strip()):
                    found.update(chr(code) for code in range(ord(part[0]), ord(part[-1]) + 1))
    return "".join(sorted(found))


def near(mask, reach=2):
    """A mask grown by `reach` pixels, so that a line displaced by a fraction of a point still matches."""
    padded = np.pad(mask, reach)
    out = np.zeros_like(mask)
    for dy in range(2 * reach + 1):
        for dx in range(2 * reach + 1):
            out |= padded[dy:dy + mask.shape[0], dx:dx + mask.shape[1]]
    return out


def compare(path, composer):
    """Render each placed piece from the built PDF and from its source, and compare the ink."""
    doc = pdfium.PdfDocument(str(path))
    worst = []
    for key, piece, index, rect, scale in composer.placed:
        src = source(piece.path)
        x0, y0, x1, y1 = piece.crop
        reference = src.image(piece.page)[int(round(y0 * INK)):int(round(y1 * INK)), int(round(x0 * INK)):int(round(x1 * INK))]
        page = doc[index]
        width, height = page.get_size()
        crop = (max(rect[0], 0), max(rect[1], 0), max(width - rect[2], 0), max(height - rect[3], 0))
        built = np.asarray(page.render(scale=INK / scale, crop=crop).to_pil().convert("RGB").resize(
            (reference.shape[1], reference.shape[0]), Image.BILINEAR))
        a, b = reference.astype(int).mean(axis=2), built.astype(int).mean(axis=2)
        ink = a < 160
        lost = float((ink & ~near(b < 215)).sum()) / max(int(ink.sum()), 1)    # source ink with no ink near it in the build
        added = float(((b < 160) & ~near(a < 215)).sum()) / max(a.size, 1)      # ink in the build with none near it in the source
        worst.append((round(lost, 4), round(added, 4), round(float(np.abs(a - b).mean()), 2), key, piece.page))
    return worst


def render(path, folder, prefix, scale=1.6):
    folder.mkdir(parents=True, exist_ok=True)
    doc = pdfium.PdfDocument(str(path))
    for index in range(len(doc)):
        doc[index].render(scale=scale).to_pil().convert("RGB").save(folder / f"{prefix}{index + 1:03d}.png")
    return len(doc)


# ---------------------------------------------------------------------------------------------- builds

def build_extended_data(quality, report):
    figures = extended_data_figures()
    refs = References(link=False)
    legends = extended_data_legends(refs)
    for n, fig in figures.items():
        width, height = fig.box
        assert width <= ED_WIDTH + 0.01 and height <= ED_HEIGHT + 0.01, (n, width, height)
        assert words(f"{legends[n][0]} {legends[n][1]}") < 1000, f"legend {n} has 1,000 words or more"
        assert panel_letters(fig) == legend_letters(legends[n][1]), \
            f"Extended Data Fig. {n} shows panels {panel_letters(fig)} and its legend names {legend_letters(legends[n][1])}"
    first = print_pdf(extended_data_html(figures, legends), "extended_data_pass1")
    found, marks = anchors(PdfReader(str(first)))
    legend_next = {n for n in figures if marks[f"legend-ed{n}"][0] != found[f"ed{n}"][0]}
    layout = print_pdf(extended_data_html(figures, legends, legend_next), "extended_data_pass2")
    composer = Composer(layout)
    found, marks = composer.place(list(figures.values()))
    pages = {n: found[f"ed{n}"][0] for n in figures}
    assert sorted(pages.values()) == sorted(set(pages.values())), "two Extended Data figures share a page"
    for n in figures:
        gap = marks[f"legend-ed{n}"][0] - pages[n]
        assert gap == (1 if n in legend_next else 0), f"legend of Extended Data Fig. {n} moved between passes"
    for n in sorted(figures):
        height = float(composer.writer.pages[pages[n]].mediabox.height)
        composer.writer.add_outline_item(title=f"Extended Data Fig. {n}", page_number=pages[n], fit=top_of(height, found[f"ed{n}"][1]))
    converted, kept = composer.jpeg(quality)
    target = OUT / "extended_data.pdf"
    composer.write(target, f"Extended Data: {blocks()['title']}", blocks()["authors"])
    report["extended_data"] = {
        "file": target.name, "figures": len(figures), "legend_on_next_page": sorted(legend_next),
        "figure_sizes_cm": {n: [round(v / PT_PER_CM, 2) for v in fig.box] for n, fig in figures.items()},
        "scales": {n: round(fig.scale, 4) for n, fig in figures.items()},
        "legend_words": {n: words(f"{legends[n][0]} {legends[n][1]}") for n in figures},
        "panel_letters": {n: panel_letters(fig) for n, fig in figures.items()},
        "text_below_5pt": {n: small_text(fig) for n, fig in figures.items()},
        "labels_set_at_5pt": {n: found for n, fig in figures.items() if (found := small_text(fig, raised=True))},
        "jpeg_images": converted, "lossless_images": kept, "hidden_text_removed": composer.removed_text,
        "text_not_stripped": sorted(composer.unstripped),
        "crop_edge_ink": {fig.key: sum(source(p.path).edge_ink(p.page, p.crop) for p in fig.pieces) for fig in figures.values()},
    }
    for n, fig in figures.items():
        expected = sum(count for count, example in small_text(fig, raised=True).values())
        assert composer.raised_text.get(fig.key, 0) == expected, \
            f"Extended Data Fig. {n}: {expected} labels fall below {MIN_TYPE} pt and {composer.raised_text.get(fig.key, 0)} were enlarged"
    return target, composer, refs


def build_supplement(quality, report):
    figures = supplementary_figures()
    refs = References(link=True)
    flat = [fig for value in figures.values() for fig in (value if isinstance(value, list) else [value])]
    for fig in flat:
        assert fig.sheet or fig.box[0] <= SI_WIDTH + 0.01, (fig.key, fig.box)
    draft = supplement_html(figures, refs)
    failed, formulas = failed_formulas(draft, "supplementary_information_pass1")
    assert failed == 0, f"{failed} formulas failed to typeset"
    first = print_pdf(draft, "supplementary_information_pass1")
    found, marks = anchors(PdfReader(str(first)))
    numbers = {key: index + 1 for key, (index, rect) in marks.items()}
    layout = print_pdf(supplement_html(figures, References(link=True), numbers), "supplementary_information_pass2")
    composer = Composer(layout)
    found, marks = composer.place(flat)
    assert {key: index + 1 for key, (index, rect) in marks.items()} == numbers, "page numbers moved between passes"
    assert len(composer.reader.pages) == len(PdfReader(str(first)).pages)

    count = len(CASES)
    for n in (1, 2):
        for k in range(1, count + 1):
            assert marks[f"legend-{n}-{k}"][0] == found[f"s{n}-{k:02d}"][0], f"legend of Supplementary Fig. {n}.{k} is not under it"
    for k in range(1, count + 1):
        sheets = figures[f"3.{k}"]
        assert marks[f"legend-3-{k}"][0] == found[sheets[-1].key][0] + 1, f"legend of Supplementary Fig. 3.{k} does not follow it"

    writer = composer.writer
    height = lambda index: float(writer.pages[index].mediabox.height)  # noqa: E731

    def item(title, key, parent=None, is_open=False):
        index, rect = marks[key]
        return writer.add_outline_item(title=title, page_number=index, parent=parent, fit=top_of(height(index), rect), is_open=is_open)

    writer.add_outline_item(title="Title page", page_number=0)
    writer.add_outline_item(title="Contents", page_number=1)
    tables = supplementary_tables()
    parent = item(f"Supplementary Tables 1–{len(tables)} | {TABLES_TITLE}", "tables")
    for k, table in enumerate(tables, 1):
        item(f"Supplementary Table {k} | {table['title']}", f"st{k}", parent)
    for n in (1, 2):
        parent = item(f"Supplementary Note {n} | {TITLES[n]}", f"note-{n}")
        for case in CASES:
            item(f"Supplementary Fig. {n}.{NUMBER[case]} | {NAME[case]}", f"fig-{n}-{NUMBER[case]}", parent)
    parent = item(f"Supplementary Note 3 | {TITLES[3]}", "note-3")
    item("Supplementary Note 3.0 | The simulated cell and its environment", "note-3-0", parent)
    for case in CASES:
        item(f"Supplementary Note 3.{NUMBER[case]} | {NAME[case]}", f"note-3-{NUMBER[case]}", parent)
    item(WORKS_TITLE, "references")
    converted, kept = composer.jpeg(quality)
    target = OUT / "supplementary_information.pdf"
    composer.write(target, f"Supplementary Information: {blocks()['title']}",
                   blocks()["authors"])
    per_note = {n: sum(1 for key in found if key.startswith(f"s{n}-") and key[-1].isdigit()) for n in (1, 2, 3)}
    report["supplementary_information"] = {
        "file": target.name, "figures_per_note": per_note, "formulas": formulas, "failed_formulas": failed,
        "scales": {key: round(fig.scale, 4) for key, fig in ((f.key, f) for f in flat) if abs(fig.scale - 1) > 1e-6},
        "text_below_5pt": {fig.key: found_small for fig in flat if (found_small := small_text(fig))},
        "jpeg_images": converted, "lossless_images": kept, "hidden_text_removed": composer.removed_text,
        "text_not_stripped": sorted(composer.unstripped),
        "crop_edge_ink": {fig.key: n for fig in flat if (n := sum(source(p.path).edge_ink(p.page, p.crop) for p in fig.pieces))},
        "note_pages": {key: numbers[key] for key in ("tables", "note-1", "note-2", "note-3", "note-3-0", "references")},
        "supplementary_references": len(blocks()["works"].splitlines()),
        "tables": len(tables),
    }
    assert per_note == {1: count, 2: count, 3: count}, per_note
    return target, composer, refs


def verify(target, composer, refs, report, name):
    texts = page_texts(target)
    links, missing = dangling_links(target)
    comparison = compare(target, composer)
    entry = report[name]
    entry.update({
        "pages": len(texts), "megabytes": round(target.stat().st_size / 1e6, 2),
        "forbidden_text": forbidden(texts), "internal_links": links, "dangling_links": missing,
        "reference_errors": reference_errors(texts, refs), "unembedded_fonts": unembedded_fonts(target),
        "standard_fonts_embedded": composer.embedded_fonts,
        "worst_lost_ink": sorted(comparison, reverse=True)[:5],
        "worst_added_ink": sorted(comparison, key=lambda row: -row[1])[:5],
    })
    return texts


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jpeg-quality", type=int, default=90)
    parser.add_argument("--only", choices=["extended_data", "supplement", "manuscript"],
                        help="Build one part. 'manuscript' also rebuilds main.pdf and preprint.pdf from the other two PDFs as they are")
    parser.add_argument("--out", type=Path, default=HERE / "build", help="Folder for the results, by default paper/submission/build")
    parser.add_argument("--render", type=Path, help="Folder for one PNG per page of the built PDFs")
    args = parser.parse_args()
    global OUT, WORK
    OUT = args.out.resolve()
    WORK = OUT / "layout"
    WORK.mkdir(parents=True, exist_ok=True)
    report = {"jpeg_quality": args.jpeg_quality}
    built = []
    if args.only in (None, "extended_data"):
        target, composer, refs = build_extended_data(args.jpeg_quality, report)
        verify(target, composer, refs, report, "extended_data")
        built.append(("ed", target))
    if args.only in (None, "supplement"):
        target, composer, refs = build_supplement(args.jpeg_quality, report)
        texts = verify(target, composer, refs, report, "supplementary_information")
        # Each figure of Notes 1 and 2 names its task in the artwork and again in its legend.
        found, marks = anchors(PdfReader(str(WORK / "supplementary_information_pass2.pdf")))
        wrong = []
        for case in CASES:
            k = NUMBER[case]
            for n in (1, 2):
                if texts[found[f"s{n}-{k:02d}"][0]].count(NAME[case]) < 2:
                    wrong.append(f"{n}.{k}")
            if NAME[case] not in texts[found[f"s3-{k:02d}"][0]] or f"Supplementary Fig. 3.{k} |" not in texts[marks[f"legend-3-{k}"][0]]:
                wrong.append(f"3.{k}")
        report["supplementary_information"]["figures_without_their_task_name"] = wrong
        built.append(("si", target))
    if args.only in (None, "manuscript"):
        # The manuscript in the preprint design, then everything in one file.
        import manuscript
        target, pending, found, marks = manuscript.build(sys.modules[__name__], args.jpeg_quality, report)
        figures = {n: found[f"fig{n}"] for n in range(1, 6)}
        manuscript.joined(sys.modules[__name__], target, figures, pending, report, "main", ["extended_data"])
        manuscript.joined(sys.modules[__name__], target, figures, pending, report, "preprint",
                          ["extended_data", "supplementary_information"])
        built.append(("ms", target))
    else:
        print("main.pdf and preprint.pdf were not rebuilt (they are rebuilt by a full build or by --only manuscript)")
    kept = json.loads((WORK / "report.json").read_text()) if args.only and (WORK / "report.json").exists() else {}
    (WORK / "report.json").write_text(json.dumps({**kept, **report}, indent=1, default=str))     # with the parts not rebuilt
    for prefix, target in built:
        if args.render:
            render(target, args.render, prefix)
    problems = []
    for name in ("extended_data", "supplementary_information"):
        entry = report.get(name)
        if not entry:
            continue
        print(f"{entry['file']}: {entry['pages']} pages, {entry['megabytes']} MB")
        if entry["unembedded_fonts"]:
            print(f"  note: fonts not embedded: {entry['unembedded_fonts']}")
        for key in ("forbidden_text", "dangling_links", "reference_errors", "text_not_stripped",
                    "figures_without_their_task_name"):
            if entry.get(key):
                problems.append(f"{name}: {key}: {entry[key][:6]}")
        if any(entry["crop_edge_ink"].values()):
            problems.append(f"{name}: a crop cuts through ink: { {k: v for k, v in entry['crop_edge_ink'].items() if v} }")
        if entry["worst_lost_ink"][0][0] > 0.02:
            problems.append(f"{name}: ink missing against the source: {entry['worst_lost_ink'][:3]}")
        if entry["megabytes"] > 30:
            problems.append(f"{name}: larger than 30 MB")
    for name in ("manuscript", "main", "preprint"):
        entry = report.get(name)
        if not entry:
            continue
        print(f"{entry['file']}: {entry['pages']} pages, {entry['megabytes']} MB")
        for note in entry["notes"]:
            print(f"  note: {note}")
        problems += [f"{name}: {problem}" for problem in entry["problems"]]
    entry = report.get("word")
    if entry:
        print(f"{entry['file']}: {entry['megabytes']} MB, {entry['figures']} figures, {entry['equations']} equations")
        for note in entry["notes"]:
            print(f"  note: {note}")
        problems += [f"word: {problem}" for problem in entry["problems"]]
    print("report:", WORK / "report.json")
    if problems:
        print("\n".join(["PROBLEMS:"] + problems))
        raise SystemExit(1)
    print("all checks passed")


if __name__ == "__main__":
    main()
