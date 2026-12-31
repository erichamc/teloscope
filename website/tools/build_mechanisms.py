# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Write the mechanism of each survey task for its page, from Supplementary Note 3.

    build_mechanisms.py           write mechanisms/ and katex/
    build_mechanisms.py --check   stop with an error if a source of the note has changed since they were written

The text, legends and equations are those of the Supplementary Information and pass through its own build
(paper/submission/build.py). Each panel is cut from the vector drawing of the mechanism figure, so that panels can be
rearranged on a narrow screen. A cut that would pass through a drawing stops the build. Needs Node.js for the equations.
"""
from __future__ import annotations

import base64
from concurrent.futures import ProcessPoolExecutor
import hashlib
import html
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SITE, ROOT = HERE.parent, HERE.parents[1]
OUT, KATEX, RECORD = SITE / "mechanisms", SITE / "katex", HERE / "mechanisms.json"
NOTE = ROOT / "paper/supplement_analyses/survey_mechanisms"
VENDOR = NOTE / "math/vendor"
SOURCES = [NOTE / name for name in ("survey_mechanisms.pdf", "page_index.json", "task_legends.md", "pages/LEGEND.md", "comparisons.py")]
SOURCES += [path for path in sorted((NOTE / "math").glob("*.md")) if path.name not in ("intro.md", "00_simulator.md", "protuberance_formation.md")]
SOURCES += [VENDOR / "katex.min.js", VENDOR / "katex.min.css", HERE / "build_mechanisms.py", HERE / "typeset.mjs"]
DENSITY = 4                    # pixels per point of a sheet. The page shows a point as two pixels
LEFT, RIGHT = 33.0, 562.0      # margins of a sheet
SMALL = ("A", "B")             # panels that are not plots


def digest():
    return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in SOURCES}


def need(condition, message):
    if not condition:
        raise SystemExit(f"build_mechanisms.py: {message}")


# Panels ----------------------------------------------------------------------------------------------

def shortest(cost):
    """The cheapest way from the top line of a grid to its bottom line, as one column for each line."""
    import numpy as np
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra
    h, w = cost.shape
    at, flat = np.arange(h * w).reshape(h, w), cost.ravel()
    pairs = [(at[:, :-1], at[:, 1:]), (at[:, 1:], at[:, :-1]), (at[:-1], at[1:])]                 # right, left and down
    start, stop = (np.concatenate([pair[k].ravel() for pair in pairs]) for k in (0, 1))
    graph = coo_matrix((flat[start] + flat[stop], (start, stop)), shape=(h * w, h * w)).tocsr()
    far, before = dijkstra(graph, indices=at[0, w // 2], return_predecessors=True)
    node, columns = at[-1, w // 2], np.full(h, w)
    while node >= 0:
        columns[node // w] = min(columns[node // w], node % w)
        node = before[node]
    return columns, far[at[-1, w // 2]]


def joined(before, after):
    """Two lines of a title as one. A hyphen at the end of a line stays, as in cell-cell, unless the note writes the word without it."""
    if not re.search(r"\w-$", before):
        return f"{before} {after}"
    note = " ".join(path.read_text() for path in SOURCES if path.suffix == ".md").lower()
    start, rest = re.search(r"\w+(?=-$)", before).group().lower(), re.match(r"\w*", after).group().lower()
    divided = re.search(rf"\b{start}{rest}\b", note) and not re.search(rf"\b{start}-{rest}\b", note)
    return (before[:-1] if divided else before) + after


class Sheet:
    """One page of the mechanism figure: where its panels are, and pictures of them."""

    def __init__(self, source, page):
        import numpy as np
        from PIL import ImageFont
        self.page, self.spans = page, source.spans(page)
        self.picture = source.doc[page - 1].render(scale=DENSITY).to_pil().convert("RGB")
        self.ink = (np.asarray(self.picture) < 250).any(axis=2)
        letters = sorted((round(y), x, words) for x, y, size, turn, words in self.spans if abs(size - 12) < .1 and re.fullmatch("[A-Z]", words))
        self.heads = sorted((y, words) for x, y, size, turn, words in self.spans
                            if abs(size - 7) < .1 and abs(x - LEFT) < 1 and re.match(r"Evidence|What the rule|From one cell|The wave on|Reduced A supply|Published principles", words))
        published = [y for y, words in self.heads if words.startswith("Published")]
        self.heads = [head for head in self.heads if not head[1].startswith("Published")]
        lowest = max(y for y, x, words in letters)
        keys = [(x, y, words) for x, y, size, turn, words in self.spans if y > lowest + 60 and abs(size - 6) < .1 and turn == 0]
        base = next(y for x, y, words in keys if words == "Neural policy")
        self.key = sorted((x, words) for x, y, words in keys if abs(y - base) < .5)
        self.key_y = base
        self.font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 100)      # the sheets are set in Helvetica
        self.panels, self.own, self.starts, self.parted = {}, {}, {}, []
        rows = {}
        for y, x, words in letters:
            rows.setdefault(y, []).append((x, words, y))
        tops = sorted(rows)
        for i, y in enumerate(tops):
            stops = [head - 9 for head, words in self.heads if head > y] + [v - 13 for v in tops[i + 1:]] + [base - 9]
            if rows[y][0][1] in SMALL and published:
                stops.append(published[0] - 9)
            self.row(rows[y], y - 11, min(stops))
        del self.font                                    # so that a sheet can come back from another process

    def px(self, value):
        return int(round(value * DENSITY))

    def clear(self, y, where):
        """The line across the sheet nearest to this height on which nothing is drawn."""
        for shift in sorted(range(self.px(-6), self.px(6)), key=abs):
            if not self.ink[self.px(y) + shift].any():
                return self.px(y) + shift
        need(False, f"page {self.page}, {where}: no line to cut along")

    def row(self, letters, top, bottom):
        """Cut one row of panels where nothing is drawn, all at one height so that their axes stay level."""
        import numpy as np
        letters.sort()
        top, bottom = (self.clear(y, f"row {letters[0][1]}") for y in (top, bottom))
        band = self.ink[top:bottom]
        lines = np.flatnonzero(band.any(axis=1))
        y0, y1 = top + lines[0] - 4, top + lines[-1] + 5
        seams = [np.zeros(y1 - y0, int)] + [self.seam(y0, y1, *letter) for letter in letters[1:]] + [np.full(y1 - y0, self.px(RIGHT + 28))]
        columns = np.arange(self.ink.shape[1])
        for (x, letter, base), a, b in zip(letters, seams, seams[1:]):
            own = (columns >= a[:, None]) & (columns < b[:, None])
            found = np.flatnonzero((self.ink[y0:y1] & own).any(axis=0))
            self.panels[letter] = (max(found[0] - 4, 0), y0, found[-1] + 5, y1)
            self.own[letter] = own
            self.starts[letter] = (x, min([other for other, *_ in letters if other > x], default=RIGHT + 28))

    def seam(self, y0, y1, x, letter, base):
        """Where to cut before a panel, for each line of its row: the path down the sheet that stays farthest from
        what is drawn. Titles and axis labels of neighbors can interlock, so a straight cut is not always possible."""
        import numpy as np
        from scipy.ndimage import distance_transform_edt
        first, last = self.px(x - 24), self.px(x + 34)
        ink = self.ink[y0:y1, first:last]
        cost = 1 / distance_transform_edt(~ink).clip(.5) ** 2
        cost[ink] = 2e4                                                      # touching marks can be parted, as a last resort
        cost[:self.px(base + 2) - y0, self.px(x) - first:] = 1e6             # the letter belongs to its own panel
        for left, y, size, turn, words in self.spans:                        # so does each text that starts to its right
            if not (x - 95 < left < x + 60 and y0 < self.px(y) <= y1) or words == letter:
                continue
            circled = re.fullmatch(r"\d", words) and y < base + 28
            if re.fullmatch(r"[\d.,−–+× -]+", words) and not circled:
                continue                                                      # numbers along an axis stand clear by themselves
            length = self.font.getlength(words) / 100 * size
            if turn == 90:
                rows, start, end = (y - length + .5, y), left - size * .76, left + 1
            else:
                rows, start, end = (y - size * .78, y + size * .1), left - (1.8 if circled else 0), left + length + (1.8 if circled else 0)
            rows = slice(max(self.px(rows[0]) - y0, 0), max(self.px(rows[1]) - y0, 0))
            if left >= x - (12 if turn == 90 else 1):
                cost[rows, max(self.px(start) - first, 0):] = 1e6
            else:
                cost[rows, :max(self.px(end) - first, 0)] = 1e6
        for r in range(self.px(base + 28), y1):                               # its data end where the axis of the neighbor ends
            line = self.ink[r, self.px(x - 90):last]
            edges = np.flatnonzero(np.diff(np.concatenate([[0], line, [0]])))
            ends = [stop for start, stop in edges.reshape(-1, 2) if stop - start > self.px(24) and start < self.px(66)]
            if ends:
                end = self.px(x - 90) + max(ends) + 2 - first
                cost[max(self.px(base + 28), r - self.px(52)) - y0:r - y0, :max(end, 0)] = 1e6
        path, total = shortest(np.pad(cost, ((1, 1), (0, 0)), constant_values=1e-3))      # over added free lines at both ends
        need(total < 5e5, f"page {self.page}, panel {letter}: no space to cut before it")
        self.parted += [letter] if total > 1e4 else []
        return first + path[1:-1]

    def crop(self, letter):
        """The panel, without what reaches into its corner from the next one."""
        import numpy as np
        from PIL import Image
        x0, y0, x1, y1 = self.panels[letter]
        pixels = np.array(self.picture)[y0:y1]
        pixels[~self.own[letter]] = 255
        return Image.fromarray(pixels[:, x0:x1])

    def title(self, letter):
        """The words printed above a plot, or the heading of a drawing."""
        x0, y0, x1, y1 = (v / DENSITY for v in self.panels[letter])
        start, stop = self.starts[letter]                # a title runs from its letter to the next one
        words = [(y, x, t) for x, y, size, turn, t in self.spans if start - 1 <= x < stop - 1 and y0 <= y <= y1 and turn == 0 and t != letter and not re.fullmatch(r"[\d.,−–\-+× ]+", t)]
        first, lines = min(y for y, x, t in words), {}
        for y, x, t in sorted(words):
            if y < first + 8.5:
                lines.setdefault(round(y), []).append(t.strip())
        out = ""
        for line in lines.values():
            if len(line) == 1:                           # a title has one text to a line. Several beside each other are the key of the plot
                out = joined(out, line[0]) if out else line[0]
        need(out, f"page {self.page}, panel {letter}: no title")
        return out

    def swatches(self):
        """The key of a sheet: each mark as a small picture, with its words."""
        out = []
        for x, words in self.key:
            mark = self.picture.crop((self.px(x - 16), self.px(self.key_y - 6), self.px(x - 1.5), self.px(self.key_y + 2)))
            data = io.BytesIO()
            mark.save(data, "WEBP", lossless=True, quality=80, method=4)
            out.append((words, f'<img src="data:image/webp;base64,{base64.b64encode(data.getvalue()).decode()}" width="{mark.width // 2}" height="{mark.height // 2}" alt="">'))
        return out


def cut(page):
    sys.path.insert(0, str(ROOT / "paper/submission"))
    import build
    return Sheet(build.source(build.MECH_PDF), page)


def save(picture, path, flat):
    """Drawings and plots have few colors and sharp edges, and are smaller without loss."""
    if flat:
        picture.quantize(128, dither=0).convert("RGB").save(path, "WEBP", lossless=True, quality=80, method=4)
    else:
        picture.save(path, "WEBP", quality=84, method=6)


# Text ------------------------------------------------------------------------------------------------

def spread(names):
    """'C, E–G' -> C E F G"""
    out = []
    for a, b in re.findall(r"([A-Z])(?:–([A-Z]))?", names):
        out += [chr(c) for c in range(ord(a), ord(b or a) + 1)]
    return out


def shared_legend(build):
    """The shared legend, by the part of the figure that it explains."""
    parts = re.split(r"\*\*(A|B|Evidence panels|Prediction panels|Published principles)\*\*,? ?", build.shared_mechanism_legend("Each figure"))
    need(parts[1::2] == ["A", "B", "Evidence panels", "Prediction panels", "Published principles"], "the shared legend has new parts")
    text = dict(zip(parts[1::2], (part.strip() for part in parts[2::2])))
    first = lambda words: words[0].upper() + words[1:]  # noqa: E731
    text["Evidence panels"] = re.sub(r"^, under the heading that names them: one", "one", text["Evidence panels"])
    text["Evidence panels"] = re.sub(r"^under the heading that names them: one", "one", text["Evidence panels"])
    text["Prediction panels"] = "These panels show " + text["Prediction panels"]
    text["Published principles"] = "The closest published relatives of the learned circuit. They are functional analogies to one trained policy."
    return {name: first(words) for name, words in text.items()}


def placed(paragraphs, evidence, predictions):
    """Legend paragraphs by section. A paragraph without a panel letter stays with the one before it."""
    out = {"A": [], "B": [], "evidence": [], "predictions": []}
    last = "evidence"
    for paragraph in paragraphs:
        # An opening on the drawings is set apart from what follows on the plots.
        pieces = re.split(r"(?<=[.)]) (?=\*\*[B-H](?:\*\*|[–,]))", paragraph)
        pieces = [paragraph] if not re.match(r"\*\*[AB]\*\*", paragraph) else pieces
        for piece in pieces:
            named = spread(" ".join(re.findall(r"\*\*([^*]+)\*\*", piece)))
            if named and named[0] in SMALL:
                last = named[0]
            elif named:
                last = "predictions" if sum(n in predictions for n in named) > sum(n in evidence for n in named) else "evidence"
            elif re.match(r"The reduced model\b", piece):
                last = "predictions"
            elif last in SMALL:
                last = "evidence"
            out[last].append(piece)
    return out


class Text:
    """Markdown of the note to HTML, with its formulas set at the end in one run of KaTeX."""

    def __init__(self, build, github):
        self.build, self.github, self.formulas = build, github, []

    def pointers(self, body):
        """Notes, supplementary figures and extended data are in the PDFs."""
        def one(match):
            kind, value = match.groups()
            name = {"note": "Supplementary Note", "fig": "Supplementary Fig.", "ed": "Extended Data Fig."}[kind]
            file = "extended_data" if kind == "ed" else "supplementary_information"
            return f'<a href="{self.github}/paper/submission/{file}.pdf" target="_blank" rel="noopener">{name}&nbsp;{value}</a>'
        body = re.sub(r"\{(note|fig|ed):([\d.]+)\}", one, body)
        need("{note" not in body and "{fig" not in body and "{ed" not in body, "a pointer of a new kind")
        return body

    def formula(self, match):
        tag, kind, tex = match.groups()
        self.formulas.append((html.unescape(tex), kind == "display"))
        cover = '<div class="formula" tabindex="0">{}</div>' if kind == "display" else "{}"
        return cover.format(f"\x00{len(self.formulas) - 1}\x00")

    def html(self, body, panels=()):
        """Set formulas aside, and make 'panel S' open that panel. `panels` are the letters of the figure."""
        body = re.sub(r'<(div|span) class="(\w+)" data-tex="([^"]*)"></\1>', self.formula, body)
        letters = r"[A-Z](?![A-Za-z])(?:–[A-Z](?![A-Za-z]))?"

        def group(match):
            before, names = match.groups()
            shown = [p for p in spread(names) if p in panels]
            need(len(shown) == len(spread(names)), f"“{match.group(0)}” names a panel that the figure does not have")
            return f'{before.replace(" ", "&nbsp;")}<button type="button" class="panel" data-panels="{"".join(shown)}">{names}</button>'
        body = re.sub(rf"\b(panels? )({letters}(?:(?:, | and ){letters})*)", group, body)
        # In parentheses alone, a letter from E on is a panel. A to D are ligands.
        plots = r"[E-Z](?![A-Za-z])(?:–[E-Z](?![A-Za-z]))?"

        def alone(match):
            names = match.group(2)
            return f'{match.group(1)}<button type="button" class="panel" data-panels="{"".join(spread(names))}">{names}</button>' if set(spread(names)) <= set(panels) else match.group(0)
        body = re.sub(rf"(\()({plots}(?:, {plots})*)(?=[);])", alone, body)
        return self.pointers(body)

    def paragraphs(self, texts, panels=()):
        return "".join(f"<p>{self.html(self.build.inline(t), panels)}</p>" for t in texts)

    def finish(self, pages):
        done = subprocess.run(["node", HERE / "typeset.mjs", VENDOR / "katex.min.js"], input=json.dumps(self.formulas), capture_output=True, text=True)
        need(done.returncode == 0, f"a formula was not typeset\n{done.stderr[-2000:]}")
        shown = json.loads(done.stdout)
        return {name: re.sub("\x00(\\d+)\x00", lambda m: shown[int(m.group(1))], page) for name, page in pages.items()}


# One task --------------------------------------------------------------------------------------------

def fold(title, inside, opened=False, kind=""):
    return f'<details{" open" if opened else ""}{f" class={chr(34)}{kind}{chr(34)}" if kind else ""}><summary>{title}</summary>\n{inside}\n</details>'


def mechanism(build, text, case, sheets, shared, legends):
    name, task = build.NAME[case], build.task_slug(case)
    folder = OUT / task
    folder.mkdir(parents=True)
    shown = [letter for sheet in sheets for letter in sheet.panels]
    need(shown == [chr(ord("A") + k) for k in range(len(shown))], f"{name}: panels {shown}")

    def picture(sheet, letter):
        crop = sheet.crop(letter)
        save(crop, folder / f"{letter}.webp", letter != "A")
        what = f"{letter}: {sheet.title(letter)}" if letter not in SMALL else {"A": f"{name}, neural policy and symbolic policy at six times", "B": f"Drawing of the cell rule of {name.lower()}. {sheet.title('B')}"}[letter]
        width = round(crop.width / DENSITY)
        return f'<img src="mechanisms/{task}/{letter}.webp" data-panel="{letter}" style="--w: {width}" width="{crop.width // 2}" height="{crop.height // 2}" loading="lazy" decoding="async" alt="{html.escape(what)}">'

    first = sheets[0]
    wide = {letter: f'<div class="wide" tabindex="0">{picture(first, letter)}</div>' for letter in SMALL}
    parts = {"evidence": [], "predictions": []}
    letters = {"evidence": [], "predictions": []}
    titles, keys = {}, {"evidence": {}, "predictions": {}}
    for sheet in sheets:
        for i, (y, words) in enumerate(sheet.heads):
            end = sheet.heads[i + 1][0] if i + 1 < len(sheet.heads) else 1e9
            inside = [l for l, box in sheet.panels.items() if y < box[1] / DENSITY + 6 < end and l not in SMALL]
            kind = "evidence" if words.startswith("Evidence") else "predictions"
            titles.setdefault(kind, []).append(words)
            letters[kind] += inside
            keys[kind].update(sheet.swatches())
            parts[kind].append((words, "".join(picture(sheet, l) for l in inside)))
    need(sorted(letters["evidence"] + letters["predictions"]) == [l for l in shown if l not in SMALL], f"{name}: a panel is under no heading")

    about = placed(legends[case], letters["evidence"], letters["predictions"])
    legend = lambda kind, lead: f'<div class="note">{text.paragraphs([shared[lead], *about[kind]], shown)}</div>'  # noqa: E731

    def plots(kind, lead):
        key = "".join(f"<li>{mark}{words}</li>" for words, mark in keys[kind].items())
        one = len(parts[kind]) == 1
        groups = "".join(f'{"" if one else f"<h5>{html.escape(words)}</h5>"}<div class="panels">{images}</div>' for words, images in parts[kind])
        return f'<ul class="marks">{key}</ul>{groups}{legend(kind, lead)}'

    single = lambda kind, else_: html.escape(titles[kind][0]) if len(titles[kind]) == 1 else else_  # noqa: E731

    # The derivation: an opening paragraph, its sections, and a closing table.
    body = text.html(build.derivation(case), shown)
    opening, *rest = re.split(r"<h3>(.*?)</h3>", body)
    last, table = rest[-1].rsplit("<table>", 1)
    need(rest[-2] == "Limits of the reduction" and table.rstrip().endswith("</table>"), f"{name}: the derivation has a new form")
    rest[-1] = last
    sections = [fold(title, f'<div class="prose">{inside.strip()}</div>') for title, inside in zip(rest[::2], rest[1::2])]
    tables = lambda part: part.replace("<table>", '<div class="wide table" tabindex="0"><table>').replace("</table>", "</table></div>")  # noqa: E731
    sections.append(fold("Predicted against simulated quantities", f'<div class="wide table" tabindex="0"><table>{table}</div>'))

    motif, cites = build.comparisons.PRECEDENTS[case][:2]
    published = "".join(f"<li>{html.escape(statement)} ({'; '.join(f'<a href={chr(34)}{url}{chr(34)} target={chr(34)}_blank{chr(34)} rel={chr(34)}noopener{chr(34)}>{html.escape(label)}</a>' for label, url in sources)})</li>"
                        for statement, sources in ((motif, cites), *build.comparisons.RELATED[case]))
    number = build.NUMBER[case]
    return f"""<h3 id="mechanism">Mechanism of the trained policy</h3>
<p class="from">From {text.pointers(f"{{note:3.{number}}}")}. Ligands A to D are secA to secD.</p>
{fold("Cell rule", wide["B"] + legend("B", "B"), True)}
{fold("Neural policy and symbolic policy", wide["A"] + legend("A", "A"))}
{fold(single("evidence", "Evidence for each interaction"), plots("evidence", "Evidence panels"))}
{fold(single("predictions", "What the rule predicts, against the simulated policies"), plots("predictions", "Prediction panels"))}
{fold("Published principles related to this mechanism", f'<div class="prose"><p>{shared["Published principles"]}</p><ul>{published}</ul></div>')}
<h3>Mathematical treatment</h3>
<div class="prose">{opening.strip()}</div>
{chr(10).join(tables(section) if "<table>" in section and "wide table" not in section else section for section in sections)}
"""


def write():
    sys.path.insert(0, str(ROOT / "paper/submission"))
    import build
    site = json.loads((SITE / "site.json").read_text())
    text = Text(build, f"{site['repository']}/blob/{site['branch']}")
    shutil.rmtree(OUT, ignore_errors=True)
    shared, legends = shared_legend(build), build.task_legends()
    numbers = {case: list(build.mechanism_pages(case)) for case in build.CASES}
    with ProcessPoolExecutor(max_workers=max(1, min(6, os.cpu_count() - 2))) as pool:
        sheets = dict(zip(sum(numbers.values(), []), pool.map(cut, sum(numbers.values(), []))))
    pages = {build.task_slug(case): mechanism(build, text, case, [sheets[page] for page in numbers[case]], shared, legends) for case in build.CASES}
    pages = text.finish(pages)
    for task, page in pages.items():
        (OUT / f"{task}.html").write_text(page)
    shutil.rmtree(KATEX, ignore_errors=True)
    (KATEX / "fonts").mkdir(parents=True)
    for name in ("katex.min.css", "LICENSE"):
        shutil.copy(VENDOR / name, KATEX / name)
    for font in (VENDOR / "fonts").glob("*.woff2"):
        shutil.copy(font, KATEX / "fonts" / font.name)
    RECORD.write_text(json.dumps(digest(), indent=2) + "\n")
    print(f"wrote {len(pages)} mechanisms with {len(list(OUT.glob('*/*.webp')))} panels and {len(text.formulas)} formulas")


def check():
    old, new = json.loads(RECORD.read_text()) if RECORD.exists() else {}, digest()
    changed = sorted(name for name in old.keys() | new.keys() if old.get(name) != new.get(name))
    need(not changed, "run it again, changed since: " + ", ".join(changed))
    print("the mechanisms are up to date")


if __name__ == "__main__":
    check() if "--check" in sys.argv[1:] else write()
