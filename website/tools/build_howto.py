# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Write the How-to page from its text.

    build_howto.py            write howto.html
    build_howto.py --check    stop with an error if howto.html is out of date

The text and the layout come from howto.html in this folder, and the training curve from howto_training.csv. A line that
the page quotes from a file of the repository and that file no longer contains stops the build.
"""
from __future__ import annotations

import csv
import html
import re
import sys

from build_page import HERE, ROOT, SITE, aspect, card, github, need, share, site

SUMMARY = "One survey task of Teloscope, population control, from a plain-language description to a trained policy and a tested mechanism."
BAND = "Middle half of the simulations"               # printed under the band of the training curve
EVERY = 4                                             # updates from one drawn point to the next
W, H, LEFT, RIGHT, TOP, BOTTOM = 640, 250, 48, 622, 8, 212
UPDATES, REWARDS, HIGH = (0, 256, 512, 768, 1024), (0, 0.2, 0.4, 0.6), 0.75


def curve():
    """The training curve as inline SVG. Its colors and type are in howto.css."""
    rows = [{k: float(v) for k, v in row.items()} for row in csv.DictReader((HERE / "howto_training.csv").open())]
    need(rows[-1]["update"] == UPDATES[-1] and max(r["q75"] for r in rows) <= HIGH, "howto_training.csv no longer fits the axes of the curve")
    drawn = rows[::EVERY] + ([rows[-1]] if (len(rows) - 1) % EVERY else [])
    x = lambda update: LEFT + update / UPDATES[-1] * (RIGHT - LEFT)
    y = lambda reward: BOTTOM - reward / HIGH * (BOTTOM - TOP)

    def path(points):                                 # steps between rounded points, which are shorter to write
        tenths = [(round(10 * a), round(10 * b)) for a, b in points]
        steps = [f"{(c - a) / 10:g} {(d - b) / 10:g}" for (a, b), (c, d) in zip(tenths, tenths[1:])]
        return f"M{tenths[0][0] / 10:g} {tenths[0][1] / 10:g}l" + " ".join(steps).replace(" -", "-")

    line = lambda key: [(x(r["update"]), y(r[key])) for r in drawn]
    ticks = "".join(f"M{x(u):g} {BOTTOM}v4" for u in UPDATES) + "".join(f"M{LEFT} {y(v):.1f}h-4" for v in REWARDS)
    under = y(min(r["q25"] for r in rows if r["update"] > 0.65 * UPDATES[-1]))
    first, last = rows[0]["reward"], rows[-1]["reward"]
    return "\n".join([
        f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Global reward against training update, from {first:.2f} at update 1 to {last:.2f} at update {UPDATES[-1]:,}">',
        f'<path class="band" d="{path(line("q75") + line("q25")[::-1])}z"/>',
        f'<path class="line" d="{path(line("reward"))}"/>',
        f'<path class="axis" d="M{LEFT} {TOP}V{BOTTOM}H{RIGHT}{ticks}"/>',
        *(f'<text x="{x(u):g}" y="{BOTTOM + 4}" dy="1.1em" text-anchor="middle">{u:,}</text>' for u in UPDATES),
        *(f'<text x="{LEFT - 7}" y="{y(v):.1f}" dy=".35em" text-anchor="end">{v:g}</text>' for v in REWARDS),
        f'<text x="{(LEFT + RIGHT) / 2:g}" y="{BOTTOM + 4}" dy="2.6em" text-anchor="middle">Training update</text>',
        f'<text transform="translate({LEFT - 7} {(TOP + BOTTOM) / 2:g}) rotate(-90)" dy="-2.3em" text-anchor="middle">Global reward</text>',
        f'<text class="note" x="{RIGHT}" y="{under:.1f}" dy="1.5em" text-anchor="end">{BAND}</text>',
        "</svg>"])


def contents(template):
    steps = re.findall(r'<section class="step" id="([^"]+)">\s*<h2>(.*?)</h2>', template, re.S)
    need(steps and len(steps) == template.count('<section class="step"'), "howto.html: a step has no id, or does not start with its title")
    return "\n".join(f'<li><a href="#{i}">{re.sub(r"<span class=\"n\">.*?</span>", "", title).strip()}</a></li>' for i, title in steps)


def quoted(match):
    """A block of lines from a file, once each line is found there, in the same order."""
    path, block = match.groups()
    need((ROOT / path).is_file(), f"howto.html quotes {path}, which does not exist")
    lines, at = [line.strip() for line in (ROOT / path).read_text().splitlines()], 0
    for line in (html.unescape(line).strip() for line in block.splitlines()):
        if line and line != "⋮":
            need(line in lines, f"howto.html quotes a line that is not in {path}: {line}")
            need(line in lines[at:], f"howto.html quotes a line out of the order of {path}: {line}")
            at = lines.index(line, at) + 1
    return f"<pre>{block}</pre>"


def command(match):
    """A command whose options are not split at the end of a line."""
    return "<pre>" + re.sub(r"(?<= )--?[a-z][\w-]*", r"<span>\g<0></span>", match.group(1)) + "</pre>"


def sized(match):
    """An image with its shown size, half its pixels, so that nothing moves when it loads."""
    from PIL import Image
    tag = match.group(0)
    src = re.search(r'\ssrc="([^"]+)"', tag)
    need(src and (SITE / src.group(1)).is_file(), f"howto.html: no such image: {tag}")
    w, h = Image.open(SITE / src.group(1)).size
    return re.sub(r"\sdata-size\b", "", tag)[:-1] + f' width="{round(w / 2)}" height="{round(h / 2)}" loading="lazy" decoding="async">'


def page():
    out = (HERE / "howto.html").read_text()
    title, url = re.search(r"<title>(.*?)</title>", out).group(1), f"{site['address']}/howto.html"
    slots = {"card": "\n".join(card(title, SUMMARY, url)), "share": share(title, url), "repository": site["repository"], "curve": curve(), "contents": contents(out)}
    out = re.sub(r"<pre>(.*?)</pre>", command, out, flags=re.S)
    out = re.sub(r'<pre data-from="([^"]+)">(.*?)</pre>', quoted, out, flags=re.S)
    out = re.sub(r"<img\s[^>]*\bdata-size\b[^>]*>", sized, out)
    out = re.sub(r"\{\{(blob|tree|raw):(.*?)\}\}", lambda m: github(m.group(2), m.group(1)), out)
    out = re.sub(r"\{\{aspect:(\w+)\}\}", lambda m: str(aspect(m.group(1))), out)
    out = re.sub(r"\{\{(\w+)\}\}", lambda m: slots.get(m.group(1), m.group(0)), out)
    left = re.findall(r"\{\{.*?\}\}|data-from|data-size", out)
    need(not left, f"howto.html: not understood: {left}")
    return out


if __name__ == "__main__":
    out = page()
    if "--check" in sys.argv:
        need((SITE / "howto.html").exists() and (SITE / "howto.html").read_text() == out, "howto.html is out of date. Run build_howto.py")
        print("howto.html is up to date")
    else:
        (SITE / "howto.html").write_text(out)
        print(f"howto.html: {len(out.encode()) / 1024:.0f} KB")
