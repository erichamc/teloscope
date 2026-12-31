#!/usr/bin/env python3
# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Print the text of the paper by section, from paper/submission/text/manuscript.json.

Usage, from the Teloscope root
------------------------------
python3 framework/.agents/skills/paper-guide/scripts/read_paper.py                      # list the sections
python3 framework/.agents/skills/paper-guide/scripts/read_paper.py "Symbolic fitting"   # print one section
python3 framework/.agents/skills/paper-guide/scripts/read_paper.py --find "reward hacking"

A section name can be shortened to any part of it. Equations are LaTeX. Needs only the standard library.
"""

import argparse
import html
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[5]
SOURCE = ROOT / "paper/submission/text/manuscript.json"


def plain(text):
    return html.unescape(re.sub(r"<[^>]+>", "", text)).strip()


def strings(value):
    """Every piece of text below a block of the manuscript, in order."""
    if isinstance(value, str):
        return [plain(value)]
    return [text for item in (value.values() if isinstance(value, dict) else value) for text in strings(item)]


def sections():
    """(part, heading, paragraphs) in the order of the paper."""
    found = []
    for part, blocks in json.loads(SOURCE.read_text()).items():
        if isinstance(blocks, str):
            continue
        found.append((part, "Title and abstract" if part == "Main text" else part, []))
        for block in blocks:
            kind, style, body = block[0], block[1] if len(block) > 1 else "", block[2:]
            if kind != "p":
                found[-1][2].append("\n".join(text for text in strings(block[1:]) if text))
                continue
            text = plain(body[0]) if body else ""
            whole_bold = body and re.fullmatch(r"<b>(?:(?!</b>).)*</b>", body[0].strip())
            legend = re.match(r"(?:Extended Data Fig\.|Figure) \d+", text)
            if str(style).startswith("h") or (style == "" and whole_bold):
                found.append((part, "Introduction" if text == "Main text:" else text, []))
            elif legend and "legends" in part:
                found.append((part, legend.group(), [text]))
            elif text:
                found[-1][2].append(text)
    return [item for item in found if item[2]]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("section", nargs="?", help="All or part of a section name")
    parser.add_argument("--find", metavar="TEXT", help="Print every paragraph that contains TEXT")
    args = parser.parse_args()
    if args.find:
        hits = [(part, heading, text) for part, heading, body in sections() for text in body
                if args.find.lower() in text.lower() and heading != "References"]
        for part, heading, text in hits:
            print(f"[{part}: {heading}]\n{text}\n")
        return 0 if hits else f"No paragraph contains {args.find!r}."
    if not args.section:
        for part, heading, body in sections():
            print(f"{part}: {heading} ({sum(len(text.split()) for text in body)} words)")
        return 0
    wanted = args.section.lower()
    named = [item for item in sections() if wanted in item[1].lower()]
    exact = [item for item in named if wanted == item[1].lower()]
    for part, heading, body in exact or named:
        print(f"## {heading} ({part})\n")
        print("\n\n".join(body) + "\n")
    return 0 if named else f"No section is named {args.section!r}. Run without arguments for the list."


if __name__ == "__main__":
    sys.exit(main())
