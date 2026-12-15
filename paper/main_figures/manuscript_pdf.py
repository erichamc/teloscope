# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Place generated figure panels and add the manuscript letters on a separate vector layer."""
import argparse
from importlib import import_module
from io import BytesIO
from pathlib import Path

from pypdf import PdfReader, PdfWriter, Transformation
import pypdfium2 as pdfium
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

HERE = Path(__file__).resolve().parent
HELVETICA = "/System/Library/Fonts/Helvetica.ttc"
# Ink left edges of the first-column glyphs, from Helvetica Bold (2048 units/em).
BEARINGS = {"A": 52, "B": 161, "E": 165, "F": 156, "G": 85, "I": 132}


def label_page(size, rows):
    width, height = size
    data = BytesIO()
    canvas = Canvas(data, pagesize=(width, height))
    pdfmetrics.registerFont(TTFont("ManuscriptHelveticaBold", HELVETICA, subfontIndex=1))
    canvas.setFont("ManuscriptHelveticaBold", 12)
    first_left = rows[0][2][0]
    for letters, baseline, starts in rows:
        for col, (letter, x) in enumerate(zip(letters, starts, strict=True)):
            if col == 0:
                x = first_left + 12 * (BEARINGS["A"] - BEARINGS[letter]) / 2048
            canvas.drawString(x, height - baseline, letter)
    canvas.save()
    return PdfReader(data).pages[0]


def write_page(output, bounds, placements, *, labels=None):
    left, top, right, bottom = bounds
    writer = PdfWriter()
    writer.pdf_header = "%PDF-1.7"
    page = writer.add_blank_page(right - left, bottom - top)
    for path, x, y, scale in placements:
        source, = PdfReader(path).pages
        transform = Transformation().scale(scale).translate(
            x - left, bottom - y - float(source.mediabox.height) * scale)
        page.merge_transformed_page(source, transform)
    if labels is not None:
        page.merge_page(labels)
    page.compress_content_streams()
    writer.write(output)


def assemble(number, parts_dir=None):
    layout = import_module(f"figure{number}.manuscript")
    output = HERE / f"figure{number}"
    panels = output / "panels"
    panels.mkdir(exist_ok=True)
    def panel_file(key):
        return panels / f"figure{number}_{key}.pdf"

    if parts_dir is not None:
        sources = layout.sources(parts_dir)
        if sources.keys() != layout.BOUNDS.keys():
            raise ValueError("Every placement needs an unlettered source")
        for key, sources_for_panel in sources.items():
            write_page(panel_file(key), layout.BOUNDS[key], sources_for_panel)

    placed = {}
    for key, (left, top, right, bottom) in layout.BOUNDS.items():
        path = panel_file(key)
        page, = PdfReader(path).pages
        if max(abs(float(page.mediabox.width) - (right - left)),
               abs(float(page.mediabox.height) - (bottom - top))) > .001:
            raise ValueError(f"Unexpected size for {path}")
        placed[key] = path, left, top, 1

    for name, members in layout.GROUPS.items():
        boxes = [layout.BOUNDS[m] for m in members]
        bounds = (min(b[0] for b in boxes), min(b[1] for b in boxes),
                  max(b[2] for b in boxes), max(b[3] for b in boxes))
        write_page(output / f"figure{number}_{name}.pdf", bounds, [placed[m] for m in members])

    full = output / f"figure{number}.pdf"
    write_page(full, (0, 0, *layout.SIZE), placed.values(), labels=label_page(layout.SIZE, layout.ROWS))
    with pdfium.PdfDocument(full) as document:
        bitmap = document[0].render(scale=400 / 72)
        bitmap.to_pil().save(full.with_suffix(".png"), dpi=(400, 400))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figure", choices=["1", "3"])
    parser.add_argument("--native-parts", type=Path,
                        help="Create placement PDFs while the source generator's temporary drawings exist")
    args = parser.parse_args()
    assemble(args.figure, args.native_parts)
