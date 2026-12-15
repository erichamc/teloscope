# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Assemble the twenty individual panel PDFs at their native size and add lettering."""
import argparse
from io import BytesIO
from pathlib import Path

from pypdf import PdfReader, PdfWriter, Transformation
import pypdfium2 as pdfium
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from layout import BANDS, GROUPS, HERE, MANUSCRIPT_WIDTH, PAGE, PANELS, ROWS


def write(out, name, letters, bounds, *, manuscript=False):
    left, top, right, bottom = bounds
    size = (right-left, bottom-top)
    writer = PdfWriter()
    writer.pdf_header = "%PDF-1.7"  # Native Matplotlib transparency and soft masks.
    page = writer.add_blank_page(*size)
    # A continuous underlay also prevents white hairlines at adjacent PDF crops.
    stream = BytesIO()
    bands = Canvas(stream, pagesize=size)
    bands.setFillColorRGB(*([239/255]*3))
    for x0, y0, x1, y1 in BANDS:
        bands.rect(x0-left, bottom-y1, x1-x0, y1-y0, stroke=0, fill=1)
    bands.save()
    page.merge_page(PdfReader(stream).pages[0])
    for letter in letters:
        source = PdfReader(out / "panels" / f"figure2_{letter}.pdf")
        panel, = source.pages
        x0, y0, x1, y1 = PANELS[letter]
        if max(abs(float(panel.mediabox.width) - (x1-x0)),
               abs(float(panel.mediabox.height) - (y1-y0))) > .005:
            raise ValueError(f"Unexpected placement page size for {letter}")
        page.merge_transformed_page(panel, Transformation().translate(x0-left, bottom-y1))
    if manuscript:
        stream = BytesIO()
        overlay = Canvas(stream, pagesize=size)
        pdfmetrics.registerFont(TTFont("PanelHelveticaBold", "/System/Library/Fonts/Helvetica.ttc",
                                       subfontIndex=1))
        overlay.setFont("PanelHelveticaBold", 12)
        # Helvetica Bold glyph bearings in 2048 units per em. Align the ink
        # edges of the first column to A, including F/K/P.
        bearing = {"A": 52, "F": 156, "K": 161, "P": 163}
        for row, baseline, xs in ROWS:
            for letter, x in zip(row, xs, strict=True):
                if letter in bearing:
                    x += (bearing["A"]-bearing[letter])*12/2048
                overlay.drawString(x-left, bottom-baseline, letter)
        overlay.save()
        page.merge_page(PdfReader(stream).pages[0])
    path = out / f"{name}.pdf"
    writer.write(path)
    with pdfium.PdfDocument(path) as document:
        bitmap = document[0].render(scale=400/72)
        bitmap.to_pil().save(path.with_suffix(".png"), dpi=(400, 400))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE)
    out = parser.parse_args().out
    for name, letters in GROUPS.items():
        boxes = [PANELS[c] for c in letters]
        bounds = (min(b[0] for b in boxes), min(b[1] for b in boxes),
                  max(b[2] for b in boxes), max(b[3] for b in boxes))
        write(out, "figure2_" + name.replace("-", "_"), letters, bounds)
    margin = (MANUSCRIPT_WIDTH - (PAGE[2] - PAGE[0])) / 2
    write(out, "figure2", "".join(PANELS), (PAGE[0]-margin, PAGE[1], PAGE[2]+margin, PAGE[3]), manuscript=True)


if __name__ == "__main__":
    main()
