# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Place generated figure panels and add the manuscript letters on a separate vector layer."""
from io import BytesIO

from pypdf import PdfReader, PdfWriter, Transformation
import pypdfium2 as pdfium
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

HELVETICA = "/System/Library/Fonts/Helvetica.ttc"
# Ink left edges of glyphs that can start a row, from Helvetica Bold (2048 units/em).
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


def compose(output, bounds, drawn, stamps, *, drawn_on_top=False):
    """Stamp panel PDFs onto a drawn page, which carries the letters, and write it as PDF and 400 dpi PNG.

    Each stamp is (path, x, y, scale), in printed points from the upper left.
    """
    page = [(drawn, 0, 0, 1)]
    write_page(output, bounds, [*stamps, *page] if drawn_on_top else [*page, *stamps])
    with pdfium.PdfDocument(output) as document:
        document[0].render(scale=400 / 72).to_pil().save(output.with_suffix(".png"), dpi=(400, 400))
    print(output)
