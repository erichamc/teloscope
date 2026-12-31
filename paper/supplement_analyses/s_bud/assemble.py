# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Place five unscaled PDF panels and add consistent letters and centered row titles."""
from io import BytesIO
from pathlib import Path
import sys

from pypdf import PdfReader
import pypdfium2 as pdfium
from reportlab.pdfgen.canvas import Canvas

import layout

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "main_figures"))
from manuscript_pdf import write_page

BEARING = dict(zip("ABCDE", (52,161,92,156,165)))
out = HERE / "s_bud.pdf"
layer = BytesIO()
page = Canvas(layer, pagesize=layout.SIZE)
placements = []
for key,(x,y,w,h) in layout.ROWS.items():
    path = HERE / "panels" / f"s_bud_{key}.pdf"
    source, = PdfReader(path).pages
    assert abs(float(source.mediabox.width)-w) < .001
    assert abs(float(source.mediabox.height)-h) < .001
    placements.append((path,x,y,1))
    baseline = layout.SIZE[1] - y + 7
    page.setFillColorRGB(0,0,0)
    page.setFont("Helvetica-Bold",12)
    page.drawString(x-12*BEARING[key]/2048,baseline,key)
    page.setFont("Helvetica",6)
    page.setFillColor("#626363")  # Group titles, as in Figures 1–3.
    page.drawCentredString(x + w / 2, baseline - 8, layout.TITLES[key])
page.save()
write_page(out,(0,0,*layout.SIZE),placements,labels=PdfReader(layer).pages[0])
with pdfium.PdfDocument(out) as doc:
    assert len(doc)==1
    doc[0].render(scale=400 / 72).to_pil().save(out.with_suffix(".png"),dpi=(400,400))
