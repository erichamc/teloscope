# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Collect the seven completed figures into a bookmarked PDF at their print sizes."""
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

from pypdf import PdfReader, PdfWriter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "survey_mechanisms"))
from atlas import printed  # noqa: E402

FIGURES = {
    "s_environment": "Environment, simulation loop and training",
    "s_sizecontrol": "Population size control",
    "s_ratio": "Cell-type ratio control",
    "s_spatial_optimization": "Spatial capabilities, throughput and the protuberance task",
    "s_bud": "Protuberance formation and turnover",
    "s_survey_configs": "Survey task configurations",
    "s_survey_rollouts": "Survey performance",
}


def main():
    grid = HERE / "survey_task_grid"
    catalog = json.loads((grid / "survey_task_grid_centered.json").read_text())
    frames = json.loads((grid / "progression_frames.json").read_text())
    names = {p["survey"]: frames[p["survey"]].get("label", p["label"])
             for p in catalog["panels"] if not p.get("placeholder")}
    config_order = json.loads((HERE / "s_survey_configs/inputs.json").read_text())
    families = [printed(f) for f in catalog["settings"]["categories"]]
    included = {r["survey"] for r in config_order}      # the tasks of Figure 4; the catalog also holds rod growth
    assert all(task in names for task in included)
    children = {
        "s_survey_configs": ["Overview", *(names[r["survey"]] for r in config_order)],
        "s_survey_rollouts": [
            "Overview", *(f["name"] for f in families if included & set(f["members"])),
            *(f"Filmstrip · {names[task]}" for f in families for task in f["members"] if task in included),
        ],
    }
    writer = PdfWriter()
    for stem, title in FIGURES.items():
        reader = PdfReader(HERE / stem / (stem + ".pdf"))
        labels = children.get(stem, [])
        if len(reader.pages) != (len(labels) or 1):
            raise ValueError(f"{stem} page count differs from its figure index")
        start = len(writer.pages)
        writer.append(reader, import_outline=False)
        parent = writer.add_outline_item(title=title, page_number=start)
        for index, label in enumerate(labels):
            writer.add_outline_item(title=label, page_number=start + index, parent=parent)
    writer.add_metadata({"/Title": "Teloscope supplementary figures"})
    target = HERE / "supplementary_figures.pdf"
    # Validate all pages before replacing a previous complete reading copy.
    with NamedTemporaryFile(dir=HERE, suffix=".pdf", delete=False) as stream:
        staged = Path(stream.name)
    try:
        writer.write(staged)
        if len(PdfReader(staged).pages) != len(writer.pages):
            raise ValueError("Incomplete supplementary PDF")
        staged.replace(target)
    finally:
        staged.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
