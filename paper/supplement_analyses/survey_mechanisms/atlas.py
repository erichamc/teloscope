# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Figure labels and the biological endpoints for the 18 tasks in Figure 4."""
import json
from pathlib import Path

GRID = Path(__file__).resolve().parents[1]/"survey_task_grid"

# Tasks appear in the family order of the main figure. Each entry gives the
# main-figure task name and an abbreviated endpoint label. The generator takes
# the full definition, horizon and units from the world table.
ENDPOINTS = {
    "001": ("Cued aggregation", "High-cue neighbors", 0),
    "002": ("Group sizing", "In both target neighborhoods (%)", 0),
    "003": ("Partner sorting", "Like-pair distance (length units)", 1),
    "004": ("Core–shell assembly", "Shell sectors occupied (of 16)", 1),
    "109": ("Noisy migration", "Near-source cell-hours (%)", 0),
    "009": ("Axis selection", "Pole contrast (field units)", 0),
    "014": ("Organizer election", "Single-organizer niche-hours (%)", 0),
    "017": ("Spot spacing", "Isolated spots (cells)", 0),
    "020": ("Positional domains", "Correct marker (%)", 0),
    "023": ("Scale-invariant morphogen", "Patch radius (length units)", 0),
    "104": ("Scale-dependent gradient", "Profile RMS error (field units)", 0),
    "025": ("Stem proportioning", "Differentiated cells", 0),
    "032": ("Population control", "Colony size (cells)", 0),
    "101": ("Developmental zonation", "Fate-count error (cells/zone)", 1),
    "105": ("Synchronized oscillation", "Synchronous active cycles (%)", 1),
    "108": ("Traveling waves", "Directed wave power (0–1)", 2),
    "110": ("Signal relay", "Selected delay (h)", 2),
    "123": ("Immune surveillance", "Healthy cells lost", 0),
}

# The arrangement of Figure 4: four columns and five rows, read row by row. None marks the two slots of the key.
# The task configuration cards (s_survey_configs) follow this reading order.
FIGURE_ROWS = (
    ("001", "002", "003", "004"),
    ("109", "009", "014", "017"),
    ("020", "023", "104", "123"),
    ("025", "032", "101", None),
    ("105", "108", "110", None),
)
assert sorted(task for row in FIGURE_ROWS for task in row if task) == sorted(ENDPOINTS)

# Family names that the paper prints in place of those in the survey data.
PRINTED = {"Threat elimination": "Immunity"}


def printed(family):
    """A family of the survey data under the name that the paper prints."""
    return dict(family, name=PRINTED.get(family["name"], family["name"]))


def task_slug(case):
    """Resolve an internal table key to the task name printed in the figure."""
    import re
    label = ENDPOINTS[case][0] if case in ENDPOINTS else "Protuberance formation" if case == "102" else None
    if not label:
        raise KeyError(case)
    return re.sub("[^a-z]+", "_", label.lower())


def families():
    """Family name and colors of each task, checked against the main figure's names and order."""
    source = json.loads((GRID/"survey_task_grid_centered.json").read_text())
    selection = json.loads((GRID/"progression_frames.json").read_text())
    labels = {p["survey"]: selection[p["survey"]].get("label", p["label"])
              for p in source["panels"] if not p.get("placeholder") and p["survey"] in ENDPOINTS}
    assert labels == {case: entry[0] for case, entry in ENDPOINTS.items()}
    family = {task: printed(group) for group in source["settings"]["categories"] for task in group["members"] if task in labels}
    assert list(ENDPOINTS) == [task for group in source["settings"]["categories"] for task in group["members"] if task in labels]
    return family


FAMILY = families()
