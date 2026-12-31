# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Compose paper-sized layout proofs from the centered survey's pinned rollouts."""
import argparse
from pathlib import Path

import generate as grid

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "survey_task_grid_centered.json"
OUTPUT = HERE / "time_layouts"
PHASES = ("Initial", "Midpoint", "Final")

PROGRESSION_ROWS = (
    ("001", "002", "009", "014"),
    ("003", "004", "017", "102"),
    ("109", "020", "023", "104"),
    ("025", "032", "101", "123"),
    ("105", "108", "110", None),
)

WINNERS = HERE / "symmetry_breaking_best_seeds.json"   # copy of the comparison's renders/best_seeds.json


def symmetry_breaking_winners():
    """Panels of the symmetry-breaking comparison's winning seeds, each with the folder of its saved rollout.

    The comparison lives in the research catalog's workspaces. The public repository has only the copy of its
    record kept here, and saves the replayed rollouts in this folder's cache.
    """
    cache = HERE / "cache/rollouts"
    return [dict(p, rollout_cache=cache) for p in grid.read_json(WINNERS)["panels"]]


def progression_source(source):
    """Substitute the symmetry-breaking comparison's pinned winners and rollout cache."""
    by_task = {p["survey"]: p for p in symmetry_breaking_winners()}
    if set(by_task) != {"009", "014", "017", "102"}:
        raise ValueError("Unexpected symmetry-breaking comparison task set")
    return dict(source, panels=[by_task.get(p["survey"], p) for p in source["panels"]])


def load_frames(source, selection=None):
    """Render selected frames using the original rollout-level field scales."""
    from PIL import Image

    frames = {}
    settings = source["settings"]
    for panel in source["panels"]:
        if panel.get("placeholder"):
            continue
        task = panel["survey"]
        record = panel["rollout_provenance"]
        rollout = panel.get("rollout_cache", HERE / "cache/rollouts") / Path(panel["frame_provenance"]["rollout"]).name
        if selection and "rollout_seed" in selection[task]:
            row = next(row for row in grid.pinned_runs(source) if row["survey"] == task)
            artifact = grid.store.run_folder(row["local_artifact_dir"]).resolve()
            rollout = grid.ensure_rollout(row, artifact,
                                          {"seed": selection[task]["rollout_seed"], "steps": record["steps"]},
                                          HERE / "cache", "auto")
            record = grid.read_json(rollout.with_suffix(".json"))
        rollout = grid.store.rollout(rollout)
        if grid.store.rollout_sha256(rollout) != record["npz_sha256"]:
            raise ValueError(f"Rollout differs from selected manuscript rollout for {task}")
        render = grid.merge(settings["render"], settings["tasks"][task].get("render", {}))
        if selection and selection[task].get("extra_render_args"):
            render["extra_args"] = render.get("extra_args", []) + selection[task]["extra_render_args"]
        steps = record["steps"]
        assert record["reset_frame"] == 0 and record["frame_count"] == steps + 1
        indices = (0, round(steps / 2), steps) if selection is None else selection[task]["frames"]
        if len(indices) != 3 or not 0 <= indices[0] < indices[1] < indices[2] <= steps:
            raise ValueError(f"Invalid frame selection for {task}: {indices}")
        images = []
        for index in indices:
            path = grid.ensure_frame(panel, rollout, dict(render, frame=index), HERE / "cache", "auto",
                                     artifact=panel["selection"]["local_artifact"])
            with Image.open(path) as raw:
                crop = [round(value * size) for value, size in zip(panel["crop"], raw.size * 2)]
                image = raw.convert("RGB").crop(crop)
            if panel["flip_vertical"]:
                image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            images.append(image)
        frames[task] = images
    return frames


# Coordinates in typographic points, measured downwards from the top left.
WIDTH = 7.18 * 72
MARGIN = 3


class Page:
    def __init__(self, height):
        from matplotlib import pyplot as plt

        self.height = height
        self.fig = plt.figure(figsize=(WIDTH / 72, height / 72), facecolor="white")
        self.frame_count = 0

    def text(self, x, y, value, size, *, bold=False, align="left", color="#202429"):
        self.fig.text(x / WIDTH, 1 - y / self.height, value, fontsize=size,
                      ha=align, va="center", weight="bold" if bold else "normal",
                      color=color, linespacing=1.02)

    def rule(self, x, y, width, color):
        from matplotlib.patches import Rectangle

        self.fig.add_artist(Rectangle((x / WIDTH, 1 - (y + 1.6) / self.height),
                            width / WIDTH, 1.6 / self.height,
                            transform=self.fig.transFigure, color=color, linewidth=0))

    def frame(self, image, x, y, side):
        ax = self.fig.add_axes([x / WIDTH, 1 - (y + side) / self.height,
                                side / WIDTH, side / self.height])
        ax.imshow(image, interpolation="lanczos", aspect="equal")
        ax.set_axis_off()
        self.frame_count += 1

    def save(self, name):
        from biomarl.viz import plotting

        if self.frame_count != 57:
            raise ValueError(f"Expected 57 snapshots, got {self.frame_count}")
        plotting.save_figure(self.fig, OUTPUT / name, dpi=400, transparent=False)


def category_block(page, x, y, width, category):
    page.text(x, y + 5, category["letter"], 9.5, bold=True)
    page.text(x + 10, y + 5, category["name"], 8.5, bold=True)
    page.rule(x, y + 11, width, category["color"])


def strips(frames, labels, categories):
    # Place two complete families in each column, balancing their task counts.
    pairs = [(0, 5), (1, 3), (2, 4)]
    gap = 9
    group_width = (WIDTH - 2 * MARGIN - 2 * gap) / 3
    side = (group_width - 2) / 3
    row = side + 12
    header = 10
    height = 2 * MARGIN + header + 2 * 16 + 7 * row + 4
    page = Page(height)
    for col, pair in enumerate(pairs):
        x = MARGIN + col * (group_width + gap)
        for i, phase in enumerate(PHASES):
            page.text(x + i * (side + 1) + side / 2, MARGIN + 4, phase, 6.5, align="center")
        y = MARGIN + header
        count = sum(len(categories[i]["members"]) for i in pair)
        extra = (7 - count) * row / (count - 1)
        seen = 0
        for family in pair:
            category = categories[family]
            category_block(page, x, y, group_width, category)
            y += 16
            for task in category["members"]:
                page.text(x, y + 4, labels[task], 6.8, bold=True)
                for index, img in enumerate(frames[task]):
                    left = x + index * (side + 1)
                    page.frame(img, left, y + 9, side)
                seen += 1
                y += row + (extra if seen < count else 0)
            y += 4
    page.save("survey_horizontal_triptychs")


def progression_grid(frames, labels, categories, timestamps):
    from PIL import Image

    # Neighbouring tasks form connected family groups. The open twentieth slot
    # holds the family key, leaving the entire page available for the survey.
    rows = PROGRESSION_ROWS
    tasks = [task for row in rows for task in row if task is not None]
    if len(tasks) != len(frames) or set(tasks) != set(frames):
        raise ValueError("The progression layout must place each selected task once")
    family = {task: c for c in categories for task in c["members"]}
    col_gap, row_gap, frame_gap = 5, 3, 0.85
    block = (WIDTH - 2 * MARGIN - 3 * col_gap) / 4
    side = (block - 2 * frame_gap) / 3
    row_height = 10 + side + 8
    page = Page(2 * MARGIN + len(rows) * row_height + (len(rows) - 1) * row_gap)
    for r, row in enumerate(rows):
        y = MARGIN + r * (row_height + row_gap)
        for c, task in enumerate(row):
            x = MARGIN + c * (block + col_gap)
            if task is None:
                for k, group in enumerate(categories):
                    label_y = y + (k + 0.5) * row_height / len(categories)
                    page.rule(x, label_y + 2.6, 7, group["color"])
                    page.text(x + 3.5, label_y - 0.8, group["letter"], 6.6,
                              bold=True, align="center", color=group["text_color"])
                    page.text(x + 10, label_y, group["name"], 6.7)
                continue
            group = family[task]
            page.rule(x, y + 7.4, block, group["color"])
            page.text(x, y + 3.6, group["letter"], 7.1, bold=True, color=group["text_color"])
            page.text(x + block / 2, y + 3.6, labels[task], 7.1, align="center")
            for i, (frame, time) in enumerate(zip(frames[task], timestamps[task], strict=True)):
                left = x + i * (side + frame_gap)
                page.frame(frame, left, y + 10, side)
                page.text(left + side / 2, y + 10 + side + 4, f"t = {time:g}",
                          6.2, align="center")
    name = "survey_progression_triptychs"
    page.save(name)
    with Image.open(OUTPUT / f"{name}.png") as image:
        image.thumbnail((1200, 640), Image.Resampling.LANCZOS)
        image.save(OUTPUT / f"{name}_laptop.png")


def short_label(label):
    # Give the narrow task columns two lines; preserve manuscript wording.
    return label.replace(" ", "\n", 1)


def bands(frames, labels, categories):
    pairs = [(0, 5), (1, 2), (3, 4)]
    rail, family_gap, task_gap, time_gap = 34, 18, 7, 1
    side = (WIDTH - 2 * MARGIN - rail - family_gap - 5 * task_gap) / 7
    band_height = 31 + 3 * side + 2 * time_gap
    page = Page(2 * MARGIN + 3 * band_height + 2 * 8)
    for band, pair in enumerate(pairs):
        y = MARGIN + band * (band_height + 8)
        counts = [len(categories[i]["members"]) for i in pair]
        span = sum(counts) * side + (sum(counts) - 2) * task_gap + family_gap
        x = MARGIN + rail + (WIDTH - 2 * MARGIN - rail - span) / 2
        for index, phase in enumerate(PHASES):
            page.text(x - 3, y + 31 + (side + time_gap) * index + side / 2,
                      phase, 6.2, align="right")
        for family in pair:
            category = categories[family]
            n = len(category["members"])
            category_block(page, x, y, n * side + (n - 1) * task_gap, category)
            for task in category["members"]:
                page.text(x + side / 2, y + 22, short_label(labels[task]),
                          6.2, bold=True, align="center")
                for index, img in enumerate(frames[task]):
                    page.frame(img, x, y + 31 + index * (side + time_gap), side)
                x += side + task_gap
            x += family_gap - task_gap
    page.save("survey_vertical_triptychs")


def atlases(frames, labels, categories, slots):
    # Transpose the manuscript's 3-row by 7-column map to fit three maps abreast.
    gap, task_gap = 9, 2
    block = (WIDTH - 2 * MARGIN - 2 * gap) / 3
    side = (block - 2 * task_gap) / 3
    row = side + 17
    top = 20
    page = Page(MARGIN + top + 7 * row + 13)
    colors = {task: c["color"] for c in categories for task in c["members"]}
    for phase, name in enumerate(PHASES):
        left = MARGIN + phase * (block + gap)
        page.text(left, MARGIN + 6, f"{'ABC'[phase]}   {name}", 10, bold=True)
        for i, task in enumerate(slots):
            if task not in frames:
                continue
            col, r = divmod(i, 7)
            x = left + col * (side + task_gap)
            y = MARGIN + top + r * row
            page.frame(frames[task][phase], x, y, side)
            page.rule(x, y + side, side, colors[task])
            page.text(x + side / 2, y + side + 8.5, short_label(labels[task]),
                      5.6, align="center")
    # One shared category key for the colored lines under the images.
    for i, category in enumerate(categories):
        x = MARGIN + i * (WIDTH - 2 * MARGIN) / len(categories)
        page.rule(x, page.height - 8, 6, category["color"])
        page.text(x + 8, page.height - 7, category["name"], 5.9)
    page.save("survey_phase_atlases")


def main():
    import matplotlib
    matplotlib.use("Agg")
    from biomarl.viz import plotting

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--progression", action="store_true", help="Render the task-specific timestamped figure")
    args = parser.parse_args()
    source = grid.read_json(SOURCE)
    selection = grid.read_json(HERE / "progression_frames.json") if args.progression else None
    if args.progression:
        source = progression_source(source)
    frames = load_frames(source, selection)
    labels = {p["survey"]: p["label"] for p in source["panels"]}
    categories = [dict(c, letter=chr(65 + index), members=[m for m in c["members"] if m in frames])
                  for index, c in enumerate(source["settings"]["categories"])]
    plotting.apply_style()
    plotting.set_plot_params(font_size=6, dpi=400)
    # Keep the requested physical page geometry when exporting through save_figure.
    matplotlib.rcParams["savefig.bbox"] = None
    if args.progression:
        timestamps = {}
        for panel in source["panels"]:
            if panel.get("placeholder"):
                continue
            task = panel["survey"]
            labels[task] = selection[task].get("label", labels[task])
            artifact = Path(panel["selection"]["local_artifact"])
            time = grid.read_json(artifact / "configs/experiment.json")["time"]
            unit_hours = {"hour": 1, "minute": 1/60, "second": 1/3600, "day": 24}
            step_hours = time["step_duration"] * unit_hours[time["step_unit"]]
            timestamps[task] = [index * step_hours for index in selection[task]["frames"]]
        progression_grid(frames, labels, categories, timestamps)
        return
    strips(frames, labels, categories)
    bands(frames, labels, categories)
    atlases(frames, labels, categories, [p["survey"] for p in source["panels"]])


if __name__ == "__main__":
    main()
