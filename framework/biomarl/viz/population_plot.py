# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Plot how many cells of each type are alive over one rollout.

Well-mixed (0-D) tasks have no positions to draw, so this trace is their
equivalent of the trajectory movie. Spatial rollouts can use it too.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Mapping, Optional, Sequence, Tuple

from matplotlib.ticker import MaxNLocator
import numpy as np

from biomarl.viz.trajectory_summary import compute_alive_counts

_TIME_AXIS_LABELS = {
    "second": "Time (s)",
    "minute": "Time (min)",
    "hour": "Time (h)",
    "day": "Time (d)",
}
_TARGET_COLOR = "#4d4d4d"


def population_targets(
    experiment_config: Any,
    fields_list: Sequence[Any],
    field_names: Sequence[str],
) -> List[Tuple[str, np.ndarray]]:
    """Return the population targets that the task's reward terms define.

    A reward term can name its target in two ways: a world field that holds
    the target (``field: target``), or a fixed number per cell type
    (``target: {A: 64}``). Each target comes back as ``(label, values over
    time)``. Tasks whose rewards are not about cell numbers return nothing.
    """

    steps = len(fields_list)
    names = [str(name) for name in field_names]
    targets: List[Tuple[str, np.ndarray]] = []
    seen: set[str] = set()
    terms = getattr(getattr(experiment_config, "rewards", None), "terms", None) or {}
    for term in terms.values():
        field = getattr(term, "field", None)
        if isinstance(field, str) and field in names and field not in seen:
            index = names.index(field)
            if all(values is not None for values in fields_list):
                series = np.array(
                    [
                        float(np.asarray(values).reshape(len(names), -1)[index].mean())
                        for values in fields_list
                    ]
                )
                targets.append(("Target", series))
                seen.add(field)
        fixed = getattr(term, "target", None)
        if isinstance(fixed, Mapping):
            for type_name, value in fixed.items():
                key = f"type:{type_name}"
                if key in seen or not isinstance(value, (int, float)):
                    continue
                targets.append((f"Target ({type_name})", np.full(steps, float(value))))
                seen.add(key)
    if len(targets) == 1:
        targets = [("Target", targets[0][1])]
    return targets


def plot_population_trace(
    pops_list: Sequence[Mapping[str, Mapping[str, Any]]],
    fields_list: Sequence[Any],
    *,
    experiment_config: Any,
    field_names: Sequence[str],
    title: Optional[str] = None,
):
    """Draw living-cell numbers per type against time, with any target."""

    from biomarl.viz import plotting as viz_plotting

    counts = compute_alive_counts(pops_list)
    if not counts:
        raise ValueError("The rollout has no cell populations to count.")
    time_cfg = getattr(experiment_config, "time", None)
    step_duration = float(getattr(time_cfg, "step_duration", 1.0))
    step_unit = str(getattr(time_cfg, "step_unit", "hour"))
    times = np.arange(len(pops_list)) * step_duration
    targets = population_targets(experiment_config, fields_list, field_names)

    viz_plotting.apply_style()
    viz_plotting.set_plot_params()
    fig, ax = viz_plotting.create_figure(figsize=(10.5, 5.4))
    palette = viz_plotting.get_palette(len(counts))

    span = float(times[-1] - times[0]) if len(times) > 1 else 1.0
    label_x = float(times[-1]) + 0.015 * span
    labels: List[Tuple[float, str, str]] = []
    for label, series in targets:
        ax.step(times, series, where="post", color=_TARGET_COLOR, linewidth=0.75, linestyle=(0, (3, 2)))
        labels.append((float(series[-1]), label, _TARGET_COLOR))
    single_type = len(counts) == 1
    for color, (type_name, series) in zip(palette, counts.items()):
        ax.step(times, series, where="post", color=color, linewidth=0.9)
        name = "Living cells" if single_type else f"{type_name} cells"
        labels.append((float(series[-1]), name, color))

    top = max([float(np.max(series)) for series in counts.values()] + [float(np.max(s)) for _, s in targets])
    ax.set_ylim(0.0, max(top, 1.0) * 1.12)
    ax.set_xlim(float(times[0]), float(times[-1]))
    ax.set_xlabel(_TIME_AXIS_LABELS.get(step_unit, f"Time ({step_unit})"))
    ax.set_ylabel("Living cells")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    if title:
        ax.set_title(title)
    viz_plotting.conform_style(ax)

    # Name each line at its right-hand end, nudged apart when two lines end together.
    y_low, y_high = ax.get_ylim()
    min_gap = 0.075 * (y_high - y_low)
    placed: List[float] = []
    for y_value, text, color in sorted(labels, key=lambda item: item[0]):
        y_text = y_value
        if placed and y_text - placed[-1] < min_gap:
            y_text = placed[-1] + min_gap
        placed.append(y_text)
        ax.text(label_x, y_text, text, color=color, fontsize=6.0, va="center", ha="left", clip_on=False)
    return fig, ax


def write_population_plot(
    pops_list: Sequence[Mapping[str, Mapping[str, Any]]],
    fields_list: Sequence[Any],
    *,
    experiment_config: Any,
    field_names: Sequence[str],
    output_path: Path | str,
    title: Optional[str] = None,
) -> Tuple[Path, ...]:
    """Save the population trace as PNG and PDF next to ``output_path``."""

    from biomarl.viz import plotting as viz_plotting

    fig, _ = plot_population_trace(
        pops_list,
        fields_list,
        experiment_config=experiment_config,
        field_names=field_names,
        title=title,
    )
    # An opaque ground: this plot is opened on its own, often in a dark viewer.
    return viz_plotting.save_figure(fig, output_path, formats=("png", "pdf"), transparent=False)


def summarize_population_trace(
    pops_list: Sequence[Mapping[str, Mapping[str, Any]]],
    fields_list: Sequence[Any],
    *,
    experiment_config: Any,
    field_names: Sequence[str],
) -> str:
    """One sentence on cell numbers, and on the gap to the target if there is one."""

    counts = compute_alive_counts(pops_list)
    if not counts:
        return "No cells were recorded."
    total = np.sum(list(counts.values()), axis=0)
    parts = [f"{int(total[0])} cells at the start, {int(total[-1])} at the end"]
    targets = population_targets(experiment_config, fields_list, field_names)
    burn_in = int(getattr(getattr(experiment_config, "rewards", None), "burn_in_steps", 0) or 0)
    if len(targets) == 1 and len(total) > burn_in:
        gap = float(np.mean(np.abs(total[burn_in:] - targets[0][1][burn_in:])))
        parts.append(
            f"on average {gap:.1f} cells away from the target"
            + (f" after the first {burn_in} steps" if burn_in else "")
        )
    return "; ".join(parts) + "."


WELL_MIXED_NOTICE = (
    "This task is well mixed: its cells have no positions, so there is no movie "
    "to draw. Cell numbers over time are plotted instead."
)


def report_population_plot(
    pops_list: Sequence[Mapping[str, Mapping[str, Any]]],
    fields_list: Sequence[Any],
    *,
    experiment_config: Any,
    field_names: Sequence[str],
    output_path: Path | str,
    well_mixed: bool,
    policy_label: str,
) -> Tuple[Path, ...]:
    """Save the population trace and print where it went and what it shows."""

    saved = write_population_plot(
        pops_list,
        fields_list,
        experiment_config=experiment_config,
        field_names=field_names,
        output_path=output_path,
    )
    summary = summarize_population_trace(
        pops_list,
        fields_list,
        experiment_config=experiment_config,
        field_names=field_names,
    )
    if well_mixed:
        print(WELL_MIXED_NOTICE)
    print(
        f"Wrote cell numbers over {max(len(pops_list) - 1, 0)} steps to {saved[0]} "
        f"(also {saved[-1].name}; policy={policy_label}). {summary}"
    )
    return saved


__all__ = [
    "WELL_MIXED_NOTICE",
    "plot_population_trace",
    "population_targets",
    "report_population_plot",
    "summarize_population_trace",
    "write_population_plot",
]
