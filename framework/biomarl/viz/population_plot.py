# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Plot how many cells of each type are alive over one rollout.

Well-mixed (0-D) tasks have no positions to draw, so this trace is their
equivalent of the trajectory movie. Spatial rollouts can use it too.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Mapping, Optional, Sequence, Tuple

import matplotlib as mpl
from matplotlib.ticker import MaxNLocator
import numpy as np

from biomarl.viz.trajectory_summary import compute_alive_counts

_TIME_AXIS_LABELS = {
    "second": "Time (seconds)",
    "minute": "Time (minutes)",
    "hour": "Time (hours)",
    "day": "Time (days)",
}
# Figure 1 population trajectories.
_COUNT_COLOR = "#758bc6"
_TARGET_COLOR = "#646567"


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


def _scheduled_pulse_steps(experiment_config: Any, steps: int) -> list[int]:
    """Mark fixed population pulses only. A sampled window has no known exact time."""
    events: set[int] = set()
    for cell_type in getattr(experiment_config, "types", {}).values():
        pulse = getattr(getattr(cell_type, "perturbations", None), "transient_population_pulse", None)
        if pulse is None or not pulse.enabled:
            continue
        if pulse.step_windows:
            events.update(w.min for w in pulse.step_windows if w.min == w.max)
            continue
        interval = pulse.interval_steps
        if interval.min != interval.max:
            continue
        if pulse.repeat and interval.min > 0:
            events.update(range(interval.min, steps, interval.min))
        else:
            events.add(interval.min)
    # An event at step n acts during the transition from sample n to n + 1.
    return sorted(step for step in events if 0 <= step < steps)


def plot_population_trace(
    pops_list: Sequence[Mapping[str, Mapping[str, Any]]],
    fields_list: Sequence[Any],
    *,
    experiment_config: Any,
    field_names: Sequence[str],
    title: Optional[str] = None,
):
    """Draw living-cell numbers per type against time, with any target."""

    from biomarl.viz import plotting as viz_plotting, task_diagram

    counts = compute_alive_counts(pops_list)
    if not counts:
        raise ValueError("The rollout has no cell populations to count.")
    time_cfg = getattr(experiment_config, "time", None)
    step_duration = float(getattr(time_cfg, "step_duration", 1.0))
    step_unit = str(getattr(time_cfg, "step_unit", "hour"))
    times = np.arange(len(pops_list)) * step_duration
    targets = population_targets(experiment_config, fields_list, field_names)

    task_diagram.apply_style()
    # Keep a sans-serif fallback for machines without the manuscript font.
    mpl.rcParams["font.family"] = "sans-serif"
    mpl.rcParams["font.sans-serif"] = ["Helvetica", *mpl.rcParams["font.sans-serif"]]
    fig, ax = viz_plotting.create_figure(figsize=(8.0, 4.5))
    single_type = len(counts) == 1
    palette = (_COUNT_COLOR,) if single_type else viz_plotting.get_palette(len(counts))

    labels: List[Tuple[float, str, str]] = []
    for label, series in targets:
        ax.plot(times, series, color="black", linewidth=0.6, linestyle="--", alpha=0.9)
        labels.append((float(series[-1]), label, _TARGET_COLOR))
    for color, (type_name, series) in zip(palette, counts.items()):
        ax.plot(times, series, color=color, linewidth=0.8, alpha=0.85)
        if not single_type:
            labels.append((float(series[-1]), f"{type_name} cells", color))

    # Compare policies on the same scale without flattening sparse populations.
    peaks = [np.max(series) for series in counts.values()]
    peaks.extend(np.max(series) for _, series in targets)
    top = max(1, int(np.ceil(max(peaks))))
    if single_type:
        cell_type = getattr(experiment_config, "types", {}).get(next(iter(counts)))
        capacity = getattr(cell_type, "max_agents", 0)
        if top <= capacity <= 2 * top:
            top = capacity
    # Put the exact target on the axis if it fits between the endpoint ticks.
    middle = top // 2
    if len(targets) == 1:
        values = targets[0][1]
        if np.all(values == values[0]) and 0.2 * top <= values[0] <= 0.8 * top:
            middle = float(values[0])
    ax.set_yticks(sorted({0, middle, top}))
    ax.set_ylim(-0.05 * top, 1.05 * top)
    ax.set_xlim(0, times[-1] if len(times) > 1 else step_duration)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10]))
    ax.set_xlabel(_TIME_AXIS_LABELS.get(step_unit, f"Time ({step_unit})"))
    ax.set_ylabel("Cells")
    pulses = _scheduled_pulse_steps(experiment_config, len(pops_list) - 1)
    if pulses:
        ax.plot(
            times[pulses], np.full(len(pulses), 1.065), "v", transform=ax.get_xaxis_transform(),
            markersize=4, markeredgewidth=0, color="black", clip_on=False,
        )
        ax.text(
            0.5, 1.16, "Perturbation" if len(pulses) == 1 else "Perturbations",
            transform=ax.transAxes, ha="center", va="bottom",
        )
    if title:
        fig.suptitle(title, fontsize=6)
    viz_plotting.conform_style(ax)

    # Separate direct labels when lines end together.
    y_low, y_high = ax.get_ylim()
    min_gap = 0.075 * (y_high - y_low)
    placed: List[float] = []
    for y_value, text, color in sorted(labels, key=lambda item: item[0]):
        y_text = y_value
        if placed and y_text - placed[-1] < min_gap:
            y_text = placed[-1] + min_gap
        placed.append(y_text)
        ax.text(
            1.015, y_text, text, transform=ax.get_yaxis_transform(),
            color=color, fontsize=6.0, va="center", ha="left", clip_on=False,
        )
    return fig, ax


@mpl.rc_context()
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
