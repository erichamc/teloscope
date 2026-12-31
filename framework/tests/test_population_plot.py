# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from biomarl.config.schemas import TransientPopulationPulseCfg, TypePerturbationsCfg
from biomarl.viz import animate
from biomarl.viz.population_plot import (
    _scheduled_pulse_steps,
    plot_population_trace,
    population_targets,
    summarize_population_trace,
    write_population_plot,
)


def _experiment(terms, *, burn_in_steps=0):
    return SimpleNamespace(
        time=SimpleNamespace(step_duration=2.0, step_unit="hour"),
        rewards=SimpleNamespace(terms=terms, burn_in_steps=burn_in_steps),
    )


def _populations(counts, capacity=8):
    return [{"A": {"alive": np.arange(capacity) < count}} for count in counts]


def test_field_target_is_read_from_the_rollout():
    experiment = _experiment({"variable_population_size": SimpleNamespace(field="target", target=None)})
    fields = [np.array([0.5, 6.0]), np.array([0.7, 6.0]), np.array([0.9, 6.0])]

    targets = population_targets(experiment, fields, ("secA", "target"))

    assert [label for label, _ in targets] == ["Target"]
    np.testing.assert_array_equal(targets[0][1], np.array([6.0, 6.0, 6.0]))


def test_fixed_targets_are_named_by_cell_type():
    experiment = _experiment(
        {"proliferation": SimpleNamespace(field=None, target={"A": 64, "B": 16})}
    )

    targets = population_targets(experiment, [None, None], ())

    assert [label for label, _ in targets] == ["Target (A)", "Target (B)"]
    np.testing.assert_array_equal(targets[0][1], np.array([64.0, 64.0]))


def test_rewards_without_a_population_target_give_no_target_line():
    experiment = _experiment({"quorum": SimpleNamespace(field=None, target=None)})

    assert population_targets(experiment, [None, None], ("secA",)) == []


def test_trace_plots_counts_and_target_in_task_time_units():
    experiment = _experiment({"variable_population_size": SimpleNamespace(field="target", target=None)})
    fields = [np.array([0.0, 4.0])] * 4

    fig, ax = plot_population_trace(
        _populations([6, 5, 4, 4]),
        fields,
        experiment_config=experiment,
        field_names=("secA", "target"),
    )
    try:
        target_line, count_line = ax.lines
        np.testing.assert_array_equal(count_line.get_ydata(), np.array([6.0, 5.0, 4.0, 4.0]))
        np.testing.assert_array_equal(target_line.get_ydata(), np.array([4.0, 4.0, 4.0, 4.0]))
        np.testing.assert_array_equal(count_line.get_xdata(), np.array([0.0, 2.0, 4.0, 6.0]))
        assert ax.get_xlabel() == "Time (hours)"
        assert ax.get_ylabel() == "Cells"
        assert {text.get_text() for text in ax.texts} == {"Target"}
        assert target_line.get_linestyle() == "--"
        assert not ax.spines["top"].get_visible()
        assert not ax.spines["right"].get_visible()
    finally:
        plt.close(fig)


def _cell_type(**settings):
    pulse = TransientPopulationPulseCfg(**settings)
    return SimpleNamespace(perturbations=TypePerturbationsCfg(transient_population_pulse=pulse))


def test_triangles_mark_pulse_onsets_in_task_time_units():
    experiment = _experiment({})
    experiment.types = {"A": _cell_type(enabled=True, interval_steps={"min": 2, "max": 2})}
    fig, ax = plot_population_trace(
        _populations([6, 6, 6, 1, 1, 3, 3]),
        [None] * 7,
        experiment_config=experiment,
        field_names=(),
    )
    try:
        # Six transitions. The pulse at step six would require one more.
        marker = ax.lines[-1]
        assert marker.get_marker() == "v"
        np.testing.assert_array_equal(marker.get_xdata(), [4.0, 8.0])
        assert marker.get_transform() == ax.get_xaxis_transform()
        assert np.all(marker.get_ydata() > 1)
        assert not marker.get_clip_on()
        assert [text.get_text() for text in ax.texts] == ["Perturbations"]
    finally:
        plt.close(fig)


def test_schedule_marks_shared_events_once_and_skips_unknown_times():
    experiment = _experiment({})
    experiment.types = {
        "A": _cell_type(enabled=True, interval_steps={"min": 2, "max": 2}, repeat=False),
        "B": _cell_type(
            enabled=True, repeat=False,
            step_windows=[{"min": 2, "max": 2}, {"min": 3, "max": 4}, {"min": 5, "max": 5}],
        ),
        "C": _cell_type(enabled=False, interval_steps={"min": 1, "max": 1}),
        "D": _cell_type(enabled=True, interval_steps={"min": 1, "max": 3}),
    }
    assert _scheduled_pulse_steps(experiment, 10) == [2, 5]


def test_multiple_population_traces_keep_their_type_labels():
    populations = _populations([3, 2])
    for pop in populations:
        pop["B"] = {"alive": np.array([True])}
    fig, ax = plot_population_trace(
        populations, [None, None], experiment_config=_experiment({}), field_names=(),
    )
    try:
        assert {text.get_text() for text in ax.texts} == {"A cells", "B cells"}
    finally:
        plt.close(fig)


def test_summary_reports_the_gap_to_the_target_after_burn_in():
    experiment = _experiment(
        {"variable_population_size": SimpleNamespace(field="target", target=None)},
        burn_in_steps=2,
    )
    fields = [np.array([0.0, 4.0])] * 4

    summary = summarize_population_trace(
        _populations([8, 7, 5, 4]),
        fields,
        experiment_config=experiment,
        field_names=("secA", "target"),
    )

    assert summary == (
        "8 cells at the start, 4 at the end; on average 0.5 cells away from the "
        "target after the first 2 steps."
    )


def test_plot_is_saved_as_png_and_pdf(tmp_path):
    experiment = _experiment({})

    saved = write_population_plot(
        _populations([3, 4, 5]),
        [None, None, None],
        experiment_config=experiment,
        field_names=(),
        output_path=tmp_path / "counts.mp4",
    )

    assert [path.name for path in saved] == ["counts.png", "counts.pdf"]
    assert all(path.stat().st_size > 0 for path in saved)


def test_population_plot_path_follows_the_requested_output(tmp_path):
    artifact_dir = tmp_path / "artifact"
    default = animate.parse_args([str(artifact_dir)])
    named = animate.parse_args([str(artifact_dir), "--output", str(tmp_path / "movie.mp4")])

    assert animate._population_plot_path(default, well_mixed=True) == artifact_dir / "population.png"
    assert animate._population_plot_path(named, well_mixed=True) == tmp_path / "movie.png"
    assert animate._population_plot_path(named, well_mixed=False) == tmp_path / "movie_population.png"
    assert animate.parse_args([str(artifact_dir), "--population-plot"]).population_plot is True
