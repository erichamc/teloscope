# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Cue windows aligned to the samples of a recorded trajectory."""
import numpy as np


def cue_segments(time, strength, *, tolerance=1e-6):
    """Piecewise-constant intervals [start, end), clipped to the plotted duration."""
    time, strength = np.asarray(time), np.asarray(strength)
    if time.shape != strength.shape or len(time) < 2 or np.any(np.diff(time) <= 0):
        raise ValueError("Cue times must be increasing and match cue samples")
    changes = np.r_[0, np.flatnonzero(np.abs(np.diff(strength)) > tolerance) + 1, len(time) - 1]
    result = []
    for start, end in zip(changes[:-1], changes[1:]):
        if end > start and strength[start] > tolerance:
            result.append({"start_hours": float(time[start]), "end_hours": float(time[end]),
                           "strength": float(strength[start])})
    return result


def recorded_cues(arrays, experiment, time):
    """Intervals of the external cues that vary in time, read from the recorded fields."""
    names = list(experiment["world"]["fields"])
    intervals = []
    for function in experiment.get("exogenous", {}).get("functions", []):
        name, params = function["name"], function.get("params", {})
        varying = name == "time_signal" and params.get("mode") == "random_steps"
        finite = name == "transient_linear_gradient" or name.endswith(".border_pulses_v1")
        if not (varying or finite):
            continue
        channel = function["output_field"]
        peak = arrays["fields"][:, names.index(channel)].max(axis=(1, 2))
        if varying:
            low, high = params.get("min_value", 0), params.get("max_value", 1)
            if high <= low:
                raise ValueError("Cue normalization requires a positive amplitude range")
            strength = np.clip((peak - low) / (high - low), 0, 1)
        else:
            strength = (peak > 1e-8).astype(float)
        intervals.extend(dict(segment, field=channel, function=name, source="recorded cue field",
                              opacity_rule="proportional to cue strength" if varying else "cue present")
                         for segment in cue_segments(time, strength))
    return intervals
