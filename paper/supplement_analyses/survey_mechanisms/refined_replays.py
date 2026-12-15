# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Identify the policies used in the archived replays for the mechanism atlas."""
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Final symbolic policy of each task that has one in refinements/, and the hourly series kept as its example.
# aligned_NNN.py policies were revised against the evidence of the task pages (record in aligned_NNN.md).
# Tasks not listed use the guide policy.
LAWS = {"001": ("aligned_cued_aggregation.py", "global_reward"), "002": ("aligned_group_sizing.py", "global_reward"), "003": ("aligned_partner_sorting.py", "same_distance"),
        "004": ("aligned_core_shell_assembly.py", "global_reward"), "009": ("aligned_axis_selection.py", "pole_contrast"),
        "014": ("aligned_organizer_election.py", "ring_n0"), "017": ("aligned_spot_spacing.py", "global_reward"),
        "020": ("aligned_positional_domains.py", "correct"),
        "023": ("aligned_scale_invariant_morphogen.py", "global_reward"), "025": ("aligned_stem_proportioning.py", "global_reward"),
        "032": ("aligned_population_control.py", "global_reward"), "101": ("aligned_developmental_zonation.py", "global_reward"),
        "102": ("aligned_protuberance_formation.py", "aspect"), "104": ("aligned_scale_dependent_gradient.py", "global_reward"),
        "105": ("aligned_synchronized_oscillation.py", "global_reward"), "108": ("aligned_traveling_waves.py", "flux_cell0"),
        "110": ("aligned_signal_relay.py", "global_reward"), "123": ("aligned_immune_surveillance.py", "global_reward")}
# The policies these replaced, kept for the record: sorting_contact.py, axis_onset.py, organizer.py, domains.py,
# rod_gradient.py and wave.py, and the guide policies of the other tasks.


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
