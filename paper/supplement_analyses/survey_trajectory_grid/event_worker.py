# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Replay one run and record when its scheduled population pulses fire.

generate.py starts this program in the framework version of the run. It observes the scheduler during the same
replay that rollout_store.py performs, and generate.py requires the replayed arrays to equal the saved ones.
"""
import json
from pathlib import Path
import runpy
import sys

import numpy as np
import biomarl.utils.trajectory as trajectory

request = json.loads(Path(sys.argv[1]).read_text())
snapshots = []
original_collect = trajectory.collect_snapshot


def collect(env, state, *args, **kwargs):
    snapshots.append({"step": int(np.asarray(state.step_idx)),
                      "next_pulse": {name: int(np.asarray(value)) for name, value in state.pulse_next_step.items()}})
    return original_collect(env, state, *args, **kwargs)


trajectory.collect_snapshot = collect
sys.argv = [request["replay"], "--replay", sys.argv[1]]
runpy.run_path(request["replay"], run_name="__main__")
events = []
for before, after in zip(snapshots[:-1], snapshots[1:]):
    for name, scheduled in before["next_pulse"].items():
        if scheduled == before["step"]:
            if after["next_pulse"][name] == scheduled:
                raise ValueError("Scheduled pulse did not advance after firing")
            events.append({"type": name, "frame": after["step"], "schedule_step": scheduled})
Path(request["events"]).write_text(json.dumps(events))
