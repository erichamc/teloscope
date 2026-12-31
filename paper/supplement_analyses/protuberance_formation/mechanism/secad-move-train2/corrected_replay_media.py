# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Capture display frames in the same pass as the corrected-policy validation."""
from collections import defaultdict
import json
from pathlib import Path
from uuid import uuid4

import numpy as np

from confirm import CENTERS
from illustrated_rollouts import FRAMES, frames


ARMS = ("native","source_cut","cut_with_intact_total","intact_with_cut_total")


class Recorder:
    def __init__(self):
        self.clips=defaultdict(lambda:defaultdict(dict))

    def record(self,actor_name,seed,arm,r):
        bank=self.clips[actor_name][seed]
        if arm not in ARMS or arm in bank:
            raise ValueError(f"Unexpected or repeated replay: {actor_name}, {seed}, {arm}")
        height=np.asarray(r["height"],dtype=float)
        if height.shape!=(256,) or not np.isfinite(height).all():
            raise ValueError("Expected 256 finite hourly heights")
        # Same quantization, stable attachment ordering and contact computation
        # as the archived guide. The initial sheet has zero excess height.
        bank[arm]=dict(frames=frames(r),height=[0.,*height[3::4].round(3).tolist()],
                       tall=float(np.mean(height>=4.05)),score=float(r["reward"].mean(dtype=float)))

    def write(self,destination,output):
        if tuple(output["arms"])!=ARMS or output["hours"]!=256 or output["tall_threshold"]!=4.05:
            raise ValueError("Validation measurements do not match the replay window")
        seeds=output["seeds"]
        actors=output["actors"]
        if set(self.clips)!=set(actors) or len(set(seeds))!=len(seeds):
            raise ValueError("Validation actors and replay actors, or seed identifiers, disagree")
        rows={r["seed"]:r for r in output["episodes"]}
        if set(rows)!=set(seeds):
            raise ValueError("Validation episodes do not cover the replay seeds")
        for name in actors:
            if set(self.clips[name])!=set(seeds):
                raise ValueError(f"Missing seed for {name}")
            for seed in seeds:
                clips=self.clips[name][seed]
                if set(clips)!=set(ARMS):
                    raise ValueError(f"Incomplete recording for {name}, seed {seed}")
                for arm,clip in clips.items():
                    measure=rows[seed][name][arm]
                    np.testing.assert_allclose([clip["tall"],clip["score"]],
                        [measure["tall"],measure["score"]],atol=1.e-9,rtol=0.)
        cohort={name:{arm:output["summary"][name]["tall"][arm] for arm in ARMS} for name in actors}
        payload=dict(hours=FRAMES,base_x=CENTERS.tolist(),seeds=seeds,actors=actors,arms=ARMS,
                     actor_sources=output["actor_sources"],clips=self.clips,cohort=cohort)
        # A locally linked script also opens with file://, without a server.
        path=Path(destination)
        path.parent.mkdir(parents=True,exist_ok=True)
        staging=path.with_name(f".{path.name}.{uuid4().hex}.tmp")
        try:
            # Use the ordinary artifact permissions of this process, including
            # its umask, so the bank can be served beside its HTML and CSS.
            with staging.open("x") as stream:
                stream.write("window.correctedReplay=")
                json.dump(payload,stream,separators=(",",":"),allow_nan=False)
                stream.write(";\n")
            staging.replace(path)
        finally:
            staging.unlink(missing_ok=True)
