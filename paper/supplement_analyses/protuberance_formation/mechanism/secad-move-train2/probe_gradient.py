# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Isolate field slope from field level by rescaling one sensed gradient."""
import json
import numpy as np
from replay import build, HERE

run = build("reference",True,concentration_challenge=True)
rows = []
for seed in (3,0,11,1):
    native = run(seed,"native",0,256)
    for t in (32,64,96,160):
        row = dict(seed=seed,time=t,native=int(native["deaths"][t]))
        for cond in ("halve_grad_A","halve_grad_D","halve_D_fate","boost_A_fate"):
            trial = run(seed,cond,t,t+1)
            np.testing.assert_array_equal(native["before"][:t+1],trial["before"][:t+1])
            row[cond] = int(trial["deaths"][t])
        rows.append(row)
(HERE/"evidence/gradient_development.json").write_text(json.dumps(rows,indent=2)+"\n")
