# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""One-hour interventions on scalar sensing for the death decision only."""
import json
import numpy as np
from replay import build, HERE

results = {}
for actor in ("reference","symbolic"):
    run = build("first" if actor == "symbolic" else actor,True,concentration_challenge=True)
    rows = []
    for seed in range(80,96):
        native = run(seed,"native",0,256)
        row = dict(seed=seed,cells=int(native["prev"][96].sum()),native=int(native["deaths"][96]))
        for condition in ("boost_A_fate","halve_D_fate"):
            r = run(seed,condition,96,97)
            np.testing.assert_array_equal(native["before"][:97],r["before"][:97])
            row[condition]=int(r["deaths"][96])
        rows.append(row)
    results[actor] = rows
(HERE/"evidence/concentration.json").write_text(json.dumps(results,indent=2)+"\n")
