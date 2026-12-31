# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""A same-state, same-key one-hour bearing intervention in a full live tissue."""
import json
import numpy as np
from replay import build, HERE

results = {}
for actor in ("reference","symbolic"):
    run = build("first" if actor == "symbolic" else actor,True,sense_challenge=True)
    rows = []
    for seed in range(64,72):
        r = run(seed,"native",0,256)
        altered = run(seed,"reverse_bearing",96,97)
        np.testing.assert_array_equal(r["before"][:97],altered["before"][:97])
        obs = r["obs"][96]
        m = r["prev"][96] & (obs[:,4]>.8*obs[:,2]*obs[:,3])
        vals = []
        for trial in (r,altered):
            vals.append(dict(deaths=int(trial["death"][96,m].sum()),
                synthesis=float(trial["action"][96,m,4].mean()),
                flux=float(trial["flux"][96,m,0].mean())))
        rows.append(dict(seed=seed,cells=int(m.sum()),native=vals[0],reversed=vals[1]))
    results[actor] = rows
(HERE/"evidence/bearing.json").write_text(json.dumps(results,indent=2)+"\n")
