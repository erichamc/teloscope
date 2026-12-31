# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Physical cue geometries synthesized for fate alone at fixed tissue state."""
import argparse,json
import numpy as np
from replay import build,HERE
ap=argparse.ArgumentParser()
ap.add_argument("actor")
ap.add_argument("--seeds",type=int,nargs="+",required=True)
ap.add_argument("--output",required=True)
args=ap.parse_args()
run=build(args.actor,True,concentration_challenge=True)
rows=[]
for seed in args.seeds:
    r=run(seed,"native",0,256)
    row={"seed":seed,"baseline":int(r["deaths"][96])}
    for cond in ("orthogonal_fate","antiparallel_fate"):
        trial=run(seed,cond,96,97)
        np.testing.assert_array_equal(r["before"][:97],trial["before"][:97])
        row[cond]=int(trial["deaths"][96])
    rows.append(row)
(HERE/args.output).write_text(json.dumps(rows,indent=2)+"\n")
