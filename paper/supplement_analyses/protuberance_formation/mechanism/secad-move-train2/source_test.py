# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Isolate local secA feedback in the secretion decision."""
import argparse
import json
import numpy as np
from replay import build,HERE

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("actor")
    ap.add_argument("--seeds",type=int,nargs="+",required=True)
    ap.add_argument("--output",required=True)
    args=ap.parse_args()
    run=build(args.actor,True,concentration_challenge=True)
    records=[]
    for seed in args.seeds:
        r=run(seed,"native",0,256)
        q=run(seed,"boost_A_source",96,97)
        np.testing.assert_array_equal(r["before"][:97],q["before"][:97])
        m=r["prev"][96]
        records.append(dict(seed=seed,n=int(m.sum()),baseline=r["flux"][96,m].mean(0).tolist(),
                            boosted=q["flux"][96,m].mean(0).tolist()))
    (HERE/args.output).write_text(json.dumps(records,indent=2)+"\n")
