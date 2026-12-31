# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Challenge the secA secretion feedback with one uniform extracellular pulse."""
import argparse
import json

import numpy as np

from replay import HERE, PULSE_TESTS, build

HOUR = 96
AMPLITUDE = 1.


def compare(run, seed):
    base = run(seed,"native",0,256)
    arms = [run(seed,name,HOUR,HOUR+16) for name in PULSE_TESTS]
    seen,hidden = arms
    live = base["prev"][HOUR]
    channels = [4,6,8]
    for r in arms:
        np.testing.assert_array_equal(r["before"][:HOUR+1],base["before"][:HOUR+1])
        np.testing.assert_allclose(r["obs"][HOUR,live,0]-base["obs"][HOUR,live,0],AMPLITUDE,atol=1e-5)
    other = [i for i in range(14) if i not in channels]
    np.testing.assert_array_equal(seen["action"][HOUR,live][:,other],hidden["action"][HOUR,live][:,other])
    np.testing.assert_allclose(hidden["action"][HOUR,live][:,channels],base["action"][HOUR,live][:,channels],atol=2e-5)
    measured = {"seed":seed}
    for name,r in zip(("native","seen","hidden"),(base,*arms)):
        measured[name] = {
            "grid_excess":(r["mean_field_A"][HOUR:HOUR+17]-base["mean_field_A"][HOUR:HOUR+17]).tolist(),
            "release_per_cell":[float(r["flux"][t,r["prev"][t],0].mean()) for t in range(HOUR,HOUR+16)],
            "deaths":r["deaths"][HOUR:HOUR+16].tolist(),
        }
    return measured


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("actor",choices=["reference","symbolic"])
    ap.add_argument("start",type=int)
    ap.add_argument("count",type=int)
    ap.add_argument("output")
    args=ap.parse_args()
    run=build(args.actor, True, pulse_amplitude=AMPLITUDE)
    rows=[]
    for seed in range(args.start,args.start+args.count):
        rows.append(compare(run,seed))
    (HERE/"evidence"/args.output).write_text(json.dumps(rows,indent=1)+"\n")
