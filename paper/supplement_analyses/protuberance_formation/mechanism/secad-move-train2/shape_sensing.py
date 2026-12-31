# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Isolate the short signal read for fate at the sides or center of an existing bud."""
import argparse
import json
import numpy as np
from confirm import CENTERS,sector
from shape_test import choose,follow
from replay import HERE,SHAPE_SENSING,build

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('actor')
    actor=ap.parse_args().actor
    run=build(actor,True,shape_challenge=True,shape_sensing=True)
    rows=[]
    for seed in range(832,864):
        r=run(seed,'native',0,256)
        center=float(CENTERS[np.argmax([sector(r,128,c).sum() for c in CENTERS])])
        initial=choose(r,128,center)
        if not len(initial) or (9.75-r['before'][128,initial,0]).max()<3: continue
        row=dict(seed=seed,native=follow(r,center,initial)['late'])
        for name in SHAPE_SENSING:
            altered=run(seed,name,128,160,center)
            np.testing.assert_array_equal(r['before'][:129],altered['before'][:129])
            row[name]=follow(altered,center,initial)['late']
        rows.append(row)
    (HERE/'evidence/shape'/f'{actor}-sensing.json').write_text(json.dumps(rows,indent=2)+'\n')
