# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Render all four-hour frames for the matched intervention cohort and verify stored endpoints."""
import json

import numpy as np

from confirm import CENTERS
from feedback_source_matched_context import MODES, OUTPUT, make_run
from illustrated_rollouts import FRAMES, OUT, frames, metrics


def main():
    report=json.loads(OUTPUT.read_text())
    records=[]
    for mode in MODES:
        simulate=make_run(mode)
        bank={}
        for row in report["episodes"]:
            seed=row["seed"]
            clips={}
            for arm,record in row[mode].items():
                r=simulate(seed,arm,0,256)
                for key,value in metrics(r,0).items():
                    np.testing.assert_allclose(value,record["whole"][key],atol=1.e-7,rtol=0)
                trace=[0.,*[round(float(v),3) for v in r["height"][3::4]]]
                clips[arm]=dict(frames=frames(r),height=trace)
            bank[seed]=clips
        records.append((mode,dict(hours=FRAMES,base_x=CENTERS.tolist(),seeds=bank)))
        print(mode,"frames verified",flush=True)
    target=OUT/"matched-frames.js"
    target.write_text("window.budReplays ??= {};\n"+"".join(
        f"window.budReplays.matched_{mode}="+json.dumps(packet,separators=(",",":"))+";\n"
        for mode,packet in records))


if __name__=="__main__":
    main()
