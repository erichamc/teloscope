# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Confirm the preregistered whole-tissue interaction of explicit short and broad source gates."""
import json
from unittest.mock import patch

import numpy as np

from feedback_source_matched_context import initial
from feedback_source_mixture import controller
from feedback_summary import estimate
from illustrated_rollouts import OUT, metrics
from replay import build


SEEDS=tuple(range(2176,2208))
MODES={"neither":"published", "short_only":"no_broad", "broad_only":"no_short", "both":"regulated"}
OUTCOMES=("tall","height","final_cells","score")


def main():
    rows=[{"seed":seed,"arms":{}} for seed in SEEDS]
    resets={}
    for arm,mode in MODES.items():
        with patch("policy.actions",controller(mode)):
            sim=build("symbolic",True)
        for row in rows:
            seed=row["seed"]
            r=sim(seed,"native",0,256)
            state=initial(r)
            if arm=="neither":
                resets[seed]=state
            else:
                for key,value in state.items():
                    np.testing.assert_array_equal(resets[seed][key],value)
            m=metrics(r,0)
            assert len(r["height"])==len(r["reward"])==256
            np.testing.assert_allclose(np.mean(r["height"]>=4.05),m["tall"])
            row["arms"][arm]={k:m[k] for k in OUTCOMES}
        print(arm,flush=True)
    summary={}
    for k in OUTCOMES:
        measurements={arm:np.asarray([r["arms"][arm][k] for r in rows]) for arm in MODES}
        absent=measurements["broad_only"]-measurements["neither"]
        present=measurements["both"]-measurements["short_only"]
        summary[k]=dict(arms={a:estimate(v) for a,v in measurements.items()},
                        broad_given_no_short=estimate(absent),broad_given_short=estimate(present),
                        short_by_broad_interaction=estimate(present-absent))
    output=dict(seeds=SEEDS,hours=256,tall_threshold=4.05,controllers=MODES,summary=summary,
                bootstrap="95% percentile interval over 16000 paired whole-seed draws",
                preregistration="gate-factorial-contract.md",episodes=rows)
    (OUT/"gate-factorial.json").write_text(json.dumps(output,indent=1)+"\n")


if __name__=="__main__":
    main()
