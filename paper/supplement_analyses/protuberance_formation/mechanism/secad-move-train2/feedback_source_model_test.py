# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Run every controller in the same archive; the reduced source takes its own challenged reading."""
import argparse
import json

from unittest.mock import patch

from feedback_source_discovery import NAMES, intervene
from feedback_source_policy import actions
from feedback_tests import metrics
from replay import HERE, build


def make_replay(actor):
    options = dict(action_intervention=intervene, intervention_names=NAMES)
    if actor == "revised":
        # build captures this callable while constructing the symbolic sampler.
        # This substitution leaves replay.py and historical policy.py intact.
        with patch("policy.actions", actions):
            return build("symbolic", True, **options)
    return build(actor, True, **options)


def evaluate(actor, first, last, arms, output):
    run = make_replay(actor)
    rows = []
    for seed in range(first, last+1):
        row = {"seed":seed}
        for name in arms:
            row[name] = metrics(run(seed,name,0,256))
        rows.append(row)
        print(actor, seed, [round(row[n]["score"], 3) for n in arms], flush=True)
    (HERE/output).write_text(json.dumps(rows,indent=1)+"\n")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("actor",choices=["reference", "symbolic", "revised"])
    p.add_argument("first",type=int)
    p.add_argument("last",type=int)
    p.add_argument("output")
    p.add_argument("arms",nargs="+",choices=["native",*NAMES])
    o=p.parse_args()
    evaluate(o.actor,o.first,o.last,o.arms,o.output)
