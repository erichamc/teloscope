# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Verify the 64-world contact comparison and export the per-type evidence for the survey."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t

HERE = Path(__file__).resolve().parent
ARMS = ("network", "previous", "contact")
CONDITIONS = ("intact", "half_ABC", "double_ABC", "short_off")


def collect(raw):
    rows = []
    reference = json.loads((raw/"network/identity.json").read_text())
    for arm in ARMS:
        identity = json.loads((raw/arm/"identity.json").read_text())
        assert (identity["controller"], identity["start"], identity["worlds"], identity["parameters"]) == (arm,84201,64,{})
        assert all(identity[k] == reference[k] for k in ("checkpoint","simulator"))
        if arm != "network":
            filename = "sorting.py" if arm == "previous" else "sorting_contact.py"
            assert hashlib.sha256((HERE/filename).read_bytes()).hexdigest() == identity["policy_sha256"]
        conditions = []
        for condition in CONDITIONS:
            record = pd.read_csv(raw/arm/f"{condition}.csv").set_index(["seed","receiver"])
            expected = pd.MultiIndex.from_product([range(84201,84265), ("A","B")], names=record.index.names)
            assert record.index.equals(expected) and record.condition.eq(condition).all()
            assert record[["score","purity","nearest","distance"]].notna().all().all()
            if conditions:
                assert record.joined.isna().equals(conditions[0].joined.isna())
            conditions.append(record)
        if arm == "previous":
            for record in conditions[1:3]:
                np.testing.assert_array_equal(conditions[0].nearest, record.nearest)
                np.testing.assert_array_equal(conditions[0].motor_change, record.motor_change)
        if arm == "contact":
            for record in conditions[1:]:
                assert record.motor_change.gt(0).all()
        rows.append(pd.concat(conditions).reset_index().assign(controller=arm))
    return pd.concat(rows,ignore_index=True)


def summarize(data):
    rows = []
    for metric in ("nearest", "joined", "cross_connected", "score", "distance", "measured_closure"):
        paired = data.pivot(index=["seed","condition","receiver"],columns="controller",values=metric)
        populations = {"own eligible":paired}
        if paired.isna().any().any():
            populations["eligible in all three"] = paired.dropna()
        for sample, subset in populations.items():
            world = subset.groupby(["seed","condition"]).mean().unstack("condition")
            for arm in ARMS:
                values = world[arm]
                for condition in CONDITIONS:
                    estimate = values[condition].dropna()
                    if condition != "intact":
                        estimate = estimate - values.intact.loc[estimate.index]
                    half_width = t.ppf(.975,len(estimate)-1)*estimate.sem()
                    mean = estimate.mean()
                    rows.append(dict(sample=sample, controller=arm, metric=metric, condition=condition,
                                     comparison="mean" if condition=="intact" else "minus intact", worlds=len(estimate),
                                     mean=mean, low=mean-half_width, high=mean+half_width))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    worlds = collect(parser.parse_args().raw)
    worlds.to_csv(HERE/"sorting_contact_worlds.csv", index=False)
    summarize(worlds).to_csv(HERE/"sorting_contact_summary.csv", index=False)
