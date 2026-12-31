# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Does stronger short-signal sensing change a founder's next successful division?"""
import json

import numpy as np

from replay import HERE, build

WINDOW_STARTS = (0, 48, 88, 144)
CONDITIONS = ("native", "boost_A_division", "boost_A_fate")


def first_fate(r, start):
    """Follow initially living identities until their first division, death or hour 22."""
    pending = set(r["life"][start, r["prev"][start]].tolist())
    n = len(pending)
    divisions = deaths = 0
    capacity_limited = set()
    for t in range(start, start + 22):
        ids = r["life"][t]
        ready_request = (r["prev"][t] & (r["age"][t] >= 21) &
                         (r["action"][t, :, 10] > .5) & ~r["death"][t])
        unfilled = ready_request & ~r["birth"][t]
        if np.any(unfilled):
            assert r["alive"][t].all()
            capacity_limited.update(pending.intersection(ids[unfilled].tolist()))
        born = pending.intersection(ids[r["birth"][t]].tolist())
        died = pending.intersection(ids[r["death"][t]].tolist())
        assert not born.intersection(died)
        divisions += len(born)
        deaths += len(died)
        pending.difference_update(born, died)
    assert n == divisions + deaths + len(pending)
    return dict(founders=n, divided=divisions, died_first=deaths, waiting=len(pending),
                denied_at_least_once=len(capacity_limited))


if __name__ == "__main__":
    run = build("reference", True, concentration_challenge=True)
    rows = {}
    for seed in range(1088, 1120):
        native = run(seed, "native", 0, 256)
        rows[seed] = {}
        for start in WINDOW_STARTS:
            rows[seed][start] = {}
            for name in CONDITIONS:
                r = native if name == "native" else run(seed, name, start, start+22)
                np.testing.assert_array_equal(native["before"][:start+1], r["before"][:start+1])
                np.testing.assert_array_equal(native["life"][start], r["life"][start])
                np.testing.assert_array_equal(native["prev"][start], r["prev"][start])
                other = 11 if name == "boost_A_division" else 10
                np.testing.assert_array_equal(native["action"][start, :, other], r["action"][start, :, other])
                rows[seed][start][name] = first_fate(r, start)
        print("Followed founders", seed, flush=True)
    (HERE / "evidence/founder-fates.json").write_text(json.dumps(rows, indent=1) + "\n")
