# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Measure how the killing ligand of sentinels recovers after a target is cleared (clearance_aligned_effector.csv).

    uv run --locked --group paper python paper/supplement_analyses/survey_mechanisms/measurements/measure_clearance.py

Eight intact episodes of the trained policy of immune surveillance (seeds 0 to 7) are recorded with pages/tools/sim.py,
in pages/cache/123/reference, or read if they are already there. mean_effector is the mean surface level of the killing
ligand over living sentinels, in each hour from the clearance of the last target to 32 h later, and pretarget_mean is
its mean over the 16 h before the first target. divisions counts the divisions of sentinels in the whole episode, and
parent_in_target_contact those of sentinels that touched a target.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent / "pages/tools"
sys.path.insert(0, str(TOOLS))
from sim import REPLAYS

CASE, SEEDS, HOURS = "123", range(8), 33
KILLING, TARGET_CONTACT = 2, 21          # surface ligand, and the observed contact with targets


def recovery(seed, path):
    """One row per hour after clearance."""
    with np.load(path) as z:
        target = z["populations/C/alive"].astype(bool).any(axis=1)
        alive = z["populations/B/alive"].astype(bool)
        stock = (z["biochem/B/surf"][:, :, KILLING] * alive).sum(1) / alive.sum(1)
        births = z["populations/B/birth_parent"][1:].astype(bool)
        contact = z["inputs/B/obs"][:, :, TARGET_CONTACT]
    first, last = np.flatnonzero(target)[[0, -1]]
    clear = last + 1
    base = stock[first - 16:first].mean()
    return [dict(seed=seed, hour_after_clearance=hour, mean_effector=level, pretarget_mean=base, first_target_hour=first,
                 clearance_hour=clear, divisions=int(births.sum()), parent_in_target_contact=int((contact[births] > 0).sum()),
                 sentinels_at_clearance=int(alive[clear].sum()), sentinels_at_end=int(alive[-1].sum()))
            for hour, level in enumerate(stock[clear:clear + HOURS])]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--jobs", type=int, default=4, help="Processes at a time")
    parser.add_argument("--out", type=Path, default=HERE, help="Folder of the table (default: this one)")
    args = parser.parse_args()
    paths = {seed: REPLAYS / CASE / f"reference/{seed}.npz" for seed in SEEDS}

    def record(seed):
        if not paths[seed].is_file():
            subprocess.run([sys.executable, str(TOOLS / "sim.py"), CASE, "--record", str(seed)], check=True)

    with ThreadPoolExecutor(args.jobs) as pool:
        list(pool.map(record, SEEDS))
    args.out.mkdir(parents=True, exist_ok=True)
    rows = [row for seed in SEEDS for row in recovery(seed, paths[seed])]
    pd.DataFrame(rows).to_csv(args.out / "clearance_aligned_effector.csv", index=False)


if __name__ == "__main__":
    main()
