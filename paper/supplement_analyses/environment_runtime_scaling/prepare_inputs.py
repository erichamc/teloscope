# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Extract the populated states that the simulator benchmark starts from.

The benchmark uses 12 frames from the second half of one replay of a trained policy, for scale-invariant morphogen
and for stem proportioning. inputs/manifest.json names the replays, and the files written here must match its digests.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
INPUTS = HERE / "inputs"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(out=INPUTS):
    sys.path.insert(0, str(HERE.parent / "survey_task_grid"))
    import rollout_store as store
    manifest = json.loads((INPUTS / "manifest.json").read_text())
    out.mkdir(parents=True, exist_ok=True)
    for task in ("023", "025"):
        expected = manifest[task]
        config, fixture = out / f"{task}.json", out / f"{task}.npz"
        name = Path(expected["rollout"]).name
        entry = store.index()[name]
        rollout = store.rollout(HERE.parents[1] / entry["cache"] / name)
        source = store.REPO / "tasks" / entry["task"] / "runs" / entry["run"] / "configs/experiment.json"
        config.write_bytes(source.read_bytes())
        with np.load(rollout) as data:
            frames = np.linspace(len(data["fields"]) // 2, len(data["fields"]) - 2, 12, dtype=int)
            keys = ["fields"]
            for t in json.loads(config.read_text())["types"]:
                keys += [f"populations/{t}/{k}" for k in ("alive", "pos", "vel", "division_elapsed", "death_elapsed")]
                keys += [f"biochem/{t}/{k}" for k in ("surf", "sec", "tf")]
            np.savez_compressed(fixture, frames=frames, **{k: data[k][frames] for k in keys})
        if (digest(config), digest(fixture)) != (expected["config_sha256"], expected["fixture_sha256"]):
            raise ValueError(f"The inputs of {entry['task']} differ from those of the saved timings")
        print(f"Prepared {entry['task']}: {len(frames)} frames", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=INPUTS, help="Folder for the inputs (default: inputs/)")
    prepare(parser.parse_args().out)
