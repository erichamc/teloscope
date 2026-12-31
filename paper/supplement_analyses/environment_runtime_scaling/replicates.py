# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""One independently launched process in the fixed-input warmed-latency experiment."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import uuid

import biomarl

from benchmark import HERE, INPUTS, SEEDS, SWEEPS, Workload, identity

RUN_COUNT = 30


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "h200"), required=True)
    parser.add_argument("--run", type=int, choices=range(1, RUN_COUNT + 1), required=True)
    parser.add_argument("--directory", type=Path, default=HERE / "replicates")
    args = parser.parse_args()
    directory = args.directory / args.device
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / f"run_{args.run:02d}.json"
    if output.exists():
        raise FileExistsError(output)
    started = datetime.now(timezone.utc).isoformat()
    meta = identity()
    if args.device == "cpu":
        if meta["backend"] != "cpu" or "Chip: Apple M4 Pro" not in meta["hardware"]:
            raise RuntimeError(meta)
    elif meta["backend"] != "gpu" or "H200" not in meta["device"]:
        raise RuntimeError(meta)
    else:
        meta["gpu_inventory"] = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid,pci.bus_id,name", "--format=csv,noheader"],
            text=True).strip().splitlines()
        meta["slurm_job_gpus"] = os.environ.get("SLURM_JOB_GPUS")
        meta["cuda_visible_devices"] = os.environ.get("CUDA_VISIBLE_DEVICES")
    if (meta["jax"], meta["jaxlib"]) != ("0.7.2", "0.7.2"):
        raise RuntimeError(meta)
    manifest = json.loads((INPUTS / "manifest.json").read_text())
    root = Path(biomarl.__file__).resolve().parents[1]
    for name, expected in manifest["sources"].items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Source mismatch: {name}")
    for task in ("023", "025"):
        for ext, key in (("json", "config_sha256"), ("npz", "fixture_sha256")):
            if hashlib.sha256((INPUTS / f"{task}.{ext}").read_bytes()).hexdigest() != manifest[task][key]:
                raise ValueError(f"Input mismatch: {task}.{ext}")
    meta.update(run=args.run, process_id=os.getpid(), session_id=str(uuid.uuid4()),
                replicates_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                started_utc=started)
    cases = list(dict.fromkeys(c for sweep in SWEEPS.values() for c in sweep))
    order = random.Random(20261104 + args.run)
    order.shuffle(cases)
    rows = []
    # All three seeds are fixed technical blocks, nested within this process.
    for index, case in enumerate(cases):
        workload = Workload(case)
        seeds = list(SEEDS)
        order.shuffle(seeds)
        for seed in seeds:
            row = workload.run(seed)
            row["condition_order"] = index
            rows.append(row)
    meta["finished_utc"] = datetime.now(timezone.utc).isoformat()
    tmp = output.with_suffix(".tmp")
    tmp.write_text(json.dumps({"metadata": meta, "rows": rows}, separators=(",", ":")) + "\n")
    tmp.replace(output)
    print(f'{args.device} run {args.run}: {len(rows)} completed blocks at {meta["finished_utc"]}', flush=True)


if __name__ == "__main__":
    main()
