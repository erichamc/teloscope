# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Run benchmark.py or replicates.py with the framework version that the saved timings measured.

usage: run_benchmark.py benchmark.py --device cpu --pilot --output <file>
       run_benchmark.py replicates.py --device cpu --run 1 --directory <folder>

The framework comes from the archive of training versions in runtimes/, and the rewards from the published tasks. The
benchmark programs check every source file and input against inputs/manifest.json before they measure.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import zipfile

from prepare_inputs import HERE, INPUTS, prepare

REPO = HERE.parents[2]
ARCHIVE = REPO / "runtimes/teloscope-historical-frameworks.zip"
VERSION = "frameworks/57036c12ea9f/"
SOURCES = HERE / "cache/sources"


def original(source):
    """A source file as it was measured, without the notice added at publication."""
    if source.startswith(b"# Teloscope\n# Copyright"):
        return source.partition(b"\n\n")[2]
    return source


def unpack():
    """Write the sources named in the manifest. The archive holds the framework, tasks/ the reward providers."""
    with zipfile.ZipFile(ARCHIVE) as archive:
        for name in json.loads((INPUTS / "manifest.json").read_text())["sources"]:
            if name.startswith("biomarl/"):
                source = archive.read(VERSION + name)
            else:
                package = name.split("/")[0]
                source = (REPO / "tasks" / package.removeprefix("teloscope_") / "src" / name).read_bytes()
            path = SOURCES / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(original(source))
            (path.parent / "__init__.py").touch()


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("benchmark.py", "replicates.py"):
        sys.exit(__doc__)
    gpu = "h200" in sys.argv
    if not all((INPUTS / f"{task}.{kind}").is_file() for task in ("023", "025") for kind in ("json", "npz")):
        prepare()
    unpack()
    environment = dict(os.environ, PYTHONSAFEPATH="1", PYTHONPATH=os.pathsep.join([str(SOURCES), str(HERE)]),
                       JAX_PLATFORMS="cuda" if gpu else "cpu", JAX_COMPILATION_CACHE_DIR=str(HERE / "cache/jax"),
                       JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS="0")
    if gpu:
        environment.update(XLA_PYTHON_CLIENT_PREALLOCATE="false", OMP_NUM_THREADS="8")
    sys.exit(subprocess.run([sys.executable, HERE / sys.argv[1], *sys.argv[2:]], env=environment).returncode)


if __name__ == "__main__":
    main()
