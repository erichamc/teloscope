# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Check the archive of framework versions against the published runs."""
from collections import defaultdict
import json
from pathlib import Path
import zipfile

import yaml

from biomarl.workspace import runtime_source_digest

ROOT = Path(__file__).resolve().parents[1]


def test_archive_holds_the_framework_source_of_each_run(tmp_path):
    with zipfile.ZipFile(ROOT / "runtimes/teloscope-historical-frameworks.zip") as archive:
        archive.extractall(tmp_path)
    index = json.loads((tmp_path / "index.json").read_text())
    runs = defaultdict(list)
    for path in sorted((ROOT / "tasks").glob("*/runs/*/run.yaml")):
        digest = yaml.safe_load(path.read_text())["training_identity"]["framework_source_digest"]
        if digest:
            runs[digest].append(path.parent.relative_to(ROOT).as_posix())
    assert {digest: item["runs"] for digest, item in index.items() if item["runs"]} == runs
    for digest, item in index.items():
        if item["in_zip"]:
            assert runtime_source_digest(tmp_path / item["path"]) == digest
        else:
            assert (ROOT / item["path"]).is_dir()
