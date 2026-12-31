# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from biomarl import submit


def test_submit_module_does_not_import_jax_on_login_node() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import biomarl.submit; print('jax' in sys.modules)",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert result.stdout.strip() == "False"


def test_worker_rechecks_controller_verified_config(tmp_path: Path, monkeypatch) -> None:
    config = tmp_path / "resolved_runner.yaml"
    config.write_text("run:\n  seed: 0\n", encoding="utf-8")
    monkeypatch.setenv("BIOMARL_CONFIG_PATH", str(config))
    monkeypatch.setenv("BIOMARL_CONFIG_DIGEST", submit._digest_file(config))
    submit._verify_worker_inputs()

    config.write_text("run:\n  seed: 1\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="changed after controller verification"):
        submit._verify_worker_inputs()


def test_hydra_owns_two_job_multirun_expansion(tmp_path: Path) -> None:
    config_dir = tmp_path / "conf"
    config_dir.mkdir()
    (config_dir / "config.yaml").write_text(
        "value: 0\n"
        "hydra:\n"
        "  job:\n"
        "    chdir: true\n"
        "  sweep:\n"
        f"    dir: {tmp_path.as_posix()}/sweep\n"
        "    subdir: ${hydra.job.num}\n",
        encoding="utf-8",
    )
    probe = tmp_path / "hydra_probe.py"
    probe.write_text(
        "import json\n"
        "from pathlib import Path\n"
        "import hydra\n"
        "from hydra.core.hydra_config import HydraConfig\n"
        "@hydra.main(version_base=None, config_path='conf', config_name='config')\n"
        "def main(cfg):\n"
        "    Path('job.json').write_text(json.dumps({'job': HydraConfig.get().job.num, 'value': cfg.value}))\n"
        "if __name__ == '__main__':\n"
        "    main()\n",
        encoding="utf-8",
    )

    subprocess.run(
        [sys.executable, str(probe), "--multirun", "value=3,5"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
    )

    jobs = [
        json.loads((tmp_path / "sweep" / str(index) / "job.json").read_text())
        for index in range(2)
    ]
    assert jobs == [{"job": 0, "value": 3}, {"job": 1, "value": 5}]
