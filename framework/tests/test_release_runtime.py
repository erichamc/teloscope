# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""The release dispatcher must fail closed if a recorded source is missing or changed."""
import json
from pathlib import Path

import pytest
import yaml

from biomarl import release_runtime as runtime
from biomarl.workspace import capsule_source_digest, runtime_source_digest


@pytest.fixture
def published(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime, "release_root", lambda: tmp_path)
    run = tmp_path / "tasks/example/runs/one"
    run.mkdir(parents=True)
    code = tmp_path / "runtimes/tasks/example/legacy"
    code.mkdir(parents=True)
    (code / "task.yaml").write_text("task: example")
    source = tmp_path / "runtimes/frameworks/legacy"
    source.mkdir(parents=True)
    (source / "pyproject.toml").write_text("[project]")
    digest = runtime_source_digest(source)
    named = dict(framework="runtimes/frameworks/legacy", task_code="runtimes/tasks/example/legacy",
                 framework_source_digest=digest, task_source_digest=capsule_source_digest(code),
                 tree_digest=capsule_source_digest(source), package_digest="sha256:recorded")
    metadata = {"provenance": {"framework": {"runtime_source_digest": digest,
                                             "package_digest": named["package_digest"]}}}
    (run / "metadata.json").write_text(json.dumps(metadata))
    (run / "run.yaml").write_text(yaml.safe_dump(dict(task="example", run="one", runtime=named)))
    (tmp_path / "runtimes/index.json").write_text(json.dumps({"tasks/example/runs/one": named}))
    return run, source, code


def test_verified_sources(published):
    run, source, code = published
    assert runtime.runtime(run)[:2] == (source, code)
    (source / "pyproject.toml").write_text("[changed]")
    with pytest.raises(ValueError, match="Framework source"):
        runtime.runtime(run)


def test_changed_task(published):
    run, _, code = published
    (code / "task.yaml").write_text("task: changed")
    with pytest.raises(ValueError, match="Replay task"):
        runtime.runtime(run)


def test_unregistered_override(published):
    run, _, _ = published
    (run / "run.yaml").write_text(yaml.safe_dump(dict(task="example", run="one")))
    with pytest.raises(ValueError, match="registration"):
        runtime.runtime(run)


def test_outside_release(published):
    run, _, _ = published
    assert not runtime.is_release_run(Path("/runs/one"))
    with pytest.raises(ValueError, match="published run"):
        runtime.runtime(run.parent)


def test_archived_headers_preserve_the_original_bytes(published, monkeypatch, tmp_path):
    monkeypatch.setenv("BIOMARL_RUNTIME_CACHE", str(tmp_path / "cache"))
    run, source, _ = published
    path = source / "entry.py"
    header = Path(runtime.__file__).read_bytes().split(b"\n\n", 1)[0] + b"\n\n"
    shebang = b"#!/usr/bin/env python3\n"
    body = b"print('hello')\n"
    path.write_bytes(shebang + header + body)
    restored = runtime._training_sources(source)
    assert restored != source
    assert (restored / "entry.py").read_bytes() == shebang + body
    assert path.read_bytes() == shebang + header + body

    path.write_bytes(shebang + header + b"changed = True\n")
    with pytest.raises(ValueError, match="Framework source"):
        runtime.runtime(run)
    path.write_bytes(shebang + b"# Unknown notice\n\n" + body)
    with pytest.raises(ValueError, match="Invalid release header"):
        runtime.runtime(run)
