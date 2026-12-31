# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from biomarl import canonical
from biomarl.experiment import deploy_canonical_variant
from biomarl.hpc_launch_batch import _read_launch_envelope
from biomarl.workspace import _python_overlay_wrapper, digest_path


def _write_canonical_fixture(root: Path) -> tuple[Path, Path, Path, dict[str, object]]:
    task = root / "task"
    framework = root / "framework"
    environment = root / "runtime"
    base = root / "base"
    (task / "data").mkdir(parents=True)
    (task / "configs").mkdir()
    (task / "variants" / "dev-variant").mkdir(parents=True)
    (framework / "biomarl").mkdir(parents=True)
    (environment / "bin").mkdir(parents=True)
    (environment / "site-packages").mkdir()
    (base / "bin").mkdir(parents=True)

    (task / "data" / "manifest.yaml").write_text(
        "schema_version: 1\nassets: {}\n", encoding="utf-8"
    )
    (task / "task.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "task": {"id": "teloscope.canonical_fixture", "version": "0.1.0"},
                "package": {
                    "distribution": "teloscope-canonical-fixture",
                    "import_package": "canonical_fixture",
                    "providers": [],
                    "hydra_choices": [],
                },
                "framework": {
                    "distribution": "biomarl",
                    "requires": ">=0.5,<0.6",
                    "capabilities": ["variant-workflow-v1"],
                },
                "data_manifest": "data/manifest.yaml",
                "execution": {"inputs": ["configs/resolved.yaml"]},
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    (task / "framework.lock.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "framework": {"distribution": "biomarl", "dirty": False},
                "capabilities": ["variant-workflow-v1"],
            }
        ),
        encoding="utf-8",
    )
    (task / "pyproject.toml").write_text(
        '[project]\nname="teloscope-canonical-fixture"\nversion="0.1.0"\n'
        "[tool.setuptools]\npackages=[]\n",
        encoding="utf-8",
    )
    config = task / "configs" / "resolved.yaml"
    config.write_text("run:\n  steps: 1\n", encoding="utf-8")
    capsule = task / "variants" / "dev-variant" / "capsule.json"
    capsule.write_text(
        json.dumps(
            {
                "kind": "biomarl-execution-capsule",
                "config": {
                    "path": "configs/resolved.yaml",
                    "digest": digest_path(config),
                },
            }
        ),
        encoding="utf-8",
    )
    variant: dict[str, object] = {
        "schema_version": 2,
        "workflow_level": "dev",
        "rerun_guarantee": "none",
        "variant_id": "dev-variant",
        "execution_inputs": [
            {"path": "configs/resolved.yaml", "reason": "resolved config"}
        ],
        "execution_capsule": {
            "manifest": "variants/dev-variant/capsule.json",
            "manifest_digest": digest_path(capsule),
        },
        "launch_hydra_overrides": [],
        "scientific_review": {"status": "not_requested"},
    }
    (task / "variants" / "dev-variant" / "variant.json").write_text(
        json.dumps(variant), encoding="utf-8"
    )

    (framework / "pyproject.toml").write_text(
        '[project]\nname="biomarl"\nversion="0.5.0"\n', encoding="utf-8"
    )
    (framework / "uv.lock").write_text("version = 1\n", encoding="utf-8")
    (framework / "biomarl" / "__init__.py").write_text("", encoding="utf-8")

    base_python = base / "bin" / "python"
    base_python.write_text("#!/bin/sh\n", encoding="utf-8")
    base_python.chmod(0o755)
    (base / "base-environment.json").write_text(
        json.dumps(
            {
                "base_environment_id": "base-fixture",
                "status": "ready",
            }
        ),
        encoding="utf-8",
    )
    runtime_python = environment / "bin" / "python"
    runtime_python.write_text(
        _python_overlay_wrapper(
            base_python=base_python,
            overlay=environment / "site-packages",
        ),
        encoding="utf-8",
    )
    runtime_python.chmod(0o755)
    runner = environment / "bin" / "biomarl-train"
    runner.write_text("#!/bin/sh\n", encoding="utf-8")
    runner.chmod(0o755)
    (environment / "environment.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "environment_id": "env-fixture",
                "environment_root": str(environment),
                "base_environment_id": "base-fixture",
                "base_environment_root": str(base),
                "dependency_lock_digest": "sha256:" + "a" * 64,
                "accelerator": "cuda13",
                "status": "ready",
            }
        ),
        encoding="utf-8",
    )
    return task, framework, environment, variant


def test_canonical_manifest_is_verified_neutral_and_accelerator_agnostic(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task, framework, environment, variant = _write_canonical_fixture(tmp_path)
    store = tmp_path / "canonical-store"
    source_variant_digest = digest_path(task / "variants" / "dev-variant" / "variant.json")
    monkeypatch.setattr(
        canonical,
        "_runtime_metadata",
        lambda _python: {
            "os": "linux",
            "architecture": "x86_64",
            "python": "3.13.7",
            "implementation": "CPython",
            "soabi": "cpython-313-x86_64-linux-gnu",
            "dependencies": ["biomarl==0.5.0"],
        },
    )
    with monkeypatch.context() as context:
        context.setattr(
            canonical,
            "reconstruct_canonical",
            lambda manifest_path, **_kwargs: {
                "status": "verified",
                "manifest": str(manifest_path),
            },
        )
        report = canonical.canonicalize_variant(
            task_root=task,
            framework_root=framework,
            variant_record=variant,
            artifact_store=store,
            environment_root=environment,
        )

    manifest = json.loads(Path(report["manifest"]).read_text(encoding="utf-8"))
    assert report["workflow_level"] == "canonical"
    assert manifest["workflow_level"] == "canonical"
    assert manifest["scientific_review"] == {"status": "not_requested"}
    assert "accelerator" not in manifest["target"]
    assert "source_accelerator" not in manifest["environment"]
    assert manifest["environment"]["accelerator_is_identity"] is False
    assert set(manifest["artifacts"]) == {
        "task",
        "framework",
        "runtime_environment",
        "base_environment",
    }
    assert source_variant_digest == digest_path(
        task / "variants" / "dev-variant" / "variant.json"
    )
    reconstruction = canonical.reconstruct_canonical(
        report["manifest"],
        destination_root=tmp_path / "local-reconstruction",
        run_smoke=False,
    )
    assert reconstruction["status"] == "verified"
    reconstructed_environment = Path(reconstruction["environment_root"])
    assert str(reconstructed_environment) in (
        reconstructed_environment / "environment.json"
    ).read_text(encoding="utf-8")

    local_config = tmp_path / "local_config.yaml"
    local_config.write_text(
        yaml.safe_dump(
            {
                "hpc": {
                    "ssh_host": "user@example.invalid",
                    "repo_dir": str(tmp_path / "remote-controller"),
                    "uv_bin": "/opt/uv",
                    "base_environment_store": str(tmp_path / "remote-environments"),
                    "capsule_roots": [str(tmp_path / "remote-capsules")],
                    "environment_roots": [str(tmp_path / "remote-environments")],
                    "output_roots": [str(tmp_path / "remote-outputs")],
                }
            }
        ),
        encoding="utf-8",
    )
    cpu_deployment = deploy_canonical_variant(
        task,
        manifest_path=report["manifest"],
        local_config=local_config,
        accelerator="cpu",
    )
    gpu_deployment = deploy_canonical_variant(
        task,
        manifest_path=report["manifest"],
        local_config=local_config,
        accelerator="cuda13",
    )
    assert cpu_deployment["target_id"] == gpu_deployment["target_id"]
    assert cpu_deployment["canonical_manifest"] == gpu_deployment["canonical_manifest"]
    assert cpu_deployment["remote"]["accelerator"] == "cpu"
    assert gpu_deployment["remote"]["accelerator"] == "cuda13"
    assert cpu_deployment["network_operation_count"] == 4
    assert gpu_deployment["network_operation_count"] == 4
    controller_stage = tmp_path / "controller-stage"
    controller_stage.mkdir()
    monkeypatch.setattr(
        "biomarl.hpc_launch_batch._controller_stage_dir", lambda: controller_stage
    )
    remote_request, _policy, _request_digest, _envelope_digest = (
        _read_launch_envelope(
            Path(cpu_deployment["request"]).parent / "launch_payload.pyz",
            uv_bin="/opt/uv",
        )
    )
    assert remote_request.workflow_level == "canonical"
    assert Path(remote_request.workspace.task_root).is_dir()
    assert Path(remote_request.workspace.environment_root, "bin", "python").is_file()
    Path(
        remote_request.workspace.environment_root, "site-packages", "tampered.txt"
    ).write_text("changed after canonical install\n", encoding="utf-8")
    with pytest.raises(ValueError, match="cache tree changed after install"):
        _read_launch_envelope(
            Path(cpu_deployment["request"]).parent / "launch_payload.pyz",
            uv_bin="/opt/uv",
        )

    task_blob = store / manifest["artifacts"]["task"]["blob"]
    task_blob.write_bytes(task_blob.read_bytes() + b"tampered")
    with pytest.raises(ValueError, match="digest mismatch"):
        canonical.reconstruct_canonical(report["manifest"], run_smoke=False)
