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

import pytest
import yaml

from biomarl.viz.artifact_runtime import (
    ArtifactRuntime,
    ArtifactRuntimeError,
    ArtifactRuntimePreparationRequired,
    dispatch_animation,
    prepare_local_replay_runtime,
    resolve_canonical_artifact_runtime,
    resolve_artifact_runtime,
)


def _write_artifact(
    root: Path,
    *,
    task_id: str | None = "teloscope.example",
    providers: tuple[str, ...] = ("biomarl", "teloscope.example"),
) -> Path:
    root.mkdir(parents=True)
    provenance = (
        {"task": {"task_id": task_id}, "framework_lock": None}
        if task_id
        else {}
    )
    (root / "metadata.json").write_text(
        json.dumps(
            {
                "artifact_version": "2.0",
                "paths": {"configs": "configs"},
                "providers": [{"name": name} for name in providers],
                "provenance": provenance,
            }
        ),
        encoding="utf-8",
    )
    return root


def _write_task_runtime(
    root: Path,
    *,
    task_id: str = "teloscope.example",
    providers: tuple[str, ...] = ("teloscope.example",),
    execution_location: str = "local",
) -> tuple[Path, Path]:
    data = root / "data"
    data.mkdir(parents=True)
    (data / "manifest.yaml").write_text("schema_version: 1\nassets: {}\n")
    (root / "task.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "task": {"id": task_id, "version": "0.1.0"},
                "package": {
                    "distribution": "teloscope-example",
                    "import_package": "teloscope_example",
                    "providers": list(providers),
                    "hydra_choices": ["teloscope/example"],
                },
                "framework": {
                    "distribution": "biomarl",
                    "requires": ">=0.5,<0.6",
                    "capabilities": ["artifact-v2", "reward-provider-api-v1"],
                },
                "data_manifest": "data/manifest.yaml",
            },
            sort_keys=False,
        ),
        encoding="utf-8",
    )
    (root / "framework.lock.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "framework": {"distribution": "biomarl", "dirty": False},
                "capabilities": ["artifact-v2", "reward-provider-api-v1"],
            }
        ),
        encoding="utf-8",
    )

    generated = root / ".biomarl-workspace"
    environment = generated / ".venv"
    binaries = environment / "bin"
    binaries.mkdir(parents=True)
    python = binaries / "python"
    runner = binaries / "biomarl-train"
    for executable in (python, runner):
        executable.write_text("#!/bin/sh\n", encoding="utf-8")
        executable.chmod(0o755)
    environment_id = "env-example"
    (environment / "environment.json").write_text(
        json.dumps(
            {
                "environment_id": environment_id,
                "status": "ready",
                "adopted": True,
            }
        ),
        encoding="utf-8",
    )
    framework = root / "framework"
    framework.mkdir()
    output = root / "runs"
    output.mkdir()
    (generated / "workspace.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "workspace_id": "example-workspace",
                "task_id": task_id,
                "execution_location": execution_location,
                "environment_id": environment_id,
                "launch_ready": True,
                "task_manifest": str(root / "task.yaml"),
                "framework_lock": str(root / "framework.lock.json"),
                "roots": {
                    "task": str(root),
                    "framework": str(framework),
                    "environment": str(environment),
                    "output": str(output),
                },
            }
        ),
        encoding="utf-8",
    )
    return environment, python


def test_resolve_artifact_runtime_uses_enclosing_task_capsule(tmp_path: Path) -> None:
    task = tmp_path / "task"
    environment, python = _write_task_runtime(task)
    artifact = _write_artifact(task / "launches" / "fetched" / "artifact")

    runtime = resolve_artifact_runtime(artifact)

    assert runtime is not None
    assert runtime.task_root == task.resolve()
    assert runtime.framework_root == (task / "framework").resolve()
    assert runtime.environment_root == environment.resolve()
    assert runtime.python == python.absolute()
    assert runtime.task_id == "teloscope.example"
    assert runtime.workspace_id == "example-workspace"


def test_resolve_prefers_initialized_capsule_over_nested_fetched_copy(
    tmp_path: Path,
) -> None:
    task = tmp_path / "task"
    _write_task_runtime(task)
    fetched = task / "launches" / "fetched" / "remote"
    (fetched / "data").mkdir(parents=True)
    (fetched / "task.yaml").write_text(
        (task / "task.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (fetched / "data" / "manifest.yaml").write_text(
        "schema_version: 1\nassets: {}\n",
        encoding="utf-8",
    )
    artifact = _write_artifact(fetched / "runs" / "artifact")

    runtime = resolve_artifact_runtime(artifact)

    assert runtime is not None
    assert runtime.task_root == task.resolve()


def test_resolve_fetched_wave_workspace_through_registry(tmp_path: Path) -> None:
    task = tmp_path / "experiments" / "task"
    _write_task_runtime(task)
    wave = tmp_path / "experiments" / "_waves" / "example-wave"
    fetched_workspace = (
        wave / "fetched" / "remote" / "workspaces" / "dev-workspace-b"
    )
    (fetched_workspace / "data").mkdir(parents=True)
    (fetched_workspace / "task.yaml").write_text(
        (task / "task.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (fetched_workspace / "data" / "manifest.yaml").write_text(
        "schema_version: 1\nassets: {}\n",
        encoding="utf-8",
    )
    artifact = _write_artifact(
        fetched_workspace / "multirun" / "run" / "0" / "artifacts" / "artifact"
    )
    (wave / "run_registry.json").write_text(
        json.dumps(
            {
                "workspaces": [
                    {
                        "workspace_id": "dev-workspace-a",
                        "local_task_root": str(tmp_path / "experiments" / "other"),
                    },
                    {
                        "workspace_id": "dev-workspace-b",
                        "local_task_root": str(task),
                    },
                ]
            }
        ),
        encoding="utf-8",
    )

    runtime = resolve_artifact_runtime(artifact)

    assert runtime is not None
    assert runtime.task_root == task.resolve()


def test_resolve_singular_fetched_evidence_requests_registry_owned_runtime(
    tmp_path: Path,
) -> None:
    task = tmp_path / "experiments" / "task"
    _write_task_runtime(task)
    (task / ".biomarl-workspace" / "workspace.json").unlink()
    fetched = tmp_path / "downloads" / "example_fetched"
    remote = fetched / "remote"
    (remote / "data").mkdir(parents=True)
    (remote / "task.yaml").write_text(
        (task / "task.yaml").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (remote / "data" / "manifest.yaml").write_text(
        "schema_version: 1\nassets: {}\n",
        encoding="utf-8",
    )
    artifact = _write_artifact(remote / "multirun" / "run" / "artifact")
    copied_registry = fetched / "local" / "variants" / "variant-a"
    copied_registry.mkdir(parents=True)
    (copied_registry / "run_registry.json").write_text(
        json.dumps(
            {
                "workspace": {
                        "workspace_id": "dev-example",
                        "local_task_root": str(task),
                        "local_framework_root": str(tmp_path / "framework-snapshot"),
                }
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ArtifactRuntimePreparationRequired) as error:
        resolve_artifact_runtime(artifact)

    assert error.value.task_root == task.resolve()
    assert error.value.framework_root == (tmp_path / "framework-snapshot").resolve()
    assert str(remote / ".biomarl-workspace") not in str(error.value)

    with pytest.raises(ArtifactRuntimePreparationRequired) as explicit_error:
        resolve_artifact_runtime(artifact, task_root=task)
    assert explicit_error.value.framework_root == (
        tmp_path / "framework-snapshot"
    ).resolve()


def test_resolve_artifact_runtime_accepts_explicit_task_root(tmp_path: Path) -> None:
    task = tmp_path / "task"
    _write_task_runtime(task)
    artifact = _write_artifact(tmp_path / "copied-artifact")

    runtime = resolve_artifact_runtime(artifact, task_root=task)

    assert runtime is not None
    assert runtime.task_root == task.resolve()


def test_resolve_core_artifact_can_use_current_runtime(tmp_path: Path) -> None:
    artifact = _write_artifact(
        tmp_path / "artifact",
        task_id=None,
        providers=("biomarl",),
    )

    assert resolve_artifact_runtime(artifact) is None


def test_resolve_rejects_artifact_config_path_escape(tmp_path: Path) -> None:
    artifact = _write_artifact(
        tmp_path / "artifact",
        task_id=None,
        providers=(),
    )
    metadata_path = artifact / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["paths"]["configs"] = "../../outside"
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")

    with pytest.raises(ArtifactRuntimeError, match="escapes the artifact directory"):
        resolve_artifact_runtime(artifact)


def test_resolve_artifact_runtime_rejects_task_identity_mismatch(tmp_path: Path) -> None:
    task = tmp_path / "task"
    _write_task_runtime(task, task_id="teloscope.other")
    artifact = _write_artifact(tmp_path / "artifact")

    with pytest.raises(ArtifactRuntimeError, match="does not match local capsule"):
        resolve_artifact_runtime(artifact, task_root=task)


def test_resolve_artifact_runtime_rejects_provider_mismatch(tmp_path: Path) -> None:
    task = tmp_path / "task"
    _write_task_runtime(task)
    artifact = _write_artifact(
        tmp_path / "artifact",
        providers=("biomarl", "teloscope.missing"),
    )

    with pytest.raises(ArtifactRuntimeError, match="does not declare artifact provider"):
        resolve_artifact_runtime(artifact, task_root=task)


def test_resolve_artifact_runtime_rejects_remote_workspace(tmp_path: Path) -> None:
    task = tmp_path / "task"
    _write_task_runtime(task, execution_location="hpc")
    artifact = _write_artifact(task / "artifact")

    with pytest.raises(ArtifactRuntimeError, match="not local execution"):
        resolve_artifact_runtime(artifact)


def test_resolve_artifact_runtime_rejects_unverified_environment(tmp_path: Path) -> None:
    task = tmp_path / "task"
    environment, _ = _write_task_runtime(task)
    (environment / "bin" / "biomarl-train").unlink()
    artifact = _write_artifact(task / "artifact")

    with pytest.raises(ArtifactRuntimeError, match="missing_installed_runner"):
        resolve_artifact_runtime(artifact)


def test_resolve_canonical_runtime_without_original_task_roots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    artifact = _write_artifact(tmp_path / "artifact")
    manifest = tmp_path / "canonical" / "manifest.json"
    manifest.parent.mkdir()
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "workflow_level": "canonical",
                "task_id": "teloscope.example",
                "target_id": "target-portable",
                "environment": {"environment_id": "env-captured"},
            }
        ),
        encoding="utf-8",
    )

    def fake_reconstruct(
        manifest_path: Path,
        *,
        destination_root: Path,
        run_smoke: bool,
    ) -> dict[str, str]:
        assert Path(manifest_path) == manifest
        assert run_smoke is False
        destination = Path(destination_root)
        task = destination / "tasks" / "example"
        framework = destination / "framework"
        environment = destination / "environment" / "runtime"
        task.mkdir(parents=True)
        framework.mkdir(parents=True)
        (environment / "bin").mkdir(parents=True)
        python = environment / "bin" / "python"
        python.write_text("#!/bin/sh\n", encoding="utf-8")
        python.chmod(0o755)
        return {
            "task_root": str(task),
            "framework_root": str(framework),
            "environment_root": str(environment),
        }

    monkeypatch.setattr("biomarl.canonical.reconstruct_canonical", fake_reconstruct)
    original_task = tmp_path / "original-task"
    assert not original_task.exists()

    runtime = resolve_canonical_artifact_runtime(
        artifact,
        canonical_manifest=manifest,
        destination_root=tmp_path / "reconstructed",
    )

    assert runtime.task_id == "teloscope.example"
    assert runtime.workspace_id == "canonical-target-portable"
    assert runtime.environment_id == "env-captured"
    assert runtime.python.is_file()


def test_dispatch_animation_reexecs_packaged_module_and_forwards_arguments(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task = tmp_path / "task"
    environment, _ = _write_task_runtime(task)
    (task / "src").mkdir()
    base = task / "base"
    base_python = base / "bin" / "python"
    base_python.parent.mkdir(parents=True)
    base_python.write_text("#!/bin/sh\n", encoding="utf-8")
    base_python.chmod(0o755)
    environment_record_path = environment / "environment.json"
    environment_record = json.loads(
        environment_record_path.read_text(encoding="utf-8")
    )
    environment_record["base_environment_root"] = str(base)
    environment_record_path.write_text(json.dumps(environment_record), encoding="utf-8")
    (environment / "site-packages").mkdir()
    artifact = _write_artifact(task / "artifact")
    captured = {}
    monkeypatch.setenv("PYTHONPATH", "/existing/pythonpath")

    class ExecCalled(Exception):
        pass

    def fake_exec(executable, command, environment):
        captured["executable"] = executable
        captured["command"] = command
        captured["environment"] = environment
        raise ExecCalled

    with pytest.raises(ExecCalled):
        dispatch_animation(
            [
                str(artifact),
                "--task-root",
                str(task),
                "--backend",
                "cpu",
                "--steps",
                "1",
            ],
            exec_fn=fake_exec,
        )

    assert captured["executable"] == str(base_python.resolve())
    assert captured["command"] == [
        str(base_python.resolve()),
        "-m",
        "biomarl.viz.animate",
        str(artifact),
        "--backend",
        "cpu",
        "--steps",
        "1",
    ]
    assert captured["environment"]["BIOMARL_TASK_ROOT"] == str(task.resolve())
    assert captured["environment"]["BIOMARL_FRAMEWORK_ROOT"] == str(
        (task / "framework").resolve()
    )
    assert captured["environment"]["BIOMARL_WORKSPACE_ID"] == "example-workspace"
    assert captured["environment"]["BIOMARL_ENVIRONMENT_ID"] == "env-example"
    assert captured["environment"]["PYTHONPATH"].split(os.pathsep) == [
        str((task / "src").resolve()),
        str((task / "framework").resolve()),
        str((environment / "site-packages").resolve()),
        "/existing/pythonpath",
    ]
    assert captured["environment"]["PYTHONSAFEPATH"] == "1"


def test_dispatch_animation_lazily_prepares_missing_dev_runtime(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task = tmp_path / "task"
    environment, python = _write_task_runtime(task)
    artifact = _write_artifact(task / "artifact")
    runtime = ArtifactRuntime(
        artifact_dir=artifact,
        task_root=task.resolve(),
        framework_root=(task / "framework").resolve(),
        environment_root=environment.resolve(),
        python=python.absolute(),
        task_id="teloscope.example",
        workspace_id="example-workspace",
        environment_id="env-example",
    )
    resolutions = 0
    prepared: dict[str, Path | None] = {}

    def fake_resolve(*args, **kwargs):
        nonlocal resolutions
        del args, kwargs
        resolutions += 1
        if resolutions == 1:
            raise ArtifactRuntimePreparationRequired(
                "missing local runtime", task_root=task.resolve()
            )
        return runtime

    def fake_prepare(task_root, *, framework_root=None):
        prepared["task_root"] = Path(task_root)
        prepared["framework_root"] = Path(framework_root)

    class ExecCalled(Exception):
        pass

    def fake_exec(executable, command, dispatched_environment):
        del executable, command, dispatched_environment
        raise ExecCalled

    monkeypatch.setattr(
        "biomarl.viz.artifact_runtime.resolve_artifact_runtime", fake_resolve
    )
    monkeypatch.setattr(
        "biomarl.viz.artifact_runtime.prepare_local_replay_runtime", fake_prepare
    )
    framework = tmp_path / "persistent-framework"
    with pytest.raises(ExecCalled):
        dispatch_animation(
            [
                str(artifact),
                "--framework-root",
                str(framework),
                "--steps",
                "1",
            ],
            exec_fn=fake_exec,
        )

    assert resolutions == 2
    assert prepared == {
        "task_root": task.resolve(),
        "framework_root": framework,
    }


def test_prepare_local_replay_runtime_initializes_builds_and_activates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task = tmp_path / "task"
    task.mkdir()
    framework = tmp_path / "framework"
    (framework / "biomarl").mkdir(parents=True)
    (framework / "pyproject.toml").write_text("[project]\nname='biomarl'\n")
    (framework / "uv.lock").write_text("version = 1\n")
    calls: list[tuple[str, object]] = []

    def fake_initialize(**kwargs):
        calls.append(("initialize", kwargs))

    def fake_plan(**kwargs):
        calls.append(("plan", kwargs))
        return {"environment_id": "env-example", "uv_cache_dir": str(tmp_path / "cache")}

    def fake_build(plan, **kwargs):
        calls.append(("build", (plan, kwargs)))

    def fake_activate(**kwargs):
        calls.append(("activate", kwargs))

    monkeypatch.setattr("biomarl.workspace.initialize_workspace", fake_initialize)
    monkeypatch.setattr("biomarl.workspace.local_replay_environment_plan", fake_plan)
    monkeypatch.setattr("biomarl.workspace.remember_local_replay_base", lambda plan: calls.append(("remember", plan)))
    monkeypatch.setattr("biomarl.workspace.build_environment", fake_build)
    monkeypatch.setattr(
        "biomarl.workspace.activate_workspace_environment", fake_activate
    )

    prepare_local_replay_runtime(task, framework_root=framework)

    assert [name for name, _ in calls] == [
        "initialize",
        "plan",
        "build",
        "activate",
        "remember",
    ]
    assert calls[0][1]["task_root"] == task.resolve()
    assert calls[0][1]["framework_root"] == framework.resolve()
    assert calls[0][1]["require_framework_lock"] is False


def test_dispatch_animation_reconstructs_canonical_runtime_and_strips_bootstrap_args(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    artifact = _write_artifact(tmp_path / "artifact")
    manifest = tmp_path / "canonical" / "manifest.json"
    manifest.parent.mkdir()
    manifest.write_text('{}\n', encoding="utf-8")
    destination = tmp_path / "reconstructed"
    task = destination / "task"
    framework = destination / "framework"
    environment = destination / "environment"
    python = environment / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("#!/bin/sh\n", encoding="utf-8")
    python.chmod(0o755)
    captured: dict[str, object] = {}

    def fake_resolve(artifact_path, **kwargs):
        captured["resolution"] = (Path(artifact_path), kwargs)
        return ArtifactRuntime(
            artifact_dir=artifact,
            task_root=task,
            framework_root=framework,
            environment_root=environment,
            python=python,
            task_id="teloscope.example",
            workspace_id="canonical-target-portable",
            environment_id="env-captured",
        )

    class ExecCalled(Exception):
        pass

    def fake_exec(executable, command, dispatched_environment):
        captured["executable"] = executable
        captured["command"] = command
        captured["environment"] = dispatched_environment
        raise ExecCalled

    monkeypatch.setattr(
        "biomarl.viz.artifact_runtime.resolve_artifact_runtime", fake_resolve
    )
    with pytest.raises(ExecCalled):
        dispatch_animation(
            [
                str(artifact),
                "--canonical-manifest",
                str(manifest),
                "--canonical-destination-root",
                str(destination),
                "--steps",
                "1",
            ],
            exec_fn=fake_exec,
        )

    assert captured["resolution"] == (
        artifact,
        {
            "task_root": None,
            "canonical_manifest": manifest,
            "canonical_destination_root": destination,
        },
    )
    assert captured["executable"] == str(python)
    assert captured["command"] == [
        str(python),
        "-m",
        "biomarl.viz.animate",
        str(artifact),
        "--steps",
        "1",
    ]
    assert captured["environment"]["BIOMARL_WORKSPACE_ID"] == (
        "canonical-target-portable"
    )


def test_dispatch_animation_rejects_canonical_destination_without_manifest(
    tmp_path: Path,
) -> None:
    artifact = _write_artifact(tmp_path / "artifact")

    with pytest.raises(
        ArtifactRuntimeError,
        match="--canonical-destination-root requires --canonical-manifest",
    ):
        dispatch_animation(
            [
                str(artifact),
                "--canonical-destination-root",
                str(tmp_path / "reconstructed"),
            ]
        )


def test_replay_offline_failure_reports_storage_without_source_substitution(tmp_path, monkeypatch):
    task = tmp_path / 'task'; task.mkdir()
    framework = tmp_path / 'snapshot'
    (framework / 'biomarl').mkdir(parents=True)
    (framework / 'pyproject.toml').write_text('[project]\nname="biomarl"\n')
    (framework / 'uv.lock').write_text('version = 1\n')
    plan = {'base_environment_root': str(tmp_path / 'base'),
            'uv_cache_dir': str(tmp_path / 'uv-cache'), 'dependency_lock': str(framework / 'uv.lock')}
    monkeypatch.setattr('biomarl.workspace.initialize_workspace', lambda **kw: None)
    monkeypatch.setattr('biomarl.workspace.local_replay_environment_plan', lambda **kw: plan)
    def fail(*args, **kwargs):
        raise RuntimeError('jaxlib missing from offline cache')
    monkeypatch.setattr('biomarl.workspace.build_environment', fail)
    with pytest.raises(ArtifactRuntimeError) as error:
        prepare_local_replay_runtime(task, framework_root=framework)
    message = str(error.value)
    for path in plan.values():
        assert path in message
    assert 'UV_CACHE_DIR' in message and 'jaxlib' in message
    assert '--framework-root' not in message
