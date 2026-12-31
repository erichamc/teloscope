# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile

import pytest
import yaml

from biomarl.workspace import (
    BIOMARL_CAPABILITIES,
    activate_workspace_environment,
    capsule_source_digest,
    digest_path,
    environment_plan,
    export_task_capsule,
    git_source_identity,
    import_task_capsule,
    initialize_workspace,
    load_framework_lock,
    load_task_manifest,
    load_workspace_descriptor,
    normalize_empty_task_package_metadata,
    plan_execution_bundle,
    resolved_data_manifest,
    snapshot_framework,
    validate_task_framework_separation,
)


def test_framework_advertises_installed_extension_contracts() -> None:
    assert "reward-provider-api-v1" in BIOMARL_CAPABILITIES
    assert "exogenous-function-provider-v1" in BIOMARL_CAPABILITIES
    assert "shared-focal-events-v1" in BIOMARL_CAPABILITIES


def _write_task(root: Path, *, capabilities: list[str] | None = None) -> None:
    (root / "data").mkdir(parents=True)
    (root / "data" / "manifest.yaml").write_text("schema_version: 1\nassets: {}\n")
    (root / "task.yaml").write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "task": {"id": "teloscope.example", "version": "0.1.0"},
                "package": {
                    "distribution": "teloscope-example",
                    "import_package": "teloscope_example",
                    "providers": ["teloscope.example"],
                    "hydra_choices": ["teloscope/example"],
                },
                "framework": {
                    "distribution": "biomarl",
                    "requires": ">=0.5,<0.6",
                    "capabilities": capabilities or ["reward-provider-api-v1"],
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
                "capabilities": capabilities or ["reward-provider-api-v1"],
            }
        ),
        encoding="utf-8",
    )
    (root / "pyproject.toml").write_text(
        '[project]\nname="teloscope-example"\nversion="0.1.0"\n', encoding="utf-8"
    )


def test_task_and_framework_contracts_round_trip(tmp_path: Path) -> None:
    _write_task(tmp_path)
    manifest = load_task_manifest(tmp_path / "task.yaml")
    lock = load_framework_lock(tmp_path / "framework.lock.json", task_root=tmp_path)
    assert manifest.task_id == "teloscope.example"
    assert manifest.providers == ("teloscope.example",)
    assert manifest.data_manifest == (tmp_path / "data" / "manifest.yaml").resolve()
    assert lock.capabilities == ("reward-provider-api-v1",)


def test_task_root_must_be_disjoint_from_framework_root(tmp_path: Path) -> None:
    framework = tmp_path / "biomarl"
    nested_task = framework / "experiments" / "task"
    sibling_task = tmp_path / "task-catalog" / "experiments" / "task"

    with pytest.raises(ValueError, match="outside the BioMARL framework root"):
        validate_task_framework_separation(
            task_root=nested_task, framework_root=framework
        )

    validate_task_framework_separation(
        task_root=sibling_task, framework_root=framework
    )


def test_task_manifest_rejects_capsule_escape(tmp_path: Path) -> None:
    _write_task(tmp_path)
    raw = yaml.safe_load((tmp_path / "task.yaml").read_text())
    raw["data_manifest"] = "../outside.yaml"
    (tmp_path / "task.yaml").write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="escapes the task root"):
        load_task_manifest(tmp_path / "task.yaml")


def test_initialize_workspace_separates_all_roots(tmp_path: Path) -> None:
    task = tmp_path / "task"
    framework = tmp_path / "biomarl"
    task.mkdir()
    framework.mkdir()
    _write_task(task)
    original_task_metadata = (task / "pyproject.toml").read_text(
        encoding="utf-8"
    )
    (framework / "pyproject.toml").write_text('[project]\nname="biomarl"\nversion="0.5.0"\n')

    descriptor = initialize_workspace(
        task_root=task,
        framework_root=framework,
        workspace_id="example-abc123",
    )
    reloaded = load_workspace_descriptor(descriptor.path)
    assert reloaded.workspace_id == "example-abc123"
    assert reloaded.task_root == task.resolve()
    assert reloaded.framework_root == framework.resolve()
    assert reloaded.output_root == (task / "runs").resolve()
    generated = (task / ".biomarl-workspace" / "pyproject.toml").read_text()
    assert str(task.resolve()) in generated
    assert str(framework.resolve()) in generated
    assert (
        task / "pyproject.toml"
    ).read_text(encoding="utf-8") == original_task_metadata


def test_initialize_workspace_allows_an_explicit_unlocked_dev_runtime(
    tmp_path: Path,
) -> None:
    task = tmp_path / "task"
    framework = tmp_path / "biomarl"
    task.mkdir()
    framework.mkdir()
    _write_task(task)
    (task / "framework.lock.json").unlink()
    (framework / "pyproject.toml").write_text(
        '[project]\nname="biomarl"\nversion="0.5.0"\n'
    )

    with pytest.raises(FileNotFoundError, match="Strict workspace initialization"):
        initialize_workspace(task_root=task, framework_root=framework)

    descriptor = initialize_workspace(
        task_root=task,
        framework_root=framework,
        require_framework_lock=False,
    )

    document = json.loads(descriptor.path.read_text(encoding="utf-8"))
    assert descriptor.framework_lock is None
    assert document["framework_lock"] is None
    assert descriptor.launch_ready is False
    assert not (task / "framework.lock.json").exists()


def test_activate_workspace_refreshes_verified_local_environment_binding(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task = tmp_path / "task"
    framework = tmp_path / "biomarl"
    task.mkdir()
    framework.mkdir()
    _write_task(task)
    (framework / "biomarl").mkdir()
    (framework / "biomarl" / "runtime.py").write_text("VALUE = 1\n")
    (framework / "pyproject.toml").write_text(
        '[project]\nname="biomarl"\nversion="0.5.0"\n'
    )
    descriptor = initialize_workspace(task_root=task, framework_root=framework)
    previous_id = descriptor.environment_id
    previous_root = descriptor.environment_root

    manifest = yaml.safe_load((task / "task.yaml").read_text(encoding="utf-8"))
    manifest["execution"] = {"inputs": ["data/manifest.yaml"]}
    (task / "task.yaml").write_text(
        yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8"
    )
    refreshed = environment_plan(task_root=task, framework_root=framework)
    assert refreshed["environment_id"] != previous_id
    monkeypatch.setattr(
        "biomarl.workspace.verify_environment",
        lambda plan: {
            "environment_id": plan["environment_id"],
            "environment_root": plan["environment_root"],
            "verified": True,
            "reasons": [],
        },
    )

    updated = activate_workspace_environment(task_root=task, plan=refreshed)

    document = json.loads(updated.path.read_text(encoding="utf-8"))
    assert updated.environment_id == refreshed["environment_id"]
    assert updated.environment_root == Path(refreshed["environment_root"])
    assert document["environment_history"] == [
        {
            "at": document["environment_history"][0]["at"],
            "environment_id": previous_id,
            "environment_root": str(previous_root),
        }
    ]


def test_activate_workspace_can_auditably_rebind_local_replay_framework(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task = tmp_path / "task"
    first_framework = tmp_path / "biomarl-first"
    second_framework = tmp_path / "biomarl-second"
    task.mkdir()
    _write_task(task)
    for framework, value in ((first_framework, 1), (second_framework, 2)):
        (framework / "biomarl").mkdir(parents=True)
        (framework / "biomarl" / "runtime.py").write_text(f"VALUE = {value}\n")
        (framework / "pyproject.toml").write_text(
            '[project]\nname="biomarl"\nversion="0.5.0"\n'
        )
    descriptor = initialize_workspace(
        task_root=task, framework_root=first_framework
    )
    plan = environment_plan(task_root=task, framework_root=second_framework)
    monkeypatch.setattr(
        "biomarl.workspace.verify_environment",
        lambda candidate: {
            "environment_id": candidate["environment_id"],
            "environment_root": candidate["environment_root"],
            "verified": True,
            "reasons": [],
        },
    )

    with pytest.raises(ValueError, match="different framework root"):
        activate_workspace_environment(task_root=task, plan=plan)

    updated = activate_workspace_environment(
        task_root=task,
        plan=plan,
        allow_framework_rebind=True,
    )

    document = json.loads(updated.path.read_text(encoding="utf-8"))
    assert updated.framework_root == second_framework.resolve()
    assert updated.environment_id == plan["environment_id"]
    assert document["framework_history"] == [
        {
            "at": document["framework_history"][0]["at"],
            "framework_root": str(first_framework.resolve()),
        }
    ]
    assert document["environment_history"][0]["environment_id"] == (
        descriptor.environment_id
    )


def test_initialize_workspace_normalizes_empty_task_package_metadata(
    tmp_path: Path,
) -> None:
    task = tmp_path / "task"
    framework = tmp_path / "biomarl"
    task.mkdir()
    framework.mkdir()
    _write_task(task)
    manifest = yaml.safe_load((task / "task.yaml").read_text(encoding="utf-8"))
    manifest["package"]["providers"] = []
    manifest["package"]["hydra_choices"] = []
    (task / "task.yaml").write_text(
        yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8"
    )
    for evidence_dir in ("history", "runs", "variants"):
        (task / evidence_dir).mkdir()
    (framework / "pyproject.toml").write_text(
        '[project]\nname="biomarl"\nversion="0.5.0"\n', encoding="utf-8"
    )

    initialize_workspace(task_root=task, framework_root=framework)

    metadata = (task / "pyproject.toml").read_text(encoding="utf-8")
    assert "[build-system]" in metadata
    assert 'build-backend = "setuptools.build_meta"' in metadata
    assert "[tool.setuptools]\npackages = []" in metadata

    wheel_dir = tmp_path / "wheels"
    wheel_dir.mkdir()
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "from setuptools.build_meta import build_wheel; "
            f"print(build_wheel({str(wheel_dir)!r}))",
        ],
        cwd=task,
        check=True,
        capture_output=True,
        text=True,
    )
    wheel = wheel_dir / completed.stdout.strip().splitlines()[-1]
    with zipfile.ZipFile(wheel) as archive:
        packaged = archive.namelist()
    assert not any(
        name.split("/", 1)[0] in {"data", "history", "runs", "variants"}
        for name in packaged
    )

    before = (task / "pyproject.toml").read_text(encoding="utf-8")
    assert normalize_empty_task_package_metadata(task) is False
    initialize_workspace(task_root=task, framework_root=framework)
    assert (task / "pyproject.toml").read_text(encoding="utf-8") == before


def test_empty_task_normalization_adds_backend_to_explicit_empty_package(
    tmp_path: Path,
) -> None:
    _write_task(tmp_path)
    manifest = yaml.safe_load((tmp_path / "task.yaml").read_text(encoding="utf-8"))
    manifest["package"]["providers"] = []
    manifest["package"]["hydra_choices"] = []
    (tmp_path / "task.yaml").write_text(
        yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8"
    )
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname="teloscope-example"\nversion="0.1.0"\n\n'
        "[tool.setuptools]\npackages = []\n",
        encoding="utf-8",
    )

    assert normalize_empty_task_package_metadata(tmp_path) is True

    normalized = (tmp_path / "pyproject.toml").read_text(encoding="utf-8")
    assert normalized.startswith("[build-system]\n")
    assert normalized.count("packages = []") == 1


def test_snapshot_framework_records_dirty_source_digest(tmp_path: Path) -> None:
    repo = tmp_path / "biomarl"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "test@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test"], check=True)
    source = repo / "source.py"
    source.write_text("VALUE = 1\n")
    subprocess.run(["git", "-C", str(repo), "add", "source.py"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-qm", "initial"], check=True)
    source.write_text("VALUE = 2\n")
    output = tmp_path / "framework.lock.json"

    first = snapshot_framework(
        repo,
        output_path=output,
        capabilities=["reward-provider-api-v1"],
        version="0.5.0",
    )
    second = snapshot_framework(
        repo,
        output_path=output,
        capabilities=["reward-provider-api-v1"],
        version="0.5.0",
    )
    assert first["framework"]["dirty"] is True
    assert first["framework"]["diff_digest"] == second["framework"]["diff_digest"]
    assert first["framework"]["diff_digest"].startswith("sha256:")


def test_source_identity_includes_untracked_file_content(tmp_path: Path) -> None:
    repo = tmp_path / "task"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.email", "test@example.com"], check=True)
    subprocess.run(["git", "-C", str(repo), "config", "user.name", "Test"], check=True)
    (repo / "tracked.txt").write_text("tracked\n")
    subprocess.run(["git", "-C", str(repo), "add", "tracked.txt"], check=True)
    subprocess.run(["git", "-C", str(repo), "commit", "-qm", "initial"], check=True)
    untracked = repo / "new.txt"
    untracked.write_text("first\n")
    first = git_source_identity(repo)
    untracked.write_text("second\n")
    second = git_source_identity(repo)
    assert first["diff_digest"] != second["diff_digest"]


def test_data_manifest_resolves_and_validates_tracked_assets(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    asset = data / "input.json"
    asset.write_text('{"value": 1}\n')
    expected = "sha256:" + hashlib.sha256(asset.read_bytes()).hexdigest()
    manifest = data / "manifest.yaml"
    manifest.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "assets": {
                    "input": {
                        "mode": "tracked",
                        "path": "data/input.json",
                        "digest": expected,
                    }
                },
            }
        )
    )
    resolved = resolved_data_manifest(manifest, task_root=tmp_path)
    assert resolved["resolved_assets"]["input"]["resolved_digest"] == expected

    asset.write_text('{"value": 2}\n')
    with pytest.raises(ValueError, match="digest mismatch"):
        resolved_data_manifest(manifest, task_root=tmp_path)


def test_capsule_digest_excludes_runtime_runs(tmp_path: Path) -> None:
    (tmp_path / "source.py").write_text("VALUE = 1\n")
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs" / "artifact.json").write_text("first")
    before = capsule_source_digest(tmp_path)
    (tmp_path / "runs" / "artifact.json").write_text("second")
    assert capsule_source_digest(tmp_path) == before


def test_bundle_plan_resolves_task_scoped_variant_id(tmp_path: Path) -> None:
    _write_task(tmp_path)
    selected = tmp_path / "selected.yaml"
    selected.write_text("value: 1\n", encoding="utf-8")
    variant_id = "example-variant-001"
    variant_dir = tmp_path / "variants" / variant_id
    variant_dir.mkdir(parents=True)
    (variant_dir / "variant.json").write_text(
        json.dumps(
            {
                "variant_id": variant_id,
                "execution_inputs": [{"path": "selected.yaml", "reason": "resolved config"}],
            }
        ),
        encoding="utf-8",
    )

    plan = plan_execution_bundle(
        task_root=tmp_path,
        variant=variant_id,
        strict_inputs=False,
    )

    assert plan["variant_id"] == variant_id
    assert any(item["path"] == "selected.yaml" for item in plan["inventory"])
    assert any(
        item["path"] == "framework.lock.json" for item in plan["inventory"]
    )


def test_tree_digest_excludes_generated_cache_content(tmp_path: Path) -> None:
    (tmp_path / "input.json").write_text('{"value": 1}\n')
    before = digest_path(tmp_path)
    cache = tmp_path / "__pycache__"
    cache.mkdir()
    (cache / "input.cpython.pyc").write_bytes(b"generated")
    (tmp_path / ".pytest_cache").mkdir()
    (tmp_path / ".pytest_cache" / "state").write_text("generated")
    assert digest_path(tmp_path) == before


def test_task_export_import_verifies_capsule_and_keeps_framework_patch_separate(
    tmp_path: Path,
) -> None:
    task = tmp_path / "task"
    framework = tmp_path / "biomarl"
    destination = tmp_path / "teloscope" / "experiments"
    task.mkdir()
    framework.mkdir()
    _write_task(task)
    package = task / "src" / "teloscope_example"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("VALUE = 1\n")
    tests = task / "tests"
    tests.mkdir()
    (tests / "test_imported_capsule.py").write_text(
        "from teloscope_example import VALUE\n\n"
        "def test_imported_source_is_active():\n"
        "    assert VALUE == 1\n"
    )
    subprocess.run(["git", "init", "-q", str(framework)], check=True)
    subprocess.run(
        ["git", "-C", str(framework), "config", "user.email", "test@example.com"],
        check=True,
    )
    subprocess.run(
        ["git", "-C", str(framework), "config", "user.name", "Test"], check=True
    )
    source = framework / "framework.py"
    source.write_text("VALUE = 1\n")
    subprocess.run(["git", "-C", str(framework), "add", "framework.py"], check=True)
    subprocess.run(["git", "-C", str(framework), "commit", "-qm", "initial"], check=True)
    source.write_text("VALUE = 2\n")

    archive = export_task_capsule(
        task_root=task,
        archive_path=tmp_path / "example.tar.gz",
        framework_root=framework,
    )
    imported = import_task_capsule(
        archive_path=archive,
        destination_root=destination,
        run_tests=True,
    )
    assert imported == destination / "example"
    assert (imported / "src" / "teloscope_example" / "__init__.py").read_text() == (
        "VALUE = 1\n"
    )
    patch = imported / "framework-patches" / "biomarl.patch"
    assert patch.is_file()
    assert "VALUE = 2" in patch.read_text()
    with pytest.raises(FileExistsError):
        import_task_capsule(
            archive_path=archive,
            destination_root=destination,
            run_tests=False,
        )
    assert import_task_capsule(
        archive_path=archive,
        destination_root=destination,
        run_tests=False,
        update_existing=True,
    ) == imported

@pytest.fixture
def replay_storage(tmp_path, monkeypatch):
    import biomarl.workspace as workspace
    monkeypatch.delenv('BIOMARL_BASE_ENVIRONMENT_STORE', raising=False)
    monkeypatch.delenv('UV_CACHE_DIR', raising=False)
    monkeypatch.setenv('XDG_CACHE_HOME', str(tmp_path / 'user-cache'))
    framework = tmp_path / 'archived-framework'
    (framework / 'biomarl').mkdir(parents=True)
    (framework / 'pyproject.toml').write_text('[project]\nname="biomarl"\nversion="0.5.0"\n')
    (framework / 'uv.lock').write_text('version = 1\n')
    task = tmp_path / 'task'
    _write_task(task)
    def cache_dir(argv, **kwargs):
        assert argv == ['uv', 'cache', 'dir']
        return str(tmp_path / 'uv-default-cache') + '\n'
    monkeypatch.setattr(workspace.subprocess, 'check_output', cache_dir)
    return workspace, task, framework


def _write_replay_base(root, plan):
    (root / 'bin').mkdir(parents=True)
    (root / 'bin/python').write_text('#!/bin/sh\n')
    (root / 'bin/python').chmod(0o755)
    keys = ('base_environment_id', 'platform', 'python', 'accelerator', 'dependency_lock_digest')
    (root / 'base-environment.json').write_text(json.dumps(
        {**{key: plan[key] for key in keys}, 'status': 'ready'}))


def test_replay_uses_shared_base_independent_of_framework_location(replay_storage):
    w, task, framework = replay_storage
    plan = w.local_replay_environment_plan(task_root=task, framework_root=framework)
    assert not Path(plan['base_environment_root']).is_relative_to(framework)
    assert plan['uv_cache_dir'].endswith('uv-default-cache')
    _write_replay_base(Path(plan['base_environment_root']), plan)
    second = task.parent / 'second-task'
    _write_task(second)
    reused = w.local_replay_environment_plan(task_root=second, framework_root=framework)
    assert not reused['base_build_required']
    assert reused['base_environment_root'] == plan['base_environment_root']
    assert reused['framework_root'] == str(framework)
    assert Path(reused['environment_root']).is_relative_to(second)


def test_replay_indexes_recorded_legacy_base_for_other_tasks(replay_storage):
    w, task, framework = replay_storage
    plan = w.local_replay_environment_plan(task_root=task, framework_root=framework)
    legacy = task / '.biomarl-workspace/environments/bases' / plan['base_environment_id']
    _write_replay_base(legacy, plan)
    runtime = Path(plan['environment_root'])
    runtime.mkdir(parents=True)
    (runtime / 'environment.json').write_text(json.dumps({
        'base_environment_root': str(legacy), 'uv_cache_dir': str(task.parent / 'recorded-cache')}))
    (task / '.biomarl-workspace/workspace.json').write_text(json.dumps({'roots': {'environment': str(runtime)}}))
    plan = w.local_replay_environment_plan(task_root=task, framework_root=framework)
    assert plan['base_environment_root'] == str(legacy)
    assert plan['uv_cache_dir'].endswith('recorded-cache')
    w.remember_local_replay_base(plan)
    second = task.parent / 'second-task'
    _write_task(second)
    reused = w.local_replay_environment_plan(task_root=second, framework_root=framework)
    assert reused['base_environment_root'] == str(legacy)
    assert not reused['base_build_required']
    (legacy / 'bin/python').unlink()
    stale = w.local_replay_environment_plan(task_root=second, framework_root=framework)
    assert stale['base_build_required']
    assert stale['base_environment_root'] != str(legacy)


@pytest.mark.parametrize('key', ['platform', 'python', 'accelerator', 'dependency_lock_digest', 'base_environment_id', 'status'])
def test_replay_rejects_incompatible_recorded_base(replay_storage, key):
    w, task, framework = replay_storage
    plan = w.local_replay_environment_plan(task_root=task, framework_root=framework)
    legacy = task / '.biomarl-workspace/environments/bases' / plan['base_environment_id']
    _write_replay_base(legacy, plan)
    path = legacy / 'base-environment.json'
    record = json.loads(path.read_text()); record[key] = 'wrong'
    path.write_text(json.dumps(record))
    actual = w.local_replay_environment_plan(task_root=task, framework_root=framework)
    assert actual['base_build_required']
    assert actual['base_environment_root'] != str(legacy)


def test_replay_explicit_new_paths_override_discovery(replay_storage, monkeypatch):
    w, task, framework = replay_storage
    plan = w.local_replay_environment_plan(task_root=task, framework_root=framework)
    _write_replay_base(Path(plan['base_environment_root']), plan)
    store = task.parent / 'explicit-store'
    cache = task.parent / 'explicit-cache'
    monkeypatch.setenv('BIOMARL_BASE_ENVIRONMENT_STORE', str(store))
    monkeypatch.setenv('UV_CACHE_DIR', str(cache))
    actual = w.local_replay_environment_plan(task_root=task, framework_root=framework)
    assert actual['base_environment_store'] == str(store)
    assert actual['uv_cache_dir'] == str(cache)
    assert actual['base_build_required']
    assert not cache.exists()
    supplied = w.local_replay_environment_plan(task_root=task, framework_root=framework,
        base_environment_store=task.parent / 'argument-store', uv_cache_dir=task.parent / 'argument-cache')
    assert supplied['uv_cache_dir'].endswith('argument-cache')
    assert supplied['base_environment_store'].endswith('argument-store')


def test_replay_marks_corrupt_shared_base_for_rebuild(replay_storage):
    w, task, framework = replay_storage
    plan = w.local_replay_environment_plan(task_root=task, framework_root=framework)
    root = Path(plan['base_environment_root'])
    _write_replay_base(root, plan)
    path = root / 'base-environment.json'
    record = json.loads(path.read_text()); record['python'] = '0.0'
    path.write_text(json.dumps(record))
    actual = w.local_replay_environment_plan(task_root=task, framework_root=framework)
    assert actual['base_build_required']


def test_replay_warm_base_builds_only_exact_local_packages(replay_storage, monkeypatch):
    w, task, framework = replay_storage
    plan = w.local_replay_environment_plan(task_root=task, framework_root=framework)
    _write_replay_base(Path(plan['base_environment_root']), plan)
    calls = []
    def install(command, **kwargs):
        calls.append(command)
        assert command[1:3] == ['pip', 'install']
        assert command[-2:] == [str(framework), str(task)]
        assert '--offline' in command and '--no-deps' in command
        overlay = Path(command[command.index('--target')+1])
        (overlay/'bin').mkdir(parents=True)
        (overlay/'bin/biomarl-train').write_text('')
    monkeypatch.setattr(w.subprocess, 'run', install)
    result = w.build_environment(plan,workspace_project=task/'.biomarl-workspace',uv_cache_dir=plan['uv_cache_dir'])
    assert result['verified'] and len(calls)==1
    record = json.loads(Path(plan['record_path']).read_text())
    assert record['uv_cache_dir']==plan['uv_cache_dir']
    assert record['base_environment_root']==plan['base_environment_root']


def test_capsule_source_identity_is_stable_across_install(tmp_path):
    (tmp_path / "task.yaml").write_text("name: example")
    clean = capsule_source_digest(tmp_path)
    assert clean == capsule_source_digest(tmp_path, version=1)
    for name in ("build/lib/code.py", "src/task.egg-info/PKG-INFO", "dist/test.whl"):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("generated")
    assert capsule_source_digest(tmp_path) == clean
    assert capsule_source_digest(tmp_path, version=1) != clean
    (tmp_path / "task.yaml").write_text("name: changed")
    assert capsule_source_digest(tmp_path) != clean


def test_portable_snapshot_uses_selected_source_and_checks_task(tmp_path):
    task = tmp_path / "task"
    task.mkdir()
    _write_task(task)
    framework = tmp_path / "framework"
    (framework / "biomarl").mkdir(parents=True)
    (framework / "pyproject.toml").write_text('[project]\nversion="0.5.1"\n')
    source = framework / "biomarl/workspace.py"
    source.write_text("BIOMARL_CAPABILITIES = frozenset({'reward-provider-api-v1', 'other'})")
    output = task / "framework.lock.json"
    record = snapshot_framework(framework, output_path=output, portable=True)
    assert record["framework"]["version"] == "0.5.1"
    assert record["capabilities"] == ["other", "reward-provider-api-v1"]
    assert record["framework"]["head_commit"] is None
    assert record == snapshot_framework(framework, output_path=output, portable=True)
    source.write_text("BIOMARL_CAPABILITIES = frozenset({'other'})")
    with pytest.raises(ValueError, match="reward-provider-api-v1"):
        snapshot_framework(framework, output_path=output, portable=True)
    assert json.loads(output.read_text()) == record
