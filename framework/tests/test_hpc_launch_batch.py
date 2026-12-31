# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import hashlib
import json
import shlex
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import hpc_launch_batch as launcher


class _FakeProcess:
    def __init__(self, poll_values: list[int | None] | None = None) -> None:
        self._poll_values = list(poll_values or [None])
        self._last_poll: int | None = None
        self.terminated = False
        self.killed = False

    def poll(self) -> int | None:
        if self._poll_values:
            self._last_poll = self._poll_values.pop(0)
        return self._last_poll

    def terminate(self) -> None:
        self.terminated = True
        self._last_poll = -15

    def kill(self) -> None:
        self.killed = True
        self._last_poll = -9

    def wait(self, timeout: float | None = None) -> int | None:
        return self._last_poll


def _valid_command(*extra: str) -> str:
    base = (
        "uv run python scripts/runner.py --multirun "
        "hydra/launcher=submitit_biomarl "
        "compute=slurm compute.device=gpu compute.num_envs=16 "
        "logging=off run.steps=4"
    )
    if not extra:
        return base
    return " ".join([base, *extra])


def _write_request(tmp_path: Path, entries: list[dict[str, object]]) -> Path:
    request_path = tmp_path / "launch_request.json"
    request_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "experiment_slug": "population_ratio",
                "wave_label": "w8",
                "batch_id": "population_ratio_w8_20260319a",
                "entries": entries,
            }
        ),
        encoding="utf-8",
    )
    return request_path


def _write_workspace_request(tmp_path: Path) -> Path:
    request_path = tmp_path / "workspace_launch_request.json"
    request_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "experiment_slug": "core_0d_minimal",
                "wave_label": "isolated",
                "batch_id": "same-human-label",
                "workspace": {
                    "workspace_id": "core-task-ab12",
                    "task_root": "/remote/workspaces/core-task-ab12/task",
                    "environment_root": (
                        "/remote/workspaces/core-task-ab12/task/"
                        ".biomarl-workspace/.venv"
                    ),
                    "output_root": "/remote/workspaces/core-task-ab12/task/runs",
                },
                "entries": [
                    {
                        "config_id": "core",
                        "run_command": (
                            "biomarl-train --multirun hydra/launcher=submitit_biomarl "
                            "compute=slurm compute.profile=cpu compute.device=cpu "
                            "compute.num_envs=1 logging=off run.steps=1 "
                            "experiment=core_0d_minimal"
                        ),
                        "expected_run_count": 1,
                        "preferred_gpu_type": "cpu",
                        "allow_queue_if_full": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return request_path


def _write_capsule_request(
    tmp_path: Path, *, suffix: str = "a"
) -> tuple[Path, launcher.RemoteRootPolicy]:
    capsule_store = tmp_path / "capsules"
    environment_store = tmp_path / "environments"
    output_store = tmp_path / "outputs"
    root = capsule_store / f"task-{suffix}"
    config = root / "variants" / "v1" / "resolved_runner.yaml"
    config.parent.mkdir(parents=True)
    config.write_text("run:\n  seed: 0\n", encoding="utf-8")
    config_digest = "sha256:" + hashlib.sha256(config.read_bytes()).hexdigest()
    relative = config.relative_to(root).as_posix()
    aggregate = hashlib.sha256()
    aggregate.update(relative.encode("utf-8"))
    aggregate.update(b"\0")
    aggregate.update(config_digest.encode("ascii"))
    aggregate.update(b"\n")
    manifest = root / "variants" / "v1" / "capsule.json"
    manifest.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "bundle_digest": f"sha256:{aggregate.hexdigest()}",
                "inventory": [
                    {
                        "path": relative,
                        "digest": config_digest,
                        "size": config.stat().st_size,
                    }
                ],
                "config": {"path": relative, "digest": config_digest},
                "environment": {"id": f"env-{suffix}"},
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    manifest_digest = "sha256:" + hashlib.sha256(manifest.read_bytes()).hexdigest()
    environment = environment_store / f"env-{suffix}"
    worker = environment / "bin" / "biomarl-train"
    worker.parent.mkdir(parents=True)
    worker.write_text("#!/bin/sh\n", encoding="utf-8")
    worker.chmod(0o755)
    output = output_store / f"task-{suffix}"
    request_path = tmp_path / f"capsule_launch_request_{suffix}.json"
    request_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "experiment_slug": f"task-{suffix}",
                "wave_label": "isolated",
                "batch_id": f"capsule-{suffix}",
                "entries": [
                    {
                        "config_id": f"config-{suffix}",
                        "variant_id": f"variant-{suffix}",
                        "capsule": {
                            "root": str(root),
                            "manifest_path": manifest.relative_to(root).as_posix(),
                            "manifest_digest": manifest_digest,
                            "config_path": relative,
                            "config_digest": config_digest,
                            "environment_root": str(environment),
                            "environment_id": f"env-{suffix}",
                            "output_root": str(output),
                        },
                        "hydra_overrides": ["run.seed=0,1"],
                        "expected_run_count": 2,
                        "preferred_gpu_type": "cpu",
                        "allow_queue_if_full": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return request_path, launcher.RemoteRootPolicy(
        capsule_roots=(str(capsule_store),),
        environment_roots=(str(environment_store),),
        output_roots=(str(output_store),),
    )


def _bind_request_workspace(path: Path, *, workspace_id: str = "task-workspace") -> None:
    document = json.loads(path.read_text(encoding="utf-8"))
    document["experiment_slug"] = "task"
    document["workspace"] = {
        "workspace_id": workspace_id,
        "task_root": "/remote/workspaces/task",
        "local_task_root": "/local/tasks/task",
        "environment_root": "/remote/environments/task",
        "environment_id": "env-task",
        "output_root": "/remote/workspaces/task/runs",
    }
    document["variant_ids"] = [document["entries"][0]["variant_id"]]
    document["fingerprints"] = {"task": "sha256:task"}
    path.write_text(json.dumps(document), encoding="utf-8")


def test_compose_launch_requests_batches_same_workspace_variants(tmp_path: Path) -> None:
    first_path, _ = _write_capsule_request(tmp_path, suffix="a")
    second_path, _ = _write_capsule_request(tmp_path, suffix="b")
    _bind_request_workspace(first_path)
    _bind_request_workspace(second_path)

    request = launcher.compose_launch_requests(
        [first_path, second_path],
        batch_id="paired-algorithms",
    )

    assert request.batch_id == "paired-algorithms"
    assert request.workspace is not None
    assert request.workspace.workspace_id == "task-workspace"
    assert [entry.config_id for entry in request.entries] == ["config-a", "config-b"]
    assert request.variant_ids == ("variant-a", "variant-b")
    assert sum(entry.expected_run_count for entry in request.entries) == 4


def test_compose_launch_requests_supports_cross_workspace_batch(tmp_path: Path) -> None:
    first_path, _ = _write_capsule_request(tmp_path, suffix="a")
    second_path, _ = _write_capsule_request(tmp_path, suffix="b")
    _bind_request_workspace(first_path, workspace_id="task-a")
    _bind_request_workspace(second_path, workspace_id="task-b")

    request = launcher.compose_launch_requests(
        [first_path, second_path],
        batch_id="cross-task-wave",
    )

    assert request.workspace is None
    assert {workspace.workspace_id for workspace in request.workspaces} == {
        "task-a",
        "task-b",
    }
    assert [entry.workspace_id for entry in request.entries] == ["task-a", "task-b"]


def test_packaged_controller_starts_outside_source_checkout(tmp_path: Path) -> None:
    completed = subprocess.run(
        [sys.executable, "-m", "biomarl.hpc_launch_batch", "--help"],
        cwd=tmp_path,
        check=False,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0
    assert "prepare-submit" in completed.stdout


def test_compose_request_cli_writes_one_multi_entry_request(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    first_path, _ = _write_capsule_request(tmp_path, suffix="a")
    second_path, _ = _write_capsule_request(tmp_path, suffix="b")
    _bind_request_workspace(first_path)
    _bind_request_workspace(second_path)
    output = tmp_path / "batch" / "launch_request.json"

    exit_code = launcher.main(
        [
            "compose-request",
            "--request",
            str(first_path),
            "--request",
            str(second_path),
            "--output",
            str(output),
            "--batch-id",
            "paired-algorithms",
        ]
    )

    summary = json.loads(capsys.readouterr().out)
    document = json.loads(output.read_text(encoding="utf-8"))
    assert exit_code == 0
    assert summary["entry_count"] == 2
    assert summary["expected_run_count"] == 4
    assert len(document["entries"]) == 2


def test_submit_batch_writes_registry_from_single_transport_call(tmp_path: Path, monkeypatch) -> None:
    request_path = _write_request(
        tmp_path,
        [
            {
                "config_id": "cfg_a",
                "run_command": _valid_command("run.seed=0"),
                "expected_run_count": 1,
                "preferred_gpu_type": "nvidia_h200",
                "allow_queue_if_full": True,
            }
        ],
    )
    registry_path = tmp_path / "run_registry.json"
    monkeypatch.setattr(
        launcher,
        "_read_local_config",
        lambda key, config_path=None: {
            "hpc.ssh_host": "researcher@login.example.edu",
            "hpc.repo_dir": "/home/researcher/src/biomarl",
            "hpc.uv_bin": "/home/researcher/.local/bin/uv",
        }[key],
    )

    calls: list[tuple[str, str, str, str]] = []

    def fake_transport(
        request: launcher.LaunchRequest,
        host: str,
        remote_repo: str,
        uv_bin: str,
    ) -> dict[str, object]:
        calls.append((request.batch_id, host, remote_repo, uv_bin))
        return {
            "schema_version": 1,
            "batch_id": request.batch_id,
            "experiment_slug": request.experiment_slug,
            "wave_label": request.wave_label,
            "entries": [
                {
                    "config_id": request.entries[0].config_id,
                    "run_command": request.entries[0].run_command,
                    "expected_run_count": 1,
                    "preferred_gpu_type": request.entries[0].preferred_gpu_type,
                    "allow_queue_if_full": True,
                    "ts": "20260319_123456789",
                    "log_path": "/home/researcher/src/biomarl/logs/runner.20260319_123456789.log",
                    "selected_gpu_type": "nvidia_h200",
                    "launch_status": "launched",
                    "runs": [{"idx": 0, "status": "unknown"}],
                }
            ],
        }

    registry = launcher.submit_batch(request_path, registry_path, transport=fake_transport)

    assert len(calls) == 1
    assert registry["batch_id"] == "population_ratio_w8_20260319a"
    assert json.loads(registry_path.read_text(encoding="utf-8")) == registry


def test_workspace_launch_routes_every_mutable_path_to_task_root(tmp_path: Path) -> None:
    request = launcher.load_launch_request(_write_workspace_request(tmp_path))
    launches: list[tuple[list[str], str, str, Path]] = []

    def fake_launch(tokens: list[str], execution_root: str, ts: str, log_path: Path) -> None:
        launches.append((tokens, execution_root, ts, log_path))

    registry = launcher.build_registry_for_remote_submit(
        request,
        remote_repo="/remote/workspaces/core-task-ab12/biomarl",
        uv_bin="/home/researcher/.local/bin/uv",
        timestamp_factory=lambda: "20260807_120000000",
        launch_runner=fake_launch,
        submission_id="submissionabcdef",
    )

    entry = registry["entries"][0]
    assert entry["ts"] == "core-task-ab12-submissionab-20260807_120000000"
    assert entry["log_path"] == (
        "/remote/workspaces/core-task-ab12/task/runs/logs/"
        "runner.core-task-ab12-submissionab-20260807_120000000.log"
    )
    assert entry["selected_project_env"] == (
        "/remote/workspaces/core-task-ab12/task/.biomarl-workspace/.venv"
    )
    assert launches[0][0][0] == (
        "/remote/workspaces/core-task-ab12/task/.biomarl-workspace/.venv/"
        "bin/biomarl-train"
    )
    assert launches[0][1] == "/remote/workspaces/core-task-ab12/task"
    assert registry["workspace"]["output_root"].endswith("/task/runs")
    assert registry["submission_id"] == "submissionabcdef"


def test_workspace_launch_preserves_config_argv_for_native_hydra(tmp_path: Path) -> None:
    request = launcher.load_launch_request(_write_workspace_request(tmp_path))
    assert request.workspace is not None
    tokens = launcher._build_remote_runner_tokens(  # type: ignore[attr-defined]
        "biomarl-train --multirun --config-path variants/v1 --config-name resolved_runner",
        remote_repo="/remote/workspaces/core-task-ab12/biomarl",
        uv_bin="uv",
        selected_gpu_type=None,
        workspace=request.workspace,
    )
    assert "--config-path" in tokens
    assert "--config-name" in tokens
    assert "runner_config_file=" not in " ".join(tokens)


def test_prepared_submissions_receive_distinct_transport_ids(tmp_path: Path) -> None:
    request = launcher.load_launch_request(_write_workspace_request(tmp_path))
    first = launcher.build_prepared_submission(
        request,
        host="researcher@login.example.edu",
        remote_repo="/remote/workspaces/core-task-ab12/biomarl",
        uv_bin="/home/researcher/.local/bin/uv",
    )
    second = launcher.build_prepared_submission(
        request,
        host="researcher@login.example.edu",
        remote_repo="/remote/workspaces/core-task-ab12/biomarl",
        uv_bin="/home/researcher/.local/bin/uv",
    )
    assert first["_submission"]["submission_id"] != second["_submission"]["submission_id"]
    assert first["_submission"]["remote_submit_command"] == (
        "/remote/workspaces/core-task-ab12/biomarl/.venv/bin/python "
        "/remote/workspaces/core-task-ab12/biomarl/scripts/hpc_launch_batch.py "
        "remote-submit --remote-repo /remote/workspaces/core-task-ab12/biomarl "
        "--uv-bin /home/researcher/.local/bin/uv"
    )


def test_typed_capsule_is_verified_and_launched_through_native_hydra(tmp_path: Path) -> None:
    request_path, policy = _write_capsule_request(tmp_path)
    request = launcher.load_launch_request(request_path)
    launches: list[tuple[list[str], str, str, Path]] = []

    def fake_launch(tokens: list[str], root: str, ts: str, log_path: Path) -> None:
        launches.append((tokens, root, ts, log_path))

    registry = launcher.build_registry_for_remote_submit(
        request,
        remote_repo="/deployment/biomarl",
        uv_bin="/deployment/uv",
        timestamp_factory=lambda: "20260810_120000000",
        launch_runner=fake_launch,
        root_policy=policy,
        submission_id="typedsubmit",
    )

    entry = registry["entries"][0]
    capsule = request.entries[0].capsule
    assert capsule is not None
    assert entry["launch_status"] == "launched"
    assert entry["capsule"]["manifest_digest"] == capsule.manifest_digest
    assert entry["capsule"]["config_digest"] == capsule.config_digest
    assert launches[0][0][0] == f"{capsule.environment_root}/bin/biomarl-train"
    assert launches[0][0][1:6] == [
        "--multirun",
        "--config-path",
        str((Path(capsule.root) / capsule.config_path).parent),
        "--config-name",
        "resolved_runner",
    ]
    assert "run.seed=0,1" in launches[0][0]
    assert launches[0][1] == capsule.root
    assert registry["workspace"]["output_root"] == capsule.output_root


def test_typed_cpu_capsule_adds_physical_core_hint_for_multiple_cpus(tmp_path: Path) -> None:
    request_path, _ = _write_capsule_request(tmp_path)
    raw = json.loads(request_path.read_text(encoding="utf-8"))
    raw["entries"][0]["hydra_overrides"].append("hydra.launcher.cpus_per_task=4")
    request_path.write_text(json.dumps(raw), encoding="utf-8")
    entry = launcher.load_launch_request(request_path).entries[0]

    tokens = launcher._build_remote_runner_tokens(  # type: ignore[attr-defined]
        None,
        remote_repo="/deployment/biomarl",
        uv_bin="/deployment/uv",
        selected_gpu_type=None,
        entry=entry,
    )

    assert "+hydra.launcher.additional_parameters.hint=nomultithread" in tokens


def test_typed_capsule_allows_slurm_node_exclusion(tmp_path: Path) -> None:
    request_path, _ = _write_capsule_request(tmp_path)
    raw = json.loads(request_path.read_text(encoding="utf-8"))
    exclude = "+hydra.launcher.additional_parameters.exclude=hpc-93-36"
    raw["entries"][0]["hydra_overrides"].append(exclude)
    request_path.write_text(json.dumps(raw), encoding="utf-8")
    entry = launcher.load_launch_request(request_path).entries[0]

    tokens = launcher._build_remote_runner_tokens(  # type: ignore[attr-defined]
        None,
        remote_repo="/deployment/biomarl",
        uv_bin="/deployment/uv",
        selected_gpu_type="p100",
        entry=entry,
    )

    assert exclude in tokens


def test_typed_capsule_rejects_executables_and_paths_outside_policy(tmp_path: Path) -> None:
    request_path, policy = _write_capsule_request(tmp_path)
    raw = json.loads(request_path.read_text(encoding="utf-8"))
    raw["entries"][0]["run_command"] = "python arbitrary.py"
    request_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="may not select a `run_command`"):
        launcher.load_launch_request(request_path)

    request_path, policy = _write_capsule_request(tmp_path, suffix="b")
    raw = json.loads(request_path.read_text(encoding="utf-8"))
    raw["entries"][0]["hydra_overrides"] = [
        "hydra.launcher.setup=[python arbitrary.py]"
    ]
    request_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="controller-owned Hydra key"):
        launcher.load_launch_request(request_path)

    request_path, policy = _write_capsule_request(tmp_path, suffix="c")
    request = launcher.load_launch_request(request_path)
    outside_policy = launcher.RemoteRootPolicy(
        capsule_roots=(str(tmp_path / "different-capsules"),),
        environment_roots=policy.environment_roots,
        output_roots=policy.output_roots,
    )
    with pytest.raises(ValueError, match="outside the controller's configured roots"):
        launcher.validate_capsule_roots(request, root_policy=outside_policy)


def test_fixed_controller_prefix_is_independent_of_capsule_root(tmp_path: Path) -> None:
    first_path, _ = _write_capsule_request(tmp_path, suffix="first")
    second_path, _ = _write_capsule_request(tmp_path, suffix="second")
    first = launcher.build_prepared_submission(
        launcher.load_launch_request(first_path),
        host="researcher@login.example.edu",
        remote_repo="/deployment/biomarl",
        uv_bin="/deployment/uv",
    )
    second = launcher.build_prepared_submission(
        launcher.load_launch_request(second_path),
        host="researcher@login.example.edu",
        remote_repo="/deployment/biomarl",
        uv_bin="/deployment/uv",
    )
    assert first["_submission"]["remote_controller_argv"] == second["_submission"][
        "remote_controller_argv"
    ]
    assert "capsules" not in " ".join(first["_submission"]["remote_controller_argv"])


def test_prepare_submit_writes_prepared_payload_and_ssh_command(tmp_path: Path, monkeypatch) -> None:
    request_path = _write_request(
        tmp_path,
        [
            {
                "config_id": "cfg_a",
                "run_command": _valid_command("run.seed=0"),
                "expected_run_count": 1,
                "preferred_gpu_type": "nvidia_h200",
                "allow_queue_if_full": True,
            }
        ],
    )
    prepared_path = tmp_path / "prepared_submit.json"
    monkeypatch.setattr(
        launcher,
        "_read_local_config",
        lambda key, config_path=None: {
            "hpc.ssh_host": "researcher@login.example.edu",
            "hpc.repo_dir": "~/src/biomarl",
            "hpc.uv_bin": "/home/researcher/.local/bin/uv",
        }[key],
    )

    prepared = launcher.prepare_submit(request_path, prepared_path)

    submission = prepared["_submission"]
    assert submission["host"] == "researcher@login.example.edu"
    assert submission["remote_repo"] == "~/src/biomarl"
    assert submission["uv_bin"] == "/home/researcher/.local/bin/uv"
    assert submission["remote_submit_command"] == (
        "/home/researcher/src/biomarl/.venv/bin/python "
        "/home/researcher/src/biomarl/scripts/hpc_launch_batch.py remote-submit "
        "--remote-repo /home/researcher/src/biomarl "
        "--uv-bin /home/researcher/.local/bin/uv"
    )
    assert submission["ssh_submit_command"] == (
        "ssh researcher@login.example.edu /home/researcher/src/biomarl/.venv/bin/python "
        "/home/researcher/src/biomarl/scripts/hpc_launch_batch.py remote-submit "
        "--remote-repo /home/researcher/src/biomarl "
        "--uv-bin /home/researcher/.local/bin/uv"
    )
    assert submission["ssh_submit_prefix_rule"] == [
        "ssh",
        "researcher@login.example.edu",
        "/home/researcher/src/biomarl/.venv/bin/python",
        "/home/researcher/src/biomarl/scripts/hpc_launch_batch.py",
        "remote-submit",
        "--remote-repo",
        "/home/researcher/src/biomarl",
        "--uv-bin",
        "/home/researcher/.local/bin/uv",
    ]
    assert prepared_path.exists()
    assert json.loads(prepared_path.read_text(encoding="utf-8")) == prepared


def test_prepare_submit_can_resolve_an_explicit_snapshot_config(
    tmp_path: Path,
    monkeypatch,
) -> None:
    request_path = _write_request(
        tmp_path,
        [
            {
                "config_id": "cfg_a",
                "run_command": _valid_command("run.seed=0"),
                "expected_run_count": 1,
                "preferred_gpu_type": "nvidia_h200",
                "allow_queue_if_full": True,
            }
        ],
    )
    prepared_path = tmp_path / "prepared_submit.json"
    snapshot_config = tmp_path / "snapshot_config.yaml"
    seen: list[Path | None] = []

    def fake_read(key, config_path=None):
        seen.append(config_path)
        return {
            "hpc.ssh_host": "researcher@login.example.edu",
            "hpc.repo_dir": "/cluster/projects/example/biomarl_snapshot",
            "hpc.uv_bin": "/home/researcher/.local/bin/uv",
        }[key]

    monkeypatch.setattr(launcher, "_read_local_config", fake_read)
    prepared = launcher.prepare_submit(
        request_path,
        prepared_path,
        local_config_path=snapshot_config,
    )

    assert seen == [snapshot_config, snapshot_config, snapshot_config, snapshot_config]
    assert prepared["_submission"]["remote_repo"] == (
        "/cluster/projects/example/biomarl_snapshot"
    )


def test_remote_submit_builds_registry_with_distinct_ts_and_queue_anyway(tmp_path: Path) -> None:
    request_path = _write_request(
        tmp_path,
        [
            {
                "config_id": "cfg_a",
                "run_command": _valid_command("run.seed=0"),
                "expected_run_count": 1,
                "preferred_gpu_type": "nvidia_h200",
                "allow_queue_if_full": True,
            },
            {
                "config_id": "cfg_b",
                "run_command": _valid_command("run.seed=1,2"),
                "expected_run_count": 2,
                "preferred_gpu_type": "nvidia_h200",
                "allow_queue_if_full": True,
            },
            {
                "config_id": "cfg_c",
                "run_command": _valid_command("run.seed=3"),
                "expected_run_count": 1,
                "preferred_gpu_type": "nvidia_h200",
                "allow_queue_if_full": True,
            },
        ],
    )
    request = launcher.load_launch_request(request_path)
    ts_iter = iter(
        [
            "20260319_123456789",
            "20260319_123456790",
            "20260319_123456791",
        ]
    )
    probe_output = """
By type
Type Total Allocated Free
nvidia_h200 32 32 0
"""
    launches: list[tuple[list[str], str, str, Path]] = []

    def fake_launch(tokens: list[str], remote_repo: str, ts: str, log_path: Path) -> None:
        launches.append((tokens, remote_repo, ts, log_path))

    registry = launcher.build_registry_for_remote_submit(
        request,
        remote_repo="/home/researcher/src/biomarl",
        uv_bin="/home/researcher/.local/bin/uv",
        timestamp_factory=lambda: next(ts_iter),
        gpu_probe=lambda: probe_output,
        launch_runner=fake_launch,
    )

    assert [entry["ts"] for entry in registry["entries"]] == [
        "20260319_123456789",
        "20260319_123456790",
        "20260319_123456791",
    ]
    assert all(entry["selected_gpu_type"] == "nvidia_h200" for entry in registry["entries"])
    assert all(entry["selected_cuda_extra"] == "cuda13" for entry in registry["entries"])
    assert all(
        entry["selected_project_env"] == "/home/researcher/src/biomarl/.venv-cuda13"
        for entry in registry["entries"]
    )
    assert all(entry["launch_status"] == "launched" for entry in registry["entries"])
    assert registry["entries"][1]["runs"] == [
        {"idx": 0, "status": "unknown"},
        {"idx": 1, "status": "unknown"},
    ]
    assert len(launches) == 3
    assert launches[0][1] == "/home/researcher/src/biomarl"
    assert launches[0][2] == "20260319_123456789"
    assert launches[0][0][0] == (
        "/home/researcher/src/biomarl/.venv-cuda13/bin/biomarl-train"
    )
    assert "hydra.launcher.additional_parameters.gres=gpu:nvidia_h200:1" in launches[0][0]
    assert "hydra.launcher.gpus_per_node=null" in launches[0][0]


def test_remote_submit_catches_probe_failures_per_entry(tmp_path: Path) -> None:
    request_path = _write_request(
        tmp_path,
        [
            {
                "config_id": "cfg_a",
                "run_command": _valid_command("run.seed=0"),
                "expected_run_count": 1,
                "preferred_gpu_type": "nvidia_h200",
                "allow_queue_if_full": True,
            },
            {
                "config_id": "cfg_b",
                "run_command": _valid_command("run.seed=1"),
                "expected_run_count": 1,
                "preferred_gpu_type": "nvidia_h200",
                "allow_queue_if_full": True,
            },
        ],
    )
    request = launcher.load_launch_request(request_path)
    launches: list[tuple[list[str], str, str, Path]] = []
    probe_calls = {"count": 0}

    def fake_probe() -> str:
        probe_calls["count"] += 1
        if probe_calls["count"] == 1:
            raise RuntimeError("probe unavailable")
        return """
By type
Type Total Allocated Free
nvidia_h200 32 32 0
"""

    def fake_launch(tokens: list[str], remote_repo: str, ts: str, log_path: Path) -> None:
        launches.append((tokens, remote_repo, ts, log_path))

    registry = launcher.build_registry_for_remote_submit(
        request,
        remote_repo="/home/researcher/src/biomarl",
        uv_bin="/home/researcher/.local/bin/uv",
        timestamp_factory=iter(["20260319_123456789", "20260319_123456790"]).__next__,
        gpu_probe=fake_probe,
        launch_runner=fake_launch,
    )

    assert len(launches) == 1
    assert registry["entries"][0]["launch_status"] == "failed"
    assert registry["entries"][0]["error"] == "probe unavailable"
    assert registry["entries"][1]["launch_status"] == "launched"


def test_remote_submit_reuses_gpu_probe_results_across_batch(tmp_path: Path) -> None:
    request_path = _write_request(
        tmp_path,
        [
            {
                "config_id": "cfg_a",
                "run_command": _valid_command("run.seed=0"),
                "expected_run_count": 1,
                "preferred_gpu_type": "nvidia_h200",
                "allow_queue_if_full": True,
            },
            {
                "config_id": "cfg_b",
                "run_command": _valid_command("run.seed=1"),
                "expected_run_count": 1,
                "preferred_gpu_type": "nvidia_h200",
                "allow_queue_if_full": True,
            },
        ],
    )
    request = launcher.load_launch_request(request_path)
    launches: list[tuple[list[str], str, str, Path]] = []
    probe_calls = {"count": 0}

    def fake_probe() -> str:
        probe_calls["count"] += 1
        return """
By type
Type Total Allocated Free
nvidia_h200 32 32 0
"""

    def fake_launch(tokens: list[str], remote_repo: str, ts: str, log_path: Path) -> None:
        launches.append((tokens, remote_repo, ts, log_path))

    registry = launcher.build_registry_for_remote_submit(
        request,
        remote_repo="/home/researcher/src/biomarl",
        uv_bin="/home/researcher/.local/bin/uv",
        timestamp_factory=iter(["20260319_123456789", "20260319_123456790"]).__next__,
        gpu_probe=fake_probe,
        launch_runner=fake_launch,
    )

    assert probe_calls["count"] == 1
    assert len(launches) == 2
    assert [entry["launch_status"] for entry in registry["entries"]] == ["launched", "launched"]


def test_load_launch_request_rejects_invalid_command_before_submission(tmp_path: Path) -> None:
    request_path = _write_request(
        tmp_path,
        [
            {
                "config_id": "cfg_bad",
                "run_command": "uv run python scripts/runner.py logging=off",
                "expected_run_count": 1,
                "preferred_gpu_type": "nvidia_h200",
                "allow_queue_if_full": True,
            }
        ],
    )

    try:
        launcher.load_launch_request(request_path)
    except ValueError as exc:
        message = str(exc)
    else:  # pragma: no cover - defensive guard
        raise AssertionError("Expected invalid launch request to raise ValueError")

    assert "failed prevalidation" in message
    assert "--multirun" in message


def test_remote_submit_skips_gpu_probe_for_generic_entries(tmp_path: Path) -> None:
    request_path = _write_request(
        tmp_path,
        [
            {
                "config_id": "cfg_generic",
                "run_command": _valid_command("run.seed=0"),
                "expected_run_count": 1,
                "preferred_gpu_type": "generic",
                "allow_queue_if_full": True,
            }
        ],
    )
    request = launcher.load_launch_request(request_path)

    def fail_probe() -> str:
        raise AssertionError("generic entries should not call the GPU probe")

    registry = launcher.build_registry_for_remote_submit(
        request,
        remote_repo="/home/researcher/src/biomarl",
        uv_bin="/home/researcher/.local/bin/uv",
        timestamp_factory=lambda: "20260319_123456789",
        gpu_probe=fail_probe,
        launch_runner=lambda *_args: None,
    )

    assert registry["entries"][0]["selected_gpu_type"] == "generic"
    assert registry["entries"][0]["selected_cuda_extra"] is None
    assert registry["entries"][0]["selected_project_env"] == "/home/researcher/src/biomarl/.venv"
    assert registry["entries"][0]["launch_status"] == "launched"


def test_selected_env_metadata_maps_cluster_gpu_types() -> None:
    cuda12_extra, cuda12_env = launcher._selected_env_metadata(  # type: ignore[attr-defined]
        remote_repo="/home/researcher/src/biomarl",
        selected_gpu_type="p100",
    )
    h100_extra, h100_env = launcher._selected_env_metadata(  # type: ignore[attr-defined]
        remote_repo="/home/researcher/src/biomarl",
        selected_gpu_type="h100",
    )
    cuda13_extra, cuda13_env = launcher._selected_env_metadata(  # type: ignore[attr-defined]
        remote_repo="/home/researcher/src/biomarl",
        selected_gpu_type="nvidia_h200",
    )

    assert cuda12_extra == "cuda12"
    assert cuda12_env == "/home/researcher/src/biomarl/.venv-cuda12"
    assert h100_extra == "cuda13"
    assert h100_env == "/home/researcher/src/biomarl/.venv-cuda13"
    assert cuda13_extra == "cuda13"
    assert cuda13_env == "/home/researcher/src/biomarl/.venv-cuda13"


def test_launch_remote_entry_invokes_native_hydra_argv_directly(tmp_path: Path, monkeypatch) -> None:
    remote_repo = tmp_path / "remote_repo"
    (remote_repo / "logs").mkdir(parents=True)
    captured: dict[str, object] = {}

    def fake_popen(args, **kwargs):
        captured["args"] = args
        captured["kwargs"] = kwargs
        return SimpleNamespace(poll=lambda: 0)

    monkeypatch.setattr(launcher.subprocess, "Popen", fake_popen)

    launcher._launch_remote_entry(  # type: ignore[attr-defined]
        ["uv", "run", "python", "scripts/runner.py"],
        remote_repo=str(remote_repo),
        ts="20260319_123456789",
        log_path=remote_repo / "logs" / "runner.20260319_123456789.log",
        selected_gpu_type="nvidia_l40s",
    )

    assert captured["args"] == ["uv", "run", "python", "scripts/runner.py"]


def test_remote_submit_marks_entry_failed_when_runner_exits_before_sweep_dir(tmp_path: Path) -> None:
    request_path = _write_request(
        tmp_path,
        [
            {
                "config_id": "cfg_early_exit",
                "run_command": _valid_command("run.seed=0"),
                "expected_run_count": 1,
                "preferred_gpu_type": "cpu",
                "allow_queue_if_full": True,
            }
        ],
    )
    request = launcher.load_launch_request(request_path)
    remote_repo = tmp_path / "remote_repo"
    (remote_repo / "logs").mkdir(parents=True)

    def fake_launch(tokens: list[str], repo: str, ts: str, log_path: Path) -> _FakeProcess:
        log_path.write_text("HYDRA_SWEEP_TS=20260319_123456789\n", encoding="utf-8")
        return _FakeProcess([1])

    registry = launcher.build_registry_for_remote_submit(
        request,
        remote_repo=str(remote_repo),
        uv_bin="/home/researcher/.local/bin/uv",
        timestamp_factory=lambda: "20260319_123456789",
        gpu_probe=lambda: "",
        launch_runner=fake_launch,
    )

    entry = registry["entries"][0]
    assert entry["launch_status"] == "failed"
    assert "runner exited before emitting the Submitit handoff marker" in entry["error"]
    assert "HYDRA_SWEEP_TS=20260319_123456789" in entry["error"]


def test_remote_submit_waits_for_handoff_marker_before_marking_launched(tmp_path: Path) -> None:
    request_path = _write_request(
        tmp_path,
        [
            {
                "config_id": "cfg_wait_for_ack",
                "run_command": _valid_command("run.seed=0"),
                "expected_run_count": 1,
                "preferred_gpu_type": "cpu",
                "allow_queue_if_full": True,
            }
        ],
    )
    request = launcher.load_launch_request(request_path)
    remote_repo = tmp_path / "remote_repo"
    (remote_repo / "logs").mkdir(parents=True)

    def fake_launch(tokens: list[str], repo: str, ts: str, log_path: Path) -> _FakeProcess:
        log_path.write_text(
            "HYDRA_SWEEP_TS=20260319_123456789\n"
            "[HYDRA] Submitit 'slurm' sweep output dir : /tmp/foo\n",
            encoding="utf-8",
        )
        return _FakeProcess([None])

    def fake_wait(process: _FakeProcess, repo: str, ts: str, log_path: Path) -> None:
        sweep_dir = Path(repo) / "multirun" / ts
        sweep_dir.mkdir(parents=True, exist_ok=True)
        launcher._wait_for_remote_launch_handoff(  # type: ignore[attr-defined]
            process,
            remote_repo=repo,
            ts=ts,
            log_path=log_path,
        )

    registry = launcher.build_registry_for_remote_submit(
        request,
        remote_repo=str(remote_repo),
        uv_bin="/home/researcher/.local/bin/uv",
        timestamp_factory=lambda: "20260319_123456789",
        gpu_probe=lambda: "",
        launch_runner=fake_launch,
        launch_waiter=fake_wait,
    )

    entry = registry["entries"][0]
    assert entry["launch_status"] == "launched"
    assert entry["ts"] == "20260319_123456789"


def test_wait_for_remote_launch_start_terminates_stalled_process(tmp_path: Path) -> None:
    remote_repo = tmp_path / "remote_repo"
    log_path = remote_repo / "logs" / "runner.20260319_123456789.log"
    log_path.parent.mkdir(parents=True)
    log_path.write_text("HYDRA_SWEEP_TS=20260319_123456789\n", encoding="utf-8")
    process = _FakeProcess([None, None, None])
    clock = iter([0.0, 0.05, 0.11])

    try:
        launcher._wait_for_remote_launch_start(  # type: ignore[attr-defined]
            process,
            remote_repo=str(remote_repo),
            ts="20260319_123456789",
            log_path=log_path,
            timeout_s=0.1,
            poll_interval_s=0.0,
            monotonic_fn=lambda: next(clock),
            sleep_fn=lambda _seconds: None,
        )
    except RuntimeError as exc:
        message = str(exc)
    else:  # pragma: no cover - defensive guard
        raise AssertionError("Expected stalled launch to raise RuntimeError")

    assert process.terminated is True
    assert "launch aborted" in message


def test_wait_for_remote_launch_handoff_returns_while_native_hydra_stays_alive(tmp_path: Path) -> None:
    remote_repo = tmp_path / "remote_repo"
    sweep_dir = remote_repo / "multirun" / "20260319_123456789"
    sweep_dir.mkdir(parents=True, exist_ok=True)
    log_path = remote_repo / "logs" / "runner.20260319_123456789.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(
        "HYDRA_SWEEP_TS=20260319_123456789\n"
        "[2026-03-19 20:56:54,849][HYDRA] Submitit 'slurm' sweep output dir : /tmp/foo\n",
        encoding="utf-8",
    )
    process = _FakeProcess([None])

    launcher._wait_for_remote_launch_handoff(  # type: ignore[attr-defined]
        process,
        remote_repo=str(remote_repo),
        ts="20260319_123456789",
        log_path=log_path,
    )

    assert process.terminated is False


def test_launch_remote_entry_sets_native_hydra_output_environment(tmp_path: Path, monkeypatch) -> None:
    remote_repo = tmp_path / "remote_repo"
    (remote_repo / "scripts").mkdir(parents=True)
    log_path = remote_repo / "logs" / "runner.20260319_123456789.log"
    runner_tokens = [
        "/home/researcher/.local/bin/uv",
        "run",
        "--directory",
        str(remote_repo),
        "python",
        "scripts/runner.py",
        "--multirun",
        "hydra/launcher=submitit_biomarl",
        "compute=slurm",
        "compute.device=gpu",
        "compute.num_envs=16",
        "logging=off",
        "run.steps=4",
    ]
    captured: dict[str, object] = {}

    class FakePopen:
        def __init__(self, cmd, **kwargs):
            captured["cmd"] = cmd
            captured["kwargs"] = kwargs

    monkeypatch.setattr(launcher.subprocess, "Popen", FakePopen)

    launcher._launch_remote_entry(
        runner_tokens,
        remote_repo=str(remote_repo),
        ts="20260319_123456789",
        log_path=log_path,
        selected_gpu_type="cpu",
    )

    assert captured["cmd"] == runner_tokens
    assert captured["kwargs"]["cwd"] == str(remote_repo)
    env = captured["kwargs"]["env"]
    assert env["HYDRA_SWEEP_TS"] == "20260319_123456789"
    assert env["HYDRA_SWEEP_DIR"] == f"{remote_repo}/multirun/20260319_123456789"
    assert env["HYDRA_RUN_DIR"] == f"{remote_repo}/outputs/20260319_123456789"


def test_run_remote_submit_over_ssh_normalizes_tilde_remote_repo_for_tokenized_ssh(monkeypatch) -> None:
    request = launcher.LaunchRequest(
        schema_version=1,
        experiment_slug="hpc_batch_smoke",
        wave_label="cpu_smoke",
        batch_id="batch",
        entries=(
            launcher.LaunchEntry(
                config_id="cfg",
                run_command=_valid_command("run.seed=0"),
                expected_run_count=1,
                preferred_gpu_type="cpu",
                allow_queue_if_full=True,
            ),
        ),
    )
    captured: dict[str, object] = {}

    def fake_run(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs
        return SimpleNamespace(returncode=0, stdout='{"schema_version":1,"batch_id":"batch","experiment_slug":"hpc_batch_smoke","wave_label":"cpu_smoke","entries":[]}', stderr="")

    monkeypatch.setattr(launcher.subprocess, "run", fake_run)

    launcher._run_remote_submit_over_ssh(  # type: ignore[attr-defined]
        request,
        host="researcher@login.example.edu",
        remote_repo="~/src/biomarl",
        uv_bin="/home/researcher/.local/bin/uv",
    )

    assert captured["cmd"] == [
        "ssh",
        "researcher@login.example.edu",
        "/home/researcher/src/biomarl/.venv/bin/python",
        "/home/researcher/src/biomarl/scripts/hpc_launch_batch.py",
        "remote-submit",
        "--remote-repo",
        "/home/researcher/src/biomarl",
        "--uv-bin",
        "/home/researcher/.local/bin/uv",
    ]


def test_load_prepared_submission_rebuilds_submission_metadata(tmp_path: Path) -> None:
    prepared_path = tmp_path / "prepared_submit.json"
    prepared_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "experiment_slug": "population_ratio",
                "wave_label": "w8",
                "batch_id": "population_ratio_w8_20260319a",
                "entries": [
                    {
                        "config_id": "cfg_a",
                        "run_command": _valid_command("run.seed=0"),
                        "expected_run_count": 1,
                        "preferred_gpu_type": "nvidia_h200",
                        "allow_queue_if_full": True,
                    }
                ],
                "_submission": {
                    "host": "researcher@login.example.edu",
                    "remote_repo": "~/src/biomarl",
                    "uv_bin": "/home/researcher/.local/bin/uv",
                    "submission_id": "submit123",
                },
            }
        ),
        encoding="utf-8",
    )

    prepared = launcher.load_prepared_submission(prepared_path)

    assert prepared["_submission"]["ssh_submit_command"] == (
        "ssh researcher@login.example.edu /home/researcher/src/biomarl/.venv/bin/python "
        "/home/researcher/src/biomarl/scripts/hpc_launch_batch.py remote-submit "
        "--remote-repo /home/researcher/src/biomarl --uv-bin /home/researcher/.local/bin/uv"
    )
    assert prepared["_submission"]["ssh_submit_prefix_rule"] == [
        "ssh",
        "researcher@login.example.edu",
        "/home/researcher/src/biomarl/.venv/bin/python",
        "/home/researcher/src/biomarl/scripts/hpc_launch_batch.py",
        "remote-submit",
        "--remote-repo",
        "/home/researcher/src/biomarl",
        "--uv-bin",
        "/home/researcher/.local/bin/uv",
    ]


def test_build_submit_transport_commands_use_remote_staging_without_local_redirection(tmp_path: Path) -> None:
    prepared_path = tmp_path / "prepared_submit.json"
    prepared_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "experiment_slug": "population_ratio",
                "wave_label": "w8",
                "batch_id": "population_ratio_w8_20260319a",
                "entries": [
                    {
                        "config_id": "cfg_a",
                        "run_command": _valid_command("run.seed=0"),
                        "expected_run_count": 1,
                        "preferred_gpu_type": "nvidia_h200",
                        "allow_queue_if_full": True,
                    }
                ],
                "_submission": {
                    "host": "researcher@login.example.edu",
                    "remote_repo": "~/src/biomarl",
                    "uv_bin": "/home/researcher/.local/bin/uv",
                    "submission_id": "submit123",
                },
            }
        ),
        encoding="utf-8",
    )
    registry_path = tmp_path / "run_registry.json"

    commands = launcher.build_submit_transport_commands(
        prepared_path=prepared_path,
        registry_path=registry_path,
    )

    assert len(commands) == 4
    assert commands[0].endswith(
        "scripts/hpc_launch_batch.py ensure-stage --protocol 1"
    )
    assert commands[1].startswith(f"scp {prepared_path} ")
    assert commands[2].startswith("ssh researcher@login.example.edu ")
    assert " remote-submit " in commands[2]
    assert " remote-submit --protocol 1 " in commands[2]
    assert " --request " in commands[2]
    assert " --registry " in commands[2]
    assert " --submission-id submit123" in commands[2]
    assert "<" not in commands[2]
    assert ">" not in commands[2]
    assert commands[3].endswith(f" {registry_path}")


def test_build_request_transport_commands_do_not_persist_prepared_payload(tmp_path: Path) -> None:
    request_path, policy = _write_capsule_request(tmp_path)
    local_config = tmp_path / "local_config.yaml"
    local_config.write_text(
        json.dumps(
            {
                "hpc": {
                    "ssh_host": "researcher@login.example.edu",
                    "repo_dir": "/deployment/biomarl",
                    "uv_bin": "/deployment/uv",
                    "capsule_roots": list(policy.capsule_roots),
                    "environment_roots": list(policy.environment_roots),
                    "output_roots": list(policy.output_roots),
                }
            }
        ),
        encoding="utf-8",
    )
    registry_path = tmp_path / "run_registry.json"

    commands = launcher.build_request_transport_commands(
        request_path=request_path,
        registry_path=registry_path,
        local_config_path=local_config,
    )

    assert len(commands) == 4
    assert commands[1].startswith(f"scp {request_path} ")
    assert "--protocol" not in commands[0]
    assert "--protocol" not in commands[2]
    assert not list(tmp_path.glob("*prepared*"))


def test_launch_payload_path_uses_declared_isolated_task_root(tmp_path: Path) -> None:
    local_task_root = tmp_path / "task-catalog" / "task-a"
    request = launcher.LaunchRequest(
        schema_version=1,
        experiment_slug="task-a",
        wave_label="screen",
        batch_id="variant-a",
        entries=(),
        workspace=launcher.LaunchWorkspace(
            workspace_id="task-a-local",
            task_root="/remote/tasks/task-a",
            local_task_root=str(local_task_root),
            environment_root="/remote/environments/task-a",
            output_root="/remote/tasks/task-a/runs",
        ),
        variant_ids=("variant-a",),
    )
    framework_request = (
        launcher.REPO_ROOT
        / "experiments"
        / "task-a"
        / "variants"
        / "variant-a"
        / "launch_request.json"
    )

    payload = launcher._local_launch_payload_path(
        request=request, request_path=framework_request
    )

    assert payload == (
        local_task_root / "variants" / "variant-a" / "launch_payload.pyz"
    ).resolve()


def test_launch_payload_path_rejects_framework_task_root() -> None:
    request = launcher.LaunchRequest(
        schema_version=1,
        experiment_slug="task-a",
        wave_label="screen",
        batch_id="variant-a",
        entries=(),
        workspace=launcher.LaunchWorkspace(
            workspace_id="task-a-local",
            task_root="/remote/tasks/task-a",
            local_task_root=str(launcher.REPO_ROOT / "experiments" / "task-a"),
            environment_root="/remote/environments/task-a",
            output_root="/remote/tasks/task-a/runs",
        ),
        variant_ids=("variant-a",),
    )

    with pytest.raises(ValueError, match="outside the BioMARL framework"):
        launcher._local_launch_payload_path(
            request=request,
            request_path=launcher.REPO_ROOT / "experiments" / "launch_request.json",
        )


def test_controller_protocol_mismatch_fails_before_staging() -> None:
    with pytest.raises(ValueError, match="Controller protocol mismatch"):
        launcher._cmd_ensure_stage(SimpleNamespace(protocol=0))  # type: ignore[attr-defined]


def test_submit_cli_fails_fast_with_safe_workflow_message(tmp_path: Path, capsys) -> None:
    request_path = tmp_path / "launch_request.json"
    registry_path = tmp_path / "run_registry.json"

    exit_code = launcher.main(
        [
            "submit",
            "--request",
            str(request_path),
            "--registry",
            str(registry_path),
        ]
    )

    captured = capsys.readouterr()

    assert exit_code == 2
    assert "disabled" in captured.err
    assert "print-submit-command" in captured.err


def test_enrich_registry_entry_from_probe_output_updates_completed_runs() -> None:
    entry = {
        "config_id": "cfg_a",
        "expected_run_count": 2,
        "runs": [{"idx": 0, "status": "unknown"}, {"idx": 1, "status": "unknown"}],
    }
    probe_output = "\n".join(
        [
            'RUN_SUMMARY idx=0 {"artifact_dir":"/tmp/art0","run_id":"artifact-0","seed":233,"status":"completed","wandb_run_dir":"/tmp/wandb/run-abc/files","wandb_run_id":"run-abc"}',
            'RUN_SUMMARY idx=1 {"artifact_dir":"/tmp/art1","run_id":"artifact-1","seed":334,"status":"completed","wandb_run_dir":"/tmp/wandb/run-def/files","wandb_run_id":"run-def"}',
        ]
    )

    enriched = launcher.enrich_registry_entry_from_probe_output(entry, probe_output)

    assert enriched["runs"] == [
        {
            "artifact_dir": "/tmp/art0",
            "idx": 0,
            "run_id": "artifact-0",
            "seed": 233,
            "status": "completed",
            "wandb_run_dir": "/tmp/wandb/run-abc/files",
            "wandb_run_id": "run-abc",
        },
        {
            "artifact_dir": "/tmp/art1",
            "idx": 1,
            "run_id": "artifact-1",
            "seed": 334,
            "status": "completed",
            "wandb_run_dir": "/tmp/wandb/run-def/files",
            "wandb_run_id": "run-def",
        },
    ]


def test_enrich_registry_entry_from_probe_output_keeps_unknown_runs_without_summaries() -> None:
    entry = {
        "config_id": "cfg_a",
        "expected_run_count": 2,
        "runs": [{"idx": 0, "status": "unknown"}],
    }

    enriched = launcher.enrich_registry_entry_from_probe_output(entry, "BM_OK idx=0 path=multirun/x/0/bm_runner.log")

    assert enriched["runs"] == [
        {"idx": 0, "status": "unknown"},
        {"idx": 1, "status": "unknown"},
    ]
