# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Proposal-model backends, including non-interactive ephemeral Codex."""

from __future__ import annotations

from collections import deque
import json
from pathlib import Path
import shutil
import time
from typing import Any, Iterable, Mapping, Protocol

from .artifacts import (
    ProposalRun,
    atomic_write_json,
    atomic_write_text,
    digest_path,
    ensure_beneath,
    generate_id,
)
from .protocol import (
    SandboxCapture,
    SandboxEnvironment,
    SandboxLaunchSpecV1,
    SandboxMount,
    SandboxResources,
)
from .responses import ProposalQuery, ProposalResponse
from .sandbox import SandboxBackend, validate_launch_spec


_WORKSPACE_EXCLUDED_NAMES = {
    ".git",
    ".venv",
    ".uv-cache",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "__pycache__",
    "htmlcov",
    "wandb",
    "outputs", "multirun", "runs", "checkpoints", "artifacts",
    ".codex", ".agents", "node_modules", ".tox", "build", "dist",
}


def _stage_task_workspace(run: ProposalRun, destination: Path) -> list[dict[str, Any]]:
    inventory = run.binding.variant_record.get("execution_bundle", {}).get("inventory", ())
    if not isinstance(inventory, list):
        inventory = []
    paths = {"task.yaml", "pyproject.toml"}
    paths.update(
        str(item["path"])
        for item in inventory
        if isinstance(item, Mapping) and item.get("path")
    )
    paths.update(
        {
            f"variants/{run.binding.variant_id}/variant.json",
            f"variants/{run.binding.variant_id}/resolved_runner.yaml",
        }
    )
    destination.mkdir(parents=True, exist_ok=False)
    records = []
    for relative_text in sorted(paths):
        relative = Path(relative_text)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"invalid task workspace input path: {relative}")
        raw_source = run.binding.task_root / relative
        if raw_source.is_symlink():
            raise ValueError(f"task workspace input may not be a symlink: {relative}")
        source = ensure_beneath(raw_source, run.binding.task_root, label="task workspace input")
        if not source.is_file():
            raise FileNotFoundError(source)
        expected = next(
            (
                item.get("digest")
                for item in inventory
                if isinstance(item, Mapping) and str(item.get("path")) == relative.as_posix()
            ),
            None,
        )
        observed = digest_path(source)
        if expected and observed != str(expected):
            raise ValueError(f"task workspace input digest mismatch: {relative}")
        target = destination / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        records.append({"path": relative.as_posix(), "digest": observed})
    return records


def _stage_full_workspace(
    run: ProposalRun,
    artifact_directory: Path,
    inputs: Path,
) -> Path:
    workspace = artifact_directory / "workspace"
    framework = workspace / "framework"
    ignored: list[str] = []

    def ignore(directory: str, names: list[str]) -> set[str]:
        current = Path(directory)
        selected = set()
        root_allowed = {
            "biomarl", "hydra_plugins", "tests", "scripts", "docs",
            "pyproject.toml", "uv.lock", "README.md", "AGENTS.md", "LICENSE",
        }
        for name in names:
            child = current / name
            if (
                name in _WORKSPACE_EXCLUDED_NAMES
                or child.is_symlink()
                or (current == run.binding.framework_root and name not in root_allowed)
                or name.startswith((".venv", ".uv-cache"))
                or (
                    current == run.binding.framework_root / "docs"
                    and name in {"plans", "reviews"}
                )
            ):
                selected.add(name)
                try:
                    relative = child.relative_to(run.binding.framework_root)
                except ValueError:
                    relative = child
                ignored.append(relative.as_posix())
        return selected

    workspace.mkdir(parents=False, exist_ok=False)
    try:
        shutil.copytree(run.binding.framework_root, framework, ignore=ignore)
        task_records = _stage_task_workspace(run, workspace / "task")
        atomic_write_json(
            inputs / "workspace-manifest.json",
            {
                "schema_version": 1,
                "mode": "full_copy",
                "ephemeral": True,
                "snapshot_policy": "source-tests-docs-v1",
                "framework_files": [
                    {"path": path.relative_to(framework).as_posix(), "digest": digest_path(path)}
                    for path in sorted(framework.rglob("*")) if path.is_file()
                ],
                "framework_source_digest": run.binding.framework_digest,
                "framework_copy_digest": digest_path(framework),
                "variant_id": run.binding.variant_id,
                "variant_digest": run.binding.variant_digest,
                "task_inputs": task_records,
                "excluded_or_symlinked_paths": sorted(set(ignored)),
            },
        )
    except BaseException:
        shutil.rmtree(workspace, ignore_errors=True)
        raise
    return workspace


class ProposalBackend(Protocol):
    def complete(self, query: ProposalQuery) -> ProposalResponse: ...


class ProposalBackendError(RuntimeError):
    pass


class FakeProposalBackend:
    """Deterministic offline backend used by tests and prompt experiments."""

    def __init__(self, responses: Iterable[Mapping[str, Any] | BaseException]):
        self._responses = deque(responses)
        self.queries: list[ProposalQuery] = []

    def complete(self, query: ProposalQuery) -> ProposalResponse:
        self.queries.append(query)
        if not self._responses:
            raise ProposalBackendError("FakeProposalBackend has no queued response")
        value = self._responses.popleft()
        if isinstance(value, BaseException):
            raise value
        return ProposalResponse(
            content=dict(value),
            provider="fake",
            model=query.model or "fake-model",
            model_revision="offline",
            parameters={"reasoning_effort": query.reasoning_effort},
            usage={},
            latency_seconds=0.0,
            finish_reason="completed",
            request_id=f"fake-{len(self.queries):04d}",
            raw_metadata={"offline": True},
        )


def _parse_codex_jsonl(stdout: str) -> tuple[list[dict[str, Any]], dict[str, Any], str, str | None]:
    events = []
    final_text = None
    request_id = None
    usage: dict[str, Any] = {}
    finish_reason = None
    for line_number, line in enumerate(stdout.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ProposalBackendError(
                f"Codex JSONL line {line_number} is malformed: {exc}"
            ) from exc
        if not isinstance(event, Mapping):
            raise ProposalBackendError(f"Codex JSONL line {line_number} is not an object")
        event = dict(event)
        events.append(event)
        event_type = event.get("type")
        if event_type == "thread.started":
            request_id = str(event.get("thread_id") or "") or None
        elif event_type == "item.completed":
            item = event.get("item")
            if isinstance(item, Mapping) and item.get("type") == "agent_message":
                text = item.get("text")
                if isinstance(text, str):
                    final_text = text
        elif event_type == "turn.completed":
            raw_usage = event.get("usage")
            if isinstance(raw_usage, Mapping):
                usage = dict(raw_usage)
            finish_reason = "completed"
        elif event_type in {"turn.failed", "error"}:
            finish_reason = str(event_type)
    if final_text is None:
        raise ProposalBackendError("Codex JSONL contained no completed agent message")
    try:
        content = json.loads(final_text)
    except json.JSONDecodeError as exc:
        raise ProposalBackendError(f"Codex final message was not valid JSON: {exc}") from exc
    if not isinstance(content, Mapping):
        raise ProposalBackendError("Codex final structured response was not an object")
    return events, dict(content), request_id or "", finish_reason


class CodexExecBackend:
    """Run fresh, ephemeral, schema-constrained Codex calls in proposal profile."""

    def __init__(
        self,
        *,
        proposal_run: ProposalRun,
        sandbox_backend: SandboxBackend,
        secret_refs: tuple[str, ...] = ("CODEX_API_KEY",),
        resources: SandboxResources | None = None,
    ):
        self.proposal_run = proposal_run
        self.sandbox_backend = sandbox_backend
        self.secret_refs = secret_refs
        self.resources = resources or SandboxResources(
            wall_timeout_seconds=900.0,
            cpu_count=2.0,
            memory_bytes=4 * 1024**3,
            pids=64,
            tmpfs_bytes=512 * 1024**2,
        )

    def complete(self, query: ProposalQuery) -> ProposalResponse:
        if query.artifact_directory is None:
            raise ValueError("CodexExecBackend requires query.artifact_directory")
        artifact_directory = Path(query.artifact_directory).expanduser().resolve()
        if self.proposal_run.root != artifact_directory and self.proposal_run.root not in artifact_directory.parents:
            raise ValueError("Codex call artifact directory must be inside its proposal run")
        inputs = artifact_directory / "inputs"
        inputs.mkdir(parents=True, exist_ok=True)
        schema_path = inputs / "response-schema.json"
        atomic_write_json(schema_path, query.response_schema)
        full_workspace = query.workspace_access == "full_copy"
        workspace = (
            _stage_full_workspace(self.proposal_run, artifact_directory, inputs)
            if full_workspace
            else None
        )
        source_bundle = self.proposal_run.context_root / "proposal_source_bundle"
        if not full_workspace and not (source_bundle / ".snapshot.json").is_file():
            raise ValueError(
                "proposal source bundle is missing; persist the task context before calling Codex"
            )

        codex_sandbox = "workspace-write" if full_workspace else "read-only"
        codex_cwd = "/proposal-workspace/framework" if full_workspace else "/proposal-source"

        argv = [
            "/runtime/bin/codex",
            "exec",
            "--ephemeral",
            "--json",
            "--color",
            "never",
            "--sandbox",
            codex_sandbox,
            "--ignore-user-config",
            "--skip-git-repo-check",
            "--output-schema",
            "/proposal-inputs/call/response-schema.json",
            "--cd",
            codex_cwd,
        ]
        if query.model:
            argv.extend(["--model", query.model])
        if query.reasoning_effort:
            argv.extend(["-c", f'model_reasoning_effort="{query.reasoning_effort}"'])
        argv.append("-")
        resources = SandboxResources(
            wall_timeout_seconds=min(query.timeout_seconds, self.resources.wall_timeout_seconds),
            cpu_count=self.resources.cpu_count,
            memory_bytes=self.resources.memory_bytes,
            pids=self.resources.pids,
            tmpfs_bytes=self.resources.tmpfs_bytes,
            gpu_devices=self.resources.gpu_devices,
        )
        mounts = [
            SandboxMount(
                role="proposal_inputs",
                source=str(self.proposal_run.context_root),
                target="/proposal-inputs/context",
                mode="ro",
                digest=digest_path(self.proposal_run.context_root),
                logical_path="context",
            ),
            SandboxMount(
                role="proposal_inputs",
                source=str(inputs),
                target="/proposal-inputs/call",
                mode="ro",
                digest=digest_path(inputs),
                logical_path=f"calls/{query.stage}/inputs",
            ),
        ]
        if workspace is not None:
            mounts.insert(
                0,
                SandboxMount(
                    role="proposal_workspace",
                    source=str(workspace),
                    target="/proposal-workspace",
                    mode="rw",
                    logical_path=f"calls/{query.stage}/ephemeral-workspace",
                ),
            )
        else:
            mounts.insert(
                0,
                SandboxMount(
                    role="proposal_source",
                    source=str(source_bundle),
                    target="/proposal-source",
                    mode="ro",
                    digest=digest_path(source_bundle),
                    logical_path="curated-proposal-source",
                ),
            )
        if query.prior_results_artifact is not None:
            relative = Path(query.prior_results_artifact)
            if (
                len(relative.parts) != 3
                or relative.parts[0] != "rounds"
                or relative.parts[2] != "prior_results"
                or query.candidate_id is None
                or not query.candidate_id.startswith(relative.parts[1] + "-candidate-")
            ):
                raise ValueError("prior results snapshot path does not match the call batch")
            prior_results = ensure_beneath(
                self.proposal_run.root / query.prior_results_artifact,
                self.proposal_run.root,
                label="prior results snapshot",
            )
            if prior_results.is_symlink() or not prior_results.is_dir():
                raise ValueError("prior results snapshot is missing or is a symlink")
            observed_digest = digest_path(prior_results)
            if observed_digest != query.prior_results_digest:
                raise ValueError("prior results snapshot digest mismatch")
            mounts.append(
                SandboxMount(
                    role="prior_results",
                    source=str(prior_results),
                    target="/prior-results",
                    mode="ro",
                    digest=observed_digest,
                    logical_path=query.prior_results_artifact,
                )
            )
        profile = (
            "proposal_codex_workspace"
            if full_workspace
            else "proposal_codex_analysis"
            if query.prior_results_artifact is not None
            else "proposal_codex"
        )
        spec = SandboxLaunchSpecV1(
            launch_id=generate_id("codex"),
            profile=profile,
            argv=tuple(argv),
            working_directory=codex_cwd,
            mounts=tuple(mounts),
            environment=SandboxEnvironment(
                inherit=(),
                set={"HOME": "/scratch/home", "NO_COLOR": "1"},
                secret_refs=self.secret_refs,
            ),
            network="provider-only",
            resources=resources,
            capture=SandboxCapture(stdout_bytes=32 * 1024**2, stderr_bytes=4 * 1024**2),
        )
        started = time.monotonic()
        try:
            validate_launch_spec(spec, proposal_run_root=self.proposal_run.root)
            process = self.sandbox_backend.launch(spec, stdin=query.prompt.encode("utf-8"))
        finally:
            if workspace is not None:
                if workspace.exists():
                    atomic_write_json(
                        artifact_directory / "workspace-lifecycle.json",
                        {
                            "schema_version": 1,
                            "ephemeral_copy_removed": True,
                        },
                    )
                shutil.rmtree(workspace, ignore_errors=True)
        latency = time.monotonic() - started
        atomic_write_text(artifact_directory / "events.jsonl", process.stdout)
        if process.stderr:
            atomic_write_text(artifact_directory / "stderr.txt", process.stderr)
        process_record = process.to_dict()
        process_record.pop("stdout", None)
        process_record.pop("stderr", None)
        process_record["stdout"] = {
            "artifact": "events.jsonl",
            "digest": digest_path(artifact_directory / "events.jsonl"),
            "bytes": (artifact_directory / "events.jsonl").stat().st_size,
        }
        process_record["stderr"] = (
            {
                "artifact": "stderr.txt",
                "digest": digest_path(artifact_directory / "stderr.txt"),
                "bytes": (artifact_directory / "stderr.txt").stat().st_size,
            }
            if process.stderr
            else None
        )
        atomic_write_json(
            artifact_directory / "launch.json",
            {"spec": spec.portable_dict(), "process": process_record},
        )
        if process.classification != "completed" or process.exit_code != 0:
            raise ProposalBackendError(
                "Codex execution failed "
                f"({process.classification}, exit={process.exit_code}): {process.stderr}"
            )
        if process.stdout_truncated:
            raise ProposalBackendError("Codex JSONL exceeded the configured stdout cap")
        events, content, request_id, finish_reason = _parse_codex_jsonl(process.stdout)
        usage = {}
        for event in reversed(events):
            if event.get("type") == "turn.completed" and isinstance(event.get("usage"), Mapping):
                usage = dict(event["usage"])
                break
        return ProposalResponse(
            content=content,
            provider="codex-exec",
            model=query.model,
            model_revision=None,
            parameters={"reasoning_effort": query.reasoning_effort, "ephemeral": True},
            usage=usage,
            latency_seconds=latency,
            finish_reason=finish_reason,
            request_id=request_id or None,
            events=tuple(events),
            stderr=process.stderr,
            raw_metadata={
                "launch_artifact": "launch.json",
                "events_artifact": "events.jsonl",
                "stderr_artifact": "stderr.txt" if process.stderr else None,
            },
        )


__all__ = [
    "CodexExecBackend",
    "FakeProposalBackend",
    "ProposalBackend",
    "ProposalBackendError",
]
