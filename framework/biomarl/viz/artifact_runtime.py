# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Resolve verified local task runtimes for visualization commands.

Artifact provenance may contain paths and environment identifiers from another
host.  This module treats those values as evidence only: local execution is
selected from an explicit, registry-owned, or enclosing task capsule and its
verified workspace descriptor.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import sys
import warnings
from typing import Any, Callable, Mapping, Sequence

from biomarl.workspace import (
    load_task_manifest,
    load_workspace_descriptor,
    verify_environment,
)


class ArtifactRuntimeError(RuntimeError):
    """Raised when an artifact cannot be bound to a safe local runtime."""


class ArtifactRuntimePreparationRequired(ArtifactRuntimeError):
    """Raised when a valid local capsule needs its replay runtime built."""

    def __init__(
        self,
        message: str,
        *,
        task_root: Path,
        framework_root: Path | None = None,
    ) -> None:
        super().__init__(message)
        self.task_root = task_root
        self.framework_root = framework_root


@dataclass(frozen=True)
class ArtifactRuntime:
    """Verified local execution context selected for one artifact."""

    artifact_dir: Path
    task_root: Path
    framework_root: Path
    environment_root: Path
    python: Path
    task_id: str
    workspace_id: str
    environment_id: str | None


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _read_artifact_metadata(artifact_dir: Path) -> Mapping[str, Any]:
    metadata_path = artifact_dir / "metadata.json"
    if not metadata_path.is_file():
        raise ArtifactRuntimeError(
            f"Artifact directory does not contain metadata.json: {artifact_dir}"
        )
    try:
        document = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactRuntimeError(
            f"Could not read artifact metadata at {metadata_path}: {exc}"
        ) from exc
    if not isinstance(document, Mapping):
        raise ArtifactRuntimeError(f"Artifact metadata must be a JSON object: {metadata_path}")
    return document


def _artifact_task_id(metadata: Mapping[str, Any]) -> str | None:
    provenance = _mapping(metadata.get("provenance"))
    task = _mapping(provenance.get("task"))
    value = task.get("task_id")
    text = str(value).strip() if value is not None else ""
    return text or None


def _configured_reward_providers(
    artifact_dir: Path,
    metadata: Mapping[str, Any],
) -> frozenset[str]:
    provider_records = metadata.get("providers") or ()
    names = {
        str(record.get("name")).strip()
        for record in provider_records
        if isinstance(record, Mapping) and record.get("name")
    }
    if names:
        return frozenset(names)

    paths = _mapping(metadata.get("paths"))
    configs_rel = paths.get("configs")
    if not configs_rel:
        return frozenset()
    configs_dir = (artifact_dir / str(configs_rel)).resolve()
    if configs_dir != artifact_dir and artifact_dir not in configs_dir.parents:
        raise ArtifactRuntimeError(
            f"Artifact configs path escapes the artifact directory: {configs_rel}"
        )
    experiment_path = configs_dir / "experiment.json"
    if not experiment_path.is_file():
        return frozenset()
    try:
        experiment = json.loads(experiment_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return frozenset()
    rewards = _mapping(_mapping(experiment).get("rewards"))
    providers = rewards.get("providers", ())
    if not isinstance(providers, Sequence) or isinstance(providers, (str, bytes)):
        return frozenset()
    return frozenset(str(name).strip() for name in providers if str(name).strip())


@dataclass(frozen=True)
class _FetchedLayout:
    fetched_root: Path
    provenance_task_root: Path
    workspace_id: str | None


@dataclass(frozen=True)
class _TaskSelection:
    task_root: Path
    framework_root: Path | None = None


def _fetched_layout(artifact_dir: Path) -> _FetchedLayout | None:
    """Recognize singular and multi-workspace terminal-evidence layouts."""

    for candidate in (artifact_dir, *artifact_dir.parents):
        if (
            candidate.parent.name == "workspaces"
            and candidate.parent.parent.name == "remote"
        ):
            remote_root = candidate.parent.parent
            fetched_root = remote_root.parent
            if (
                fetched_root.name == "fetched"
                or fetched_root.name.endswith("_fetched")
                or (fetched_root / "terminal_fetch_manifest.json").is_file()
            ):
                return _FetchedLayout(
                    fetched_root=fetched_root,
                    provenance_task_root=candidate,
                    workspace_id=candidate.name,
                )
        if candidate.name == "remote":
            fetched_root = candidate.parent
            if (
                fetched_root.name == "fetched"
                or fetched_root.name.endswith("_fetched")
                or (fetched_root / "terminal_fetch_manifest.json").is_file()
            ):
                return _FetchedLayout(
                    fetched_root=fetched_root,
                    provenance_task_root=candidate,
                    workspace_id=None,
                )
    return None


def _enclosing_task_root(start: Path) -> Path | None:
    current = start.parent if start.is_file() else start
    fetched = _fetched_layout(current)
    nearest_uninitialized: Path | None = None
    for candidate in (current, *current.parents):
        if (candidate / "task.yaml").is_file():
            if fetched is not None and candidate == fetched.provenance_task_root:
                continue
            if nearest_uninitialized is None:
                nearest_uninitialized = candidate
            descriptor = candidate / ".biomarl-workspace" / "workspace.json"
            if descriptor.is_file():
                return candidate
    return nearest_uninitialized


def _read_json_mapping(path: Path, *, label: str) -> Mapping[str, Any]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactRuntimeError(f"Could not read {label} {path}: {exc}") from exc
    if not isinstance(document, Mapping):
        raise ArtifactRuntimeError(f"{label.capitalize()} must be a JSON object: {path}")
    return document


def _workspace_records(document: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    singular = document.get("workspace")
    if isinstance(singular, Mapping):
        return [singular]
    plural = document.get("workspaces", ())
    if isinstance(plural, Sequence) and not isinstance(plural, (str, bytes)):
        return [record for record in plural if isinstance(record, Mapping)]
    return []


def _fetched_registry_paths(layout: _FetchedLayout) -> list[Path]:
    """Find authoritative and fetched registry copies for terminal evidence."""

    fetched_root = layout.fetched_root
    candidates: list[Path] = []
    terminal_manifest = fetched_root / "terminal_fetch_manifest.json"
    if terminal_manifest.is_file():
        manifest = _read_json_mapping(
            terminal_manifest, label="terminal fetch manifest"
        )
        registry_value = str(manifest.get("registry_path", "")).strip()
        if registry_value:
            registry = Path(registry_value).expanduser()
            if not registry.is_absolute():
                registry = terminal_manifest.parent / registry
            candidates.append(registry.resolve())

    candidates.extend(
        path.resolve()
        for path in fetched_root.glob("local/variants/*/run_registry.json")
    )
    candidates.extend(
        [
            (fetched_root / "run_registry.json").resolve(),
            (fetched_root.parent / "run_registry.json").resolve(),
        ]
    )
    return list(dict.fromkeys(path for path in candidates if path.is_file()))


def _fetched_task_root(artifact_dir: Path) -> _TaskSelection | None:
    """Resolve fetched provenance to its registry-owned local task capsule."""

    layout = _fetched_layout(artifact_dir)
    if layout is None:
        return None
    registry_paths = _fetched_registry_paths(layout)
    if not registry_paths:
        return None

    matched_records: list[tuple[Path, Mapping[str, Any]]] = []
    for registry_path in registry_paths:
        registry = _read_json_mapping(
            registry_path, label="fetched artifact registry"
        )
        records = _workspace_records(registry)
        if layout.workspace_id is None:
            if len(records) == 1:
                matched_records.append((registry_path, records[0]))
        else:
            matched_records.extend(
                (registry_path, record)
                for record in records
                if str(record.get("workspace_id", "")).strip()
                == layout.workspace_id
            )

    roots: dict[Path, dict[str, Any]] = {}
    for registry_path, record in matched_records:
        value = str(record.get("local_task_root", "")).strip()
        if not value:
            continue
        root = Path(value).expanduser()
        if not root.is_absolute():
            root = registry_path.parent / root
        resolved_root = root.resolve()
        root_record = roots.setdefault(
            resolved_root,
            {"registries": [], "framework_roots": set()},
        )
        root_record["registries"].append(registry_path)
        framework_value = str(record.get("local_framework_root", "")).strip()
        if framework_value:
            framework = Path(framework_value).expanduser()
            if not framework.is_absolute():
                framework = registry_path.parent / framework
            root_record["framework_roots"].add(framework.resolve())
    if len(roots) == 1:
        task_root, record = next(iter(roots.items()))
        framework_roots = record["framework_roots"]
        if len(framework_roots) > 1:
            details = ", ".join(
                str(root) for root in sorted(framework_roots, key=str)
            )
            raise ArtifactRuntimeError(
                "Fetched artifact registries disagree about the local framework "
                f"root: {details}. Pass --framework-root explicitly."
            )
        return _TaskSelection(
            task_root=task_root,
            framework_root=(
                next(iter(framework_roots)) if framework_roots else None
            ),
        )
    if len(roots) > 1:
        details = ", ".join(str(root) for root in sorted(roots, key=str))
        raise ArtifactRuntimeError(
            "Fetched artifact registries disagree about the local task root: "
            f"{details}. Pass --task-root to select its local capsule explicitly."
        )
    if matched_records:
        identity = layout.workspace_id or "singular workspace"
        raise ArtifactRuntimeError(
            f"Fetched artifact {identity!r} has no local_task_root in its registry. "
            "Pass --task-root to select its local capsule explicitly."
        )
    return None


def _candidate_task_root(
    artifact_dir: Path,
    *,
    task_root: str | Path | None,
) -> _TaskSelection | None:
    if task_root is not None:
        explicit = Path(task_root).expanduser().resolve()
        fetched = _fetched_task_root(artifact_dir)
        if fetched is not None and fetched.task_root == explicit:
            return fetched
        return _TaskSelection(explicit)
    enclosing = _enclosing_task_root(artifact_dir)
    if (
        enclosing is not None
        and (enclosing / ".biomarl-workspace" / "workspace.json").is_file()
    ):
        fetched = _fetched_task_root(artifact_dir)
        if fetched is not None and fetched.task_root == enclosing:
            return fetched
        return _TaskSelection(enclosing)
    fetched = _fetched_task_root(artifact_dir)
    if fetched is not None:
        return fetched
    configured = os.environ.get("BIOMARL_TASK_ROOT")
    if configured:
        candidate = Path(configured).expanduser().resolve()
        if (candidate / "task.yaml").is_file():
            return _TaskSelection(candidate)
    return _TaskSelection(enclosing) if enclosing is not None else None


def resolve_artifact_runtime(
    artifact_path: str | Path,
    *,
    task_root: str | Path | None = None,
    canonical_manifest: str | Path | None = None,
    canonical_destination_root: str | Path | None = None,
) -> ArtifactRuntime | None:
    """Resolve a verified local task environment for ``artifact_path``.

    ``None`` means the artifact does not identify or reside beneath an external
    task capsule and can use the caller's current BioMARL environment.
    """

    if canonical_manifest is not None:
        if canonical_destination_root is None:
            raise ArtifactRuntimeError(
                "Canonical artifact resolution requires canonical_destination_root "
                "so the reconstructed runtime remains available to the caller."
            )
        return resolve_canonical_artifact_runtime(
            artifact_path,
            canonical_manifest=canonical_manifest,
            destination_root=canonical_destination_root,
        )

    artifact_dir = Path(artifact_path).expanduser().resolve()
    metadata = _read_artifact_metadata(artifact_dir)
    artifact_task_id = _artifact_task_id(metadata)
    artifact_providers = _configured_reward_providers(artifact_dir, metadata)
    external_providers = artifact_providers - {"biomarl"}

    selection = _candidate_task_root(artifact_dir, task_root=task_root)
    if selection is None:
        if external_providers or artifact_task_id:
            identity = artifact_task_id or ", ".join(sorted(external_providers))
            raise ArtifactRuntimeError(
                f"No local task capsule was found for artifact identity '{identity}'. "
                "Place the artifact below its task capsule or pass --task-root."
            )
        return None
    selected_task_root = selection.task_root

    manifest_path = selected_task_root / "task.yaml"
    if not manifest_path.is_file():
        raise ArtifactRuntimeError(
            f"Selected task root does not contain task.yaml: {selected_task_root}"
        )
    try:
        manifest = load_task_manifest(manifest_path)
    except (OSError, ValueError) as exc:
        raise ArtifactRuntimeError(
            f"Could not load task capsule at {selected_task_root}: {exc}"
        ) from exc

    if artifact_task_id and artifact_task_id != manifest.task_id:
        raise ArtifactRuntimeError(
            f"Artifact task ID '{artifact_task_id}' does not match local capsule "
            f"'{manifest.task_id}' at {selected_task_root}"
        )
    declared_providers = set(manifest.providers) | set(manifest.legacy_providers)
    missing_providers = sorted(external_providers - declared_providers)
    if missing_providers:
        raise ArtifactRuntimeError(
            f"Local task capsule '{manifest.task_id}' does not declare artifact provider(s): "
            + ", ".join(missing_providers)
        )

    descriptor_path = selected_task_root / ".biomarl-workspace" / "workspace.json"
    if not descriptor_path.is_file():
        raise ArtifactRuntimePreparationRequired(
            f"Task capsule '{manifest.task_id}' has no local workspace descriptor at "
            f"{descriptor_path}.",
            task_root=selected_task_root,
            framework_root=selection.framework_root,
        )
    try:
        descriptor = load_workspace_descriptor(descriptor_path)
    except (OSError, ValueError) as exc:
        raise ArtifactRuntimeError(
            f"Could not load local workspace descriptor {descriptor_path}: {exc}"
        ) from exc

    if descriptor.execution_location != "local":
        raise ArtifactRuntimeError(
            f"Workspace descriptor {descriptor_path} is for "
            f"'{descriptor.execution_location}', not local execution"
        )
    if descriptor.task_root != selected_task_root:
        raise ArtifactRuntimeError(
            f"Workspace descriptor task root {descriptor.task_root} does not match "
            f"selected capsule {selected_task_root}"
        )
    if descriptor.task_id and descriptor.task_id != manifest.task_id:
        raise ArtifactRuntimeError(
            f"Workspace task ID '{descriptor.task_id}' does not match capsule "
            f"'{manifest.task_id}'"
        )
    if (
        selection.framework_root is not None
        and descriptor.framework_root != selection.framework_root
    ):
        raise ArtifactRuntimePreparationRequired(
            f"Local workspace for task '{manifest.task_id}' is bound to framework "
            f"{descriptor.framework_root}, but the fetched run registry records "
            f"{selection.framework_root}.",
            task_root=selected_task_root,
            framework_root=selection.framework_root,
        )

    verification = verify_environment(
        {
            "environment_id": descriptor.environment_id,
            "environment_root": str(descriptor.environment_root),
        }
    )
    if not verification["verified"]:
        raise ArtifactRuntimePreparationRequired(
            f"Local environment for task '{manifest.task_id}' is not verified: "
            + ", ".join(str(reason) for reason in verification["reasons"]),
            task_root=selected_task_root,
            framework_root=selection.framework_root,
        )
    python = Path(str(verification["python"])).expanduser().absolute()
    if not python.is_file() or not os.access(python, os.X_OK):
        raise ArtifactRuntimeError(f"Verified runtime Python is not executable: {python}")

    return ArtifactRuntime(
        artifact_dir=artifact_dir,
        task_root=selected_task_root,
        framework_root=descriptor.framework_root,
        environment_root=descriptor.environment_root,
        python=python,
        task_id=manifest.task_id,
        workspace_id=descriptor.workspace_id,
        environment_id=descriptor.environment_id,
    )


def resolve_canonical_artifact_runtime(
    artifact_path: str | Path,
    *,
    canonical_manifest: str | Path,
    destination_root: str | Path,
) -> ArtifactRuntime:
    """Resolve an artifact through captured canonical bytes, not current roots."""
    artifact_dir = Path(artifact_path).expanduser().resolve()
    metadata = _read_artifact_metadata(artifact_dir)
    artifact_task_id = _artifact_task_id(metadata)
    manifest_path = Path(canonical_manifest).expanduser().resolve()
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactRuntimeError(
            f"Could not read canonical manifest {manifest_path}: {exc}"
        ) from exc
    if not isinstance(manifest, Mapping) or manifest.get("workflow_level") != "canonical":
        raise ArtifactRuntimeError(
            f"Manifest is not a canonical runtime record: {manifest_path}"
        )
    canonical_task_id = str(manifest.get("task_id", "")).strip()
    if not canonical_task_id:
        raise ArtifactRuntimeError("Canonical manifest has no task_id")
    if artifact_task_id and artifact_task_id != canonical_task_id:
        raise ArtifactRuntimeError(
            f"Artifact task ID '{artifact_task_id}' does not match canonical target "
            f"'{canonical_task_id}'"
        )
    destination = Path(destination_root).expanduser().resolve()
    if destination.exists() and any(destination.iterdir()):
        raise ArtifactRuntimeError(
            f"Canonical destination must be empty: {destination}"
        )
    try:
        from biomarl.canonical import reconstruct_canonical

        reconstruction = reconstruct_canonical(
            manifest_path,
            destination_root=destination,
            run_smoke=False,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        raise ArtifactRuntimeError(
            f"Could not reconstruct canonical runtime {manifest_path}: {exc}"
        ) from exc
    task = Path(str(reconstruction["task_root"])).resolve()
    framework = Path(str(reconstruction["framework_root"])).resolve()
    environment = Path(str(reconstruction["environment_root"])).resolve()
    python = environment / "bin" / "python"
    if not python.is_file() or not os.access(python, os.X_OK):
        raise ArtifactRuntimeError(
            f"Canonical runtime Python is not executable: {python}"
        )
    environment_record = _mapping(manifest.get("environment"))
    environment_id_value = environment_record.get("environment_id")
    environment_id = (
        str(environment_id_value).strip() if environment_id_value is not None else None
    ) or None
    target_id = str(manifest.get("target_id", "canonical")).strip() or "canonical"
    return ArtifactRuntime(
        artifact_dir=artifact_dir,
        task_root=task,
        framework_root=framework,
        environment_root=environment,
        python=python,
        task_id=canonical_task_id,
        workspace_id=f"canonical-{target_id}",
        environment_id=environment_id,
    )


def _without_runtime_selection_options(argv: Sequence[str]) -> list[str]:
    """Remove dispatcher-only runtime options before invoking the renderer."""
    forwarded: list[str] = []
    index = 0
    while index < len(argv):
        argument = str(argv[index])
        if argument in {
            "--task-root",
            "--framework-root",
            "--canonical-manifest",
            "--canonical-destination-root",
        }:
            index += 2
            continue
        if argument.startswith(
            (
                "--task-root=",
                "--framework-root=",
                "--canonical-manifest=",
                "--canonical-destination-root=",
            )
        ):
            index += 1
            continue
        forwarded.append(argument)
        index += 1
    return forwarded


def _source_framework_root() -> Path | None:
    """Return the source checkout providing this dispatcher when available."""

    module_path = Path(__file__).resolve()
    for candidate in module_path.parents:
        if (
            (candidate / "pyproject.toml").is_file()
            and (candidate / "uv.lock").is_file()
            and (candidate / "biomarl" / "workspace.py").is_file()
        ):
            return candidate
    return None


def _selected_framework_root(explicit: str | Path | None) -> Path:
    if explicit is not None:
        candidate = Path(explicit).expanduser().resolve()
        source = "--framework-root"
    else:
        configured = os.environ.get("BIOMARL_FRAMEWORK_ROOT", "").strip()
        if configured:
            candidate = Path(configured).expanduser().resolve()
            source = "BIOMARL_FRAMEWORK_ROOT"
        else:
            discovered = _source_framework_root()
            if discovered is None:
                raise ArtifactRuntimeError(
                    "A local replay runtime is required, but biomarl-animate is not "
                    "running from a BioMARL source checkout. Pass --framework-root "
                    "with a persistent local checkout."
                )
            candidate = discovered
            source = "the checkout providing biomarl-animate"
    if not (candidate / "pyproject.toml").is_file() or not (
        candidate / "uv.lock"
    ).is_file():
        raise ArtifactRuntimeError(
            f"BioMARL framework root selected from {source} is not a complete "
            f"source checkout: {candidate}"
        )
    return candidate


def prepare_local_replay_runtime(
    task_root: str | Path,
    *,
    framework_root: str | Path | None = None,
    base_environment_store: str | Path | None = None,
    uv_cache_dir: str | Path | None = None,
) -> None:
    """Idempotently build and bind the CPU runtime needed for dev replay."""

    from biomarl.workspace import (
        activate_workspace_environment,
        build_environment,
        local_replay_environment_plan,
        remember_local_replay_base,
        initialize_workspace,
    )

    task = Path(task_root).expanduser().resolve()
    descriptor_path = task / ".biomarl-workspace" / "workspace.json"
    plan = None
    try:
        if descriptor_path.is_file():
            descriptor = load_workspace_descriptor(descriptor_path)
            if descriptor.execution_location != "local":
                raise ValueError(
                    f"existing descriptor is for {descriptor.execution_location!r}, not local"
                )
            if descriptor.task_root != task:
                raise ValueError(
                    f"existing descriptor belongs to task root {descriptor.task_root}"
                )
            if framework_root is not None:
                selected_framework = _selected_framework_root(framework_root)
            else:
                selected_framework = descriptor.framework_root
        else:
            selected_framework = _selected_framework_root(framework_root)
            initialize_workspace(
                task_root=task,
                framework_root=selected_framework,
                execution_location="local",
                accelerator="cpu",
                require_framework_lock=False,
            )

        plan = local_replay_environment_plan(
            task_root=task,
            framework_root=selected_framework,
            base_environment_store=base_environment_store,
            uv_cache_dir=uv_cache_dir,
        )
        build_environment(
            plan,
            workspace_project=task / ".biomarl-workspace",
            uv_cache_dir=plan["uv_cache_dir"],
        )
        activate_workspace_environment(
            task_root=task,
            plan=plan,
            allow_framework_rebind=True,
        )
        try:
            remember_local_replay_base(plan)
        except OSError as exc:
            # An optional discovery index must not break an already verified
            # runtime (for example when the shared cache is read-only).
            warnings.warn(f"Replay runtime is ready, but its shared dependency "
                          f"location could not be recorded: {exc}", RuntimeWarning)
    except ArtifactRuntimeError:
        raise
    except Exception as exc:
        locations = (f" Dependency base: {plan['base_environment_root']}; "
                     f"uv cache: {plan['uv_cache_dir']}; lockfile: {plan['dependency_lock']}."
                     if plan else "")
        raise ArtifactRuntimeError(
            f"Could not prepare the local replay runtime for {task}: {exc}. "
            f"{locations} The build is offline. Populate this cache with the "
            "locked dependencies using a network-enabled uv sync, or set "
            "UV_CACHE_DIR to a populated cache / BIOMARL_BASE_ENVIRONMENT_STORE "
            "to a compatible dependency store, then retry. "
            "Changing the framework snapshot is not required."
        ) from exc


def _prepare_dev_source_dispatch(
    runtime: ArtifactRuntime,
    environment: dict[str, str],
) -> Path:
    """Prefer current dev sources without rebuilding a stale task overlay."""

    record_path = runtime.environment_root / "environment.json"
    try:
        record = json.loads(record_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return runtime.python
    if not isinstance(record, Mapping):
        return runtime.python
    base_root_value = str(record.get("base_environment_root", "")).strip()
    if not base_root_value:
        return runtime.python
    base_python = Path(base_root_value).expanduser().resolve() / "bin" / "python"
    dependency_overlay = runtime.environment_root / "site-packages"
    if (
        not base_python.is_file()
        or not os.access(base_python, os.X_OK)
        or not dependency_overlay.is_dir()
    ):
        return runtime.python

    task_source = runtime.task_root / "src"
    source_roots = [
        task_source if task_source.is_dir() else runtime.task_root,
        runtime.framework_root,
        dependency_overlay,
    ]
    existing = environment.get("PYTHONPATH", "")
    candidates = [str(path) for path in source_roots]
    if existing:
        candidates.extend(part for part in existing.split(os.pathsep) if part)
    environment["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(candidates))
    # ``python -m`` otherwise prepends the caller's current directory, which
    # can shadow the registry-selected framework with another BioMARL checkout.
    environment["PYTHONSAFEPATH"] = "1"
    return base_python


def dispatch_animation(
    argv: Sequence[str] | None = None,
    *,
    exec_fn: Callable[[str, list[str], Mapping[str, str]], Any] = os.execve,
) -> int:
    """Dispatch animation to a verified task runtime when one is required."""

    arguments = list(sys.argv[1:] if argv is None else argv)
    from biomarl.viz.animate_cli import parse_args

    parsed = parse_args(arguments, include_task_root=True)
    if (
        parsed.canonical_destination_root is not None
        and parsed.canonical_manifest is None
    ):
        raise ArtifactRuntimeError(
            "--canonical-destination-root requires --canonical-manifest."
        )
    if parsed.canonical_manifest is not None and parsed.framework_root is not None:
        raise ArtifactRuntimeError(
            "--framework-root cannot be combined with --canonical-manifest."
        )
    forwarded = _without_runtime_selection_options(arguments)
    from biomarl.release_runtime import in_runtime, is_release_run

    if parsed.canonical_manifest is None and is_release_run(parsed.artifact_dir):
        run = Path(parsed.artifact_dir).resolve()
        if parsed.task_root and Path(parsed.task_root).resolve() != run.parents[1]:
            raise ArtifactRuntimeError("The task root differs from the published run's capsule.")
        if parsed.framework_root:
            raise ArtifactRuntimeError("Published runs select their own verified framework.")
        try:
            return in_runtime(run, forwarded, action="biomarl.viz.animate").returncode
        except (ValueError, OSError, KeyError) as exc:
            raise ArtifactRuntimeError(str(exc)) from exc
    try:
        runtime = resolve_artifact_runtime(
            parsed.artifact_dir,
            task_root=parsed.task_root,
            canonical_manifest=parsed.canonical_manifest,
            canonical_destination_root=parsed.canonical_destination_root,
        )
    except ArtifactRuntimePreparationRequired as required:
        if parsed.canonical_manifest is not None:  # pragma: no cover - defensive
            raise
        print(
            f"biomarl-animate: preparing reusable local replay runtime for "
            f"{required.task_root}",
            file=sys.stderr,
        )
        prepare_local_replay_runtime(
            required.task_root,
            framework_root=parsed.framework_root or required.framework_root,
        )
        runtime = resolve_artifact_runtime(
            parsed.artifact_dir,
            task_root=parsed.task_root,
        )
    if runtime is None:
        from biomarl.viz.animate import main as animate_in_current_runtime

        animate_in_current_runtime(forwarded)
        return 0

    environment = os.environ.copy()
    environment.update(
        {
            "BIOMARL_TASK_ROOT": str(runtime.task_root),
            "BIOMARL_FRAMEWORK_ROOT": str(runtime.framework_root),
            "BIOMARL_WORKSPACE_ID": runtime.workspace_id,
        }
    )
    if runtime.environment_id:
        environment["BIOMARL_ENVIRONMENT_ID"] = runtime.environment_id
    executable = runtime.python
    if parsed.canonical_manifest is None:
        executable = _prepare_dev_source_dispatch(runtime, environment)
    command = [
        str(executable),
        "-m",
        "biomarl.viz.animate",
        *forwarded,
    ]
    exec_fn(str(executable), command, environment)
    raise ArtifactRuntimeError("Runtime dispatch returned without executing the animation")


def animate_main(argv: Sequence[str] | None = None) -> int:
    """Console entry point for artifact-aware animation."""

    try:
        return dispatch_animation(argv)
    except ArtifactRuntimeError as exc:
        print(f"biomarl-animate: error: {exc}", file=sys.stderr)
        return 2


__all__ = [
    "ArtifactRuntime",
    "ArtifactRuntimeError",
    "ArtifactRuntimePreparationRequired",
    "animate_main",
    "dispatch_animation",
    "prepare_local_replay_runtime",
    "resolve_canonical_artifact_runtime",
    "resolve_artifact_runtime",
]
