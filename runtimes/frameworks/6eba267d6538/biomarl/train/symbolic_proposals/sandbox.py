# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Fixed sandbox profiles and backend adapters.

`LocalProcessBackend` runs requests as ordinary local subprocesses when
Docker/Podman worker images are not desired. Codex keeps its own read-only
sandbox, while generated-policy validation and evaluation run locally.
`SubprocessSandboxBackend` is its backwards-compatible test-oriented name.
`OCISandboxBackend` maps the same launch request to Docker or Podman without
using a shell.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import selectors
import signal
import shlex
import subprocess
import sys
import tempfile
import time
from typing import Mapping, Protocol

from .artifacts import digest_path, ensure_beneath
from .protocol import SandboxLaunchSpecV1, SandboxProcessResult


_PROPOSAL_PROFILES = {
    "proposal_codex",
    "proposal_codex_analysis",
    "proposal_codex_workspace",
}


_PROFILE_RULES = {
    "proposal_codex": {
        "network": "provider-only",
        "argv0": "/runtime/bin/codex",
        "roles": {
            "proposal_source",
            "prior_results",
            "variant_inputs",
            "proposal_inputs",
        },
        "rw_roles": set(),
        "secrets": True,
        "environment_keys": {"HOME", "NO_COLOR"},
    },
    "proposal_codex_analysis": {
        "network": "provider-only",
        "argv0": "/runtime/bin/codex",
        "roles": {
            "proposal_source",
            "prior_results",
            "variant_inputs",
            "proposal_inputs",
        },
        "rw_roles": set(),
        "secrets": True,
        "environment_keys": {"HOME", "NO_COLOR"},
    },
    "proposal_codex_workspace": {
        "network": "provider-only",
        "argv0": "/runtime/bin/codex",
        "roles": {"proposal_workspace", "prior_results", "proposal_inputs"},
        "rw_roles": {"proposal_workspace"},
        "secrets": True,
        "environment_keys": {"HOME", "NO_COLOR"},
    },
    "policy_validate": {
        "network": "none",
        "argv0": "/runtime/bin/python",
        "roles": {"worker_request", "candidate_source", "policy_interface", "result_staging"},
        "rw_roles": {"result_staging"},
        "secrets": False,
        "environment_keys": {
            "HOME",
            "PYTHONDONTWRITEBYTECODE",
            "PYTHONUNBUFFERED",
            "JAX_PLATFORMS",
            "XLA_FLAGS",
        },
    },
    "policy_evaluate": {
        "network": "none",
        "argv0": "/runtime/bin/python",
        "roles": {"worker_request", "sealed_candidate", "variant_inputs", "task_inputs", "result_staging"},
        "rw_roles": {"result_staging"},
        "secrets": False,
        "environment_keys": {
            "HOME",
            "PYTHONDONTWRITEBYTECODE",
            "PYTHONUNBUFFERED",
            "JAX_PLATFORMS",
            "XLA_FLAGS",
        },
    },
}

_ROLE_TARGETS = {
    "proposal_codex": {
        "proposal_source": {"/proposal-source"},
        "prior_results": {"/prior-results"},
        "variant_inputs": {"/proposal-inputs/variant"},
        "proposal_inputs": {"/proposal-inputs/context", "/proposal-inputs/call"},
    },
    "proposal_codex_analysis": {
        "proposal_source": {"/proposal-source"},
        "prior_results": {"/prior-results"},
        "variant_inputs": {"/proposal-inputs/variant"},
        "proposal_inputs": {"/proposal-inputs/context", "/proposal-inputs/call"},
    },
    "proposal_codex_workspace": {
        "proposal_workspace": {"/proposal-workspace"},
        "prior_results": {"/prior-results"},
        "proposal_inputs": {"/proposal-inputs/context", "/proposal-inputs/call"},
    },
    "policy_validate": {
        "worker_request": {"/inputs/worker_request.json"},
        "candidate_source": {"/inputs/candidate/policy.py"},
        "policy_interface": {"/inputs/runtime_policy_interface.json"},
        "result_staging": {"/outputs"},
    },
    "policy_evaluate": {
        "worker_request": {"/inputs/worker_request.json"},
        "sealed_candidate": {"/inputs/candidate"},
        "variant_inputs": {"/inputs/variant"},
        "task_inputs": {"/inputs/task"},
        "result_staging": {"/outputs"},
    },
}

_REQUIRED_ROLES = {
    "proposal_codex": {"proposal_source", "proposal_inputs"},
    "proposal_codex_analysis": {"proposal_source", "proposal_inputs", "prior_results"},
    "proposal_codex_workspace": {"proposal_workspace", "proposal_inputs"},
    "policy_validate": {
        "worker_request",
        "candidate_source",
        "policy_interface",
        "result_staging",
    },
    "policy_evaluate": {"worker_request", "task_inputs", "result_staging"},
}


def _is_empty_directory(path: Path) -> bool:
    return path.is_dir() and next(path.iterdir(), None) is None


def _target_contains(target: str, part: str) -> bool:
    return part in PurePosixPath(target).parts


def _reject_symlink_escapes(source: Path, *, skip_volatile: bool) -> None:
    if not source.is_dir():
        return
    volatile = {".git", ".venv", ".uv-cache", "__pycache__"}
    for current, directories, files in os.walk(source, followlinks=False):
        if skip_volatile:
            directories[:] = [item for item in directories if item not in volatile]
        for name in [*directories, *files]:
            child = Path(current) / name
            if not child.is_symlink():
                continue
            resolved = child.resolve()
            if resolved != source and source not in resolved.parents:
                raise ValueError(f"mount contains a symlink escape: {child} -> {resolved}")


def validate_launch_spec(
    spec: SandboxLaunchSpecV1,
    *,
    proposal_run_root: str | Path,
) -> None:
    rules = _PROFILE_RULES[spec.profile]
    if spec.network != rules["network"]:
        raise ValueError(f"{spec.profile} requires network={rules['network']!r}")
    if spec.argv[0] != rules["argv0"]:
        raise ValueError(f"{spec.profile} executable is fixed to {rules['argv0']}")
    if spec.environment.inherit:
        raise ValueError("sandbox profiles do not inherit ambient environment variables")
    if spec.environment.secret_refs and not rules["secrets"]:
        raise ValueError(f"{spec.profile} may not receive provider secrets")
    if spec.profile not in _PROPOSAL_PROFILES:
        forbidden = {
            "OPENAI_API_KEY",
            "CODEX_API_KEY",
            "CODEX_HOME",
            "OPENAI_BASE_URL",
        }
        leaked = forbidden & set(spec.environment.set)
        if leaked:
            raise ValueError(f"policy workers may not receive model credentials: {sorted(leaked)}")
    unexpected_environment = set(spec.environment.set) - rules["environment_keys"]
    if unexpected_environment:
        raise ValueError(
            f"{spec.profile} contains unsupported environment keys: "
            f"{sorted(unexpected_environment)}"
        )
    if spec.profile not in _PROPOSAL_PROFILES:
        expected_worker_argv = (
            "/runtime/bin/python",
            "-m",
            "biomarl.train.symbolic_proposals.worker",
            "--request",
        )
        if spec.argv[:4] != expected_worker_argv:
            raise ValueError("policy worker argv does not match the fixed internal entrypoint")
        if len(spec.argv) != 5 or spec.argv[4] != "/inputs/worker_request.json":
            raise ValueError("policy worker request path is fixed")
    else:
        if spec.argv[:2] != ("/runtime/bin/codex", "exec"):
            raise ValueError("proposal Codex argv must use the fixed exec entrypoint")
        if "--dangerously-bypass-approvals-and-sandbox" in spec.argv:
            raise ValueError("proposal Codex may not bypass its sandbox")
        if spec.argv.count("--sandbox") != 1:
            raise ValueError("proposal Codex requires exactly one --sandbox option")
        if spec.argv.count("--skip-git-repo-check") != 1:
            raise ValueError(
                "proposal Codex requires --skip-git-repo-check for the curated source bundle"
            )
        sandbox_index = spec.argv.index("--sandbox")
        expected_codex_sandbox = (
            "workspace-write"
            if spec.profile == "proposal_codex_workspace"
            else "read-only"
        )
        if (
            sandbox_index + 1 >= len(spec.argv)
            or spec.argv[sandbox_index + 1] != expected_codex_sandbox
        ):
            raise ValueError(
                f"{spec.profile} requires --sandbox {expected_codex_sandbox}"
            )

    allowed_roles = rules["roles"]
    observed_roles = {mount.role for mount in spec.mounts}
    unknown_roles = sorted(observed_roles - allowed_roles)
    if unknown_roles:
        raise ValueError(f"{spec.profile} contains forbidden mount roles: {unknown_roles}")
    missing_roles = sorted(_REQUIRED_ROLES[spec.profile] - observed_roles)
    if missing_roles:
        raise ValueError(f"{spec.profile} is missing required mount roles: {missing_roles}")
    for mount in spec.mounts:
        allowed_targets = _ROLE_TARGETS[spec.profile][mount.role]
        if mount.target not in allowed_targets:
            raise ValueError(
                f"mount role {mount.role!r} has forbidden target {mount.target!r}; "
                f"expected one of {sorted(allowed_targets)}"
            )
    if spec.profile not in _PROPOSAL_PROFILES and "result_staging" not in observed_roles:
        raise ValueError(f"{spec.profile} requires one result_staging mount")
    if len([mount for mount in spec.mounts if mount.role == "result_staging"]) > 1:
        raise ValueError("only one result_staging mount is permitted")
    targets = [PurePosixPath(mount.target) for mount in spec.mounts]
    for index, target in enumerate(targets):
        for other in targets[index + 1 :]:
            if target in other.parents or other in target.parents:
                raise ValueError(f"overlapping mount targets are forbidden: {target}, {other}")

    expected_working_directory = (
        "/proposal-workspace/framework"
        if spec.profile == "proposal_codex_workspace"
        else "/proposal-source"
        if spec.profile in _PROPOSAL_PROFILES
        else "/outputs"
    )
    if spec.working_directory != expected_working_directory:
        raise ValueError(
            f"{spec.profile} working directory is fixed to {expected_working_directory}"
        )

    run_root = Path(proposal_run_root).expanduser().resolve()
    home = Path.home().resolve()
    for mount in spec.mounts:
        source_raw = Path(mount.source).expanduser()
        if source_raw.is_symlink():
            raise ValueError(f"top-level mount source may not be a symlink: {source_raw}")
        source = source_raw.resolve()
        if source == Path("/") or source == home:
            raise ValueError(f"broad mount source is forbidden: {source}")
        if source.name in {"docker.sock", "podman.sock"}:
            raise ValueError("container-engine sockets may not be mounted")
        if not source.exists():
            raise FileNotFoundError(source)
        _reject_symlink_escapes(
            source,
            skip_volatile=False,
        )
        if mount.role in rules["rw_roles"]:
            if mount.mode != "rw":
                raise ValueError(f"mount role {mount.role!r} must be writable")
            ensure_beneath(source, run_root, label="writable sandbox mount")
            if mount.role == "proposal_workspace":
                if not (source / "framework/biomarl").is_dir():
                    raise ValueError("proposal workspace is missing the BioMARL copy")
                if not (source / "task/task.yaml").is_file():
                    raise ValueError("proposal workspace is missing task inputs")
            elif not _is_empty_directory(source):
                raise ValueError("result staging must be a new empty directory")
        else:
            if mount.mode != "ro":
                raise ValueError(f"mount role {mount.role!r} must be read-only")
            observed_digest = digest_path(source)
            if observed_digest != mount.digest:
                raise ValueError(f"mount digest mismatch for role {mount.role!r}")
        if spec.profile in _PROPOSAL_PROFILES:
            if _target_contains(mount.target, "evaluations"):
                raise ValueError("proposal Codex may not receive evaluation trees")
            if mount.role != "prior_results" and "evaluations" in source.parts:
                raise ValueError("proposal source mounts may not point into evaluation results")
            if mount.role == "prior_results":
                ensure_beneath(source, run_root / "rounds", label="prior-results snapshot")
                if source.name != "prior_results" or not (source / "manifest.json").is_file():
                    raise ValueError(
                        "prior-results mounts must be curated round snapshots with a manifest"
                    )
        if spec.profile == "policy_validate" and mount.role in {"variant_inputs", "task_inputs"}:
            raise ValueError("validation workers may not receive runnable task inputs")


class SandboxBackend(Protocol):
    name: str
    isolation: bool

    def launch(
        self,
        spec: SandboxLaunchSpecV1,
        *,
        stdin: bytes | None = None,
    ) -> SandboxProcessResult: ...


def _iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _capped_text(value: bytes, limit: int) -> tuple[str, bool]:
    truncated = len(value) > limit
    selected = value[:limit]
    return selected.decode("utf-8", errors="replace"), truncated


def _classify_exit(exit_code: int | None) -> str:
    if exit_code is None:
        return "launch_failed"
    if exit_code < 0:
        return "terminated"
    if exit_code in {137, 143}:
        return "resource_exhausted" if exit_code == 137 else "terminated"
    return "completed"


def _run_process(
    argv: list[str],
    *,
    cwd: str,
    environment: Mapping[str, str],
    stdin: bytes | None,
    timeout: float,
    stdout_limit: int,
    stderr_limit: int,
    backend: str,
    backend_version: str | None,
    isolation: bool,
) -> SandboxProcessResult:
    started_at = _iso_now()
    started = time.monotonic()
    input_file = tempfile.TemporaryFile()
    if stdin is not None:
        input_file.write(stdin)
        input_file.seek(0)
    try:
        process = subprocess.Popen(
            argv,
            cwd=cwd,
            env=dict(environment),
            stdin=input_file,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            shell=False,
            start_new_session=True,
        )
    except OSError as exc:
        input_file.close()
        finished = time.monotonic()
        return SandboxProcessResult(
            backend=backend,
            backend_version=backend_version,
            isolation=isolation,
            started_at=started_at,
            finished_at=_iso_now(),
            elapsed_seconds=finished - started,
            exit_code=None,
            terminating_signal=None,
            classification="launch_failed",
            stdout="",
            stderr=f"{type(exc).__name__}: {exc}",
        )
    input_file.close()
    classification = "completed"
    buffers = {"stdout": bytearray(), "stderr": bytearray()}
    limits = {"stdout": stdout_limit, "stderr": stderr_limit}
    truncated = {"stdout": False, "stderr": False}

    def stop_group():
        try:
            if os.name == "posix":
                os.killpg(process.pid, signal.SIGKILL)
            else:
                process.kill()
        except ProcessLookupError:
            pass

    try:
        with selectors.DefaultSelector() as selector:
            selector.register(process.stdout, selectors.EVENT_READ, "stdout")
            selector.register(process.stderr, selectors.EVENT_READ, "stderr")
            while selector.get_map():
                if time.monotonic() - started >= timeout:
                    classification = "timed_out"
                    stop_group()
                    break
                exhausted = False
                for key, _ in selector.select(timeout=min(0.1, max(timeout - (time.monotonic() - started), 0))):
                    chunk = os.read(key.fileobj.fileno(), 65536)
                    if not chunk:
                        selector.unregister(key.fileobj)
                        continue
                    name = key.data
                    remaining = max(limits[name] - len(buffers[name]), 0)
                    buffers[name].extend(chunk[:remaining])
                    if len(chunk) > remaining:
                        truncated[name] = True
                        classification = "resource_exhausted"
                        exhausted = True
                if exhausted:
                    stop_group()
                    break
            remaining = max(timeout - (time.monotonic() - started), 0.01)
            try:
                process.wait(timeout=remaining)
            except subprocess.TimeoutExpired:
                classification = "timed_out"
                stop_group()
    finally:
        # Also reap descendants after normal completion or caller cancellation.
        stop_group()
        process.wait()
        process.stdout.close()
        process.stderr.close()
    stdout, stderr = bytes(buffers["stdout"]), bytes(buffers["stderr"])
    elapsed = time.monotonic() - started
    exit_code = process.returncode
    if classification == "completed":
        classification = _classify_exit(exit_code)
    stdout_text, stdout_truncated = _capped_text(stdout, stdout_limit)
    stderr_text, stderr_truncated = _capped_text(stderr, stderr_limit)
    return SandboxProcessResult(
        backend=backend,
        backend_version=backend_version,
        isolation=isolation,
        started_at=started_at,
        finished_at=_iso_now(),
        elapsed_seconds=elapsed,
        exit_code=exit_code,
        terminating_signal=(-exit_code if exit_code is not None and exit_code < 0 else None),
        classification=classification,  # type: ignore[arg-type]
        stdout=stdout_text,
        stderr=stderr_text,
        stdout_truncated=stdout_truncated or truncated["stdout"],
        stderr_truncated=stderr_truncated or truncated["stderr"],
    )


class LocalProcessBackend:
    """Run worker launch specifications locally without Docker or Podman.

    Only explicitly supplied proposal secrets are passed to Codex. Policy
    validation/evaluation subprocesses never receive them through their
    environment, although untrusted code still has the host user's filesystem
    and network authority because this mode is intentionally not isolated.
    Codex itself retains the read-only or copied-workspace sandbox configured
    by CodexExecBackend.
    """

    name = "local-process"
    isolation = False

    def __init__(
        self,
        *,
        executable_map: Mapping[str, str] | None = None,
        secrets: Mapping[str, str] | None = None,
        codex_home: str | Path | None = None,
        analysis_python: str | Path | None = None,
    ):
        default_codex = shutil.which("codex") or "/runtime/bin/codex"
        self.executable_map = {
            "/runtime/bin/python": sys.executable,
            "/runtime/bin/codex": default_codex,
            **dict(executable_map or {}),
        }
        self.secrets = dict(secrets or {})
        selected_analysis_python = Path(analysis_python or sys.executable).expanduser()
        if not selected_analysis_python.is_file():
            raise ValueError(
                f"Local-process analysis Python does not exist: {selected_analysis_python}"
            )
        # Deliberately do not resolve this path: resolving a venv launcher can
        # replace it with the base interpreter and lose the venv site-packages.
        self.analysis_python = str(selected_analysis_python)
        resolved_codex_home = (
            Path(codex_home).expanduser().resolve()
            if codex_home is not None
            else None
        )
        if resolved_codex_home is not None and not resolved_codex_home.is_dir():
            raise ValueError(
                f"Local-process Codex home does not exist: {resolved_codex_home}"
            )
        self.codex_home = (
            str(resolved_codex_home) if resolved_codex_home is not None else None
        )

    @staticmethod
    def _translate(value: str, mounts: Mapping[str, str]) -> str:
        for target in sorted(mounts, key=len, reverse=True):
            if value == target or value.startswith(target.rstrip("/") + "/"):
                suffix = value[len(target) :].lstrip("/")
                return str(Path(mounts[target]) / suffix)
        return value

    def launch(
        self,
        spec: SandboxLaunchSpecV1,
        *,
        stdin: bytes | None = None,
    ) -> SandboxProcessResult:
        with tempfile.TemporaryDirectory(prefix="biomarl-symbolic-local-") as scratch:
            scratch_root = Path(scratch)
            (scratch_root / "home").mkdir()
            mounts = {mount.target: mount.source for mount in spec.mounts}
            if spec.profile in _PROPOSAL_PROFILES:
                for role, destination_name in (
                    ("proposal_source", "proposal-source"),
                    ("prior_results", "prior-results"),
                    ("proposal_workspace", "proposal-workspace"),
                ):
                    selected = [mount for mount in spec.mounts if mount.role == role]
                    if not selected:
                        continue
                    if len(selected) != 1:
                        raise ValueError(f"proposal profile received multiple {role} mounts")
                    mount = selected[0]
                    proposal_view = scratch_root / destination_name
                    shutil.copytree(mount.source, proposal_view)
                    if mount.digest is not None and digest_path(proposal_view) != mount.digest:
                        raise ValueError(f"local {role} copy digest mismatch")
                    mounts[mount.target] = str(proposal_view)
            mounts["/scratch"] = str(scratch_root)
            argv = [self._translate(item, mounts) for item in spec.argv]
            argv[0] = self.executable_map.get(spec.argv[0], argv[0])
            cwd = self._translate(spec.working_directory, mounts)
            environment = {
                name: self._translate(value, mounts)
                for name, value in spec.environment.set.items()
            }
            inherited_path = os.environ.get("PATH", os.defpath)
            if spec.profile in {
                "proposal_codex_analysis",
                "proposal_codex_workspace",
            }:
                analysis_bin = scratch_root / "analysis-bin"
                analysis_bin.mkdir()
                python3 = analysis_bin / "python3"
                python3.write_text(
                    "#!/bin/sh\n"
                    f"exec {shlex.quote(self.analysis_python)} \"$@\"\n",
                    encoding="utf-8",
                )
                python3.chmod(0o755)
                (scratch_root / "home/.zprofile").write_text(
                    f"export PATH={shlex.quote(str(analysis_bin))}:\"$PATH\"\n",
                    encoding="utf-8",
                )
                environment["PATH"] = f"{analysis_bin}{os.pathsep}{inherited_path}"
            else:
                environment["PATH"] = inherited_path
            environment["TMPDIR"] = str(scratch_root)
            environment["BIOMARL_SYMBOLIC_MOUNT_MAP"] = json.dumps(
                mounts, sort_keys=True
            )
            if spec.profile in _PROPOSAL_PROFILES:
                if self.codex_home is not None:
                    environment["CODEX_HOME"] = self.codex_home
                for name in spec.environment.secret_refs:
                    if name not in self.secrets:
                        raise ValueError(
                            f"Local-process secret reference is unavailable: {name}"
                        )
                    environment[name] = self.secrets[name]
            elif spec.environment.secret_refs:
                raise ValueError("Local-process policy workers may not receive secrets")
            if spec.profile in {
                "proposal_codex_analysis",
                "proposal_codex_workspace",
            }:
                preflight = (
                    "from biomarl.utils.trajectory import load_trajectory"
                    if spec.profile == "proposal_codex_analysis"
                    else (
                        "from pathlib import Path; import biomarl; "
                        "root=Path.cwd().resolve(); module=Path(biomarl.__file__).resolve(); "
                        "assert module == root/'biomarl/__init__.py' or root in module.parents, "
                        "f'BioMARL imported outside copied workspace: {module}'"
                    )
                )
                login_shell = shutil.which("zsh") or shutil.which("sh") or "/bin/sh"
                checked = subprocess.run(
                    [
                        login_shell,
                        "-lc",
                        f"python3 -c {shlex.quote(preflight)}",
                    ],
                    cwd=cwd,
                    env=environment,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if checked.returncode != 0:
                    detail = checked.stderr.strip() or checked.stdout.strip()
                    raise ValueError(
                        "Local-process proposal login shell cannot resolve the required "
                        f"BioMARL analysis runtime: {detail}"
                    )
            return _run_process(
                argv,
                cwd=cwd,
                environment=environment,
                stdin=stdin,
                timeout=spec.resources.wall_timeout_seconds,
                stdout_limit=spec.capture.stdout_bytes,
                stderr_limit=spec.capture.stderr_bytes,
                backend=self.name,
                backend_version=None,
                isolation=False,
            )


class SubprocessSandboxBackend(LocalProcessBackend):
    """Backwards-compatible name used by the protocol test suite."""

    name = "subprocess"


class OCISandboxBackend:
    """Docker/Podman adapter for the production sandbox protocol."""

    name = "oci"
    isolation = True

    def __init__(
        self,
        *,
        images: Mapping[str, str],
        engine: str | None = None,
        provider_network: str | None = None,
        secrets: Mapping[str, str] | None = None,
    ):
        self.engine = engine or shutil.which("docker") or shutil.which("podman") or ""
        if not self.engine:
            raise RuntimeError("Neither docker nor podman is available")
        self.images = dict(images)
        self.provider_network = provider_network
        self.secrets = dict(secrets or {})
        version = subprocess.run(
            [self.engine, "--version"], check=False, capture_output=True, text=True
        )
        self.version = version.stdout.strip() or version.stderr.strip() or None

    def launch(
        self,
        spec: SandboxLaunchSpecV1,
        *,
        stdin: bytes | None = None,
    ) -> SandboxProcessResult:
        image = self.images.get(spec.profile)
        if not image:
            raise ValueError(f"No OCI image configured for {spec.profile}")
        if spec.network == "provider-only" and not self.provider_network:
            raise ValueError(
                "proposal_codex requires a preconfigured provider-only OCI network"
            )
        network = "none" if spec.network == "none" else str(self.provider_network)
        argv = [
            self.engine,
            "run",
            "--rm",
            "--interactive",
            "--read-only",
            "--network",
            network,
            "--workdir",
            spec.working_directory,
            "--cpus",
            str(spec.resources.cpu_count),
            "--memory",
            str(spec.resources.memory_bytes),
            "--pids-limit",
            str(spec.resources.pids),
            "--tmpfs",
            f"/scratch:rw,nosuid,nodev,noexec,size={spec.resources.tmpfs_bytes}",
        ]
        for mount in spec.mounts:
            option = (
                f"type=bind,src={Path(mount.source).resolve()},dst={mount.target}"
                + (",readonly" if mount.mode == "ro" else "")
            )
            argv.extend(["--mount", option])
        for name, value in spec.environment.set.items():
            argv.extend(["--env", f"{name}={value}"])
        process_environment = dict(os.environ)
        for name in spec.environment.secret_refs:
            if name not in self.secrets:
                raise ValueError(f"Sandbox secret reference is unavailable: {name}")
            process_environment[name] = self.secrets[name]
            argv.extend(["--env", name])
        for device in spec.resources.gpu_devices:
            argv.extend(["--device", device])
        argv.extend([image, *spec.argv])
        return _run_process(
            argv,
            cwd=str(Path.cwd()),
            environment=process_environment,
            stdin=stdin,
            timeout=spec.resources.wall_timeout_seconds,
            stdout_limit=spec.capture.stdout_bytes,
            stderr_limit=spec.capture.stderr_bytes,
            backend=self.name,
            backend_version=self.version,
            isolation=True,
        )


__all__ = [
    "OCISandboxBackend",
    "LocalProcessBackend",
    "SandboxBackend",
    "SubprocessSandboxBackend",
    "validate_launch_spec",
]
