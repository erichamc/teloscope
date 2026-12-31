#!/usr/bin/env python3
# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Pre-validate an HPC runner command locally before launch."""

from __future__ import annotations

import argparse
import itertools
import math
import re
import shlex
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

from hydra import compose, initialize_config_dir, initialize_config_module
from hydra.core.override_parser.overrides_parser import OverridesParser


_FORBIDDEN_METADATA_KEYS = {"config_id"}
_REDIRECTION_TOKENS = {">", "1>", "2>", "<", ">>", "1>>", "2>>", "2>&1"}
_TYPED_GRES_RE = re.compile(r"^gpu:([^:]+):(\d+)$")
_BRACKET_INDEX_RE = re.compile(r"\[(\d+)\]")


@dataclass(frozen=True)
class ParsedCommand:
    normalized_command: str
    tokens: list[str]
    overrides: list[str]
    config_name: str
    config_path: Path | None
    has_multirun: bool
    runner_kind: str
    runner_index: int


@dataclass
class ValidationReport:
    normalized_command: str = ""
    overrides: list[str] = field(default_factory=list)
    sweep_dimensions: list[tuple[str, int]] = field(default_factory=list)
    sweep_cardinality: int = 1
    compose_checks_run: int = 0
    compose_checks_total: int = 0
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.errors


def normalize_command_text(text: str) -> str:
    parts: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.endswith("\\"):
            line = line[:-1].strip()
        parts.append(line)
    return " ".join(parts).strip()


def _is_uv_token(token: str) -> bool:
    return Path(token).name == "uv"


def _is_python_token(token: str) -> bool:
    return Path(token).name in {"python", "python3"}


def _is_runner_token(token: str) -> bool:
    return Path(token).as_posix().endswith("scripts/runner.py")


def _is_installed_runner_token(token: str) -> bool:
    return Path(token).name == "biomarl-train"


def _parse_runner_post_args(
    post_runner_tokens: Sequence[str],
) -> tuple[list[str], str, Path | None, bool]:
    overrides: list[str] = []
    config_name = "runner"
    config_path: Path | None = None
    has_multirun = False

    idx = 0
    while idx < len(post_runner_tokens):
        token = post_runner_tokens[idx]

        if token in _REDIRECTION_TOKENS or token.startswith("2>") or token.startswith("1>"):
            break

        if token in {"--multirun", "-m"}:
            has_multirun = True
            idx += 1
            continue

        if token in {"--config-name", "--config-path"}:
            if idx + 1 >= len(post_runner_tokens):
                break
            value = post_runner_tokens[idx + 1]
            if token == "--config-name":
                config_name = value
            else:
                config_path = Path(value)
            idx += 2
            continue

        if token.startswith("--config-name="):
            config_name = token.split("=", 1)[1]
            idx += 1
            continue

        if token.startswith("--config-path="):
            config_path = Path(token.split("=", 1)[1])
            idx += 1
            continue

        if token.startswith("-"):
            idx += 1
            continue

        overrides.append(token)
        idx += 1

    return overrides, config_name, config_path, has_multirun


def parse_runner_command(command: str) -> tuple[ParsedCommand | None, list[str]]:
    errors: list[str] = []
    normalized = normalize_command_text(command)
    if not normalized:
        return None, ["Command is empty after normalization."]

    try:
        tokens = shlex.split(normalized)
    except ValueError as exc:
        return None, [f"Failed to parse shell command quoting: {exc}"]

    runner_indices = [
        idx
        for idx, token in enumerate(tokens)
        if _is_runner_token(token) or _is_installed_runner_token(token)
    ]
    if not runner_indices:
        return None, ["Command must invoke `biomarl-train` or `python scripts/runner.py`."]
    runner_idx = runner_indices[-1]
    runner_kind = "installed" if _is_installed_runner_token(tokens[runner_idx]) else "source"

    if runner_kind == "source":
        python_idx = max(
            (idx for idx in range(runner_idx) if _is_python_token(tokens[idx])),
            default=-1,
        )
        if python_idx < 0:
            errors.append("Missing `python` before `scripts/runner.py`.")

        run_idx = max(
            (idx for idx in range(max(python_idx, 0)) if tokens[idx] == "run"),
            default=-1,
        )
        if run_idx < 0:
            errors.append("Missing `uv run` segment before `python scripts/runner.py`.")

        if run_idx >= 0 and not any(_is_uv_token(token) for token in tokens[:run_idx]):
            errors.append("Missing `uv` executable before `run`.")

    post_runner_tokens = tokens[runner_idx + 1 :]
    overrides, config_name, config_path, has_multirun = _parse_runner_post_args(post_runner_tokens)
    if not has_multirun:
        errors.append("Runner command must include `--multirun` for HPC launch validation.")

    parsed = ParsedCommand(
        normalized_command=normalized,
        tokens=tokens,
        overrides=overrides,
        config_name=config_name,
        config_path=config_path,
        has_multirun=has_multirun,
        runner_kind=runner_kind,
        runner_index=runner_idx,
    )
    return parsed, errors


def _override_to_string(override: Any, *, value_override: str | None = None) -> str:
    if override.is_delete():
        return f"~{override.key_or_group}"
    if override.is_force_add():
        prefix = "++"
    elif override.is_add():
        prefix = "+"
    else:
        prefix = ""
    value = value_override if value_override is not None else override.get_value_string()
    return f"{prefix}{override.key_or_group}={value}"


def _last_override_value(parsed_overrides: Sequence[Any], key: str) -> str | None:
    value: str | None = None
    for override in parsed_overrides:
        if override.key_or_group != key or override.is_delete():
            continue
        value = override.get_value_string()
    return value


def _suggest_dot_index(override_text: str) -> str:
    if "=" not in override_text:
        return _BRACKET_INDEX_RE.sub(lambda match: f".{match.group(1)}", override_text)
    key, value = override_text.split("=", 1)
    key = _BRACKET_INDEX_RE.sub(lambda match: f".{match.group(1)}", key)
    return f"{key}={value}"


def _build_override_options(parsed_overrides: Sequence[Any]) -> list[list[str]]:
    options: list[list[str]] = []
    for override in parsed_overrides:
        if override.is_sweep_override():
            values = list(override.sweep_string_iterator())
            options.append([_override_to_string(override, value_override=value) for value in values])
        else:
            options.append([_override_to_string(override)])
    return options


def expand_override_combinations(overrides: Sequence[str]) -> list[list[str]]:
    override_parser = OverridesParser.create()
    parsed_overrides = override_parser.parse_overrides(list(overrides))
    override_options = _build_override_options(parsed_overrides)
    if not override_options:
        return [[]]
    return [list(combo) for combo in itertools.product(*override_options)]


def resolve_config_dir(parsed: ParsedCommand, *, repo_root: Path) -> Path:
    config_dir = parsed.config_path if parsed.config_path is not None else repo_root / "configs"
    if not config_dir.is_absolute():
        config_dir = (repo_root / config_dir).resolve()
    return config_dir


def config_initialization_context(parsed: ParsedCommand, *, repo_root: Path, job_name: str):
    """Return Hydra initialization for either installed or source runner commands."""
    if parsed.runner_kind == "installed" and parsed.config_path is None:
        return initialize_config_module(
            version_base=None,
            config_module="biomarl.conf",
            job_name=job_name,
        )
    config_dir = resolve_config_dir(parsed, repo_root=repo_root)
    return initialize_config_dir(
        version_base=None,
        config_dir=str(config_dir),
        job_name=job_name,
    )


def _check_compose_variants(
    parsed: ParsedCommand,
    parsed_overrides: Sequence[Any],
    report: ValidationReport,
    *,
    max_compose_checks: int,
    repo_root: Path,
) -> None:
    from biomarl.config.runner_validation import validate_runner_config

    override_options = _build_override_options(parsed_overrides)
    if not override_options:
        override_options = [[]]  # run one baseline compose check

    total_checks = 1
    for option_list in override_options:
        total_checks *= len(option_list)
    report.compose_checks_total = int(total_checks)

    if parsed.runner_kind == "source" or parsed.config_path is not None:
        config_dir = resolve_config_dir(parsed, repo_root=repo_root)
        if not config_dir.exists():
            report.errors.append(f"Hydra config path does not exist: {config_dir}")
            return

    checks_to_run = min(report.compose_checks_total, max_compose_checks)
    report.compose_checks_run = checks_to_run
    if report.compose_checks_total > max_compose_checks:
        report.warnings.append(
            "Compose checks truncated: "
            f"validated {max_compose_checks}/{report.compose_checks_total} combinations."
        )

    combos: Iterable[tuple[str, ...]]
    if override_options == [[]]:
        combos = [tuple()]
    else:
        combos = itertools.product(*override_options)

    with config_initialization_context(
        parsed,
        repo_root=repo_root,
        job_name="hpc_prevalidate",
    ):
        for combo_idx, combo in enumerate(itertools.islice(combos, checks_to_run), start=1):
            try:
                cfg = compose(config_name=parsed.config_name, overrides=list(combo))
                validate_runner_config(cfg)
            except Exception as exc:  # pragma: no cover - exercised in integration-style tests
                preview = " ".join(combo)
                report.errors.append(
                    f"Runner config validation failed for combination {combo_idx}/{report.compose_checks_total}: {exc}"
                )
                if preview:
                    report.errors.append(f"Failing override set: {preview}")
                break


def prevalidate_command(
    command: str,
    *,
    repo_root: Path | None = None,
    max_compose_checks: int = 128,
) -> ValidationReport:
    report = ValidationReport()
    parsed, parse_errors = parse_runner_command(command)
    if parsed is None:
        report.errors.extend(parse_errors)
        return report

    report.normalized_command = parsed.normalized_command
    report.overrides = list(parsed.overrides)
    report.errors.extend(parse_errors)
    if report.errors:
        return report

    override_parser = OverridesParser.create()
    try:
        parsed_overrides = override_parser.parse_overrides(parsed.overrides)
    except Exception as exc:
        report.errors.append(f"Hydra override parse failed: {exc}")
        for override_text in parsed.overrides:
            key_text = override_text.split("=", 1)[0]
            if "[" in key_text and "]" in key_text:
                report.errors.append(
                    "List index syntax must use dots in this launcher path. "
                    f"Use `{_suggest_dot_index(override_text)}`."
                )
        return report

    sweep_sizes: list[int] = []
    for override in parsed_overrides:
        key = override.key_or_group

        if key in _FORBIDDEN_METADATA_KEYS:
            report.errors.append(
                f"Override `{key}` is notebook metadata, not a Hydra config key. Remove it before launch."
            )

        if key == "logging.wandb.notes" and override.is_sweep_override():
            report.warnings.append(
                "`logging.wandb.notes` is being swept; unescaped commas create extra jobs. "
                "Quote or escape commas if this was not intentional."
            )

        if override.is_sweep_override():
            values = list(override.sweep_string_iterator())
            report.sweep_dimensions.append((key, len(values)))
            sweep_sizes.append(len(values))

    report.sweep_cardinality = int(math.prod(sweep_sizes)) if sweep_sizes else 1

    has_launcher_group = any(
        (override.key_or_group == "hydra/launcher" and not override.is_delete())
        for override in parsed_overrides
    )
    touches_launcher_fields = any(
        override.key_or_group.startswith("hydra.launcher.") for override in parsed_overrides
    )
    if touches_launcher_fields and not has_launcher_group:
        report.errors.append(
            "Command sets `hydra.launcher.*` overrides without selecting a launcher. "
            "Add `hydra/launcher=submitit_biomarl`."
        )

    compute_mode = _last_override_value(parsed_overrides, "compute")
    if compute_mode == "slurm":
        if _last_override_value(parsed_overrides, "compute.device") is None:
            report.warnings.append("`compute=slurm` is set without `compute.device`.")
        if _last_override_value(parsed_overrides, "compute.num_envs") is None:
            report.warnings.append(
                "`compute=slurm` is set without `compute.num_envs`; this can fail local conversion checks."
            )

    gres_value = _last_override_value(parsed_overrides, "hydra.launcher.additional_parameters.gres")
    if gres_value is not None:
        gres_unquoted = gres_value.strip("'\"")
        typed_match = _TYPED_GRES_RE.match(gres_unquoted)
        if typed_match is not None:
            gpu_type = typed_match.group(1)
            gpus_per_node_value = _last_override_value(parsed_overrides, "hydra.launcher.gpus_per_node")
            if gpu_type and gpu_type != "1" and gpus_per_node_value != "null":
                report.warnings.append(
                    "Typed GRES override detected without `hydra.launcher.gpus_per_node=null`; "
                    "this can produce submitit/Slurm GRES conflicts."
                )

    if report.errors:
        return report

    root = repo_root if repo_root is not None else Path(__file__).resolve().parents[1]
    _check_compose_variants(
        parsed,
        parsed_overrides,
        report,
        max_compose_checks=max_compose_checks,
        repo_root=root,
    )
    return report


def _format_report(report: ValidationReport) -> str:
    lines: list[str] = []
    lines.append(f"Normalized command: {report.normalized_command or '<unavailable>'}")
    lines.append(f"Overrides: {len(report.overrides)}")
    lines.append(f"Sweep cardinality: {report.sweep_cardinality}")
    lines.append(
        f"Compose checks: {report.compose_checks_run}/{report.compose_checks_total or 0}"
    )

    if report.sweep_dimensions:
        lines.append("Sweep dimensions:")
        for key, size in report.sweep_dimensions:
            lines.append(f"- {key}: {size}")

    if report.warnings:
        lines.append("Warnings:")
        for warning in report.warnings:
            lines.append(f"- {warning}")

    if report.errors:
        lines.append("Errors:")
        for error in report.errors:
            lines.append(f"- {error}")
    else:
        lines.append("Validation passed.")

    return "\n".join(lines)


def _read_command_input(command: str | None, command_file: str | None) -> str:
    if bool(command) == bool(command_file):
        raise ValueError("Provide exactly one of --command or --command-file.")
    if command_file is not None:
        return Path(command_file).read_text(encoding="utf-8")
    assert command is not None
    return command


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Pre-validate an HPC Hydra runner command.")
    parser.add_argument("--command", type=str, help="Single-line command string to validate.")
    parser.add_argument(
        "--command-file",
        type=str,
        help="Path to a command file (multi-line commands with trailing backslashes are supported).",
    )
    parser.add_argument(
        "--max-compose-checks",
        type=int,
        default=128,
        help="Maximum number of sweep combinations to hydra-compose locally (default: 128).",
    )
    parser.add_argument(
        "--strict-warnings",
        action="store_true",
        help="Treat warnings as failures (non-zero exit).",
    )
    args = parser.parse_args(argv)

    try:
        input_command = _read_command_input(args.command, args.command_file)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    report = prevalidate_command(
        input_command,
        max_compose_checks=max(1, int(args.max_compose_checks)),
    )
    print(_format_report(report))

    if report.errors:
        return 2
    if args.strict_warnings and report.warnings:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
