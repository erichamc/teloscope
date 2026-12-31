#!/usr/bin/env python3
# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Create experiment notebooks inside a Teloscope task capsule."""

from __future__ import annotations

import argparse
from datetime import datetime
import os
from pathlib import Path

INDEX_TABLE_HEADER = "| Session Notebook | Created | High-Level Focus |"
INDEX_TABLE_SEPARATOR = "|---|---|---|"


def _biomarl_repo_root() -> Path:
    return Path(__file__).resolve().parents[4]


def _skill_dir() -> Path:
    return Path(__file__).resolve().parents[1]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create history/experiment_notebook.md inside a Teloscope task capsule "
            "and scaffold a dated detailed notebook beside it."
        )
    )
    parser.add_argument(
        "--task-root",
        help=(
            "Task capsule root. Defaults to BIOMARL_TASK_ROOT, or to the adjacent "
            "tasks/<slug> checkout when --slug is given."
        ),
    )
    parser.add_argument(
        "--slug",
        help="Task slug used for adjacent-catalog discovery and display.",
    )
    parser.add_argument("--title", help="Notebook title. Defaults to a title-cased slug.")
    parser.add_argument(
        "--task-spec",
        help="Inline task specification text to seed the notebook.",
    )
    parser.add_argument(
        "--task-spec-file",
        help="Path to a file containing task specification text.",
    )
    parser.add_argument(
        "--session-summary",
        default="Initial experiment wave.",
        help=(
            "High-level description of what this dated notebook examines. "
            "Recorded in experiment_notebook.md."
        ),
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing high-level experiment_notebook.md index if present.",
    )
    return parser.parse_args()


def _read_task_spec(args: argparse.Namespace) -> str:
    if args.task_spec and args.task_spec_file:
        raise ValueError("Provide either --task-spec or --task-spec-file, not both.")

    if args.task_spec:
        return args.task_spec.strip()

    if args.task_spec_file:
        path = Path(args.task_spec_file).expanduser().resolve()
        if not path.exists():
            raise FileNotFoundError(f"Task spec file not found: {path}")
        return path.read_text(encoding="utf-8").strip()

    return "TODO: Fill in the task specification."


def _resolve_task_root(args: argparse.Namespace) -> Path:
    configured = args.task_root or os.environ.get("BIOMARL_TASK_ROOT")
    if configured:
        task_root = Path(configured).expanduser().resolve()
        framework_root = _biomarl_repo_root()
        if task_root == framework_root or framework_root in task_root.parents:
            raise ValueError(
                "Task root must not be inside the BioMARL checkout; use the "
                "adjacent tasks catalog for canonical "
                "tasks or workspaces for isolated copies"
            )
        return task_root

    slug = (args.slug or "").strip()
    if slug:
        candidate = (
            _biomarl_repo_root().parent
            / "tasks"
            / slug
        ).resolve()
        if candidate.exists():
            return candidate

    raise ValueError(
        "Provide --task-root (preferred), set BIOMARL_TASK_ROOT, or provide --slug "
        "for an existing adjacent Teloscope catalog task."
    )


def _default_title(slug: str) -> str:
    words = slug.replace("-", " ").replace("_", " ").split()
    if not words:
        return "Experiment"
    return " ".join(word.capitalize() for word in words)


def _render_template(template_text: str, mapping: dict[str, str]) -> str:
    rendered = template_text
    for key, value in mapping.items():
        rendered = rendered.replace(f"{{{{{key}}}}}", value)
    return rendered


def _alpha_suffix(index: int) -> str:
    if index < 0:
        raise ValueError("Suffix index must be non-negative.")

    chars: list[str] = []
    value = index
    while True:
        value, remainder = divmod(value, 26)
        chars.append(chr(ord("a") + remainder))
        if value == 0:
            break
        value -= 1
    return "".join(reversed(chars))


def _next_dated_notebook_path(experiment_dir: Path, date_prefix: str) -> Path:
    base_path = experiment_dir / f"{date_prefix}_experiment_notebook.md"
    if not base_path.exists():
        return base_path

    suffix_index = 0
    while True:
        suffix = _alpha_suffix(suffix_index)
        candidate = experiment_dir / f"{date_prefix}{suffix}_experiment_notebook.md"
        if not candidate.exists():
            return candidate
        suffix_index += 1


def _normalize_table_cell(value: str) -> str:
    normalized = " ".join(value.split())
    return normalized.replace("|", "\\|")


def _append_session_reference(index_path: Path, row: str) -> None:
    text = index_path.read_text(encoding="utf-8")
    lines = text.splitlines()

    if row in lines:
        return

    try:
        header_idx = lines.index(INDEX_TABLE_HEADER)
    except ValueError:
        appendix = (
            "\n## Experiment Session Index\n\n"
            f"{INDEX_TABLE_HEADER}\n"
            f"{INDEX_TABLE_SEPARATOR}\n"
            f"{row}\n"
        )
        index_path.write_text(f"{text.rstrip()}\n{appendix}", encoding="utf-8")
        return

    separator_idx = header_idx + 1
    if separator_idx >= len(lines) or lines[separator_idx] != INDEX_TABLE_SEPARATOR:
        raise ValueError(
            f"Malformed session index table in {index_path}: "
            "missing expected separator row."
        )

    insert_idx = separator_idx + 1
    while insert_idx < len(lines) and lines[insert_idx].startswith("|"):
        insert_idx += 1

    lines.insert(insert_idx, row)
    index_path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")


def main() -> None:
    args = _parse_args()
    task_root = _resolve_task_root(args)
    slug = (args.slug or task_root.name).strip()
    if not slug:
        raise ValueError("Task slug must not be empty.")

    notebook_dir = task_root / "history"
    index_notebook_path = notebook_dir / "experiment_notebook.md"

    index_template_path = _skill_dir() / "assets" / "experiment_notebook_template.md"
    if not index_template_path.exists():
        raise FileNotFoundError(f"Template not found: {index_template_path}")
    session_template_path = _skill_dir() / "assets" / "experiment_session_notebook_template.md"
    if not session_template_path.exists():
        raise FileNotFoundError(f"Template not found: {session_template_path}")

    title = (args.title or _default_title(slug)).strip() or "Experiment"
    task_spec = _read_task_spec(args)
    now_dt = datetime.now()
    now = now_dt.strftime("%Y-%m-%d %H:%M")
    date_prefix = now_dt.strftime("%d%m%Y")
    session_notebook_path = _next_dated_notebook_path(notebook_dir, date_prefix)
    session_notebook_name = session_notebook_path.name
    session_summary = _normalize_table_cell(args.session_summary.strip() or "Initial experiment wave.")

    index_template_text = index_template_path.read_text(encoding="utf-8")
    index_notebook_text = _render_template(
        index_template_text,
        {
            "TITLE": title,
            "DATE": now,
            "SLUG": slug,
            "TASK_ROOT": str(task_root),
            "TASK_SPEC": task_spec,
            "SESSION_NOTEBOOK": session_notebook_name,
            "SESSION_SUMMARY": session_summary,
        },
    )
    session_template_text = session_template_path.read_text(encoding="utf-8")
    session_notebook_text = _render_template(
        session_template_text,
        {
            "TITLE": title,
            "DATE": now,
            "SLUG": slug,
            "TASK_ROOT": str(task_root),
            "TASK_SPEC": task_spec,
            "SESSION_NOTEBOOK": session_notebook_name,
        },
    )

    notebook_dir.mkdir(parents=True, exist_ok=True)

    index_created = False
    if not index_notebook_path.exists() or args.force:
        index_notebook_path.write_text(index_notebook_text, encoding="utf-8")
        index_created = True

    if not index_created:
        row = f"| `{session_notebook_name}` | {now} | {session_summary} |"
        _append_session_reference(index_notebook_path, row)

    session_notebook_path.write_text(session_notebook_text, encoding="utf-8")

    print(f"Task capsule: {task_root}")
    print(f"Experiment history folder: {notebook_dir}")
    if index_created:
        print(f"Created high-level notebook index: {index_notebook_path}")
    else:
        print(f"Updated high-level notebook index: {index_notebook_path}")
    print(f"Created detailed notebook: {session_notebook_path}")


if __name__ == "__main__":
    main()
