#!/usr/bin/env python3
# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Copy a trained run into a starter example as its included policy.

Usage
-----
python scripts/package_example_policy.py runs/artifacts/<run> examples/<name>

Writes ``examples/<name>/trained/`` with only what a replay needs:
``metadata.json``, ``configs/`` and ``params/``. Checkpoints and per-update
metrics stay behind. Absolute paths recorded in the metadata are rewritten to
placeholders so the published folder does not describe the machine it was
trained on; the script stops if any still remain.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
from typing import Any, List, Sequence, Tuple

FRAMEWORK_ROOT = Path(__file__).resolve().parent.parent
_KEPT_FOLDERS = ("configs", "params")
_DROPPED_PATH_KEYS = ("metrics", "checkpoints")
_ABSOLUTE_PATH = re.compile(r"(?:^|[\s\"'=:(\[])(/(?:Users|home|root|private|tmp|var|Volumes|mnt|scratch|data)/[^\s\"']*)")


def _replacements(artifact_dir: Path, example_dir: Path, extra: Sequence[str]) -> List[Tuple[str, str]]:
    pairs: List[Tuple[str, str]] = []
    for item in extra:
        prefix, _, label = item.partition("=")
        if not prefix or not label:
            raise SystemExit(f"--strip expects PREFIX=LABEL, got '{item}'")
        pairs.append((prefix, label))
    resolved_run = artifact_dir.resolve()
    roots = [
        (example_dir.resolve(), f"examples/{example_dir.name}"),
        (FRAMEWORK_ROOT.resolve(), "<biomarl>"),
        (resolved_run.parent, "<runs>"),
        (Path.home().resolve(), "~"),
    ]
    # Runs are saved under <working folder>/runs/artifacts/<run>, and the
    # metadata also records that working folder.
    if len(resolved_run.parents) > 2:
        roots.append((resolved_run.parents[2], "<workdir>"))
    for path, label in roots:
        pairs.append((str(path), label))
        pairs.append((path.as_uri(), label))
    # Longest prefix first, so a folder inside the checkout wins over the checkout.
    return sorted(pairs, key=lambda pair: len(pair[0]), reverse=True)


def _scrub(node: Any, pairs: Sequence[Tuple[str, str]]) -> Any:
    if isinstance(node, dict):
        return {key: _scrub(value, pairs) for key, value in node.items()}
    if isinstance(node, list):
        return [_scrub(value, pairs) for value in node]
    if isinstance(node, str):
        for prefix, label in pairs:
            node = node.replace(prefix, label)
        return node
    return node


def _remaining_paths(node: Any, where: str = "") -> List[str]:
    if isinstance(node, dict):
        return [hit for key, value in node.items() for hit in _remaining_paths(value, f"{where}.{key}")]
    if isinstance(node, list):
        return [hit for index, value in enumerate(node) for hit in _remaining_paths(value, f"{where}[{index}]")]
    if isinstance(node, str) and _ABSOLUTE_PATH.search(node):
        return [f"{where}: {node}"]
    return []


def package(artifact_dir: Path, example_dir: Path, *, strip: Sequence[str] = (), force: bool = False) -> Path:
    metadata_path = artifact_dir / "metadata.json"
    if not metadata_path.is_file():
        raise SystemExit(f"{artifact_dir} is not a training run: metadata.json is missing.")
    if not (example_dir / "example.yaml").is_file():
        raise SystemExit(f"{example_dir} is not an example folder: example.yaml is missing.")
    destination = example_dir / "trained"
    if destination.exists():
        if not force:
            raise SystemExit(f"{destination} already exists; pass --force to replace it.")
        shutil.rmtree(destination)

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    for key in _DROPPED_PATH_KEYS:
        metadata.get("paths", {}).pop(key, None)
    metadata.pop("metrics", None)
    metadata.pop("checkpoint", None)
    pairs = _replacements(artifact_dir, example_dir, strip)
    metadata = _scrub(metadata, pairs)
    remaining = _remaining_paths(metadata)

    configs = {}
    for folder in _KEPT_FOLDERS:
        for source in sorted((artifact_dir / folder).rglob("*")):
            if source.is_file() and source.suffix == ".json":
                document = _scrub(json.loads(source.read_text(encoding="utf-8")), pairs)
                remaining.extend(_remaining_paths(document, f"{folder}/{source.name}"))
                configs[source] = document
    if remaining:
        listing = "\n  ".join(remaining)
        raise SystemExit(
            "Machine-specific paths would be published. Add --strip PREFIX=LABEL for each:\n  "
            + listing
        )

    destination.mkdir(parents=True)
    for folder in _KEPT_FOLDERS:
        for source in sorted((artifact_dir / folder).rglob("*")):
            if not source.is_file():
                continue
            target = destination / source.relative_to(artifact_dir)
            target.parent.mkdir(parents=True, exist_ok=True)
            if source in configs:
                target.write_text(json.dumps(configs[source], indent=2) + "\n", encoding="utf-8")
            else:
                shutil.copyfile(source, target)
    (destination / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return destination


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("artifact_dir", type=Path, help="The training run to publish.")
    parser.add_argument("example_dir", type=Path, help="The example folder that receives trained/.")
    parser.add_argument(
        "--strip",
        action="append",
        default=[],
        metavar="PREFIX=LABEL",
        help="Rewrite another absolute path prefix found in the run's metadata.",
    )
    parser.add_argument("--force", action="store_true", help="Replace an existing trained/ folder.")
    args = parser.parse_args(argv)
    destination = package(args.artifact_dir, args.example_dir, strip=args.strip, force=args.force)
    size = sum(path.stat().st_size for path in destination.rglob("*") if path.is_file())
    print(f"Wrote {destination} ({size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
