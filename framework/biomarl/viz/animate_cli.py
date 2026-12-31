# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Argument schema shared by animation bootstrap and runtime execution."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

from biomarl.viz.render_cli import add_common_movie_arguments, add_render_style_arguments


def build_parser(*, include_task_root: bool = False) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Render a movie from a BioMARL training artifact.")
    parser.add_argument(
        "artifact_dir",
        type=Path,
        help="Path to artifact directory (containing metadata.json).",
    )
    if include_task_root:
        runtime_group = parser.add_mutually_exclusive_group()
        runtime_group.add_argument(
            "--task-root",
            type=Path,
            default=None,
            help="Explicit local task capsule used to select the animation runtime.",
        )
        runtime_group.add_argument(
            "--canonical-manifest",
            type=Path,
            default=None,
            help="Canonical manifest used to reconstruct an exact animation runtime.",
        )
        parser.add_argument(
            "--canonical-destination-root",
            type=Path,
            default=None,
            help=(
                "Empty destination where the selected canonical runtime is "
                "reconstructed; required with --canonical-manifest."
            ),
        )
        parser.add_argument(
            "--framework-root",
            type=Path,
            default=None,
            help=(
                "BioMARL source checkout used to lazily build a missing local "
                "dev replay runtime. Defaults to BIOMARL_FRAMEWORK_ROOT or the "
                "checkout providing biomarl-animate."
            ),
        )
    add_common_movie_arguments(
        parser,
        output_help="Output mp4 path (default: <artifact_dir>/animation.mp4).",
    )
    policy_group = parser.add_mutually_exclusive_group()
    policy_group.add_argument(
        "--random-policy",
        "--random-initialized-policy",
        "--random-init-policy",
        dest="random_policy",
        action="store_true",
        help=(
            "Ignore saved learned params and rollout with a freshly initialized "
            "policy network using the artifact policy metadata."
        ),
    )
    policy_group.add_argument(
        "--random-actions",
        action="store_true",
        help="Ignore policy networks and rollout with uniform random actions.",
    )
    parser.add_argument(
        "--population-plot",
        action="store_true",
        help=(
            "Also plot the number of living cells of each type over the rollout "
            "(<output stem>_population.png, or <artifact_dir>/population.png). "
            "Well-mixed tasks have no movie and always get this plot."
        ),
    )
    add_render_style_arguments(parser)
    return parser


def parse_args(
    argv: Optional[Sequence[str]] = None,
    *,
    include_task_root: bool = False,
) -> argparse.Namespace:
    return build_parser(include_task_root=include_task_root).parse_args(argv)


__all__ = ["build_parser", "parse_args"]
