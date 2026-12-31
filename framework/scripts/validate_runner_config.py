#!/usr/bin/env python3
# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Validate a Hydra runner config without importing the training entrypoint."""

from __future__ import annotations

import argparse
from pathlib import Path

from omegaconf import OmegaConf

from biomarl.config.runner_validation import compose_and_validate_runner_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("overrides", nargs="*", help="Hydra overrides to validate.")
    parser.add_argument("--config-name", default="runner", help="Hydra config name to compose.")
    parser.add_argument(
        "--config-dir",
        default=None,
        help="Hydra config directory. Defaults to <repo>/configs.",
    )
    parser.add_argument(
        "--yaml",
        action="store_true",
        help="Print the composed config YAML after successful validation.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    config_dir = Path(args.config_dir).resolve() if args.config_dir else None
    result = compose_and_validate_runner_config(
        list(args.overrides),
        config_dir=config_dir,
        config_name=args.config_name,
    )

    if args.yaml:
        print(OmegaConf.to_yaml(result.cfg, resolve=False), end="")
        return

    print(
        "Runner config validation passed "
        f"(config={args.config_name}, experiment_types={len(result.experiment.types)})."
    )


if __name__ == "__main__":
    main()
