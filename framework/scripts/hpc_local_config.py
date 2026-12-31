#!/usr/bin/env python3
# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Read values from configs/local_config.yaml."""

from __future__ import annotations

import argparse

from biomarl.utils.hpc import get_local_config_value


def main() -> None:
    parser = argparse.ArgumentParser(description="Read values from configs/local_config.yaml")
    parser.add_argument(
        "--config",
        default="configs/local_config.yaml",
        help="Path to local config YAML",
    )
    parser.add_argument(
        "--get",
        required=True,
        help="Dot-separated key to read (example: hpc.ssh_host)",
    )
    args = parser.parse_args()

    try:
        value = get_local_config_value(args.get, config_path=args.config)
    except KeyError as exc:
        raise SystemExit(f"Missing key: {exc.args[0]}") from exc

    print(value)


if __name__ == "__main__":
    main()
