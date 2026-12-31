#!/usr/bin/env bash
# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
framework_root="$(cd "${script_dir}/.." && pwd)"
uv_bin="${BIOMARL_UV_BIN:-uv}"
python_version="${BIOMARL_BOOTSTRAP_PYTHON:-3.13}"

export PYTHONPATH="${framework_root}${PYTHONPATH:+:${PYTHONPATH}}"
exec "${uv_bin}" run --no-project --offline --python "${python_version}" \
  --with pyyaml python -m biomarl.workspace "$@"
