#!/usr/bin/env bash
# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

#SBATCH --job-name=teloscope-first
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --gres=gpu:1
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=teloscope-first-%j.log

# Submit from the Teloscope root after preparing .venv-gpu on shared storage.
# Partition, account and any site-specific resource flags belong on sbatch.
set -euo pipefail
: "${SLURM_JOB_ID:?Submit this script with sbatch from the Teloscope root}"
: "${SLURM_SUBMIT_DIR:?Missing Slurm submission directory}"
cd "$SLURM_SUBMIT_DIR"
example="$PWD/.venv-gpu/bin/biomarl-example"
if [[ ! -x "$example" || ! -d framework/examples/population_size ]]; then
    echo "Prepare .venv-gpu and submit from the Teloscope root. See docs/compute.md." >&2
    exit 1
fi

# Keep logs and the runner summary separate from other jobs.
mkdir -p runs/first-gpu
work=$(mktemp -d "$PWD/runs/first-gpu/${SLURM_JOB_ID}.XXXXXXXX")
echo "Job directory: $work"
cd "$work"
"$example" machine
"$example" train population_size --gpu --updates 1
test -s runner_summary.json
echo "Completed one GPU training update. Summary: $work/runner_summary.json"
