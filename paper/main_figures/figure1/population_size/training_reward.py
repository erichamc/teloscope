# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Plot the recorded training reward for the seed used in the checkpoint panel."""

from pathlib import Path
from importlib.util import find_spec

import matplotlib as mpl
mpl.use("Agg")
import numpy as np

from biomarl.viz import plotting
from figure1_layout import OUT, TRAINING_WIDTHS, panel


RUN = "run-20260604_112428-5omqa0uf"
ARTIFACT = "popsize_varfield_t4_16_nomut_gateoff_mindiv16_schedlin_prod1e7_l40s_ckpt4"


def main():
    metrics = Path(__file__).resolve().parents[4] / "tasks/population_size/runs/training-checkpoints/metrics/metrics_time_env.npz"
    with np.load(metrics) as history:
        # The trainer already averaged each environment's reward over 512 rollout steps.
        values = history["global_reward"]
        if values.shape != (512, 128, 1) or not np.isfinite(values).all():
            raise ValueError(f"Incomplete or unexpected reward history in {metrics}")
        reward = values[:, :, 0].mean(axis=1, dtype=np.float64)
    updates = np.arange(1, len(reward) + 1)

    with mpl.rc_context():
        plotting.apply_style()
        plotting.set_plot_params()
        # Match the adjacent plot area, omitting its right-hand annotation margin.
        fig, ax = panel((65, TRAINING_WIDTHS[1]))
        ax.plot(updates, reward, color="#262626", linewidth=.65)
        ax.set(xlim=(0, 512), xticks=[0, 256, 512], xlabel="Training updates",
               ylim=(0, 1), yticks=[0, .5, 1], yticklabels=["0", "0.5", "1"],
               ylabel="Mean reward")
        plotting.conform_style(ax)
        with mpl.rc_context({"savefig.bbox": None, "svg.fonttype": "none"}):
            plotting.save_figure(fig, OUT / "training_reward", formats=("pdf", "svg", "png"), dpi=400)


if __name__ == "__main__":
    main()
