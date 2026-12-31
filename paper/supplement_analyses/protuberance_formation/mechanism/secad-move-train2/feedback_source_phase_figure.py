# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Plot first entry and later height occupancy from paired source-cue experiments."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from biomarl.viz import plotting


HERE = Path(__file__).resolve().parent
GREEN, RUST, INK = "#19695f", "#aa512e", "#253b37"


def tall_hours(episode, arm):
    bits = bytes.fromhex(episode["reference"][arm]["tall_bits"])
    return np.unpackbits(np.frombuffer(bits, dtype=np.uint8), bitorder="little")


def main():
    path = HERE / "evidence/illustrated-feedback/phase-context.json"
    episodes = json.loads(path.read_text())["episodes"]
    tall_at_fork = [e for e in episodes if e["reference"]["native"]["at_switch"]]
    plotting.apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 2.85))
    fig.subplots_adjust(left=.103, right=.982, wspace=.34, bottom=.23, top=.72)
    for ax, title, letters in zip(axes, ("First reaching a tall bud", "After an established bud loses the cue"), ("A", "B")):
        plotting.conform_style(ax, color=INK, font_size=9, major_tick_length=3)
        ax.grid(False)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title(f"{letters}    {title}", loc="left", color=INK, fontsize=10.3, weight="bold", pad=10)
        ax.set(ylim=(-2, 103), yticks=[0, 50, 100], xlabel="Simulated hour")
    for arm, color, style in (("native", GREEN, "-"), ("early", RUST, "--")):
        histories = np.array([tall_hours(e, arm)[:128] for e in episodes])
        ever = np.maximum.accumulate(histories, axis=1).mean(axis=0) * 100
        axes[0].step(np.arange(129), np.r_[0, ever], where="post", color=color, ls=style, lw=1.8)
    for arm, color, style in (("native", GREEN, "-"), ("late", RUST, "--")):
        histories = np.array([tall_hours(e, arm)[127:] for e in tall_at_fork])
        axes[1].plot(np.arange(128, 257), histories.mean(axis=0)*100, color=color, ls=style, lw=1.5,
                             label="Full cue" if arm=="native" else "Cue withheld")
    axes[0].set(xlim=(0, 128), xticks=[0, 64, 128], ylabel="Ever tall (% of 32 tissues)")
    axes[1].set(xlim=(128, 256), xticks=[128, 192, 256], ylabel=f"Currently tall (% of {len(tall_at_fork)})")
    fig.legend(*axes[1].get_legend_handles_labels(), loc="upper center", ncol=2,
               frameon=False, bbox_to_anchor=(.5,1.012), fontsize=9.2)
    plotting.save_figure(fig, HERE/"illustrations/feedback_source_phase", dpi=206, transparent=False)


if __name__ == "__main__":
    main()
