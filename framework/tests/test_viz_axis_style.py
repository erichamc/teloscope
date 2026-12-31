# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import pytest

from biomarl.viz import plotting


@pytest.mark.parametrize("setup", [plotting.apply_style, plotting.set_plot_params, plotting.conform_style])
def test_axis_dimensions_in_points(setup):
    with mpl.rc_context({"axes.linewidth": 3, "xtick.major.pad": 8, "ytick.major.size": 9}):
        if setup is plotting.conform_style:
            fig, ax = plt.subplots()
            setup(ax)
        else:
            setup()
            fig, ax = plt.subplots()
        try:
            assert all(spine.get_linewidth() == .5 for spine in ax.spines.values())
            for axis in (ax.xaxis, ax.yaxis):
                tick = axis.get_major_ticks()[0]
                assert tick.tick1line.get_markeredgewidth() == .5
                assert tick.tick1line.get_markersize() == 2.5
                assert tick.get_pad() == 2
        finally:
            plt.close(fig)
