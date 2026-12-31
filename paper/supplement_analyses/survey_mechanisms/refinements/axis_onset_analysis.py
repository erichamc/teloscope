# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Validate the frozen axis-onset cohort and plot hourly contrast and establishment."""
import argparse
import csv
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t as student

from biomarl.viz import plotting
from measure import axis_stats, write

HERE = Path(__file__).resolve().parent
SEEDS = range(81101, 81149)
CHALLENGES = ("initial_Aplus", "initial_Bplus", "D_off_early", "D_rescue8", "redistribute_A")
ORDINARY = ("network", "induction", "refined", "base_response", "base_source", "survey")


@lru_cache(maxsize=8)
def transport_kernel(positions):
    """Impulse from each cell to the two components of the field dipole at cell sites."""
    xy = np.array(positions)
    dx = 10 / 64
    deposits = np.zeros((len(xy), 64, 64))
    for i, point in enumerate(xy/dx - .5):
        y, x = np.floor(point).astype(int)
        fy, fx = point % 1
        deposits[i, y:y+2, x:x+2] = np.outer([1-fy,fy], [1-fx,fx])
    weights = (xy-xy.mean(0)).T @ deposits.reshape(len(xy), -1) / len(xy)
    mu = 2 - 2*np.cos(2*np.pi*np.fft.fftfreq(64))
    rate = .2 + .02*(mu[:,None] + mu[None,:])/dx**2
    impulses = np.fft.fft2(deposits)
    kernel = []
    for age in range(1, 25):
        fields = np.fft.ifft2(impulses*np.exp(-age*rate)).real
        kernel.append(fields.reshape(len(xy), -1) @ weights.T / dx**2)
    return np.array(kernel)


def inspect(data, score):
    contrast = data["pole_contrast"].astype(float)
    if contrast.shape != (192,) or not np.isclose(score, data["global_reward"].mean(dtype=float), atol=1e-10, rtol=0):
        raise ValueError("Hourly axis replay differs from the ledger")
    crossings = np.flatnonzero(np.convolve((contrast >= 2).astype(int), np.ones(3), "valid") == 3)
    xy = data["A_pos"][0].astype(float)
    kernel = transport_kernel(tuple(map(tuple, xy)))
    xy -= xy.mean(axis=0)
    flux = data["A_flux"][:, :, 0].astype(float)
    directed = np.linalg.norm(flux @ xy, axis=1) / len(xy)
    # Given measured release, predict the directional field using only passive
    # transport. Index t+1 in the pre-action observation is post-hour t+1.
    predicted = np.array([np.einsum("ac,acd->d", flux[t::-1], kernel[:t+1]) for t in range(24)])
    observed = data["A_obs"][1:25,:,2] @ xy / len(xy)
    return dict(field_model_rmse=np.sqrt(np.mean((predicted-observed)**2)),
                field_observed_rms=np.sqrt(np.mean(observed**2)),
                field_h9=np.linalg.norm(observed[8]), seed_only_h9=np.linalg.norm(flux[0] @ kernel[8]),
                onset_h=int(crossings[0]+1) if len(crossings) else "", early=contrast[7:24].mean(),
                late=contrast[96:].mean(), score=score, h1=contrast[0], h9=contrast[8],
                flux_h1=directed[0], flux_h9=directed[8], flux_h5_12=directed[4:12].mean(),
                d_before_h3=data["A_obs"][2,:,5].mean(), **axis_stats(data)), contrast


def collect(raw):
    rows, curves = [], {}
    first_packets = {}
    for condition in ("native", *CHALLENGES):
        for arm in ORDINARY if condition == "native" else ("network", "refined"):
            traces = []
            with (raw/f"009-{arm}-{condition}-{SEEDS.start}.csv").open() as f:
                ledger = list(csv.DictReader(f))
            if [int(r["seed"]) for r in ledger] != list(SEEDS):
                raise ValueError(f"Unexpected resets for {arm} {condition}")
            for record in ledger:
                seed = int(record["seed"])
                with np.load(raw/f"009-{arm}-{condition}-{seed}.npz") as data:
                    metrics, contrast = inspect(data, float(record["score"]))
                    if arm in ("network", "refined") and condition == "native":
                        first_packets[arm,seed] = data["A_flux"][0,:,0].copy()
                    if condition == "redistribute_A" and not np.array_equal(first_packets[arm,seed], data["A_flux"][0,:,0]):
                        raise ValueError("First-hour per-cell A release changed during redistribution")
                rows.append(dict(case="009", cohort=SEEDS.start, seed=seed, arm=arm, condition=condition, **metrics))
                traces.append(contrast)
            curves[arm,condition] = np.array(traces)
    for arm in ("network", "refined"):
        if not np.array_equal(curves[arm,"native"][:,0], curves[arm,"redistribute_A"][:,0]):
            raise ValueError("First packet changed during redistribution")
    return rows, curves


def plot(rows, curves):
    plotting.apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.25))
    fig.subplots_adjust(left=.068, right=.983, bottom=.19, top=.75, wspace=.37)
    for arm, name, color, style in (
        ("network", "Neural policy", "#245c85", "-"),
        ("induction", "Previous symbolic", "#83858b", "--"),
        ("refined", "Corrected symbolic", "#087b68", "-"),
    ):
        traces = curves[arm, "native"]
        n = len(traces)
        times = np.arange(1, 193)
        for ax, time, series in [(axes[0],times[:24],traces[:,:24]), (axes[2],times,traces)]:
            mean = series.mean(0)
            half = student.ppf(.975,n-1)*series.std(0,ddof=1)/np.sqrt(n)
            ax.fill_between(time,mean-half,mean+half,color=color,lw=0,alpha=.12)
            ax.plot(time,mean,color=color,ls=style,lw=1.7,label=name)
        onset = [r["onset_h"] or np.inf for r in rows if r["arm"]==arm and r["condition"]=="native"]
        fraction = (np.asarray(onset)[:,None] <= times).mean(0)
        axes[1].step(times,100*fraction,where="post",color=color,ls=style,lw=1.7)
    axes[0].set(title="First day", ylabel="Pole contrast (field units)", xlim=(1,24), xticks=[1,6,12,18,24])
    axes[1].set(title="Sustained pole onset", ylabel="Worlds established (%)", xlim=(1,48),
                xticks=[1,12,24,36,48], ylim=(0,103))
    axes[2].set(title="Full episode", ylabel="Pole contrast (field units)", xlim=(1,192), xticks=[1,48,96,144,192])
    for ax in axes:
        ax.grid(False)
        ax.set_xlabel("Hour")
        ax.set_ylim(bottom=0)
        plotting.conform_style(ax, font_size=9, major_tick_length=3)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center", ncol=3, frameon=False, fontsize=10)
    plotting.save_figure(fig,HERE/"axis_onset_comparison",dpi=170,transparent=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    rows, curves = collect(parser.parse_args().raw)
    write(HERE/"axis_onset_worlds.csv", rows)
    plot(rows, curves)
