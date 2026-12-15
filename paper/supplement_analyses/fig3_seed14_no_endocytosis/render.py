# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Render the November seed-14 Fig. 3 assets at their original Matplotlib sizes."""
import colorsys
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import numpy as np
from biomarl.viz import plotting, task_diagram
from replay import CACHE, HERE, TASK
from mutant import OFF_DIAGONAL_STARTS

from symmetric_knockout_growth import LEVELS, response

OUT = HERE / "panels"
PREFIX = "fig3_s14_noendo_"
CLEAN, KO = "#555555", "#00786b"
FIG2_NAIVE, FIG2_ROBUST = "#8c5ea3", "#b4475c"
TUNE_COLORS = plt.cm.Set2(np.arange(5))
SECRETION_CMAP = mpl.colors.LinearSegmentedColormap.from_list(
    "secretion", mpl.colormaps["YlOrBr"](np.linspace(.34, .93, 256))
)
SIZE = (1.2, 1.0)
SQUARE = (1.2, 1.05)
GROWTH_NORM = mpl.colors.Normalize(vmin=-1, vmax=1)
GROWTH_CMAP = mpl.colormaps["bwr"].resampled(257)
GROWTH_LABEL = "∆ Growth"


def panel(size=SIZE):
    fig, ax = plt.subplots(figsize=size, constrained_layout=True, dpi=400)
    plotting.conform_style(ax, font_size=6, major_tick_length=3, minor_tick_length=1.6)
    ax.grid(False)
    return fig, ax


def save(fig, name):
    plotting.save_figure(fig, OUT / (PREFIX + name), dpi=400)


def plot_trajectory():
    data = np.load(CACHE / "trajectory.npz")
    fig, ax = panel()
    time = np.r_[np.arange(169), 168+np.arange(169)]
    counts = np.concatenate([data["pre"],data["post"]])
    fractions = counts[...,0] / counts.sum(-1)
    for color, y in zip(plt.cm.viridis(np.linspace(0,.8,4)), fractions.T):
        ax.plot(time, y, color=color, lw=.6)
    ax.set(xlabel="Time (h)",ylabel="A / (A + B)",xlim=(0,336),ylim=(-.02,1.02))
    save(fig,"C_ratio_pulse")


def draw_heatmap(ax, net, show_slice=False, *, cmap=GROWTH_CMAP):
    half_bin = (LEVELS[1] - LEVELS[0]) / 2
    bounds = (LEVELS[0] - half_bin, LEVELS[-1] + half_bin)
    ax.imshow(net, extent=(*bounds, *bounds), origin="lower", norm=GROWTH_NORM,
              cmap=cmap, interpolation="nearest")
    if show_slice:
        ax.axhline(1,color="#333333",lw=.65,ls=(0,(2,2)))
    ax.set(xlabel="A signal (×)",ylabel="B signal (×)",xlim=(0,2),ylim=(0,2),
           xticks=(0,1,2),yticks=(0,1,2),aspect="equal")
    return ax.images[-1]


def heatmap(net, name, show_slice=False):
    fig, ax = panel()
    draw_heatmap(ax, net, show_slice)
    save(fig,name)


def responses():
    for t in "AB":
        net, _ = response("clean",t)
        heatmap(net,"F_clean_"+t+"_growth")
    ko_map, ko_slice = response("ab-ko","A")
    heatmap(ko_map,"mutant_02_KO_A_growth",True)
    fig, ax = plt.subplots(figsize=(.1,.5),constrained_layout=False,dpi=400)
    cbar=fig.colorbar(plt.cm.ScalarMappable(norm=GROWTH_NORM,cmap=GROWTH_CMAP),
                      cax=ax,ticks=(GROWTH_NORM.vmin,0,GROWTH_NORM.vmax))
    cbar.ax.set_title(GROWTH_LABEL, pad=6)
    plotting.conform_style(cbar.ax, font_size=6, major_tick_length=3, minor_tick_length=1.6)
    # The colorbar has a dedicated outline separate from the four axis spines.
    cbar.ax.spines[["left", "right", "top", "bottom"]].set_visible(False)
    cbar.outline.set_edgecolor(cbar.ax.spines["left"].get_edgecolor())
    save(fig,"F_growth_colorbar")
    fig, ax = panel()
    _, clean_slice = response("clean","A")
    # Match the stroke colors and opacity of the Fig. 2L growth-response overlay.
    for label, color, s in (("Naive", FIG2_NAIVE, clean_slice),
                            ("KO-trained", FIG2_ROBUST, ko_slice)):
        net = s[:,0] - s[:,1]
        ax.plot(LEVELS,net,lw=.85,color=color,alpha=.85,ls="-",label=label)
    ax.axhline(0,color=".7",lw=.4,zorder=0)
    ax.set(xlabel="A signal (×)",ylabel=GROWTH_LABEL,xlim=(0,2),ylim=(-1.02,1.02),
           xticks=(0,1,2),yticks=(-1,0,1))
    save(fig,"mutant_03_A_growth_slice")


def mutant_timecourse():
    fig, ax = panel()
    ax.axvline(168,color=".6",lw=.5,ls=":")
    for condition,label,color,style in (("clean","Naive",CLEAN,"--"),("ab-ko","KO-trained",KO,"-")):
        rec = np.load(CACHE/f"mutant_{condition}.npz")["series"]
        frac = rec[...,0]/rec[...,:2].sum(-1)
        time = np.arange(frac.shape[0])
        lo,hi = np.quantile(frac,[.25,.75],axis=1)
        ax.fill_between(time,lo,hi,color=color,alpha=.2,linewidth=0)
        ax.plot(time,frac.mean(1),color=color,label=label,ls=style,lw=.75)
    ax.set(xlabel="Time (h)",ylabel="A / (A + B)",xlim=(0,680),ylim=(.46,.67),
           xticks=(0,336,672),yticks=(.48,.54,.60))
    ax.legend(loc="upper right",frameon=False,fontsize=4.8,handlelength=1.1,borderpad=.1,labelspacing=.15)
    save(fig,"mutant_01_A_KO_ratio")


def mutant_count_trajectories():
    fig, ax = panel(SQUARE)
    ax.plot([12, 34], [12, 34], color=".75", lw=.45, ls=":", zorder=0)
    for condition, color in (("clean", FIG2_NAIVE), ("ab-ko", FIG2_ROBUST)):
        with np.load(CACHE / f"mutant_{condition}.npz") as record:
            # Hour 168 is the intervention; columns 0 and 1 count all living A and B.
            idx, = np.flatnonzero(record["seeds"] == 1000)
            counts = record["series"][168:, idx, :2]
        ax.plot(*counts.T, color=color, lw=.9, zorder=2)
        ax.plot(*counts[-1], marker="o", ms=2.4, color=color, mew=0, zorder=4)
        if condition == "clean":
            ax.plot(*counts[0], marker="o", ms=4.2, mfc="none", mec="black", mew=.5, zorder=3)
            # Mark the direction along the longest observed hourly displacement.
            steps = np.diff(counts, axis=0)
            i = np.argmax(np.linalg.norm(steps, axis=1))
            task_diagram.dart_patch(ax, counts[i] + .33*steps[i], counts[i] + .66*steps[i], head=3, lw=.7,
                                    color=color)
    ax.set(xlabel="A count", ylabel="B count", aspect="equal", xlim=(12, 34), ylim=(12, 34),
           xticks=(16, 24, 32), yticks=(16, 24, 32))
    save(fig, "mutant_04_A_KO_count_trajectories")


def size_shades(base):
    """A light shade for the small start and a dark one for the large start of one circuit."""
    rgb = mpl.colors.to_rgb(base)
    hue, lightness, saturation = colorsys.rgb_to_hls(*rgb)
    # A base that is already darker than the dark shade is used as it is.
    dark = rgb if lightness <= .35 else colorsys.hls_to_rgb(hue, .35, 1.5*saturation)
    return {"small": colorsys.hls_to_rgb(hue, .71, .75*saturation), "large": dark}


def draw_count_trajectories_by_size(ax, *, colors=None):
    naive, robust = colors or (FIG2_NAIVE, FIG2_ROBUST)
    sizes = ("small", "large")
    rollout_seeds = {
        "clean": {"small": 1000, "large": 1002},
        "ab-ko": {"small": 1003, "large": 1005},
    }
    ax.plot([0, 34], [0, 34], color=".75", lw=.45, ls=":", zorder=0)
    for condition, base in (("clean", naive), ("ab-ko", robust)):
        shades = size_shades(base)
        for size in sizes:
            initial = OFF_DIAGONAL_STARTS[size]
            with np.load(CACHE / f"mutant_{condition}_initial_KO_{size}.npz") as record:
                idx, = np.flatnonzero(record["seeds"] == rollout_seeds[condition][size])
                series = record["series"][:, idx]
                assert record["induction_hour"] == 0 and series.shape == (513, 3)
                np.testing.assert_array_equal(series[0], [*initial, 1])
            counts = series[:, :2]
            color = shades[size]
            ax.plot(*counts.T, color=color, lw=.8, solid_capstyle="round")
            ax.plot(*counts[-1], marker="o", ms=2.6, color=color, mew=0, zorder=4)
    for size in sizes:
        initial = OFF_DIAGONAL_STARTS[size]
        ax.plot(*initial, marker="o", ms=3.3, mfc="white", mec="black", mew=.55, zorder=3)
    ax.set(xlabel="A count", ylabel="B count", aspect="equal", xlim=(0, 34), ylim=(0, 34),
           xticks=(0, 16, 32), yticks=(0, 16, 32))


def mutant_count_trajectories_by_size():
    fig, ax = panel(SQUARE)
    draw_count_trajectories_by_size(ax)
    save(fig, "mutant_05_A_KO_off_diagonal_trajectories")


def bin_segment(values, edges, sums):
    points, deltas = values[:-1].reshape(-1,2), np.diff(values,axis=0).reshape(-1,2)
    for i, weights in enumerate((None,deltas[:,0],deltas[:,1])):
        sums[i] += np.histogram2d(*points.T,bins=edges,weights=weights)[0]


def draw_portrait(ax, count, mean, edges, labels, *, stream_color="#7a7a7a", stream_width=.9):
    speed=np.hypot(*mean)
    mask=count.T<2
    centers=[(e[1:]+e[:-1])/2 for e in edges]
    limits=(edges[0][0],edges[0][-1],edges[1][0],edges[1][-1])
    ax.imshow((count/count.max()).T,extent=limits,origin="lower",cmap="Reds",
              vmin=0,vmax=1/.85,alpha=(count/count.max()).T,interpolation="nearest")
    ax.streamplot(*centers,*(np.ma.array(v.T,mask=mask) for v in mean),color=stream_color,
                  density=1.15,linewidth=stream_width*np.sqrt(speed.T/speed[count>=2].max()),
                  arrowstyle=task_diagram.Dart("head"))
    # Figure 1's notched head, unstroked so it stays sharp. It covers the area of the stroked triangle that
    # Matplotlib would draw at arrowsize .408, which grows with the line width at that point.
    for patch in ax.patches:
        if isinstance(patch, FancyArrowPatch) and isinstance(patch.get_arrowstyle(), task_diagram.Dart):
            patch.set(mutation_scale=1.8+1.45*patch.get_linewidth(),linewidth=0)
    ax.set(xlabel=labels[0],ylabel=labels[1],xlim=limits[:2],ylim=limits[2:],aspect="equal")


def portraits():
    files = sorted(CACHE.glob("lattice_*.npz"))
    assert len(files)==32
    extent = np.zeros(2)
    for f in files:
        with np.load(f) as data:
            for phase in ("pre","post"):
                extent=np.maximum(extent,data[phase+"_fields"].max(axis=(0,1)))
    ends = (np.arange(.5,33),np.arange(.5,33))
    unit = np.linspace(0,1,33)
    sums = {k:np.zeros((3,32,32)) for k in ("counts","fields")}
    for f in files:
        with np.load(f) as data:
            for phase in ("pre","post"):
                bin_segment(data[phase+"_counts"],ends,sums["counts"])
                bin_segment(data[phase+"_fields"]/extent,(unit,unit),sums["fields"])
    for key,edges,labels,name in (("counts",ends,("A count","B count"),"D_count_dynamics"),
                                  ("fields",(unit,unit),("A signal","B signal"),"E_field_dynamics")):
        count,dx,dy=sums[key]
        mean=np.divide([dx,dy],count,out=np.zeros((2,32,32)),where=count>0)
        fig,ax=panel(SQUARE)
        draw_portrait(ax, count, mean, edges, labels)
        save(fig,name)
        np.savez_compressed(CACHE/(name+".npz"),support=count,mean_delta=mean,
                            edges=edges,field_max=extent)
    return extent.tolist()


def tuning_density(supports):
    density=[]
    for s in supports:
        threshold=np.percentile(s[s>0],10)
        density.append(np.where(s>threshold,np.log1p(s)/np.log1p(s.max()),0))
    return np.array(density)


def draw_tuning_contours(ax, density, colors):
    grid=np.arange(1,33)
    for d,c in zip(density,colors):
        cmap=mpl.colors.LinearSegmentedColormap.from_list("support",[(1,1,1,0),(*c[:3],.82)])
        levels=np.linspace(.2,1,5)
        ax.contourf(grid,grid,d.T,levels=levels,cmap=cmap,antialiased=True)
        ax.contour(grid,grid,d.T,levels=levels[1:-1],colors=[c],linewidths=.25)
    ax.set(xlabel="A count",ylabel="B count",aspect="equal",xlim=(.5,32.5),ylim=(.5,32.5))


def tuning():
    for condition in ("clean","ko"):
        data=np.load(HERE/(condition+"_model")/"tuning.npz")
        folds=data["qA_fold"]
        supports=data["support"]
        assert np.allclose(folds,[.25,.5,1,2,4]) and supports.shape==(5,32,32)
        density=tuning_density(supports)
        intensity=density.max(0)**.8
        rgb=1-intensity[...,None]*(1-TUNE_COLORS[density.argmax(0),:3])
        fig,ax=panel(SQUARE)
        ax.imshow(rgb.transpose(1,0,2),extent=(.5,32.5,.5,32.5),origin="lower",interpolation="nearest")
        ax.set(xlabel="A count",ylabel="B count")
        save(fig,"I_"+condition+"_qA_support")
        fig,ax=panel(SQUARE)
        draw_tuning_contours(ax, density, SECRETION_CMAP(np.linspace(0,1,len(folds))))
        save(fig,"I_"+condition+"_qA_contours")

    fig, ax = plt.subplots(figsize=(.1, .5), constrained_layout=False, dpi=400)
    key = fig.colorbar(plt.cm.ScalarMappable(cmap=SECRETION_CMAP,
                       norm=mpl.colors.LogNorm(vmin=.25, vmax=4)), cax=ax, ticks=(.25, 4))
    key.set_ticklabels(["Low", "High"])
    key.minorticks_off()
    ax.set_title("Secretion\nrate rA", pad=4)
    plotting.conform_style(ax, font_size=6, major_tick_length=3, minor_tick_length=1.6)
    ax.spines[["left", "right", "top", "bottom"]].set_visible(False)
    key.outline.set_edgecolor("black")
    save(fig, "I_qA_contour_colorbar")

    # Show the centerline measured in the 12:12 native checks against the model sweep.
    fig,ax=panel()
    folds=np.array([.25,.5,1,2,4])
    for name,color,marker in (("clean",CLEAN,"o"),("ko",KO,"s")):
        data=np.load(HERE/(name+"_model")/"tuning.npz")
        ax.plot(folds,data["final_fraction"][:,11,11],color=color,lw=.65,ls="--" if name=="clean" else "-")
        if name=="clean":
            raw=np.load(HERE/"clean_model/source_learned.npz")
            counts=raw["counts"]
            settle=np.mean(counts[-32:,:,0]/counts[-32:].sum(-1),axis=0)
            native=[settle[raw["qA_fold"]==f].mean() for f in folds]
        else:
            raw=np.load(HERE/"ko_model/tuning_learned.npz")
            a,b=raw["countA"],raw["countB"]
            cases=raw["cases"]
            settle=np.mean(a[-32:]/(a[-32:]+b[-32:]),axis=0)
            native=[settle[(cases[:,0]==12)&(cases[:,1]==12)&(cases[:,2]==f)].mean() for f in folds]
        ax.plot(folds,native,marker=marker,ms=2.7,mfc="none",mec=color,mew=.55,lw=0,
                label="Naive" if name=="clean" else "KO-trained")
    ax.set_xscale("log",base=2)
    ax.set(xlabel="A secretion (×)",ylabel="A / (A + B)",ylim=(0,1),xticks=[.25,1,4],
           xticklabels=["¼","1","4"],yticks=(0,.5,1))
    ax.legend(loc="upper right",fontsize=4.6,frameon=False,handlelength=.6,borderpad=.1,labelspacing=.15)
    save(fig,"I_ratio_tuning")


if __name__=="__main__":
    if sys.argv[1:2] == ["--figure2"]:
        import subprocess
        manuscript = HERE.parents[1] / "main_figures/figure2/generate.py"
        subprocess.run([sys.executable, manuscript, "--panels", "MNOQRST", *sys.argv[2:]], check=True)
        sys.exit(0)
    plotting.apply_style()
    plotting.set_plot_params(font_size=6,dpi=400)
    plt.rcParams["axes.grid"]=False
    OUT.mkdir(exist_ok=True)
    plot_trajectory()
    responses()
    mutant_timecourse()
    mutant_count_trajectories()
    mutant_count_trajectories_by_size()
    tuning()
    print("Field maxima",portraits())
