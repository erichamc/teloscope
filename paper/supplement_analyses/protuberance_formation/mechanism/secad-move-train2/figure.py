# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Draw the recorded geometry, the slab prediction and the site-specific rescue."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from biomarl.viz import plotting

HERE = Path(__file__).resolve().parent
data = json.loads((HERE/"evidence/movie.json").read_text())
plotting.apply_style(dpi=170, base_font_size=9)
fig, axes = plt.subplots(2,2, figsize=(8.5,6.2),layout="constrained")
blue, orange = "#306c99", "#b15228"

for ax,t in zip(axes[0], (96,128)):
    y,x = np.array(data["snapshots"][str(t)]).T
    z = 9.75-y
    ax.scatter(.25+.5*np.arange(20),np.zeros(20),s=22,marker="s",color="#646c73")
    for center,color in ((1.1,orange),(6.7,blue)):
        select=(abs((x-center+5)%10-5)<1.25)&(z>1.25)
        ax.scatter(x[select],z[select],s=23,color=color)
    rest=(abs((x-1.1+5)%10-5)>=1.25)&(abs((x-6.7+5)%10-5)>=1.25)
    rest|=z<=1.25
    ax.scatter(x[rest],z[rest],s=21,color="#b0b9bd")
    ax.set(xlim=(-.2,10.2),ylim=(-.35,6.5),xlabel="Position along base",ylabel="Depth above base",
           title=f"Recorded tissue at hour {t}")
    ax.set_aspect("equal",adjustable="box")
    if t==96:
        ax.text(1.1,3.65,"Rival",ha="center",color=orange)
        ax.text(6.7,5.05,"Winner",ha="center",color=blue)

ax=axes[1,0]
w=np.linspace(0,4,201)
for q,ell,color,label in ((.18,np.sqrt(.1),orange,"secA"),(.45,np.sqrt(10),blue,"secD")):
    gradient=q*(1-np.exp(-w/ell))/(2*np.sqrt(.004))
    ax.plot(w,gradient,color=color)
    ax.text(3.98,gradient[-1]+.08,label,ha="right",color=color)
ax.axvline(1.602,color="0.5",lw=.8,ls=":")
ax.text(1.66,.26,"1.60",color="0.25")
ax.set(xlabel="Thickness of source tissue",ylabel="Inward gradient / cell density",ylim=(0,3.1),
       title="Predicted reversal at a tissue edge")

ax=axes[1,1]
for key,color,label in (("native",orange,"Untreated rival"),("protect_rival",blue,"Rival with death blocked")):
    ax.plot(np.arange(65,181),data[key]["counts"]["1.1"][65:181],color=color,label=label,lw=1.8)
ax.axvspan(96,128,color="#dce4ec",alpha=.55,zorder=-1)
ax.legend(frameon=False,fontsize=8,loc="upper left")
ax.set(xlabel="Hour",ylabel="Elevated cells in rival sector",ylim=(-1,43),title="A local block of death rescues the rival")
for ax in axes.flat:
    plotting.conform_style(ax,font_size=9,major_tick_length=3)
    ax.grid(False)
plotting.save_figure(fig,HERE/"mechanism",dpi=170,transparent=False)
