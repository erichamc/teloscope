# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""The local angular response and its independently tested collective consequences."""
import json
from pathlib import Path
import sys
import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from biomarl.viz import plotting

from extension_policy import death_log_odds
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/"development/pathway_algebra"))
from slope_interaction import death_logit
COLORS=("#253d3a","#087f73","#b45b32")
LABELS=("Learned","Full directional law","Signed-axis rule")
def main():
    d=json.loads((HERE/"evidence/angular-reconstruction/final-confirmation.json").read_text())
    reference=json.loads((HERE/"development/pathway_algebra/confirmation-32600-32647.json").read_text())["summary"]
    cell=json.loads((HERE/"development/pathway_algebra/example-cells-32000.json").read_text())[1]
    a,wide,g,b,m,c=cell["observed"]
    degrees=np.linspace(-180.,180.,241)
    angles=np.radians(degrees)
    fixed=jnp.asarray(np.column_stack((np.tile([a,wide,g,b],(len(angles),1)),g*b*np.cos(angles),g*b*np.sin(angles))),dtype=jnp.float32)
    prob=[np.asarray(jax.nn.sigmoid(fn(fixed))) for fn in (death_logit(),death_log_odds,lambda o:death_log_odds(o,axial=True))]
    plotting.apply_style(base_font_size=9)
    plotting.set_plot_params(font_size=9,line_width=1.25,dpi=205)
    fig,axes=plt.subplots(1,3,figsize=(12.35,3.85),gridspec_kw={"width_ratios":[1.18,1.,1.]})
    fig.subplots_adjust(left=.069,right=.985,bottom=.21,top=.73,wspace=.42)
    for i,(ax,title) in enumerate(zip(axes,("Rotate the signals at one cell","Start from a flat sheet","Keep the death count fixed"))):
        plotting.conform_style(ax,color="#304842",font_size=9,major_tick_length=3)
        ax.grid(False)
        ax.spines[["top","right"]].set_visible(False)
        box=ax.get_position()
        fig.text(box.x0-.032,.835,chr(65+i),fontsize=13,weight="bold")
        fig.text(box.x0,.835,title,fontsize=10.7,weight="bold")
    for i,p in enumerate(prob):
        axes[0].plot(degrees,100*p,color=COLORS[i],lw=2 if i==0 else 1.75,linestyle=("-","--",":")[i])
    axes[0].set(xlim=(-180,180),xticks=(-180,-90,0,90,180),ylim=(-2,103),yticks=(0,25,50,75,100),
                xlabel="Angle between gradients (degrees)",ylabel="Hourly chance of death (%)")
    def series(ax,keys,role,index):
        for j,group in enumerate(("learned","extension","axial")):
            for i,(name,label) in enumerate(keys):
                if role=="ordinary":
                    v=d[group]["native"][name]
                else:
                    v=reference[name]["tall"] if group=="learned" else d[group]["angle"][name]["tall"]
                low,high=v["ci95"];mean=v["mean"]
                ax.errorbar([i+(j-1)*.16],[mean*100],yerr=[[100*(mean-low)],[100*(high-mean)]],
                            fmt=("o","s","^")[j],ms=5.3,color=COLORS[j],capsize=2.6,lw=1.15)
        ax.set(xticks=range(len(keys)),xticklabels=[t[1] for t in keys],xlim=(-.45,len(keys)-.55),ylim=(0,index),
               ylabel="Starting tissues (%)" if role=="ordinary" else "Hours with an attached tall bud (%)")
    series(axes[1],[("ever","Reach\n4.05"),("sustained","Stay tall\n24 h"),("six","Reach\n6")],"ordinary",104)
    series(axes[2],[("native","Intact"),("no_bearing_matched","Remove\ndirection"),("no_isotropic_matched","Remove joint\nstrength")],"angle",64)
    for i,(label,color) in enumerate(zip(LABELS,COLORS)):
        fig.text((.19,.42,.69)[i],.955,("●   ","■   ","▲   ")[i]+label,color=color,fontsize=10,weight="bold")
    plotting.save_figure(fig,HERE/"illustrations/extension_policy_evidence",formats=("png","pdf"),dpi=220,transparent=False)
if __name__=="__main__":
    main()
