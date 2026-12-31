# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Plot the four physical short-deposit conditions directly from validated rollouts."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from biomarl.viz import plotting
from corrected_replay_media import ARMS
from feedback_source_transplant_figure import BODY, INK, MUTE, SOURCE
from feedback_summary import estimate


LABELS=("Intact source","Broad cue cut","Cut with intact total","Intact with cut total")


def actor_pair(data,candidate):
    available=data["actors"]
    if "reference" not in available:
        raise ValueError("The comparison needs the learned reference in the validation results")
    if candidate is None:
        other=[a for a in available if a not in ("reference","published")]
        if len(other)!=1:
            raise ValueError("Select the symbolic controller with --candidate")
        candidate=other[0]
    if candidate not in available or candidate=="reference":
        raise ValueError("The selected symbolic controller is absent from the validation results")
    return "reference",candidate


def make_figure(validation,output,candidate=None,symbolic_label="Corrected symbolic policy",show_seeds=False):
    data=json.loads(validation.read_text())
    if tuple(data["arms"])!=ARMS or data["hours"]!=256 or data["tall_threshold"]!=4.05:
        raise ValueError("Expected the four validated 256-hour source conditions")
    learned,corrected=actor_pair(data,candidate)
    rows=data["episodes"]
    assert [r["seed"] for r in rows]==data["seeds"]
    plotting.apply_style(dpi=150,base_font_size=9)
    fig,axes=plt.subplots(1,2,figsize=(7.9,3.30))
    fig.subplots_adjust(left=.240,right=.984,bottom=.207,top=.727,wspace=.34)
    for ax,metric,scale,xlabel in zip(axes,("tall","score"),(100.,1.),
            ("Time with tall attached growth (%)","Mean task reward (v4)")):
        for row,arm in enumerate(ARMS):
            for a,offset,col,shape in ((learned,.115,SOURCE,"o"),(corrected,-.115,BODY,"s")):
                v=np.asarray(data["summary"][a][metric][arm])
                check=estimate([r[a][arm][metric] for r in rows])
                np.testing.assert_allclose(v,check,atol=1.e-8,rtol=0.)
                mean,lo,hi=v*scale
                y=3-row+offset
                ax.plot([lo,hi],[y,y],color=col,lw=1.5,solid_capstyle="round")
                ax.plot(mean,y,shape,ms=5.2,mfc=col if a==learned else "white",mec=col,mew=1.2)
        ax.set(ylim=(-.43,3.45),yticks=range(4),yticklabels=LABELS[::-1] if metric=="tall" else [],
               xlabel=xlabel)
        if metric=="tall":
            hi=max(data["summary"][a][metric][arm][2]*100 for a in (learned,corrected) for arm in ARMS)
            lim=min(100,max(10,np.ceil(hi/10)*10))
            tick=20 if lim>60 else 10 if lim>=30 else 5
            ax.set(xlim=(-lim*.025,lim*1.025),xticks=np.arange(0,lim+1,tick))
        else:
            ax.margins(x=.12)
        plotting.conform_style(ax,font_size=8.8,color=INK,major_tick_length=3)
        ax.spines[["top","right","left"]].set_visible(False);ax.tick_params(axis="y",length=0)
        ax.grid(False)
    for i,(ax,title) in enumerate(zip(axes,("Attached growth","Official task reward"))):
        p=ax.get_position()
        fig.text(p.x0-.04,.877,"AB"[i],fontsize=12.7,color=INK,weight="bold")
        fig.text(p.x0,.877,title,fontsize=10.5,color=INK,weight="bold")
    fig.text(.241,.790,"●  Learned policy",color=SOURCE,fontsize=8.8)
    fig.text(.49,.790,"□  "+symbolic_label,color=BODY,fontsize=8.8)
    noun="start" if len(rows)==1 else "starts"
    first,last=data["seeds"][0],data["seeds"][-1]
    span=f" (seeds {first}–{last})" if show_seeds and len(rows)>1 else ""
    fig.text(.027,.032,f"{len(rows)} paired {noun}{span} · 256 hours from reset · 95% seed-bootstrap intervals",
             color=MUTE,fontsize=8.2)
    plotting.save_figure(fig,output,dpi=220,transparent=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("validation",type=Path)
    p.add_argument("--candidate",help="Actor key in the validation JSON when several candidates are present")
    p.add_argument("--symbolic-label",default="Corrected symbolic policy",help="Display name of the selected symbolic policy")
    p.add_argument("--show-seeds",action="store_true",help="Include the cohort seed range on the figure")
    p.add_argument("--output",type=Path,default=Path(__file__).resolve().parent/"illustrations/corrected_policy_outcomes")
    args=p.parse_args()
    make_figure(args.validation,args.output,args.candidate,args.symbolic_label,args.show_seeds)
