# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Render the guide's explanatory plates, including measured cell and lineage replays."""
import base64
import json
from pathlib import Path
import re
import tempfile

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, Rectangle
import matplotlib.patheffects as effects
import numpy as np

from biomarl.viz import plotting

HERE = Path(__file__).resolve().parent
INK, SOFT, CELL, OUTLINE = "#233e3a", "#53665e", "#dbe5dd", "#90a69a"
SHORT, LONG, TRACK = "#137a70", "#ad552a", "#3d567c"
PALE_TRACK, PALE_CHILD = "#8099bb", "#cfdae9"
WHITE = "#ffffff"
W = 462


def text(ax,x,y,s,*,size=12,color=INK,anchor="left",bold=False):
    ax.text(x,y,s,ha=anchor,va="center",color=color,fontsize=size,
            weight="semibold" if bold else "normal",linespacing=1.22,zorder=9)


def cell(ax,x,y,r=10,*,face=CELL,edge=OUTLINE,focus=False,child=False):
    if focus or child:
        face,edge=(PALE_TRACK if focus else PALE_CHILD),TRACK
    ax.add_patch(Circle((x,y),r,facecolor=face,edgecolor=edge,
                        linewidth=1.9 if focus or child else .85,zorder=3))
    if focus or child:
        ax.add_patch(Circle((x,y),r*.26,facecolor=TRACK if focus else WHITE,
                            edgecolor=TRACK,linewidth=.7,zorder=4))


def arrow(ax,x1,y1,x2,y2,color=INK,width=1.6,head=10,halo=False):
    a=FancyArrowPatch((x1,y1),(x2,y2),arrowstyle="-|>",shrinkA=0,shrinkB=0,
                      mutation_scale=head,linewidth=width,color=color,zorder=7)
    if halo:
        a.set_path_effects([effects.Stroke(linewidth=width+2.2,foreground=WHITE),effects.Normal()])
    ax.add_patch(a)


def line(ax,xs,ys,color="#b1bfb6",width=1):
    ax.plot(xs,ys,color=color,linewidth=width,zorder=2,solid_capstyle="round")


BASE, BASE_EDGE = "#acc0b4", "#80968a"
OUTGROWTH_W = 520


def basal_row(ax, xs, y, radius):
    for x in xs:
        cell(ax, x, y, radius, face=BASE, edge=BASE_EDGE)


def flat_sheet(ax):
    xs = np.arange(20)*22 + 51
    cx = xs[10]
    basal_row(ax, xs, 158, 10.5)
    for x in xs:
        cell(ax, x, 136, 10.5, focus=x == cx)
    # Paired arrows show how receivers on either side respond to a single source.
    for sign in (-1, 1):
        arrow(ax, cx+sign*55, 97, cx+sign*15, 97, SHORT, 2.6, 11)
        arrow(ax, cx+sign*34, 47, cx+sign*154, 47, LONG, 2.6, 11)
    text(ax, cx, 27, "Long-range repulsion", color=LONG, bold=True, anchor="center")
    text(ax, cx, 77, "Short-range attraction", color=SHORT, bold=True, anchor="center")
    line(ax, [cx, cx], [106, 123], OUTLINE)
    text(ax, cx, 186, "Cues from one cell in a flat sheet", anchor="center", color=SOFT)
    text(ax, 33, 158, "Base", anchor="right", color=SOFT, size=10.8)


def division_orientations(ax):
    frames = json.loads((HERE / "evidence/outgrowth-frames.json").read_text())
    scale = 75
    for cx, hour, parent_id, child_id, orientation in (
            (129, 3, 19, 41, "Along the row"), (391, 13, 9, 48, "Away from the base")):
        f = frames[str(hour)]
        ids = np.array(f["ids"])
        x, z = np.array(f["x"]), np.array(f["height"])
        parent = f["ids"].index(parent_id)
        child = f["ids"].index(child_id)
        assert f["parents"][child] == parent_id
        center = x[parent]
        def local_x(v):
            return (v-center+5) % 10-5
        bases = local_x(.25 + .5*np.arange(20))
        basal_row(ax, cx+scale*bases[abs(bases)<1.18], 140, .245*scale)
        horizontal = local_x(x)
        slots = np.flatnonzero((abs(horizontal)<1.18) & ~np.isin(ids, [parent_id, child_id]))
        for i in [*slots, parent, child]:
            cell(ax, cx+scale*horizontal[i], 140-scale*z[i], .24*scale,
                 focus=i==parent, child=i==child)
        # At birth the disks overlap. Mark both centers on top of the daughter.
        for i, fill in ((parent, TRACK), (child, WHITE)):
            ax.add_patch(Circle((cx+scale*horizontal[i], 140-scale*z[i]), 4.3,
                                facecolor=fill, edgecolor=TRACK, linewidth=1, zorder=6))
        text(ax, cx, 25, orientation, anchor="center", size=15, bold=True)
    cell(ax, 160, 188, 7, focus=True)
    text(ax, 173, 188, "Parent", size=12)
    cell(ax, 286, 188, 7, child=True)
    text(ax, 300, 188, "Daughter", size=12)


def two_depths(ax):
    # Three neighborhoods share a scale. Division adds cells between the
    # first two stages. Rearrangement preserves their count in the last two.
    shallow = [(-4, 9), (-.5, 2)]
    built = [(-4, 9), (-2.5, 6), (-1, 3), (-.5, 2)]
    extended = [(-4, 9), (-1.5, 5), (-1, 3), (-.5, 2), (0, 1)]
    assert sum(n for _, n in built) == sum(n for _, n in extended)
    step, dy, bottom = 15, 13, 160
    radius = step / 2
    panels = [(85, shallow, "Shallow bump"), (260, built, "Divisions add depth"),
              (435, extended, "Crest gains height")]
    for panel, (cx, rows, title) in enumerate(panels):
        text(ax, cx, 21, title, size=13, bold=True, anchor="center")
        basal_row(ax, cx+step*np.arange(-4, 5), bottom+step, radius)
        for j, (left, count) in enumerate(rows):
            for i in range(count):
                cell(ax, cx+(left+i)*step, bottom-j*dy, radius)
        edge_x = cx-3*step
        crest_x = cx+(rows[-1][0] + rows[-1][1]-1)*step
        crest_y = bottom-(len(rows)-1)*dy
        if panel < 2:
            for x,y,push in ((edge_x,bottom,10),(crest_x,crest_y,16 if panel==0 else 36)):
                cell(ax, x,y,radius,focus=True)
                arrow(ax,x-4,y,x-4,y+22,SHORT,2.2,9,True)
                arrow(ax,x+4,y,x+4,y-push,LONG,2.2,9,True)
        else:
            top = []
            for u in np.arange(-4, 4.01, .5):
                hits = [bottom-j*dy-np.sqrt(max(0., radius**2-(step*(left+i-u))**2))
                        for j,(left,count) in enumerate(built) for i in range(count)
                        if abs(left+i-u)<=.5]
                top.append(min(hits))
            envelope = np.convolve(np.pad(top, 1, mode="edge"), [.25,.5,.25], mode="valid")
            ax.plot(cx+step*np.arange(-4,4.01,.5),envelope,color=SOFT,lw=1.5,
                    ls=(0,(3,2)),zorder=6,path_effects=[
                        effects.Stroke(linewidth=3,foreground=WHITE),effects.Normal()])
        label = ("Both steer inward", "Crest steers outward", "The flank stays low")[panel]
        text(ax, cx, 196, label, anchor="center", size=11.5)
    for x in (162,337):
        arrow(ax,x,145,x+18,145,SOFT,1.4,8)
    arrow(ax, 29,216,29,230,SHORT,2,8)
    text(ax, 38,223,"Short-range pull",color=SHORT,size=11.5)
    arrow(ax, 203,230,203,216,LONG,2,8)
    text(ax, 212,223,"Long-range push",color=LONG,size=11.5)
    ax.plot([375,395],[223,223],color=SOFT,ls=(0,(3,2)),lw=1.5)
    text(ax,402,223,"Earlier edge",color=SOFT,size=11.5)


def movie_outgrowth(ax):
    frames = json.loads((HERE / "evidence/outgrowth-frames.json").read_text())
    scale = 39.2
    def X(x):
        return 103 + scale*x
    for t, base_y in ((22, 90), (64, 245)):
        f = frames[str(t)]
        raised = {i for group in f["raised_ids"] for i in group}
        if t == 64:
            assert len(raised) == 10
        basal_row(ax, X(.25 + .5*np.arange(20)), base_y, .24*scale)
        for x, z, i in zip(f["x"], f["height"], f["ids"]):
            cell(ax, X(x), base_y - scale*z, .245*scale,
                 face=PALE_TRACK if i in raised else CELL,
                 edge=TRACK if i in raised else OUTLINE)
        text(ax, 17, base_y-15, f"{t} h", bold=True, size=16)
    text(ax, 300, 113, "Two raised clusters", color=TRACK, anchor="center", size=14, bold=True)
    f = frames["64"]
    for group in f["raised_ids"]:
        slots = [f["ids"].index(i) for i in group]
        x = X(np.mean(np.array(f["x"])[slots]))
        y = 245 - scale*np.max(np.array(f["height"])[slots])-13
        start = 218 if x < 300 else 382
        line(ax, [start, x, x], [116, 116, y], TRACK, 1)


def relative_growth(ax):
    # Keep the initial shape and the advance of the surrounding sheet identical.
    # The only difference is the final height of the bump above its neighbors.
    x = np.linspace(-100, 100, 201)
    bump = .5 * (1 + np.cos(np.pi * np.clip(x / 50, -1, 1)))
    initial_height = 18
    for cx, final_height, title in ((132, 18, "Without amplification"),
                                    (391, 55, "With amplification")):
        for level, height, color, style in ((151, initial_height, SOFT, (0, (3, 2))),
                                            (103, final_height, TRACK, "solid")):
            edge = level - height * bump
            if style == "solid":
                ax.fill_between(cx + x, edge, 173, color=CELL, zorder=0)
            ax.plot(cx + x, edge, color=color, linestyle=style, lw=2, zorder=4)
            # Project the crest and the adjacent sheet to a shared height bracket.
            bracket_x = cx + 69
            ax.plot([cx, bracket_x], [level-height]*2, color=color, lw=.75,
                    linestyle=":", zorder=2)
            ax.plot([bracket_x, bracket_x], [level-height, level], color=color, lw=1.4)
            for y in (level-height, level):
                ax.plot([bracket_x-3, bracket_x+3], [y, y], color=color, lw=1.4)
        basal_row(ax, cx + np.arange(-4, 5)*22, 183, 10.5)
        text(ax, cx, 18, title, bold=True, anchor="center", size=15)
    ax.plot([39, 66], [218, 218], color=SOFT, linestyle=(0, (3, 2)), lw=1.8)
    text(ax, 74, 218, "Earlier edge", color=SOFT, size=12)
    ax.plot([181, 208], [218, 218], color=TRACK, lw=2.2)
    text(ax, 216, 218, "Later edge", color=TRACK, size=12)
    ax.plot([322, 322], [212, 224], color=INK, lw=1.3)
    for y in (212, 224):
        ax.plot([319, 325], [y, y], color=INK, lw=1.3)
    text(ax, 333, 218, "Height above neighbors", color=INK, size=12)


OUTGROWTH_PLATES = (
    ("flat-sheet", flat_sheet, 205, "Twenty growing cells on a basal row. Arrows toward and away from one sender show attraction nearby and repulsion over a longer distance."),
    ("division-orientation", division_orientations, 210, "Two measured neighborhoods in the original movie. At hour 3 a daughter lies alongside its parent. At hour 13 another daughter lies above its parent."),
    ("steering-with-depth", two_depths, 240, "A shallow bump and its flank both steer inward. After divisions add depth, the repellent overtakes attraction at the crest while the flank still steers inward. With the same number of cells as in the middle panel, the crest rises above its earlier outline."),
    ("first-buds", movie_outgrowth, 263, "The starting sheet in the original movie at 22 and 64 hours, drawn at the same scale. At 64 hours two attached clusters of five raised cells each are highlighted."),
    ("relative-advance", relative_growth, 238, "Both panels start with the same shallow bump, and the surrounding sheet advances equally. Brackets show that the bump retains its original height above its neighbors on the left and grows taller relative to them on the right."),
)


# All diagrams use the same side view. Missing sites on the left represent a
# local notch; cells on the opposite side still connect the tip to the base.
GAP = frozenset({(-1.5, 0), (-1.5, 1)})
PARENT_SITE = (-.5, 0)
ARRIVAL_SITE = (-1.5, 1)
DAUGHTER_SITE = (-1.5, 0)
LOSSES = frozenset({PARENT_SITE, (-.5, 1), (.5, 0), (.5, 1)})
FREE_NEIGHBOR = (-2.9, 1.35)


def stalk_xy(cx, cy, step, site):
    u, v = site
    stagger = .30 if int(v) % 2 else 0
    return cx+(u+stagger)*step, cy+.88*v*step


def stalk(ax, cx, cy, step, *, missing=GAP, neighbor=None, daughter=False,
          parent=False, sources=(), dying=(), whole=False, marked=()):
    """Draw a stalk, with optional close-range signal around particular sources."""
    r = .49*step
    def xy(site):
        return stalk_xy(cx, cy, step, site)
    sites = [(u,v) for v in range(-2,3) for u in (-1.5,-.5,.5,1.5)]
    if whole:
        sites.extend([(-1,-3),(0,-3),(1,-3),(-.5,-4),(.5,-4),(0,-5)])
        sites.extend((u,3) for u in (-2.5,-1.5,-.5,.5,1.5,2.5))
        basal_row(ax, cx+np.arange(-3,4)*step, cy+3.67*step, r)
    if neighbor is not None and neighbor not in sites:
        sites.append(neighbor)
    for site in sites:
        if site in missing:
            continue
        x,y = xy(site)
        if site == neighbor:
            cell(ax,x,y,r,face="#b2d9cb",edge=SHORT)
        else:
            cell(ax,x,y,r,focus=(parent and site==PARENT_SITE) or site in marked,
                 child=daughter and site==DAUGHTER_SITE)
    # The translucent, cell-sized field stays centered on the emitting cell.
    for site in sources:
        x,y=xy(site)
        for size in (2.65,2.12,1.60):
            ax.add_patch(Circle((x,y),r*size,facecolor=SHORT,alpha=.085,
                                edgecolor="none",zorder=4))
    for site in dying:
        x,y=xy(site)
        for sign in (-1,1):
            ax.plot([x-.43*r,x+.43*r],[y-sign*.43*r,y+sign*.43*r],
                    color=LONG,lw=1.9,zorder=7)


def stalk_problem(ax):
    cx,cy,step=112,136,21
    stalk(ax,cx,cy,step,whole=True)
    arrow(ax, cx+8,42,cx+8,14,TRACK,2.3,10)
    text(ax, cx+21,27,"Advancing tip",color=TRACK,size=13)
    # Magnify the same notch in place, maintaining the same cell arrangement.
    ax.add_patch(Rectangle((cx-2.1*step,cy-1.55*step),4.55*step,3.7*step,
                           fill=False,edgecolor=SOFT,linewidth=1,linestyle=(0,(3,2)),zorder=6))
    line(ax,[cx+2.45*step,296],[cy-1.55*step,65],OUTLINE)
    line(ax,[cx+2.45*step,296],[cy+2.15*step,217],OUTLINE)
    stalk(ax,387,139,32)
    text(ax, 388,33,"A gap in the stalk",bold=True,size=15,anchor="center")
    arrow(ax, 288,147,339,147,SOFT,1.5,8)
    text(ax, cx,236,"Base",anchor="center",color=SOFT)


def stalk_steering(ax):
    cx,cy,step=235,133,20
    stalk(ax,cx,cy,step,whole=True,missing=(),
          marked=((0,-5),(-.5,-4),(-1.5,0),(1.5,0)))
    # Paired opposed cues at the tip and flanks. Relative arrow lengths show
    # which cue dominates; they are not individual measured displacements.
    x,y=stalk_xy(cx,cy,step,(0,-5))
    arrow(ax,x-5,y,x-5,y+19,SHORT,2.6,9,True)
    arrow(ax,x+5,y,x+5,y-37,LONG,2.6,11,True)
    for flank,sign in ((-1.5,-1),(1.5,1)):
        x,y=stalk_xy(cx,cy,step,(flank,0))
        arrow(ax,x,y-4,x-32*sign,y-4,SHORT,2.6,10,True)
        arrow(ax,x,y+4,x+12*sign,y+4,LONG,2.6,8,True)
    fx, fy = stalk_xy(cx,cy,step,(-.5,-4))
    arrow(ax,fx-2,fy+2,fx+10,fy-15,SHORT,2.3,9,True)
    text(ax,20,57,"Follower advances\ninto the gap",bold=True,size=13)
    ax.plot([147,197,fx-8],[57,57,fy],color=OUTLINE,lw=1,zorder=5)
    # Separate physical binding at the root from the two directional cues.
    anchor_y = cy+.5*(3*.88+3.67)*step
    for x in (cx-38,cx-18,cx+2,cx+22):
        ax.plot([x,x+2],[anchor_y-3,anchor_y+3],color=TRACK,lw=2.4,zorder=6)
    text(ax,318,191,"Adhesion to base",color=TRACK,bold=True,size=13)
    ax.plot([cx+23,295,311],[anchor_y,191,191],color=TRACK,lw=.9,zorder=6)
    text(ax, 299,39,"Tip moves outward",bold=True,size=14)
    text(ax, 307,126,"Living cells converge",bold=True,size=14)
    line(ax,[250,291],[46,39],OUTLINE)
    line(ax,[278,298],[135,126],OUTLINE)
    arrow(ax, 69,232,94,232,SHORT,2.4,10)
    text(ax, 102,232,"Short-range pull",color=SHORT)
    arrow(ax, 285,232,310,232,LONG,2.4,10)
    text(ax, 318,232,"Long-range push",color=LONG)


def stalk_repair(ax):
    centers=(91,263,435)
    cy,step=108,23
    arrived = GAP - {ARRIVAL_SITE}
    stalk(ax,centers[0],cy,step,neighbor=FREE_NEIGHBOR,parent=True)
    x,y=stalk_xy(centers[0],cy,step,FREE_NEIGHBOR)
    arrow(ax,x+11,y-2,x+28,y-10,SHORT,1.8,8,True)
    stalk(ax,centers[1],cy,step,missing=arrived,neighbor=ARRIVAL_SITE,
          parent=True,sources=(ARRIVAL_SITE,))
    stalk(ax,centers[2],cy,step,missing=(),neighbor=ARRIVAL_SITE,
          parent=True,daughter=True,sources=(ARRIVAL_SITE,DAUGHTER_SITE))
    for cx,label in zip(centers,("Neighbor enters","Local support returns","Daughter fills gap")):
        text(ax,cx,22,label,bold=True,size=12.5,anchor="center")
    for x in (160,332):
        arrow(ax,x,106,x+19,106,SOFT,1.5,8)
    ax.add_patch(Circle((27,195),10,facecolor=SHORT,edgecolor="none",alpha=.20))
    text(ax,42,195,"Survival signal",color=SHORT,size=12)
    cell(ax,221,195,7,focus=True)
    text(ax,235,195,"Parent",size=12)
    cell(ax,369,195,7,child=True)
    text(ax,383,195,"Daughter",size=12)


def stalk_pruning(ax):
    cy,step=107,23
    for cx,missing,dying,sources,label in (
            (86,GAP,(PARENT_SITE,),(PARENT_SITE,),"A cell dies"),
            (259,GAP|{PARENT_SITE},((-.5,1),),(),"Its neighbor loses support"),
            (435,GAP|LOSSES,(),(),"The gap spreads")):
        stalk(ax,cx,cy,step,missing=missing,dying=dying,sources=sources)
        text(ax,cx,22,label,bold=True,size=12.3,anchor="center")
    for x in (156,331):
        arrow(ax,x,107,x+20,107,SOFT,1.5,8)
    text(ax,260,185,"×  Cell loss",color=LONG,anchor="center",size=13)


def repair_or_loss(ax):
    step = 16
    start_x, end_x = 84, 420
    start_y, repair_y, loss_y = 178, 112, 281
    # One initial tissue feeds both alternatives. All three use the exact
    # same coordinates for unaffected cells and the same linear scale.
    stalk(ax,start_x,start_y,step,whole=True,neighbor=FREE_NEIGHBOR,parent=True)
    stalk(ax,end_x,repair_y,step,whole=True,missing=(),neighbor=ARRIVAL_SITE,
          parent=True,daughter=True,sources=(ARRIVAL_SITE,DAUGHTER_SITE))
    stalk(ax,end_x,loss_y,step,whole=True,missing=GAP|LOSSES)
    text(ax,start_x,84,"Same initial gap",bold=True,anchor="center",size=15)
    split_x = 173
    line(ax,[start_x+47,split_x],[start_y,start_y],SOFT,1.5)
    line(ax,[split_x,split_x],[repair_y,loss_y],SOFT,1.5)
    for y,outcome,cause in ((repair_y,"Gap repaired","Arrival and division"),
                            (loss_y,"Gap widens","Further cell losses")):
        arrow(ax,split_x,y,end_x-45,y,SOFT,1.5,9)
        text(ax,275,y-17,outcome,bold=True,anchor="center",size=15)
        text(ax,275,y+16,cause,anchor="center",size=12,color=SOFT)
    # Mark the opening across one row of the stalk from its former outer
    # edge to the first remaining cell. It closes entirely in the repair arm.
    for cx,cy,first_live in ((start_x,start_y,-.5),(end_x,loss_y,1.5)):
        left, right = cx-1.99*step, cx+(first_live-.49)*step
        ax.plot([left,right],[cy,cy],color=LONG,lw=1.3,zorder=7)
        for x in (left,right):
            ax.plot([x,x],[cy-3,cy+3],color=LONG,lw=1.3,zorder=7)


EXTENSION_PLATES = (
    ("stalk-gap",stalk_problem,249,"An advancing bud remains attached to its basal sheet. A magnified stalk segment shows a small gap on one side with the opposite side still connected."),
    ("stalk-steering",stalk_steering,252,"Long-range repulsion steers the tip outward. A follower moves into a small gap toward the tip when the short-range attractant rises ahead and the follower touches another cell. Side cells converge while surface adhesion links growing cells to the stationary base."),
    ("stalk-repair",stalk_repair,215,"A neighbor enters a gap beside a surviving parent. Local survival signal reaches the parent. A daughter occupies the remaining gap and supplies signal nearby."),
    ("stalk-pruning",stalk_pruning,203,"A cell dies beside a notch. Its signal disappears and a neighboring cell is lost. Repeated losses narrow the living bridge through the stalk."),
    ("repair-or-loss",repair_or_loss,352,"Two schematic outcomes from one identical starting gap. With a neighboring cell arriving and a parent dividing, the gap closes. With further cell losses the same gap widens, leaving a thinner stalk."),
)


def shape_frames():
    return json.loads((HERE/'evidence/shape/example.json').read_text())


def width_panels(ax):
    ex=shape_frames()
    for center,cond,title in ((115,"native","Ordinary bud"),(347,"protect_shoulders","Side cells protected")):
        text(ax,center,12,title,size=13,bold=True,anchor="center")
        f=ex[cond]["160"]
        scale=35
        # Enlarge the same middle section in both views. No auto-scaling between arms.
        for x,z in zip(f["x"],f["z"]):
            if 1.25 < z < 4.0:
                cell(ax,center+x*scale,187-scale*z,8.0,
                     face="#a4bdae" if 1.5<=z<3 else "#e2e9e3")
        lengths=[]
        for lo in (1.5,2,2.5):
            xx=[x for x,z in zip(f["x"],f["z"]) if lo<=z<lo+.5]
            if xx:
                lengths.append(max(xx)-min(xx)+.5)
                Y=187-scale*(lo+.25)
                ax.plot([center+(min(xx)-.25)*scale,center+(max(xx)+.25)*scale],[Y,Y],color=TRACK,lw=1.8,zorder=6)
            else: lengths.append(0)
        text(ax,center,168,f"Stalk width {np.mean(lengths):.2f}",size=12,bold=True,color=TRACK,anchor="center")


def wall(ax):
    ex=shape_frames()["native"]["128"]
    z=np.array(ex["z"]); x=np.array(ex["x"])
    cx=114; scale=22
    for u,v in zip(x,z):
        cell(ax,cx+scale*u,158-scale*v,5.3)
    X=cx+scale*x[z.argmax()];Y=158-scale*z.max()
    arrow(ax,X,Y-3,X,Y-26,TRACK,3,11,True)
    ii=np.flatnonzero((z>=2)&(z<2.5))
    for sign in (-1,1):
        i=ii[(sign*x[ii]).argmax()]
        X=cx+scale*x[i];Y=158-scale*z[i]
        arrow(ax,X+sign*24,Y,X-sign*3,Y,SHORT,3,11,True)
    text(ax,221,37,"Tip cells steer outward",size=14,bold=True,color=TRACK)
    text(ax,221,58,"The long signal’s push wins.",size=12,color=SOFT)
    text(ax,221,112,"Side cells steer inward",size=14,bold=True,color=SHORT)
    text(ax,221,133,"The nearby cells’ pull wins.",size=12,color=SOFT)
    text(ax,W/2,167,"Movie outline · arrows show the average directions across runs.",size=10.5,anchor="center",color=SOFT)


def lineage(ax):
    data=json.loads((HERE/'evidence/card-lineage.json').read_text())
    # Identical spatial crop, scale, and cell markers in both experimental arms.
    centers=(168,287,405); scale=18
    for top,condition,times,name in ((17,'native',(96,106,128),"Ordinary"),(142,'rescue',(96,112,128),"Deaths blocked")):
        text(ax,5,top+60,name,size=12,bold=True)
        for cx,t in zip(centers,times):
            f=data[condition][str(t)]; base=top+92
            line(ax,[cx-26,cx+26],[base,base],SOFT,1.5)
            for c in sorted(f,key=lambda q:q["id"] in (203,276)):
                X,Y=cx+c["x"]*scale,base-c["height"]*scale
                cell(ax,X,Y,4.4,focus=c["id"]==203,child=c["id"]==276)
                if c['id']==203 and c['dies']:
                    for sign in (-1,1):
                        ax.plot([X-4.1,X+4.1],[Y-sign*4.1,Y+sign*4.1],color=WHITE,lw=1.6,zorder=10)
            text(ax,cx,base+13,f"{t} h",size=11,anchor="center",color=SOFT)
    text(ax,centers[0],10,"Same cells",size=12,anchor="center",bold=True)
    text(ax,centers[1],10,"Cell 203",size=12,anchor="center",bold=True)
    text(ax,centers[2],10,"Same site",size=12,anchor="center",bold=True)
    text(ax,centers[1],42,"dies",size=10.5,anchor="center",color=TRACK)
    text(ax,centers[1],149,"has a daughter",size=10.5,anchor="center",color=TRACK)


def main():
    page=HERE/'mechanism-guide.html'
    html=page.read_text()
    specs=[
        ('wall',wall,'Movie bud outline with the average measured steering directions from the held-out learned runs, outward at the tip and inward on the sides.'),
        ('width',width_panels,'Same rooted bud at hour 160, untreated and with deaths blocked on its sides. Three horizontal slices show how stalk width is measured.'),
        ('lineage',lineage,'Two replays of the same small bud. Cell 203 dies at hour 106 in the ordinary run. With deaths locally blocked it has daughter 276 by hour 112. Both survive in the bud at 128.')]
    plotting.apply_style(dpi=160,base_font_size=11)
    with tempfile.TemporaryDirectory() as tmp:
        plates = [(name, draw, OUTGROWTH_W, h, alt, HERE/"illustrations"/"outgrowth")
                  for name, draw, h, alt in OUTGROWTH_PLATES]
        plates.extend((name, draw, OUTGROWTH_W, h, alt, HERE/"illustrations"/"extension")
                      for name, draw, h, alt in EXTENSION_PLATES)
        plates.extend((name, draw, W, 265 if name=="lineage" else 180, alt, Path(tmp))
                      for name, draw, alt in specs)
        for name, draw, w, h, alt, directory in plates:
            fig=plt.figure(figsize=(w/72,h/72))
            ax=fig.add_axes((0,0,1,1),aspect='equal',xlim=(0,w),ylim=(h,0))
            plotting.conform_style(ax,font_size=11)
            ax.set_axis_off()
            draw(ax)
            ax.set_xlim(0,w);ax.set_ylim(h,0)
            with plt.rc_context({'savefig.bbox':None,'savefig.pad_inches':0}):
                png,_=plotting.save_figure(fig,directory/name,dpi=160,transparent=directory == Path(tmp))
            raw=base64.b64encode(png.read_bytes()).decode()
            tag=f'<img data-neighborhood="{name}" class="neighborhood" width="{w}" height="{h}" alt="{alt}" src="data:image/png;base64,{raw}">'
            html,n=re.subn(f'<img data-neighborhood="{name}"[^>]*>',tag,html)
            assert n==1,name
    page.write_text(html)

if __name__=='__main__':
    main()
