# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Plot the two gated secretion decisions of bud_policy on idealized local readings.

Full short and broad gradients, the broad level and starting store are rounded
from archived development cell 175 at hour 94 of seed 2444. The geometry,
short concentration sweeps and weakened slopes are controlled illustration
inputs. No trajectories or checkpoint weights enter the response calculation.
"""
import json
from pathlib import Path

import jax.numpy as jnp
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np

from biomarl.envs.core.biochem_update import update_secreted_internal
from biomarl.viz import plotting
from bud_policy import short_rates
from corrected_response_figure import arrow, heading
from feedback_source_visuals import INK, LONG, MUTED, SHORT, SYMBOL

HERE = Path(__file__).resolve().parent
OUT = HERE / 'illustrations/bud_policy_response'
TRACE = HERE / 'development/neighborhood_source_reserve_halfopen_2444_2451.json'
SHALLOW = '#517b76'


def constants():
    trace = json.loads(TRACE.read_text())['2444']['local']
    frame = next(frame for frame in trace if frame['hour'] == 94)
    cell = next(cell for cell in frame['cells'] if cell['id'] == 175)
    result = dict(short=round(cell['short']), broad=round(cell['broad']),
                  level=round(cell['d']), store=round(cell['store'], 1))
    assert result == dict(short=3, broad=5, level=21, store=.4)
    return result


def deposit(a, ga, gd, ref):
    a, ga, gd = np.broadcast_arrays(np.atleast_1d(a).astype(float), ga, gd)
    # Orthogonal gradients ensure the same angle and dot product throughout.
    obs = np.column_stack((a, np.full_like(a, ref['level']), ga, gd, np.zeros_like(a), ga*gd))
    p, k, u = short_rates(jnp.asarray(obs)).T
    s = jnp.full_like(p, ref['store'])
    _, q = update_secreted_internal(s, p, k, u, 1.)
    # Cross-check all plotted points against the continuous one-hour integral.
    p, k, u = [np.asarray(v, dtype=float) for v in (p, k, u)]
    b = k + u
    integral = -np.expm1(-b)/b
    expected = u*(ref['store']*integral + p*(1.-integral)/b)
    np.testing.assert_allclose(q, expected, rtol=1.e-6, atol=2.e-7)
    return np.asarray(q)


def neighborhood(ax, short, broad):
    # Same focal cell and neighbors in every schematic. Length changes within
    # each color show only the imposed strength of that sensed gradient.
    for x, y, r in ((-.52,-.35,.31),(.13,-.51,.33),(.72,-.19,.32),
                    (.66,.44,.29),(-.64,.43,.25)):
        ax.add_patch(Circle((x,y), r, facecolor='#eef2ef',edgecolor='#c1cec6',lw=.9))
    ax.add_patch(Circle((0.,0.),.31,facecolor='#dfebe7',edgecolor=INK,lw=1.7))
    arrow(ax,(0.,.025),(0.,.025+.155*broad),LONG)
    arrow(ax,(.025,-.025),(.025+.155*short,-.025),SHORT)
    ax.set(xlim=(-1.02,1.02),ylim=(-.72,.94),aspect='equal')
    ax.set_axis_off()


def style(ax):
    plotting.conform_style(ax, font_size=9.3, color=INK, major_tick_length=3)
    ax.spines[['top','right']].set_visible(False)
    ax.grid(False)


def main():
    ref = constants()
    plotting.apply_style(dpi=150,base_font_size=9)
    plotting.set_plot_params(font_size=9.5,tick_label_size=9,major_tick_length=3,dpi=150)
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Helvetica','Arial','DejaVu Sans']})
    fig=plt.figure(figsize=(9.,5.71))
    heading(fig,.079,.942,'A','Does the broad cue mark an edge?')
    heading(fig,.581,.942,'B','How steep is the local short cue?')
    for x, ga, gd, text in ((.147,3,.5,'Weak broad slope  0.5'),(.349,3,5,'Strong broad slope  5'),
                            (.636,3,5,'Full short slope  3'),(.842,.75,5,'Quarter short slope  0.75')):
        neighborhood(fig.add_axes([x-.081,.718,.162,.192]),ga,gd)
        fig.text(x,.703,text,ha='center',va='center',color=INK,fontsize=9.2)
    fig.text(.079,.645,'Outlined cell supplies the secA deposit.',fontsize=8.8,color=MUTED)
    fig.text(.386,.645,'Arrows point toward higher',fontsize=8.8,color=MUTED)
    fig.text(.557,.645,'secA (short)',fontsize=8.8,color=SHORT,fontweight='bold')
    fig.text(.657,.645,'and',fontsize=8.8,color=MUTED)
    fig.text(.699,.645,'secD (broad).',fontsize=8.8,color=LONG,fontweight='bold')
    heading(fig,.079,.57,'C','The broad slope permits release')
    heading(fig,.581,.57,'D','Short-signal reinforcement fades with supply')

    c=fig.add_axes([.097,.256,.335,.285])
    gd=np.linspace(0.,5.,251)
    for a,col in ((2.,SHORT),(5.,SYMBOL)):
        q=deposit(a,ref['short'],gd,ref)
        c.plot(gd,q,color=col,lw=2.4,ls='-' if a==2 else (0,(3.4,1.8)))
        c.annotate(f'secA {a:g}',(gd[-1],q[-1]),xytext=(4,0),textcoords='offset points',
                   va='center',color=col,fontweight='bold',fontsize=8.6)
    dots=deposit(2.,ref['short'],[.5,5.],ref)
    c.plot([.5,5.],dots,'o',ms=4.5,mfc='white',mec=SHORT,mew=1.35,clip_on=False)
    c.set(xlim=(-.06,5.03),ylim=(0,.34),xticks=range(6),yticks=[0.,.1,.2,.3],
          xlabel='Broad gradient magnitude',ylabel='secA released per cell in one hour\n(simulation mass units)')
    style(c)

    d=fig.add_axes([.6,.256,.349,.285])
    a=np.linspace(1.,6.,251)
    changes=[]
    d.axhline(0,color='#a6b1aa',lw=.85,zorder=0)
    for slope,col in ((ref['short'],SHORT),(ref['short']/4,SHALLOW)):
        q=deposit(a+1.,slope,ref['broad'],ref)-deposit(a,slope,ref['broad'],ref)
        y=float(q[100]); changes.append(y)
        d.plot(a,q,color=col,lw=2.4,ls='-' if slope==3 else (0,(3.4,1.8)))
        d.plot(3,y,'o',ms=4.5,mfc='white',mec=col,mew=1.35)
    # Label next to separate line swatches so the replete tails remain legible.
    for y,col,txt,ls in ((.86,SHORT,'Full slope','-'),(.72,SHALLOW,'Quarter slope',(0,(3.4,1.8)))):
        d.plot([.638,.720],[y,y],transform=d.transAxes,color=col,lw=2.3,ls=ls)
        d.text(.738,y,txt,transform=d.transAxes,va='center',fontsize=8.5,fontweight='bold',color=col)
    d.set(xlim=(.95,6.04),ylim=(-.019,.061),xticks=range(1,7),yticks=[-.015,0,.025,.05],
          yticklabels=['−.015','0','+.025','+.050'],xlabel='Starting secA concentration',
          ylabel='Change in one-hour deposit\nwhen secA rises by 1')
    style(d)
    assert changes[0] > 0 > changes[1] and dots[1] > dots[0]
    fig.text(.079,.149,f'At secA 2, the deposit rises from {dots[0]:.3f} to {dots[1]:.3f}.',color=INK,fontsize=8.9)
    fig.text(.581,.149, f'At secA 3, the change is {changes[0]:+.3f} (full) or {changes[1]:+.3f} (quarter).'.replace('-','−'),
             color=INK,fontsize=8.9)
    fig.text(.079,.088,'Idealized perpendicular gradients. The broad concentration is 21 and the initial short store is 0.4 mass units.',
             color=MUTED,fontsize=8.6)
    fig.text(.079,.052,'Slopes use concentration per world unit. Screening lengths are 0.316 (secA) and 3.162 (secD) world units.',
             color=MUTED,fontsize=8.6)
    plotting.save_figure(fig,OUT,dpi=240,transparent=False)
    print(f'Poor cell: {dots[0]:.6f} -> {dots[1]:.6f}; full and quarter +1: {changes[0]:+.6f} and {changes[1]:+.6f}')


if __name__=='__main__':
    main()
