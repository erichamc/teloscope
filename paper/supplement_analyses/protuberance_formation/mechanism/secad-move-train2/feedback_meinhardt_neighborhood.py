# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Illustrate a paired fixed-strip exposure, the Guo receiver law and a true tip mode."""
import json

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from scipy.integrate import solve_ivp

from biomarl.viz import plotting
from feedback_meinhardt import DURATION, DX, HERE, N_SITES, REPLICATES, STATES, equilibrium, simulate

RUST, TEAL, INK, GREY = '#ad512e', '#176e68', '#253c39', '#6c7975'
SWITCH = (1-np.sqrt(.6))/2
DATA = HERE/'evidence/feedback-meinhardt-neighborhood.json'
FIGURE = HERE/'illustrations/feedback_meinhardt_neighborhood'


def receiver_rate(z, a):
    return .008*a - .1*z + z*z/(1+10*z*z)


def draw_data():
    archive=json.loads((HERE/'feedback_meinhardt.json').read_text())
    gain=archive['parameters']['mapped_gain']
    a_trace, z_trace, active = [], [], []
    def observe(t, a, h, z, gate):
        if t <= DURATION:
            a_trace.append(a.copy())
            z_trace.append(z.copy())
            active.append(np.zeros_like(a,dtype=int) if gate is None else (2*gate).astype(int))
    report=simulate(*STATES['near_onset'],0,4,0,reporter=True,observe=observe)
    assert report['128']['any_switched'].sum()==6 and report['256']['any_switched'].sum()==68
    above=np.array(z_trace)>SWITCH
    examples=[]
    for rep in np.flatnonzero(above[-1].any(1)):
        t, site=np.argwhere(above[:,rep])[0]
        examples.append((int(t),int(rep),int(site)))
    # Lower-median first-crossing time among all six strips that switch under noise.
    wash,rep,site=sorted(examples)[(len(examples)-1)//2]
    snapshot=wash-8
    start=int(np.clip(site-2,0,N_SITES-5))
    neighborhood=np.arange(start,start+5)
    result=dict(trial=rep,site=site,snapshot=snapshot,wash=wash,sites=neighborhood.tolist(),
                active_emitters=active[snapshot][rep,neighborhood].tolist(),
                first_crossings=sorted(examples), source_gain=gain, threshold=SWITCH,
                low_z=0.,high_z=(1+np.sqrt(.6))/2, near_onset_sy=list(STATES['near_onset']),
                tip_sy=list(STATES['tip_window']),arms={})
    for name in ['published','full_gain']:
        if name=='published':
            aa,zz,aa_sites=np.array(a_trace)[:,rep,site],np.array(z_trace)[:,rep,site],a_trace[snapshot][rep,neighborhood]
        else:
            local_a,local_z,local_sites=[],[],[]
            def focal(t,a,h,z,gate):
                if t<=wash:
                    local_a.append(a[rep,site]);local_z.append(z[rep,site])
                if t==snapshot:
                    np.testing.assert_array_equal((2*gate[rep,neighborhood]).astype(int),result['active_emitters'])
                    local_sites.extend(a[rep,neighborhood])
            reg=simulate(*STATES['near_onset'],gain,4,0,reporter=True,observe=focal)
            assert reg['256']['any_switched'].sum()==0
            aa,zz,aa_sites=np.array(local_a),np.array(local_z),np.array(local_sites)
        withdrawal=np.arange(0,121)
        response=solve_ivp(lambda t,state:receiver_rate(state,0.), (0,120),[zz[wash]],
                           t_eval=withdrawal,rtol=1.e-10,atol=1.e-12).y[0]
        result['arms'][name]=dict(neighborhood_a=aa_sites.tolist(),a_before_wash=aa[:wash+1].tolist(),
                                  z_before_wash=zz[:wash+1].tolist(),z_after_wash=response.tolist())
    assert result['arms']['published']['z_after_wash'][-1] > .88
    assert result['arms']['full_gain']['z_after_wash'][-1] < .0001
    a0,_=equilibrium(*STATES['tip_window'])
    tip={}
    for name,g in [('published',0),('full_gain',gain)]:
        def profile(t,a,h,z,gate):
            if t in (0,DURATION):
                tip.setdefault(name,{})[str(t)]=(100*(a[0]/a0-1)).tolist()
        data=simulate(*STATES['tip_window'],g,None,.02,count=1,observe=profile)
        reference=archive['regimes']['tip_window']['challenges']['None']['summary'][name]
        np.testing.assert_allclose(data['signed'][0],reference['signed_mode2_mean'])
    result['tip_profiles_percent']=tip
    return result


def design():
    plotting.apply_style(dpi=160,base_font_size=9)
    plotting.set_plot_params(font_size=9,tick_label_size=8,major_tick_length=3,dpi=180)
    plt.rcParams.update({'axes.grid':False,'axes.linewidth':.7,'mathtext.default':'regular','font.sans-serif':['Helvetica']})


def label(fig,x,y,letter,title):
    fig.text(x-.047,y,letter,fontsize=13,fontweight='bold',color=INK,va='baseline')
    fig.text(x,y,title,fontsize=11,fontweight='bold',color=INK,va='baseline')


def axis(fig,rect):
    ax=fig.add_axes(rect)
    plotting.conform_style(ax,font_size=8,color=INK,major_tick_length=3)
    ax.spines[['top','right']].set_visible(False)
    ax.grid(False)
    return ax


def neighborhood(fig,data):
    ax=fig.add_axes([.055,.565,.416,.21]); ax.axis('off')
    ax.set(xlim=(-1.67,5.1),ylim=(-1.45,1.2))
    for i,(site,n) in enumerate(zip(data['sites'],data['active_emitters'])):
        focus=site==data['site']
        ax.add_patch(Rectangle((i,.08),1,.91,facecolor='#edf3ef',edgecolor=INK,linewidth=1.8 if focus else .65))
        coords=[(.28,.67),(.52,.67),(.28,.41),(.52,.41)]
        for order,(xx,yy) in enumerate(coords):
            ax.plot(i+xx,yy,marker='o',ms=4.25,mec=INK,mew=.7,mfc=INK if order<n else 'white')
        if focus:
            ax.plot(i+.77,.50,marker='D',ms=5.6,mew=.9,mec=RUST,mfc='#fff5e8')
        for y,k,col in [(-.37,'published',RUST),(-.88,'full_gain',TEAL)]:
            ax.text(i+.50,y,f"{data['arms'][k]['neighborhood_a'][i]:.2f}",ha='center',va='center',fontsize=9,color=col)
    ax.text(-.13,-.37,'Published $A$',ha='right',va='center',fontsize=8.4,color=RUST)
    ax.text(-.13,-.88,'Regulated $A$',ha='right',va='center',fontsize=8.4,color=TEAL)
    ax.text(-.13,.58,'Fixed sites',ha='right',va='center',fontsize=8.4,color=INK)
    ax.plot([5,5],[-.01,1.08],lw=2.4,color=INK)
    ax.text(4.91,-1.32,'Reflecting edge',ha='right',fontsize=8.2,color=INK)
    fig.text(.066,.796,r'$\bullet$  Releasing emitter     $\circ$  Silent emitter',color=INK,fontsize=8.8)
    fig.text(.066,.762,r'$\diamond$  Focal receiver',color=RUST,fontsize=8.8)


def trajectories(fig,data):
    wash=data['wash']; left=.595; width=.35
    a=axis(fig,[left,.719,width,.081]); z=axis(fig,[left,.546,width,.120])
    for k,c in [('published',RUST),('full_gain',TEAL)]:
        arm=data['arms'][k]
        before=np.arange(wash+1);after=wash+np.arange(121)
        a.plot(np.r_[before,after],np.r_[arm['a_before_wash'],np.zeros(len(after))],color=c,lw=1.5)
        z.plot(np.r_[before,after],np.r_[arm['z_before_wash'],arm['z_after_wash']],color=c,lw=1.7)
    for ax in (a,z):
        ax.axvline(wash,color=GREY,lw=.8,ls=':');ax.set_xlim(70,wash+120)
    a.set(ylim=(-.08,2.15),yticks=[0,1,2],ylabel='$A$');a.tick_params(axis='x',bottom=False,labelbottom=False);a.spines['bottom'].set_visible(False)
    z.set(ylim=(-.04,1.04),yticks=[0,.5,1],xticks=[80,116,160,200,236],xlabel='Model time',ylabel='Receiver $z$')
    z.axhline(SWITCH,color=GREY,ls='--',lw=.75,zorder=0)
    a.text(wash+3,1.30,'Activator set to zero',color=GREY,fontsize=8)
    z.text(184,.70,'Published · committed',color=RUST,fontsize=8.4)
    z.text(166,.20,'Regulated · uncommitted',color=TEAL,fontsize=8.4)


def response(fig,data):
    ax=axis(fig,[.100,.110,.35,.205]); x=np.linspace(0,.215,361)
    ax.axhline(0,color=GREY,lw=.75)
    ax.plot(x,receiver_rate(x,0),color=INK,lw=1.9)
    ax.axvline(SWITCH,color=GREY,lw=.8,ls='--')
    for name,c in [('published',RUST),('full_gain',TEAL)]:
        state=data['arms'][name]['z_before_wash'][-1]
        ax.plot(state,receiver_rate(state,0),'o',color=c,ms=5)
    ax.set(xlim=(0,.21),ylim=(-.0048,.012),xticks=[0,.05,.10,.15,.20],yticks=[-.004,0,.004,.008,.012],
           xlabel='Receiver state $z$',ylabel='Change in $z$ per unit time')
    ax.annotate('Rises toward 0.887',xy=(.187,receiver_rate(.187,0)),xytext=(.132,.0107),color=INK,fontsize=8.2,
                arrowprops=dict(arrowstyle='-',color=GREY,lw=.7))
    ax.text(.011,-.00425,'Falls toward zero',fontsize=8.1,color=INK)
    ax.text(SWITCH+.005,.0039,'0.113',color=GREY,fontsize=8)


def tip(fig,data):
    ax=axis(fig,[.595,.110,.35,.205]); pos=(np.arange(N_SITES)+.5)*DX
    profiles=data['tip_profiles_percent']
    ax.axhline(0,color='#b8c3be',lw=.65)
    for profile,c,style in [(profiles['published']['0'],GREY,':'),(profiles['published']['128'],RUST,'-'),(profiles['full_gain']['128'],TEAL,'-')]:
        ax.plot(pos,profile,c=c,ls=style,lw=1.7)
    ax.set(xlim=(0,9.6),ylim=(-10,11),xticks=[0,2.4,4.8,7.2,9.6],yticks=[-8,-4,0,4,8],
           xlabel='Position across strip',ylabel='Activator deviation (%)')
    ax.text(7.05,8.6,'Published',color=RUST,fontsize=8.5)
    ax.annotate('Initial 2% cue',xy=(6.5,np.interp(6.5,pos,profiles['published']['0'])),xytext=(3.12,5.15),fontsize=8.2,color=GREY,
                arrowprops=dict(arrowstyle='-',color=GREY,lw=.7))
    ax.annotate('Regulated',xy=(8.65,np.interp(8.65,pos,profiles['full_gain']['128'])),
                xytext=(7.30,-3.3),color=TEAL,fontsize=8.5,
                arrowprops=dict(arrowstyle='-',color=TEAL,lw=.7))


def plot(data):
    design(); fig=plt.figure(figsize=(8.8,6.6),facecolor='white')
    fig.text(.055,.972,'Meinhardt branching model on a fixed strip',fontsize=15,fontweight='bold',color=INK)
    label(fig,.099,.880,'A','The same source bursts reach an edge site')
    label(fig,.595,.880,'B','A brief exposure can change a fate')
    label(fig,.099,.422,'C','The receiver after activator removal')
    label(fig,.595,.422,'D','At a tip, feedback also damps a spatial cue')
    fig.text(.066,.838,f"Five of 32 sites at model time {data['snapshot']}",fontsize=9,color=GREY)
    fig.text(.556,.838,'Focal site in paired simulations',fontsize=9,color=GREY)
    fig.text(.066,.368,r'$dz/dt=0.008A-0.1z+z^2/(1+10z^2),\quad A=0$',fontsize=9,color=INK)
    fig.text(.556,.368,'Tip profiles after 128 model time units',fontsize=9,color=GREY)
    neighborhood(fig,data); trajectories(fig,data); response(fig,data); tip(fig,data)
    plotting.save_figure(fig,FIGURE,dpi=210,transparent=False)


if __name__=='__main__':
    data=draw_data();DATA.write_text(json.dumps(data,indent=1)+'\n');plot(data)
