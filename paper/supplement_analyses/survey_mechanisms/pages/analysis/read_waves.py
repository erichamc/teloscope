# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Period, direction and wavelength of a traveling wave, read from the hourly release of every cell.

The last 72 hourly releases of each cell lose their mean and linear drift and are transformed at periods of 7
to 24 h. The strongest period gives a complex amplitude per cell. Both signs of every wavevector are searched over
those amplitudes, with no candidate direction given. The angle error is measured afterward from the axis along which
the policies read the D slope.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.signal import find_peaks

PERIOD=np.arange(7.,24.00001,.15)
DIRECTION=np.array([.556,-.831])
DIRECTION/=np.linalg.norm(DIRECTION)


def infer(geometry,events):
    # Last 72 physical hourly fluxes. Each cell has its own nuisance linear drift.
    time=np.arange(len(events),dtype=float)
    time-=time.mean()
    x=events-events.mean(axis=0)
    x-=np.outer(time,time@x/(time@time))
    fourier=2/len(time)*np.exp(-2j*np.pi*time[None,:]/PERIOD[:,None])@x
    total=np.mean(abs(fourier)**2,axis=1)
    idx=np.argmax(total)
    coeff=fourier[idx];energy=max(total[idx],1e-16)
    pos=geometry-geometry.mean(axis=0)
    # Both signs of each wavevector are evaluated. No candidate direction
    # appears in this search; the supplied direction is used only afterward.
    phi=2*np.pi*np.arange(88)/88
    radial=np.linspace(2*np.pi/20,2*np.pi/1.8,42)
    kk=(radial[:,None,None]*np.stack([np.cos(phi),np.sin(phi)],axis=1)[None,:,:]).reshape(-1,2)
    phase=np.exp(-1j*(kk@pos.T))
    power=(abs(phase@coeff/len(coeff))**2-abs(phase.conj()@coeff/len(coeff))**2)/energy
    def signed(params):
        length,angle=params
        k=length*np.array([np.cos(angle),np.sin(angle)])
        carrier=np.exp(-1j*(pos@k))
        f=np.mean(carrier*coeff);b=np.mean(carrier.conj()*coeff)
        return (abs(f)**2-abs(b)**2)/energy
    # Optimize off-grid from the coarse maximum and three separated radial bands.
    p2=power.reshape(len(radial),len(phi));starts=[np.argmax(power)]
    for indices in np.array_split(np.arange(len(radial)),3):
        j=np.argmax(p2[indices])
        starts.append(indices[j//len(phi)]*len(phi)+j%len(phi))
    results=[]
    for center in set(starts):
        i,j=divmod(center,len(phi))
        opt=minimize(lambda v:-signed(v),[radial[i],phi[j]],method='L-BFGS-B',
                     bounds=[(radial[0],radial[-1]),(phi[j]-.35,phi[j]+.35)])
        results.append((-opt.fun,opt.x))
    best,(r,angle)=max(results,key=lambda v:v[0])
    k_unit=np.array([np.cos(angle),np.sin(angle)])
    errors=np.degrees(np.arccos(np.clip(k_unit@DIRECTION,-1,1)))
    intervals=[]
    for signal in events.T:
        prominence=max(.05,.2*np.ptp(signal))
        peaks,_=find_peaks(signal,distance=5,prominence=prominence)
        if len(peaks)>2:
            intervals.extend(np.diff(peaks))
    return dict(period=PERIOD[idx],directed_power=best,wavelength=2*np.pi/r,
                phase_y=k_unit[0],phase_x=k_unit[1],angle_error_deg=errors,
                median_peak_interval=np.median(intervals) if intervals else 0,
                harmonic_amplitude=np.sqrt(energy))
