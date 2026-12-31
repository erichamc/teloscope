# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Check the normal-drive crossover and linear response of a sharp, steady source band."""
import numpy as np
from scipy.optimize import brentq

# (steady source per cell, diffusivity, extracellular decay), equal motor gains.
SHORT = (.18, .02, .2)
LONG = (.45, .2, .02)


def edge(w, cue):
    q, diffusivity, decay = cue
    length = np.sqrt(diffusivity / decay)
    return q*(-np.expm1(-w/length))/(2*np.sqrt(diffusivity*decay))


def slope(w, cue):
    q, diffusivity, decay = cue
    return q*np.exp(-w/np.sqrt(diffusivity/decay))/(2*diffusivity)


def corrugation_response(w, wavelength, cue, amplitude=1e-5):
    """Exterior vertical gradient at a sinusoidal edge of an infinite periodic band.

    Integrate the screened Green function over each source column, then
    sum the Fourier harmonics. The probe sits 3 amplitudes above the edge
    to use the exterior solution everywhere; take the small-amplitude limit.
    """
    q, diffusivity, decay = cue
    phase = np.arange(256)*2*np.pi/256
    shape = amplitude*np.cos(phase)
    probe_offset = 3*amplitude + shape
    gradient = np.zeros_like(phase)
    for n in range(5):
        k = 2*np.pi*n/wavelength
        alpha = np.sqrt(k*k + decay/diffusivity)
        column = np.expm1(alpha*shape) - np.expm1(-alpha*w)
        mode = np.mean(column*np.cos(n*phase))
        kernel = q*np.exp(-alpha*probe_offset)/(2*diffusivity*alpha)
        gradient += (1 if n==0 else 2)*mode*kernel*np.cos(n*phase)
    return 2*np.mean(gradient*np.cos(phase))/amplitude


if __name__ == "__main__":
    drive = lambda w: edge(w,LONG)-edge(w,SHORT)
    relative = lambda w: slope(w,LONG)-slope(w,SHORT)
    print("Outward crossover", brentq(drive,.1,4))
    print("Relative-drive crossover", brentq(relative,.1,4))
    for w in (.25,1.,2.):
        for wavelength in (1.25,2.5,5.):
            measured = corrugation_response(w,wavelength,LONG)-corrugation_response(w,wavelength,SHORT)
            np.testing.assert_allclose(measured,relative(w),atol=.001)
            print(w,wavelength,round(measured,5),round(relative(w),5))
