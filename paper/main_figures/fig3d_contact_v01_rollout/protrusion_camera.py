# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Fixed periodic camera centered on the final largest supported protrusion."""
from collections import deque
import importlib.util
from pathlib import Path
import numpy as np
from scipy.sparse.csgraph import connected_components

def visible_growth_camera(spec, config, populations, connection_distance=0.55, diameter=0.5):
    """Center the final attached growth silhouette horizontally in the periodic world."""
    final = populations[-1]
    living = lambda cell: np.asarray(final[cell]["pos"])[np.asarray(final[cell]["alive"], bool)]
    cells, base = living("A"), living("Base")
    height, width = spec.world_size
    depth = base[0, 0] - cells[:, 0]
    def wrapped_dx(x):
        return x - width * np.round(x / width)

    dx = wrapped_dx(cells[:, None, 1] - cells[None, :, 1])
    near = dx**2 + (depth[:, None] - depth[None, :])**2 <= connection_distance**2
    _, labels = connected_components(near, directed=False)
    base_dx = wrapped_dx(cells[:, None, 1] - base[None, :, 1])
    roots = (depth > 0) & np.any(depth[:, None]**2 + base_dx**2 <= connection_distance**2, axis=1)
    attached = np.isin(labels, labels[roots]) & (depth > 0)
    if not np.any(attached):
        raise ValueError("No base-attached growth in the final frame")

    # Top outline of the attached cell disks at each final-frame pixel column.
    x = np.arange(config.width) * width / config.width
    dx = wrapped_dx(x[:, None] - cells[attached, 1])
    radius = diameter / 2
    cap = np.sqrt(np.maximum(0, radius**2 - dx**2))
    outline = np.max(np.where(np.abs(dx) <= radius, depth[attached] + cap, 0), axis=1)
    excess = np.maximum(0, outline - (diameter + radius))
    if excess.sum() == 0:
        raise ValueError("No visible growth above the initial cell layer at the final frame")
    moment = np.sum(excess * np.exp(2j * np.pi * x / width)) / excess.sum()
    if abs(moment) < 1e-6:
        raise ValueError("Final silhouette has no unique horizontal circular center")
    cx = float(np.angle(moment) % (2 * np.pi) * width / (2 * np.pi))
    camera = dict(mode="fixed horizontal periodic camera", center_x=cx, center_y=height/2,
                  selection="circular centroid of the final base-attached silhouette above the initial A layer",
                  reference_frame=len(populations)-1, silhouette_baseline=diameter + radius,
                  horizontal_resultant=float(abs(moment)), attached_cells=int(attached.sum()), zoom=1)
    return _fixed_renderer(spec, config, cx), camera


def camera_renderer(spec, config, populations, connection_distance=0.55, diameter=0.5):
    final = populations[-1]
    p = np.asarray(final["A"]["pos"]); alive = np.asarray(final["A"]["alive"],bool)
    base = np.asarray(final["Base"]["pos"]); ba = np.asarray(final["Base"]["alive"],bool)
    height, width = spec.world_size
    depth = (base[ba][0,0]-p[:,0]) % height
    dx = p[:,None,1]-p[None,:,1]; dx -= width*np.round(dx/width)
    near = (depth[:,None]-depth[None,:])**2+dx**2 <= connection_distance**2
    bdx=p[:,None,1]-base[None,:,1]; bdx-=width*np.round(bdx/width)
    root=alive & np.any(ba[None,:] & (depth[:,None]>0) & (depth[:,None]**2+bdx**2<=connection_distance**2),axis=1)
    _, labels=connected_components(near & alive[:,None] & alive[None,:],directed=False)
    attached=alive & np.isin(labels,labels[root])
    surface=np.maximum(np.max(np.where((abs(bdx)<=diameter*(.5+1e-6)) & attached[:,None],depth[:,None],0),axis=0),diameter)
    reference=np.median(surface[ba])
    above=alive & (depth>reference+1e-6*diameter)
    _, buds=connected_components(near & above[:,None] & above[None,:],directed=False)
    candidates=[np.flatnonzero(above & (buds==label)) for label in np.unique(buds[above & attached])]
    if not candidates:
        raise ValueError("No supported protrusion above the basal sheet in final frame")
    largest=max(candidates,key=lambda ids:(len(ids),float(depth[ids].max())))
    phase=np.exp(2j*np.pi*p[largest,1]/width).mean()
    cx=float(np.angle(phase)%(2*np.pi)*width/(2*np.pi))
    camera=dict(mode="fixed horizontal periodic camera",center_x=cx,center_y=height/2,
                selection="largest final-frame supported above-sheet component by living cell count",
                component_cells=len(largest),sheet_depth=float(reference),zoom=1)
    return _fixed_renderer(spec, config, cx), camera


def _fixed_renderer(spec, config, cx):
    height = spec.world_size[0]
    path=Path(__file__).resolve().parents[2] / "supplement_analyses/survey_task_grid/periodic_view.py"
    module_spec=importlib.util.spec_from_file_location("protrusion_periodic_view",path)
    module=importlib.util.module_from_spec(module_spec);module_spec.loader.exec_module(module)
    module.periodic_center=lambda *_:dict(center_world_yx=[height/2,cx])
    class CenteredRenderer(module.PeriodicRenderer):
        def iter_frames_from_trajectory(self,states,biochem,fields,highlight_series=None):
            self._prepare_field_scale(fields)
            self._prepare_signal_scales(states,biochem)
            contexts=self._prepare_frame_contexts(states)
            trails={name:deque(maxlen=max(1,self.config.agents.trail_length)) for name in self.spec.agent_types}
            for i,(pop,bio,field) in enumerate(zip(states,biochem,fields)):
                pixels,_=self.render_centered_frame(pop,bio,field,t=i,trail_histories=trails,frame_context=contexts[i])
                yield pixels
    return CenteredRenderer(spec,config)

