# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0


import jax.numpy as jnp
from typing import Dict, Tuple

# Canonical ordering of action vector segments. Must match env action spec.
RATE_ORDER = [
    "surf_prod","surf_decay",
    "sec_prod","sec_decay","sec_release",
    "rec_prod","rec_decay","field_endocytosis","tf_dt","tf_sigma"
]

def pack_actions(components: Dict[str, jnp.ndarray], dims: Dict[str,int], move_key: str = "vel") -> jnp.ndarray:
    """Pack per-head sampled action components into a single flat action vector.

    Ordering (if present & dimension > 0):
        RATE_ORDER heads (in order) → p_birth → p_differentiate → p_die → move
    """
    parts = []
    B = None
    for k in RATE_ORDER:
        d = dims.get(k,0)
        if d>0:
            v = components[k]
            if B is None: B = v.shape[0]
            parts.append(v)
    if dims.get("p_birth",0)>0:
        parts.append(components["p_birth"])  # shape [B,1]
        if B is None: B = parts[-1].shape[0]
    if dims.get("p_differentiate",0)>0:
        parts.append(components["p_differentiate"])  # shape [B,K]
        if B is None: B = parts[-1].shape[0]
    if dims.get("p_die",0)>0:
        parts.append(components["p_die"])    # shape [B,1]
        if B is None: B = parts[-1].shape[0]
    if move_key in components and components[move_key].shape[-1] > 0:
        parts.append(components[move_key])
        if B is None: B = parts[-1].shape[0]
    if not parts:
        if B is None:
            return jnp.zeros((0,0))
        return jnp.zeros((B,0))
    return jnp.concatenate(parts, axis=-1)

def unpack_actions(action_vec: jnp.ndarray, dims: Dict[str,int], move_dim: int, move_key: str = "vel") -> Dict[str,jnp.ndarray]:
    """Inverse of pack_actions.

    Returns dict with same keys used in packing (only those with dim>0).
    """
    out: Dict[str,jnp.ndarray] = {}
    idx = 0
    B = action_vec.shape[0]
    for k in RATE_ORDER:
        d = dims.get(k,0)
        if d>0:
            out[k] = action_vec[:, idx:idx+d]
            idx += d
    if dims.get("p_birth",0)>0:
        out["p_birth"] = action_vec[:, idx:idx+1]
        idx += 1
    if dims.get("p_differentiate",0)>0:
        width = int(dims.get("p_differentiate", 0))
        out["p_differentiate"] = action_vec[:, idx:idx+width]
        idx += width
    if dims.get("p_die",0)>0:
        out["p_die"] = action_vec[:, idx:idx+1]
        idx += 1
    if move_dim>0:
        out[move_key] = action_vec[:, idx:idx+move_dim]
        idx += move_dim
    return out
