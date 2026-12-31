# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

import os, pathlib, jax, jax.numpy as jnp, numpy as np
import pytest
import time
from pathlib import Path
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.train.mappo import train as mappo_train, MAPPOConfig

def save_params(params: dict, save_dir: Path, param_dir: str = None):
    """
    Save each agent type's parameters to a separate npz file.
    Each file is named <type_name>_params.npz and contains a flattened
    dictionary of parameter arrays, with keys joined by '/'.

    Args:
        params: dict[type_name] = FrozenDict({...})
        save_dir: Directory to save the parameter files.
        param_dir: Optional subdirectory within save_dir to save parameters.
    """
    import flax
    if param_dir:
        save_dir = save_dir / Path(param_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    for t, p in params.items():
        # store leaves as numpy arrays
        flat = flax.traverse_util.flatten_dict(p)
        np.savez(save_dir / f"{t}_params.npz", **{"/".join(k): np.array(v) for k,v in flat.items()})

def load_saved_params(param_dir) -> dict:
    """
    Reverse of the saving logic:
      - Reads each *_params.npz
      - Splits flattened keys on '/'
      - Unflattens into the original nested dict
      - Wraps in FrozenDict (Flax expected structure)
    Returns:
        dict[type_name] = FrozenDict({...})
    """
    from pathlib import Path
    import flax
    from flax.core import FrozenDict
    param_dir = Path(param_dir)
    params_by_type = {}
    for npz_file in param_dir.glob("*_params.npz"):
        agent_type = npz_file.name.removesuffix("_params.npz")
        data = np.load(npz_file)
        # Build flat dict with tuple keys
        flat = {tuple(k.split("/")): jnp.array(v) for k, v in data.items()}
        nested = flax.traverse_util.unflatten_dict(flat)
        # Optionally ensure leaf arrays are jnp (already converted) and wrap
        params_by_type[agent_type] = FrozenDict(nested)
    return params_by_type