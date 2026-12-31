# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Developmental zonation: positions of every cell and the B field, hourly, for the B budget of model_developmental_zonation.py.

    python pages/analysis/measure.py developmental_zonation     # writes pages/cache/101/film

Arrays hold the state after each hourly step, and `before/...` the state before it.
"""


def measure(env, state, nxt, obs, actions):
    out = {"field_B": nxt.fields[1]}
    for kind in ("S", "SC1", "SC2", "A", "B"):
        old, new = state.pops[kind], nxt.pops[kind]
        out[f"{kind}/pos"], out[f"{kind}/alive"], out[f"{kind}/life_id"] = new.pos, new.alive, new.life_id
        out[f"before/{kind}/alive"], out[f"before/{kind}/life_id"] = old.alive, old.life_id
    return out
