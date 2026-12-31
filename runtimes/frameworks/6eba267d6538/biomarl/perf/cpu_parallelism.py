# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Iterable, Tuple


SHARDED_ENV_STEP_METHODS = ("pmap_vmap", "shard_map_vmap")


def parse_int_csv(raw: str | None) -> Tuple[int, ...]:
    if raw is None:
        return tuple()
    values = []
    for chunk in str(raw).split(","):
        token = chunk.strip()
        if not token:
            continue
        values.append(int(token))
    return tuple(values)


def default_pmap_device_counts(cpus_per_task: int | None) -> Tuple[int, ...]:
    if cpus_per_task is None or cpus_per_task <= 0:
        return (2, 4, 8)

    # Keep at least ~4 CPUs available per logical device by default.
    counts = tuple(d for d in (2, 4, 8) if d * 4 <= int(cpus_per_task))
    if counts:
        return counts

    if cpus_per_task >= 2:
        return (2,)
    return tuple()


def unique_positive(values: Iterable[int]) -> Tuple[int, ...]:
    out = []
    seen = set()
    for value in values:
        ivalue = int(value)
        if ivalue <= 0 or ivalue in seen:
            continue
        out.append(ivalue)
        seen.add(ivalue)
    return tuple(out)


def parse_method_csv(raw: str | None) -> Tuple[str, ...]:
    if raw is None:
        return tuple()

    out = []
    seen = set()
    for chunk in str(raw).split(","):
        method = chunk.strip()
        if not method or method in seen:
            continue
        if method not in SHARDED_ENV_STEP_METHODS:
            allowed = ", ".join(SHARDED_ENV_STEP_METHODS)
            raise ValueError(f"Unsupported sharded env-step method '{method}'. Expected one of: {allowed}")
        out.append(method)
        seen.add(method)
    return tuple(out)
