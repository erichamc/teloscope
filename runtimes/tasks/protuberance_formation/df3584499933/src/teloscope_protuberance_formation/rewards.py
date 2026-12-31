# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Orientation-free, growth-supported connected-rod objective."""
from dataclasses import dataclass
import math

import jax
import jax.numpy as jnp

from biomarl.rewards import RewardDefinition, RewardProvider

TASK_PROVIDER = "teloscope.protuberance-formation"
TASK_KIND = f"{TASK_PROVIDER}.connected_rod_v1"


@dataclass(frozen=True)
class RodParams:
    type_name: str = "A"
    cell_diameter: float = 0.5
    connection_distance: float = 0.55
    target_aspect: float = 5.0
    target_span_fraction: float = 0.9
    growth_count: float = 24.0


def component_labels(edges, valid):
    """Exact proximity-graph components by bounded label propagation."""
    size = valid.shape[0]
    labels = jnp.where(valid, jnp.arange(size), size)

    def cond(carry):
        iteration, _, changed = carry
        return (iteration < size) & changed

    def body(carry):
        iteration, previous, _ = carry
        updated = jnp.min(jnp.where(edges, previous[None, :], size), axis=1)
        return iteration + 1, updated, jnp.any(updated != previous)

    _, labels, _ = jax.lax.while_loop(cond, body, (0, labels, jnp.asarray(True)))
    return labels


def largest_component_fraction(positions, alive, cutoff):
    size = alive.shape[0]
    valid = alive.astype(bool)
    distance2 = jnp.sum((positions[:, None] - positions[None, :]) ** 2, axis=-1)
    edges = (distance2 <= cutoff ** 2) & valid[:, None] & valid[None, :]
    labels = component_labels(edges, valid)
    counts = jnp.sum((labels[:, None] == jnp.arange(size)[None, :]) & valid[:, None], axis=0)
    return jnp.max(counts) / jnp.maximum(jnp.sum(alive), 1.0)


def _components(term, signals):
    p = term.params
    pos = jax.lax.stop_gradient(jnp.asarray(signals["pos"][p.type_name], jnp.float32))
    alive = jnp.asarray(signals["alive"][p.type_name], jnp.float32)
    count = jnp.sum(alive)
    center = jnp.sum(pos * alive[:, None], axis=0) / jnp.maximum(count, 1.0)
    centered = pos - center
    cov = jnp.einsum("ni,nj,n->ij", centered, centered, alive) / jnp.maximum(count, 1.0)
    # Analytic 2-D principal axis avoids an eigensolver in every reward step.
    angle = 0.5 * jnp.arctan2(2.0 * cov[0, 1], cov[0, 0] - cov[1, 1])
    axis = jnp.stack((jnp.cos(angle), jnp.sin(angle)))
    normal = jnp.stack((-axis[1], axis[0]))

    def extent(direction):
        projected = centered @ direction
        upper = jnp.max(jnp.where(alive > 0, projected, -1e10))
        lower = jnp.min(jnp.where(alive > 0, projected, 1e10))
        return jnp.where(count > 0, upper - lower + p.cell_diameter, 0.0)

    length, width = extent(axis), extent(normal)
    aspect = length / jnp.maximum(width, p.cell_diameter)
    world = jnp.asarray(signals["world_size"][:2], jnp.float32)
    chord = jnp.min(world / jnp.maximum(jnp.abs(axis), 1e-6))
    span_fraction = length / chord
    connected_fraction = largest_component_fraction(pos, alive, p.connection_distance)
    q_growth = jnp.clip(count / p.growth_count, 0.0, 1.0)
    q_aspect = jnp.clip(aspect / p.target_aspect, 0.0, 1.0)
    q_span = jnp.clip(span_fraction / p.target_span_fraction, 0.0, 1.0)
    score = q_growth * q_aspect * q_span * connected_fraction ** 2
    score = jnp.where(count >= 2, score, 0.0)
    return dict(score=score, count=count, center=center, axis=axis, length=length,
                width=width, aspect=aspect, span_fraction=span_fraction,
                connected_fraction=connected_fraction, q_growth=q_growth,
                q_aspect=q_aspect, q_span=q_span)


def _global_handler(term, signals, _types):
    return jnp.asarray(term.weight, jnp.float32) * _components(term, signals)["score"]


def _validate(experiment, instance_name, term, params):
    context = f"rewards.terms.{instance_name}.params"
    if isinstance(params, ProtrusionParams):
        if experiment.world.dim != 2 or experiment.world.boundary != "wrap":
            raise ValueError(f"{context} requires a 2-D wrap world")
        base = experiment.types.get(params.base_type)
        if base is None or not base.physics.stationary or base.min_initial < 1:
            raise ValueError(f"{context} requires a populated, stationary base")
        if base.actions.proliferation.enabled or base.actions.death.enabled or base.actions.velocity:
            raise ValueError(f"{context} requires a base without lifecycle or movement actions")
        if not math.isclose(2 * base.physics.cell_radius, params.cell_diameter):
            raise ValueError(f"{context} requires equal base and growing cell diameters")
    elif experiment.world.dim != 2 or experiment.world.boundary != "clamp":
        raise ValueError(f"{context} requires a 2-D clamp world")
    if params.type_name not in experiment.types:
        raise ValueError(f"{context} references an unknown type")
    for name in ("cell_diameter", "connection_distance", "target_aspect", "target_span_fraction", "growth_count"):
        value = float(getattr(params, name))
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{context}.{name} must be finite and positive")
    if params.target_aspect <= 1 or params.target_span_fraction > 1:
        raise ValueError(f"{context} requires aspect > 1 and span fraction <= 1")
    cell = experiment.types[params.type_name]
    if not math.isclose(params.cell_diameter, 2 * cell.physics.cell_radius):
        raise ValueError(f"{context}.cell_diameter must match physical cell diameter")
    if params.connection_distance < params.cell_diameter:
        raise ValueError(f"{context}.connection_distance must include touching cells")
    if params.growth_count <= cell.max_initial or params.growth_count > cell.max_agents:
        raise ValueError(f"{context}.growth_count must exceed founders and fit capacity")


@dataclass(frozen=True)
class ProtrusionParams(RodParams):
    base_type: str = "Base"


def _periodic_delta(delta, period):
    return delta - period * jnp.round(delta / period)


def _component_widths(x, labels, period, diameter):
    """Complement of the largest circular gap within each component."""
    n = x.size
    order = jnp.lexsort((x, labels))
    label, coord = labels[order], x[order]
    starts = jnp.full(n + 1, period, dtype=x.dtype).at[label].min(coord)
    ends = jnp.zeros(n + 1).at[label].max(coord)
    same = label[1:] == label[:-1]
    gaps = jnp.where(same, coord[1:] - coord[:-1], 0.0)
    largest_gap = (period + starts - ends).at[label[1:]].max(gaps)
    return jnp.clip(period - largest_gap + diameter, diameter, period)


def _sheet_height(depth, attached_cells, base_dx, base_alive, diameter):
    """Typical outward cell-center depth across the living basal row."""
    # A common radius added to every center to get its outer edge cancels
    # in tip minus surface. Include both columns on exact half-cell ties.
    in_column = jnp.abs(base_dx) <= diameter * (0.5 + 1e-6)
    observed = jnp.where(in_column & attached_cells[:, None], depth[:, None], 0.0)
    surface = jnp.maximum(jnp.max(observed, axis=0), diameter)
    ordered = jnp.sort(jnp.where(base_alive, surface, jnp.inf))
    last = jnp.maximum(jnp.count_nonzero(base_alive) - 1, 0)
    median = (ordered[last // 2] + ordered[(last + 1) // 2]) * 0.5
    return jnp.where(jnp.any(base_alive), median, diameter)


def _protrusion_factors(term, signals, *, relative_height=False):
    p = term.params
    pos = jnp.asarray(signals["pos"][p.type_name], jnp.float32)
    base = jnp.asarray(signals["pos"][p.base_type], jnp.float32)
    alive = signals["alive"][p.type_name].astype(bool)
    base_alive = signals["alive"][p.base_type].astype(bool)
    height, period = signals["world_size"][:2]
    # Unroll the torus at the basal row. Only its rendered upper face is an
    # origin for growth; distances along x still use the minimum image.
    depth = (base[jnp.argmax(base_alive), 0] - pos[:, 0]) % height
    x = pos[:, 1] % period
    base_dx = _periodic_delta(x[:, None] - base[None, :, 1], period)
    root = alive & jnp.any(
        base_alive[None, :] & (depth[:, None] > 0)
        & (depth[:, None] ** 2 + base_dx ** 2 <= p.connection_distance ** 2),
        axis=1,
    )
    dx = _periodic_delta(x[:, None] - x[None, :], period)
    dy = depth[:, None] - depth[None, :]
    near = dy ** 2 + dx ** 2 <= p.connection_distance ** 2
    # Cells directly on the base can support a sprout anywhere. Leaving
    # those cells out of its width permits a narrow rod on an intact sheet.
    body = alive & ~root
    labels = component_labels(near & body[:, None] & body[None, :], body)
    n = x.size
    rooted = jnp.any(near & root[None, :], axis=1) & body
    attached = jnp.zeros(n + 1, dtype=bool).at[labels].max(rooted)
    counts = jnp.zeros(n + 1).at[labels].add(body.astype(jnp.float32))
    tips = jnp.zeros(n + 1).at[labels].max(jnp.where(body, depth, 0.0))
    reference = p.cell_diameter
    if relative_height:
        anchored_cells = root | (body & attached[labels])
        reference = _sheet_height(depth, anchored_cells, base_dx, base_alive, p.cell_diameter)
    length = jnp.maximum(tips - reference, 0.0)
    width = _component_widths(x, labels, period, p.cell_diameter)
    span_target = (height - 2 * p.cell_diameter) * p.target_span_fraction
    growth = jnp.minimum(counts / p.growth_count, 1.0)
    aspect = jnp.minimum(length / (width * p.target_aspect), 1.0)
    span = jnp.minimum(length / span_target, 1.0)
    fraction = counts / jnp.maximum(jnp.sum(body), 1)
    height_credit = jnp.where(attached, span * fraction ** 2, 0.0)
    rod_credit = jnp.where(counts >= 2, growth * aspect * height_credit, 0.0)
    return height_credit, rod_credit


def _protrusion_reward(term, signals, _types):
    _, rod = _protrusion_factors(term, signals)
    return term.weight * jnp.max(rod)


def _viable_protrusion_reward(term, signals, _types, *, relative_height=False):
    height, rod = _protrusion_factors(term, signals, relative_height=relative_height)
    name = term.params.type_name
    count = jnp.count_nonzero(signals["alive"][name])
    viability = jnp.minimum(count / term.params.growth_count, 1.0)
    lost_last = (count == 0) & jnp.any(signals["alive_prev"][name])
    # Score the same attached component for both height and mature rod shape.
    shape = jnp.max(0.2 * height + 0.6 * rod)
    return term.weight * (0.2 * viability + shape - 0.25 * lost_last)


def _relative_protrusion_reward(term, signals, types):
    return _viable_protrusion_reward(term, signals, types, relative_height=True)


def _excess_protrusion_factors(term, signals):
    """Measure buds above the sheet; test their support through all living tissue.

    Supporting layers may connect separate buds without becoming part of
    their measured width, cell count, or competition for shape credit.
    """
    p = term.params
    pos = jnp.asarray(signals["pos"][p.type_name], jnp.float32)
    base = jnp.asarray(signals["pos"][p.base_type], jnp.float32)
    alive = signals["alive"][p.type_name].astype(bool)
    base_alive = signals["alive"][p.base_type].astype(bool)
    world_height, period = signals["world_size"][:2]
    depth = (base[jnp.argmax(base_alive), 0] - pos[:, 0]) % world_height
    x = pos[:, 1] % period
    base_dx = _periodic_delta(x[:, None] - base[None, :, 1], period)
    root = alive & jnp.any(
        base_alive[None, :] & (depth[:, None] > 0)
        & (depth[:, None] ** 2 + base_dx ** 2 <= p.connection_distance ** 2),
        axis=1,
    )
    dx = _periodic_delta(x[:, None] - x[None, :], period)
    dy = depth[:, None] - depth[None, :]
    near = dy ** 2 + dx ** 2 <= p.connection_distance ** 2
    n = alive.size

    # This graph answers only whether a cell has a living path to the base.
    tissue_labels = component_labels(near & alive[:, None] & alive[None, :], alive)
    supported = jnp.zeros(n + 1, dtype=bool).at[tissue_labels].max(root)
    attached_cells = alive & supported[tissue_labels]
    reference = _sheet_height(depth, attached_cells, base_dx, base_alive, p.cell_diameter)

    # Cut off the supporting sheet before identifying and measuring buds.
    # A tiny length tolerance makes exact surface ties insensitive to roundoff.
    above = alive & (depth > reference + 1e-6 * p.cell_diameter)
    labels = component_labels(near & above[:, None] & above[None, :], above)
    attached = jnp.zeros(n + 1, dtype=bool).at[labels].max(above & attached_cells)
    counts = jnp.zeros(n + 1).at[labels].add(above.astype(jnp.float32))
    tips = jnp.zeros(n + 1).at[labels].max(jnp.where(above, depth, 0.0))
    length = jnp.maximum(tips - reference, 0.0)
    width = _component_widths(x, labels, period, p.cell_diameter)
    span_target = (world_height - 2 * p.cell_diameter) * p.target_span_fraction
    growth = jnp.minimum(counts / p.growth_count, 1.0)
    aspect = jnp.minimum(length / (width * p.target_aspect), 1.0)
    span = jnp.minimum(length / span_target, 1.0)
    fraction = counts / jnp.maximum(jnp.sum(above), 1)
    height_credit = jnp.where(attached, span * fraction ** 2, 0.0)
    rod_credit = jnp.where(counts >= 2, growth * aspect * height_credit, 0.0)
    return height_credit, rod_credit


def _excess_protrusion_reward(term, signals, _types):
    height, rod = _excess_protrusion_factors(term, signals)
    name = term.params.type_name
    count = jnp.count_nonzero(signals["alive"][name])
    viability = jnp.minimum(count / term.params.growth_count, 1.0)
    lost_last = (count == 0) & jnp.any(signals["alive_prev"][name])
    shape = jnp.max(0.2 * height + 0.6 * rod)
    return term.weight * (0.2 * viability + shape - 0.25 * lost_last)


def reward_provider():
    return RewardProvider(
        name=TASK_PROVIDER, api_version=1, version="0.1.0",
        config_base="pkg://teloscope_protuberance_formation.conf",
        definitions=(RewardDefinition(
            kind=TASK_KIND, provider=TASK_PROVIDER, provider_api_version=1,
            supported_scopes=frozenset({"global"}), global_handler=_global_handler,
            validator=_validate, signal_requirements=frozenset(),
            parameter_type=RodParams, semantic_version="1",
        ), RewardDefinition(
            kind=f"{TASK_PROVIDER}.anchored_protrusion_v1", provider=TASK_PROVIDER, provider_api_version=1,
            supported_scopes=frozenset({"global"}), global_handler=_protrusion_reward,
            validator=_validate, signal_requirements=frozenset(),
            parameter_type=ProtrusionParams, semantic_version="1",
        ), RewardDefinition(
            kind=f"{TASK_PROVIDER}.anchored_protrusion_v2", provider=TASK_PROVIDER, provider_api_version=1,
            supported_scopes=frozenset({"global"}), global_handler=_viable_protrusion_reward,
            validator=_validate, signal_requirements=frozenset(),
            parameter_type=ProtrusionParams, semantic_version="2",
        ), RewardDefinition(
            kind=f"{TASK_PROVIDER}.anchored_protrusion_v3", provider=TASK_PROVIDER, provider_api_version=1,
            supported_scopes=frozenset({"global"}), global_handler=_relative_protrusion_reward,
            validator=_validate, signal_requirements=frozenset(),
            parameter_type=ProtrusionParams, semantic_version="3",
        ), RewardDefinition(
            kind=f"{TASK_PROVIDER}.anchored_protrusion_v4", provider=TASK_PROVIDER, provider_api_version=1,
            supported_scopes=frozenset({"global"}), global_handler=_excess_protrusion_reward,
            validator=_validate, signal_requirements=frozenset(),
            parameter_type=ProtrusionParams, semantic_version="4",
        )),
    )
