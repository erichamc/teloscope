# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Behavior-level schematic renderers for BioMARL visualizations."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Dict, Mapping, Optional, Sequence, Tuple

from matplotlib.axes import Axes
from matplotlib.patches import Circle, FancyArrowPatch
import numpy as np


__all__ = [
    "TransitionSchematicStyle",
    "transition_schematic_net_edges",
    "transition_schematic",
    "transition_schematic_centroid",
    "transition_schematic_death_center",
    "transition_schematic_edge_curvature",
    "transition_schematic_offset_anchor",
    "transition_schematic_node_positions",
    "transition_schematic_outward_unit",
    "transition_schematic_self_loop_points",
]


@dataclass(frozen=True)
class TransitionSchematicStyle:
    """Style configuration for transition schematics."""

    layout_radius: float = 1.05
    node_radius: float = 0.18
    death_radius: float = 0.08
    death_gap: float = 0.34
    min_linewidth: float = 0.35
    linewidth_scale: float = 4.5
    node_linewidth: float = 0.8
    death_linewidth: float = 0.7
    edge_color: str = "#111111"
    node_edge_color: str = "#111111"
    label_color: str = "#111111"
    label_size: float = 11.0
    title_size: float = 8.0
    arrow_mutation_scale: float = 8.0
    curve_base: float = 0.18
    curve_step: float = 0.06
    padding: float = 0.55


def _normalize(vector: np.ndarray) -> np.ndarray:
    arr = np.asarray(vector, dtype=float)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        return np.array([1.0, 0.0], dtype=float)
    return arr / norm


def _perpendicular(vector: np.ndarray) -> np.ndarray:
    arr = np.asarray(vector, dtype=float)
    return np.array([-arr[1], arr[0]], dtype=float)


def _rotate(vector: np.ndarray, angle: float) -> np.ndarray:
    arr = np.asarray(vector, dtype=float)
    c = math.cos(angle)
    s = math.sin(angle)
    return np.array(
        [
            c * arr[0] - s * arr[1],
            s * arr[0] + c * arr[1],
        ],
        dtype=float,
    )


def transition_schematic_node_positions(
    node_order: Sequence[str],
    *,
    radius: float = 1.05,
    rotation: Optional[float] = None,
) -> Dict[str, np.ndarray]:
    """Return deterministic node positions for the requested ordering."""
    ordered = tuple(str(name) for name in node_order)
    count = len(ordered)
    if count == 0:
        return {}
    if count == 1:
        return {ordered[0]: np.array([0.0, 0.0], dtype=float)}
    if count == 2:
        return {
            ordered[0]: np.array([-radius, 0.0], dtype=float),
            ordered[1]: np.array([radius, 0.0], dtype=float),
        }

    if rotation is None:
        rotation = math.pi if count == 3 else (math.pi / 2.0)
    step = (2.0 * math.pi) / float(count)
    return {
        name: np.array(
            [
                radius * math.cos(rotation + idx * step),
                radius * math.sin(rotation + idx * step),
            ],
            dtype=float,
        )
        for idx, name in enumerate(ordered)
    }


def transition_schematic_centroid(positions: Mapping[str, np.ndarray]) -> np.ndarray:
    """Return the centroid of the provided node positions."""
    if not positions:
        return np.array([0.0, 0.0], dtype=float)
    stacked = np.stack([np.asarray(pos, dtype=float) for pos in positions.values()], axis=0)
    return np.mean(stacked, axis=0)


def transition_schematic_outward_unit(
    position: np.ndarray,
    centroid: np.ndarray,
) -> np.ndarray:
    """Return the outward radial unit vector for a node position."""
    delta = np.asarray(position, dtype=float) - np.asarray(centroid, dtype=float)
    norm = float(np.linalg.norm(delta))
    if norm <= 1e-12:
        return np.array([1.0, 0.0], dtype=float)
    return delta / norm


def transition_schematic_death_center(
    position: np.ndarray,
    centroid: np.ndarray,
    *,
    node_radius: float,
    death_gap: float,
) -> np.ndarray:
    """Return the center of the death glyph for a node."""
    outward = transition_schematic_outward_unit(position, centroid)
    return np.asarray(position, dtype=float) + outward * (node_radius + death_gap)


def transition_schematic_offset_anchor(
    position: np.ndarray,
    centroid: np.ndarray,
    *,
    node_radius: float,
    angle_offset: float,
) -> np.ndarray:
    """Return a point on the node circle rotated away from the radial axis."""
    outward = transition_schematic_outward_unit(position, centroid)
    anchor_direction = _rotate(outward, angle_offset)
    return np.asarray(position, dtype=float) + anchor_direction * node_radius


def transition_schematic_self_loop_points(
    position: np.ndarray,
    centroid: np.ndarray,
    *,
    node_radius: float,
    angle_offset: float = 0.55,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return the endpoints used to draw a self-loop on the outward side."""
    outward = transition_schematic_outward_unit(position, centroid)
    loop_direction = _rotate(outward, angle_offset)
    tangent = _perpendicular(loop_direction)
    anchor = np.asarray(position, dtype=float) + loop_direction * (0.92 * node_radius)
    span = 0.58 * node_radius
    start = anchor - tangent * span
    end = anchor + tangent * span
    return start, end


def transition_schematic_net_edges(
    node_order: Sequence[str],
    edge_probs: Mapping[Tuple[str, str], float],
) -> Dict[Tuple[str, str], float]:
    """Collapse pairwise directed edges to net one-way edges."""
    ordered = tuple(str(name) for name in node_order)
    net_edges: Dict[Tuple[str, str], float] = {}
    for source in ordered:
        self_prob = float(np.clip(edge_probs.get((source, source), 0.0), 0.0, 1.0))
        net_edges[(source, source)] = self_prob

    for src_idx, source in enumerate(ordered):
        for target in ordered[src_idx + 1 :]:
            forward = float(np.clip(edge_probs.get((source, target), 0.0), 0.0, 1.0))
            reverse = float(np.clip(edge_probs.get((target, source), 0.0), 0.0, 1.0))
            delta = forward - reverse
            if abs(delta) <= 1e-12:
                continue
            if delta > 0.0:
                net_edges[(source, target)] = delta
            else:
                net_edges[(target, source)] = -delta
    return net_edges


def transition_schematic_edge_curvature(
    node_order: Sequence[str],
    source: str,
    target: str,
    *,
    base: float = 0.18,
    step: float = 0.06,
) -> float:
    """Return a deterministic signed curvature for a directed edge."""
    ordered = tuple(str(name) for name in node_order)
    if source == target:
        return 0.0
    if source not in ordered or target not in ordered:
        raise KeyError(f"Unknown nodes in edge curvature request: {source!r} -> {target!r}")

    count = len(ordered)
    if count <= 1:
        return 0.0

    src_idx = ordered.index(source)
    dst_idx = ordered.index(target)
    if count == 2:
        return base if src_idx < dst_idx else -base

    forward = (dst_idx - src_idx) % count
    backward = (src_idx - dst_idx) % count
    distance = min(forward, backward)
    if forward == backward:
        sign = 1.0 if src_idx < dst_idx else -1.0
    else:
        sign = 1.0 if forward < backward else -1.0
    magnitude = base + step * max(distance - 1, 0)
    return sign * magnitude


def _linewidth(probability: float, style: TransitionSchematicStyle) -> float:
    prob = float(np.clip(probability, 0.0, 1.0))
    return style.min_linewidth + style.linewidth_scale * prob


def _draw_transition_edge(
    ax: Axes,
    source_pos: np.ndarray,
    target_pos: np.ndarray,
    source_centroid: np.ndarray,
    target_centroid: np.ndarray,
    *,
    curvature: float,
    linewidth: float,
    style: TransitionSchematicStyle,
) -> None:
    direction = _normalize(np.asarray(target_pos, dtype=float) - np.asarray(source_pos, dtype=float))
    source_outward = transition_schematic_outward_unit(source_pos, source_centroid)
    target_outward = transition_schematic_outward_unit(target_pos, target_centroid)
    source_tangent = _perpendicular(source_outward)
    target_tangent = _perpendicular(target_outward)
    tangent_sign = 1.0 if curvature >= 0.0 else -1.0
    lateral = tangent_sign * 0.22 * style.node_radius

    start = (
        np.asarray(source_pos, dtype=float)
        + direction * (0.96 * style.node_radius)
        + source_tangent * lateral
    )
    end = (
        np.asarray(target_pos, dtype=float)
        - direction * (0.96 * style.node_radius)
        + target_tangent * lateral
    )

    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=style.arrow_mutation_scale,
            linewidth=linewidth,
            color=style.edge_color,
            shrinkA=0.0,
            shrinkB=0.0,
            connectionstyle=f"arc3,rad={curvature}",
            zorder=1,
        )
    )


def _draw_self_loop(
    ax: Axes,
    position: np.ndarray,
    centroid: np.ndarray,
    *,
    linewidth: float,
    style: TransitionSchematicStyle,
) -> None:
    start, end = transition_schematic_self_loop_points(
        position,
        centroid,
        node_radius=style.node_radius,
        angle_offset=0.55,
    )
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=style.arrow_mutation_scale,
            linewidth=linewidth,
            color=style.edge_color,
            shrinkA=0.0,
            shrinkB=0.0,
            connectionstyle="arc3,rad=1.35",
            zorder=1,
        )
    )


def _draw_death_transition(
    ax: Axes,
    position: np.ndarray,
    centroid: np.ndarray,
    death_center: np.ndarray,
    *,
    linewidth: float,
    style: TransitionSchematicStyle,
) -> None:
    outward = transition_schematic_outward_unit(position, centroid)
    base_direction = _rotate(outward, -0.55)
    start = np.asarray(position, dtype=float) + base_direction * (0.98 * style.node_radius)
    end = (
        np.asarray(death_center, dtype=float)
        - outward * (1.05 * style.death_radius)
    )
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=style.arrow_mutation_scale,
            linewidth=linewidth,
            color=style.edge_color,
            shrinkA=0.0,
            shrinkB=0.0,
            connectionstyle="arc3,rad=-0.12",
            zorder=1,
        )
    )

    ax.add_patch(
        Circle(
            death_center,
            radius=style.death_radius,
            fill=False,
            linewidth=style.death_linewidth,
            edgecolor=style.node_edge_color,
            zorder=2,
        )
    )
    slash_extent = style.death_radius * 1.2 / math.sqrt(2.0)
    ax.plot(
        [death_center[0] - slash_extent, death_center[0] + slash_extent],
        [death_center[1] - slash_extent, death_center[1] + slash_extent],
        color=style.node_edge_color,
        linewidth=style.death_linewidth,
        zorder=2,
    )


def transition_schematic(
    ax: Axes,
    node_order: Sequence[str],
    edge_probs: Mapping[Tuple[str, str], float],
    death_probs: Mapping[str, float],
    *,
    node_labels: Optional[Mapping[str, str]] = None,
    title: Optional[str] = None,
    style: Optional[TransitionSchematicStyle] = None,
    layout_radius: Optional[float] = None,
    node_radius: Optional[float] = None,
    death_radius: Optional[float] = None,
    death_gap: Optional[float] = None,
    min_linewidth: Optional[float] = None,
    linewidth_scale: Optional[float] = None,
    edge_color: Optional[str] = None,
    node_color: Optional[str] = None,
    label_color: Optional[str] = None,
    label_size: Optional[float] = None,
    title_size: Optional[float] = None,
) -> Axes:
    """Render a transition schematic onto the provided axis."""
    ordered = tuple(str(name) for name in node_order)
    if not ordered:
        raise ValueError("transition schematic requires at least one node.")

    style = style or TransitionSchematicStyle()
    style = replace(
        style,
        layout_radius=style.layout_radius if layout_radius is None else layout_radius,
        node_radius=style.node_radius if node_radius is None else node_radius,
        death_radius=style.death_radius if death_radius is None else death_radius,
        death_gap=style.death_gap if death_gap is None else death_gap,
        min_linewidth=style.min_linewidth if min_linewidth is None else min_linewidth,
        linewidth_scale=style.linewidth_scale if linewidth_scale is None else linewidth_scale,
        edge_color=style.edge_color if edge_color is None else edge_color,
        node_edge_color=style.node_edge_color if node_color is None else node_color,
        label_color=style.label_color if label_color is None else label_color,
        label_size=style.label_size if label_size is None else label_size,
        title_size=style.title_size if title_size is None else title_size,
    )
    positions = transition_schematic_node_positions(ordered, radius=style.layout_radius)
    centroid = transition_schematic_centroid(positions)
    net_edges = transition_schematic_net_edges(ordered, edge_probs)
    death_centers = {
        node_name: transition_schematic_death_center(
            positions[node_name],
            centroid,
            node_radius=style.node_radius,
            death_gap=style.death_gap,
        )
        for node_name in ordered
    }

    ax.set_aspect("equal")
    ax.set_axis_off()
    if title:
        ax.set_title(title, fontsize=style.title_size, color=style.label_color, pad=4.0)

    for (source, target), probability in net_edges.items():
        if source == target:
            continue
        curvature = transition_schematic_edge_curvature(
            ordered,
            source,
            target,
            base=style.curve_base,
            step=style.curve_step,
        )
        _draw_transition_edge(
            ax,
            positions[source],
            positions[target],
            centroid,
            centroid,
            curvature=curvature,
            linewidth=_linewidth(probability, style),
            style=style,
        )

    for node_name in ordered:
        _draw_self_loop(
            ax,
            positions[node_name],
            centroid,
            linewidth=_linewidth(net_edges.get((node_name, node_name), 0.0), style),
            style=style,
        )

    for node_name in ordered:
        _draw_death_transition(
            ax,
            positions[node_name],
            centroid,
            death_centers[node_name],
            linewidth=_linewidth(death_probs.get(node_name, 0.0), style),
            style=style,
        )

    for node_name in ordered:
        center = positions[node_name]
        ax.add_patch(
            Circle(
                center,
                radius=style.node_radius,
                fill=False,
                linewidth=style.node_linewidth,
                edgecolor=style.node_edge_color,
                zorder=3,
            )
        )
        label = node_labels.get(node_name, node_name) if node_labels is not None else node_name
        ax.text(
            center[0],
            center[1],
            str(label),
            ha="center",
            va="center",
            fontsize=style.label_size,
            color=style.label_color,
            zorder=4,
        )

    all_points = list(positions.values()) + list(death_centers.values())
    stacked = np.stack([np.asarray(point, dtype=float) for point in all_points], axis=0)
    x_min = float(np.min(stacked[:, 0]) - style.node_radius - style.padding)
    x_max = float(np.max(stacked[:, 0]) + style.node_radius + style.padding)
    y_min = float(np.min(stacked[:, 1]) - style.node_radius - style.padding)
    y_max = float(np.max(stacked[:, 1]) + style.node_radius + style.padding)
    if math.isclose(x_min, x_max):
        x_min -= 1.0
        x_max += 1.0
    if math.isclose(y_min, y_max):
        y_min -= 1.0
        y_max += 1.0
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    return ax


render_transition_schematic = transition_schematic
