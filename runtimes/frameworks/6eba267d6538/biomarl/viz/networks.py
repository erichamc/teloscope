# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Policy network structure visualization.
This module builds a stage-aware graph describing BioPolicy and GenericPolicy
information flow and renders a pastel Sankey-style diagram with Matplotlib.
Example (Jupyter):
    from biomarl.viz.networks import plot_policy_flow
    ts = env.type_static["T_cell"]
    policy = BioPolicy(
        dims=dict(ts.action_dims),
        tf_dim=ts.tf_dim,
        rec_dim=ts.R,
        move_dim=ts.action_dims.get("vel", 0),
        spatial_dim=ts.D,
        pop_feat_dim=getattr(env, "population_feature_dim", 0),
    )
    fig, ax = plot_policy_flow(policy, obs_spec=ts.obs_spec, show=False)
    display(fig)
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
import math
from collections import OrderedDict
from biomarl.agents.policies.biopolicy import BioPolicy, GenericPolicy
from biomarl.agents.policies.packer import RATE_ORDER
# Public API -----------------------------------------------------------------
__all__ = [
    "FlowNode",
    "FlowEdge",
    "PolicyFlowGraph",
    "describe_policy_flow",
    "plot_policy_flow",
]
# --------------------------------------------------------------------------- #
# Data containers
@dataclass
class FlowNode:
    key: str
    label: str
    size: float
    group: str
    stage_index: int
    meta: Dict[str, object] = field(default_factory=dict)
    x: float = 0.0
    y: float = 0.0
    height: float = 0.0
@dataclass
class FlowEdge:
    source: str
    target: str
    weight: float
    group: str
@dataclass
class PolicyFlowGraph:
    nodes: Dict[str, FlowNode]
    edges: List[FlowEdge]
    def stage_order(self) -> List[int]:
        """Return sorted unique stage indices."""
        return sorted({node.stage_index for node in self.nodes.values()})
# --------------------------------------------------------------------------- #
# Graph construction helpers
_OBS_CATEGORY_LABELS: List[Tuple[str, str]] = [
    ("field:", "Field Observables"),
    ("grad:", "Field Gradients"),
    ("contactdir:", "Contact Directions"),
    ("contact:", "Contact Aggregates"),
    ("self:", "Self State"),
    ("population:", "Population Signals"),
]
def _group_observables(
    obs_spec: Optional[Sequence[str]],
    obs_dim: Optional[int],
) -> List[Tuple[str, int]]:
    if obs_spec:
        counts: "OrderedDict[str, int]" = OrderedDict((label, 0) for _, label in _OBS_CATEGORY_LABELS)
        counts["Other Observables"] = 0
        for feat in obs_spec:
            picked = False
            for prefix, label in _OBS_CATEGORY_LABELS:
                if feat.startswith(prefix):
                    counts[label] += 1
                    picked = True
                    break
            if not picked:
                counts["Other Observables"] += 1
        return [(label, count) for label, count in counts.items() if count > 0]
    if obs_dim is None:
        raise ValueError("obs_spec or obs_dim must be provided to annotate observation inputs.")
    return [("Observables", int(obs_dim))]
def _block_display_size(hidden: Sequence[int], fallback: int) -> int:
    if hidden:
        return max(hidden)
    return max(fallback, 1)
def _format_layers(hidden: Sequence[int]) -> str:
    if not hidden:
        return "layers: —"
    return "layers: " + " → ".join(str(h) for h in hidden)


def _differentiate_output_label(policy: object, differentiate_dim: int) -> str:
    child_types = tuple(getattr(policy, "differentiate_child_types", ()))
    if child_types:
        return "Differentiation Prob. (" + ", ".join(child_types) + ")"
    return f"Differentiation Prob. ({differentiate_dim})"


def _rate_groups(dims: Mapping[str, int]) -> List[Tuple[str, str, int]]:
    # (label, key, total_dim)
    buckets: List[Tuple[str, List[str]]] = [
        ("Surface Rates", ["surf_prod", "surf_decay"]),
        ("Secreted Rates", ["sec_prod", "sec_decay", "sec_release"]),
        ("Receptor Rates", ["rec_prod", "rec_decay"]),
    ]
    groups: List[Tuple[str, str, int]] = []
    seen = set()
    for label, keys in buckets:
        total = sum(int(dims.get(k, 0)) for k in keys)
        if total > 0:
            groups.append((label, "::".join(keys), total))
            seen.update(keys)
    other_keys: List[str] = []
    for key, value in dims.items():
        if key in seen or key in ("p_birth", "p_differentiate", "p_die", "vel", "field_endocytosis"):
            continue
        if value > 0:
            other_keys.append(key)
    if other_keys:
        total = sum(int(dims.get(k, 0)) for k in other_keys)
        groups.append(("Other Rates", "::".join(other_keys), total))
    return groups


def _prune_unused_inputs(nodes: Dict[str, FlowNode], edges: Sequence[FlowEdge]) -> None:
    if not nodes:
        return
    used_sources = {edge.source for edge in edges}
    for key, node in list(nodes.items()):
        if node.stage_index == 0 and key not in used_sources:
            nodes.pop(key, None)


def _make_biopolicy_graph(
    policy: BioPolicy,
    obs_groups: List[Tuple[str, int]],
) -> PolicyFlowGraph:
    nodes: Dict[str, FlowNode] = {}
    edges: List[FlowEdge] = []
    tf_dim = int(policy.tf_dim)
    rec_dim = int(policy.rec_dim)
    rec_act_dim = rec_dim
    pop_dim = int(getattr(policy, "pop_feat_dim", 0))
    move_dim = int(policy.move_dim)
    dims = dict(policy.dims)
    endo_dim = int(dims.get("field_endocytosis", 0))
    birth_dim = int(dims.get("p_birth", 0))
    differentiate_dim = int(dims.get("p_differentiate", 0))
    die_dim = int(dims.get("p_die", 0))
    rate_dims = {key: int(dims.get(key, 0)) for key in RATE_ORDER if key != "field_endocytosis"}
    rate_groups = _rate_groups(rate_dims)
    rate_total = sum(size for _, _, size in rate_groups)
    # Stage 0: inputs
    for idx, (label, size) in enumerate(obs_groups):
        key = f"obs_{idx}"
        nodes[key] = FlowNode(
            key=key,
            label=f"{label} ({size})",
            size=max(size, 1),
            group="observations",
            stage_index=0,
        )
    if rec_dim > 0:
        nodes["rec_in"] = FlowNode(
            key="rec_in",
            label=f"Receptor Conc. ({rec_dim})",
            size=rec_dim,
            group="receptors",
            stage_index=0,
        )
    if tf_dim > 0:
        nodes["tf_in"] = FlowNode(
            key="tf_in",
            label=f"TF State ({tf_dim})",
            size=tf_dim,
            group="tf",
            stage_index=0,
        )
    if pop_dim > 0:
        nodes["pop_in"] = FlowNode(
            key="pop_in",
            label=f"Population Features ({pop_dim})",
            size=pop_dim,
            group="population",
            stage_index=0,
        )
    # Stage 1: primary blocks
    if rec_act_dim > 0:
        nodes["n2_block"] = FlowNode(
            key="n2_block",
            label=f"N2 Env→Rec (receptor activations)\n{_format_layers(policy.n2_hidden)}",
            size=_block_display_size(policy.n2_hidden, rec_act_dim),
            group="block",
            stage_index=1,
            meta={"output_dim": rec_act_dim, "height_factor": 1.4},
        )
    if rate_total + birth_dim + differentiate_dim + die_dim > 0:
        nodes["n1_block"] = FlowNode(
            key="n1_block",
            label=f"N1 TF→Rates\n{_format_layers(policy.n1_hidden)}",
            size=_block_display_size(policy.n1_hidden, rate_total + birth_dim + differentiate_dim + die_dim),
            group="block",
            stage_index=2,
        )
    if rec_act_dim > 0 and tf_dim > 0:
        nodes["n3_block"] = FlowNode(
            key="n3_block",
            label=f"N3 Rec+TF→TF\n{_format_layers(policy.n3_hidden)}",
            size=_block_display_size(policy.n3_hidden, tf_dim),
            group="block",
            stage_index=2,
        )
    if move_dim > 0:
        nodes["n4_block"] = FlowNode(
            key="n4_block",
            label=f"N4 Rec→Move\n{_format_layers(policy.n4_hidden)}",
            size=_block_display_size(policy.n4_hidden, move_dim),
            group="block",
            stage_index=2,
        )
    if endo_dim > 0:
        nodes["n5_block"] = FlowNode(
            key="n5_block",
            label=f"N5 TF+Rec→Endo\n{_format_layers(policy.n5_hidden)}",
            size=_block_display_size(policy.n5_hidden, endo_dim),
            group="block",
            stage_index=2,
        )
    if tf_dim > 0:
        nodes["tf_update"] = FlowNode(
            key="tf_update",
            label=f"TF Update ({tf_dim})",
            size=tf_dim,
            group="output",
            stage_index=3,
        )
    # Stage 2 outputs
    for label, key, size in rate_groups:
        node_key = f"rates_{key}"
        nodes[node_key] = FlowNode(
            key=node_key,
            label=f"{label} ({size})",
            size=size,
            group="output",
            stage_index=3,
        )
    if birth_dim > 0:
        nodes["birth_out"] = FlowNode(
            key="birth_out",
            label=f"Birth Probability ({birth_dim})",
            size=birth_dim,
            group="output",
            stage_index=3,
        )
    if differentiate_dim > 0:
        nodes["differentiate_out"] = FlowNode(
            key="differentiate_out",
            label=_differentiate_output_label(policy, differentiate_dim),
            size=differentiate_dim,
            group="output",
            stage_index=3,
        )
    if die_dim > 0:
        nodes["death_out"] = FlowNode(
            key="death_out",
            label=f"Death Probability ({die_dim})",
            size=die_dim,
            group="output",
            stage_index=3,
        )
    if move_dim > 0:
        nodes["move_out"] = FlowNode(
            key="move_out",
            label=f"Movement ({move_dim})",
            size=move_dim,
            group="output",
            stage_index=3,
        )
    if endo_dim > 0:
        nodes["endo_out"] = FlowNode(
            key="endo_out",
            label=f"Endocytosis ({endo_dim})",
            size=endo_dim,
            group="output",
            stage_index=3,
        )
    # Edges
    if "n2_block" in nodes:
        for idx, (label, size) in enumerate(obs_groups):
            if size <= 0:
                continue
            edges.append(FlowEdge(f"obs_{idx}", "n2_block", size, "observations"))
        if rec_dim > 0:
            edges.append(FlowEdge("rec_in", "n2_block", rec_dim, "receptors"))
    if "n1_block" in nodes:
        if tf_dim > 0:
            edges.append(FlowEdge("tf_in", "n1_block", tf_dim, "tf"))
        if "n2_block" in nodes:
            edges.append(FlowEdge("n2_block", "n1_block", rec_act_dim or 1, "receptors"))
        for label, key, size in rate_groups:
            node_key = f"rates_{key}"
            edges.append(FlowEdge("n1_block", node_key, max(size, 1), "output"))
        if birth_dim > 0:
            edges.append(FlowEdge("n1_block", "birth_out", birth_dim, "output"))
        if differentiate_dim > 0:
            edges.append(FlowEdge("n1_block", "differentiate_out", differentiate_dim, "output"))
        if die_dim > 0:
            edges.append(FlowEdge("n1_block", "death_out", die_dim, "output"))
    if "n3_block" in nodes:
        if tf_dim > 0:
            edges.append(FlowEdge("tf_in", "n3_block", tf_dim, "tf"))
        if "n2_block" in nodes:
            edges.append(FlowEdge("n2_block", "n3_block", rec_act_dim or 1, "receptors"))
        edges.append(FlowEdge("n3_block", "tf_update", tf_dim or 1, "output"))
    if move_dim > 0 and "n4_block" in nodes:
        if "n2_block" in nodes:
            edges.append(FlowEdge("n2_block", "n4_block", rec_act_dim or move_dim or 1, "receptors"))
        edges.append(FlowEdge("n4_block", "move_out", move_dim, "output"))
    if endo_dim > 0 and "n5_block" in nodes:
        if tf_dim > 0:
            edges.append(FlowEdge("tf_in", "n5_block", tf_dim, "tf"))
        if "n2_block" in nodes:
            edges.append(FlowEdge("n2_block", "n5_block", rec_act_dim or 1, "receptors"))
        edges.append(FlowEdge("n5_block", "endo_out", endo_dim, "output"))
    _prune_unused_inputs(nodes, edges)
    return PolicyFlowGraph(nodes=nodes, edges=edges)


def _make_genericpolicy_graph(
    policy: GenericPolicy,
    obs_groups: List[Tuple[str, int]],
) -> PolicyFlowGraph:
    nodes: Dict[str, FlowNode] = {}
    edges: List[FlowEdge] = []
    tf_dim = int(policy.tf_dim)
    rec_dim = int(policy.rec_dim)
    rec_act_dim = rec_dim
    move_dim = int(policy.move_dim)
    dims = dict(policy.dims)
    endo_dim = int(dims.get("field_endocytosis", 0))
    birth_dim = int(dims.get("p_birth", 0))
    differentiate_dim = int(dims.get("p_differentiate", 0))
    die_dim = int(dims.get("p_die", 0))
    rate_dims = {key: int(dims.get(key, 0)) for key in RATE_ORDER if key != "field_endocytosis"}
    rate_groups = _rate_groups(rate_dims)
    # Stage 0 inputs
    for idx, (label, size) in enumerate(obs_groups):
        key = f"obs_{idx}"
        order = 5 + idx
        if label == "Field Observables":
            order = 0
        nodes[key] = FlowNode(
            key=key,
            label=f"{label} ({size})",
            size=max(size, 1),
            group="observations",
            stage_index=0,
            meta={"order": order},
        )
    obs_total = sum(size for _, size in obs_groups)
    if tf_dim > 0:
        nodes["tf_in"] = FlowNode(
            key="tf_in",
            label=f"TF State ({tf_dim})",
            size=tf_dim,
            group="tf",
            stage_index=0,
            meta={"order": 2},
        )
    if rec_dim > 0:
        nodes["rec_in"] = FlowNode(
            key="rec_in",
            label=f"Receptor Conc. ({rec_dim})",
            size=rec_dim,
            group="receptors",
            stage_index=0,
            meta={"order": 1},
        )
    rec_hidden = getattr(policy, "rec_activation_hidden", ())
    show_rec_tower = rec_dim > 0 and (obs_total > 0 or rec_act_dim > 0 or rec_hidden)
    if show_rec_tower:
        nodes["n2_block"] = FlowNode(
            key="n2_block",
            label=f"N2 Env→Rec (receptor activations)\n{_format_layers(rec_hidden)}",
            size=_block_display_size(rec_hidden, max(rec_act_dim, 1)),
            group="block",
            stage_index=1,
            meta={"output_dim": rec_act_dim, "height_factor": 1.4},
        )
    actor_input_dim = tf_dim + (rec_act_dim if rec_act_dim > 0 else 0)
    nodes["actor_block"] = FlowNode(
        key="actor_block",
        label=f"Actor MLP\n{_format_layers(policy.policy_hidden)}",
        size=_block_display_size(policy.policy_hidden, max(actor_input_dim, 1)),
        group="block",
        stage_index=3,
    )
    output_stage = 4
    for label, key, size in rate_groups:
        nodes[f"rates_{key}"] = FlowNode(
            key=f"rates_{key}",
            label=f"{label} ({size})",
            size=size,
            group="output",
            stage_index=output_stage,
        )
    if birth_dim > 0:
        nodes["birth_out"] = FlowNode(
            key="birth_out",
            label=f"Birth Probability ({birth_dim})",
            size=birth_dim,
            group="output",
            stage_index=output_stage,
        )
    if differentiate_dim > 0:
        nodes["differentiate_out"] = FlowNode(
            key="differentiate_out",
            label=_differentiate_output_label(policy, differentiate_dim),
            size=differentiate_dim,
            group="output",
            stage_index=output_stage,
        )
    if die_dim > 0:
        nodes["death_out"] = FlowNode(
            key="death_out",
            label=f"Death Probability ({die_dim})",
            size=die_dim,
            group="output",
            stage_index=output_stage,
        )
    if move_dim > 0:
        nodes["move_out"] = FlowNode(
            key="move_out",
            label=f"Movement ({move_dim})",
            size=move_dim,
            group="output",
            stage_index=output_stage,
        )
    if endo_dim > 0:
        nodes["endo_out"] = FlowNode(
            key="endo_out",
            label=f"Endocytosis ({endo_dim})",
            size=endo_dim,
            group="output",
            stage_index=output_stage,
        )
    # Edges
    if "n2_block" in nodes:
        for idx, (label, size) in enumerate(obs_groups):
            if size > 0:
                edges.append(FlowEdge(f"obs_{idx}", "n2_block", size, "observations"))
        if rec_dim > 0:
            edges.append(FlowEdge("rec_in", "n2_block", rec_dim, "receptors"))
    if "n2_block" in nodes:
        edges.append(FlowEdge("n2_block", "actor_block", max(rec_act_dim, 1), "receptors"))
    if tf_dim > 0:
        edges.append(FlowEdge("tf_in", "actor_block", tf_dim if actor_input_dim > 0 else 1, "tf"))
    for label, key, size in rate_groups:
        edges.append(FlowEdge("actor_block", f"rates_{key}", max(size, 1), "output"))
    if birth_dim > 0:
        edges.append(FlowEdge("actor_block", "birth_out", birth_dim, "output"))
    if differentiate_dim > 0:
        edges.append(FlowEdge("actor_block", "differentiate_out", differentiate_dim, "output"))
    if die_dim > 0:
        edges.append(FlowEdge("actor_block", "death_out", die_dim, "output"))
    if move_dim > 0:
        edges.append(FlowEdge("actor_block", "move_out", move_dim, "output"))
    if endo_dim > 0:
        edges.append(FlowEdge("actor_block", "endo_out", endo_dim, "output"))
    _prune_unused_inputs(nodes, edges)
    return PolicyFlowGraph(nodes=nodes, edges=edges)


def describe_policy_flow(
    policy: object,
    *,
    obs_spec: Optional[Sequence[str]] = None,
    obs_dim: Optional[int] = None,
) -> PolicyFlowGraph:
    """Return a normalized graph description for the given policy."""
    obs_groups = _group_observables(obs_spec, obs_dim)
    if isinstance(policy, BioPolicy):
        return _make_biopolicy_graph(policy, obs_groups)
    if isinstance(policy, GenericPolicy):
        return _make_genericpolicy_graph(policy, obs_groups)
    raise TypeError(f"Unsupported policy type {type(policy)!r}")
# --------------------------------------------------------------------------- #
# Plotting
_GROUP_COLORS: Dict[str, Tuple[float, float, float]] = {
    "observations": (0.65, 0.78, 0.94),  # soft blue
    "receptors": (0.62, 0.88, 0.78),     # mint
    "tf": (0.83, 0.73, 0.95),            # lavender
    "population": (0.98, 0.80, 0.90),    # pink
    "block": (0.98, 0.88, 0.73),         # peach
    "intermediate": (0.78, 0.85, 0.90),  # pale teal
    "output": (0.99, 0.77, 0.70),        # coral
    "value": (0.74, 0.78, 0.83),         # gray-blue
}
def _blend(color: Tuple[float, float, float], factor: float) -> Tuple[float, float, float]:
    return tuple(min(1.0, max(0.0, c + (1.0 - c) * factor)) for c in color)
def _layout_graph(graph: PolicyFlowGraph) -> None:
    stages = graph.stage_order()
    if not stages:
        return
    stage_positions = {stage: idx for idx, stage in enumerate(stages)}
    stage_to_nodes: Dict[int, List[FlowNode]] = {stage: [] for stage in stages}
    text_metrics: Dict[str, Tuple[int, int]] = {}
    base_width = 1.6
    char_width = 0.105
    line_height = 0.58
    for idx, node in enumerate(graph.nodes.values()):
        node.meta.setdefault("_insertion", idx)
        stage_to_nodes.setdefault(node.stage_index, []).append(node)
        lines = node.label.splitlines()
        if not lines:
            lines = [node.label]
        line_count = len(lines)
        max_chars = max((len(line) for line in lines), default=1)
        max_chars = max(max_chars, 1)
        text_metrics[node.key] = (line_count, max_chars)
        text_width = max_chars * char_width + 0.9
        node.meta["width"] = max(base_width, text_width)
    max_size = max((node.size for node in graph.nodes.values() if node.size > 0), default=1.0)
    height_scale = 2.4 / math.sqrt(max_size)
    min_height = 0.6
    max_width = max((node.meta.get("width", base_width) for node in graph.nodes.values()), default=base_width)
    stage_gap = max(2.6, max_width + 1.0)
    vertical_gap = 0.6
    for stage in stages:
        nodes = stage_to_nodes.get(stage, [])
        if not nodes:
            continue
        nodes.sort(
            key=lambda node: (
                node.meta.get("order", node.meta.get("_insertion", 0)),
                node.meta.get("_insertion", 0),
            )
        )
        total_height = 0.0
        for node in nodes:
            line_count, _ = text_metrics.get(node.key, (1, len(node.label)))
            text_height = line_count * line_height + 0.35
            size_height = max(min_height, math.sqrt(max(node.size, 1)) * height_scale)
            base_height = max(size_height, text_height)
            factor = float(node.meta.get("height_factor", 1.0))
            if factor <= 0:
                factor = 1.0
            node.height = base_height * factor
            total_height += node.height
        total_gaps = vertical_gap * (len(nodes) - 1) if len(nodes) > 1 else 0.0
        current_y = (total_height + total_gaps) / 2.0
        for node in nodes:
            center_y = current_y - node.height / 2.0
            node.x = stage_positions[stage] * stage_gap
            node.y = center_y
            current_y = center_y - node.height / 2.0 - vertical_gap
def _draw_graph(
    graph: PolicyFlowGraph,
    ax,
    *,
    edge_alpha: float = 0.55,
) -> None:
    import matplotlib.patches as patches
    import matplotlib.path as mpath
    _layout_graph(graph)
    nodes = graph.nodes
    edges = graph.edges
    # Draw edges first
    default_lw = 4.0
    for edge in edges:
        src = nodes[edge.source]
        dst = nodes[edge.target]
        width = src.meta.get("width", 1.2)
        src_point = (src.x + width / 2.0, src.y)
        dst_point = (dst.x - dst.meta.get("width", 1.2) / 2.0, dst.y)
        color = _GROUP_COLORS.get(edge.group, (0.7, 0.7, 0.7))
        lw = default_lw
        path_data = [
            (mpath.Path.MOVETO, src_point),
            (mpath.Path.CURVE4, (src_point[0] + 0.8, src_point[1])),
            (mpath.Path.CURVE4, (dst_point[0] - 0.8, dst_point[1])),
            (mpath.Path.CURVE4, dst_point),
        ]
        codes, verts = zip(*path_data)
        path = mpath.Path(verts, codes)
        patch = patches.PathPatch(
            path,
            linewidth=lw,
            edgecolor=_blend(color, 0.3),
            facecolor="none",
            alpha=edge_alpha,
            capstyle="round",
            joinstyle="round",
            zorder=1,
        )
        ax.add_patch(patch)
    # Draw nodes on top
    for node in nodes.values():
        width = node.meta.get("width", 1.2)
        rect = patches.FancyBboxPatch(
            (node.x - width / 2.0, node.y - node.height / 2.0),
            width,
            node.height,
            boxstyle="round,pad=0.02",
            linewidth=1.2,
            edgecolor=_blend(_GROUP_COLORS.get(node.group, (0.6, 0.6, 0.6)), 0.1),
            facecolor=_GROUP_COLORS.get(node.group, (0.85, 0.85, 0.85)),
            alpha=0.95,
            zorder=2,
        )
        ax.add_patch(rect)
        ax.text(
            node.x,
            node.y,
            node.label,
            ha="center",
            va="center",
            fontsize=9,
            color="#1d1c1a",
            zorder=3,
            wrap=True,
        )
def _draw_legend(ax, graph: PolicyFlowGraph) -> None:
    import matplotlib.patches as mpatches
    seen: Dict[str, Tuple[float, float, float]] = {}
    for node in graph.nodes.values():
        seen.setdefault(node.group, _GROUP_COLORS.get(node.group, (0.85, 0.85, 0.85)))
    handles = [
        mpatches.Patch(color=color, label=group.replace("_", " ").title())
        for group, color in seen.items()
    ]
    if handles:
        ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False)
def plot_policy_flow(
    policy: object,
    *,
    obs_spec: Optional[Sequence[str]] = None,
    obs_dim: Optional[int] = None,
    show: bool = False,
    ax=None,
    figsize: Tuple[float, float] = (12.0, 6.5),
    title: Optional[str] = None,
) -> Tuple["PolicyFlowGraph", "matplotlib.axes.Axes"]:
    """Render a Sankey-style diagram describing the policy structure."""
    graph = describe_policy_flow(policy, obs_spec=obs_spec, obs_dim=obs_dim)
    import matplotlib.pyplot as plt
    created = False
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
        created = True
    else:
        fig = ax.figure
    _draw_graph(graph, ax)
    _draw_legend(ax, graph)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_frame_on(False)
    if graph.nodes:
        min_x = min(node.x - node.meta.get("width", 1.6) / 2.0 for node in graph.nodes.values())
        max_x = max(node.x + node.meta.get("width", 1.6) / 2.0 for node in graph.nodes.values())
        min_y = min(node.y - node.height / 2.0 for node in graph.nodes.values())
        max_y = max(node.y + node.height / 2.0 for node in graph.nodes.values())
    else:
        min_x, max_x = -1.0, 1.0
        min_y, max_y = -1.0, 1.0
    ax.set_xlim(min_x - 0.6, max_x + 0.6)
    ax.set_ylim(min_y - 0.8, max_y + 0.8)
    if title:
        ax.set_title(title, fontsize=12, pad=12)
    fig.tight_layout()
    if show:
        plt.show()
    return graph, ax
