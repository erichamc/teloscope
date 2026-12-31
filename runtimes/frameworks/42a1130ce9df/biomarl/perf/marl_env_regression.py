# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, Literal, Mapping

import jax
import jax.numpy as jnp
import numpy as np

from biomarl.config.schemas import (
    ActionsCfg,
    AgentTypeCfg,
    BiochemChannelsCfg,
    BiophysicsCfg,
    ContactCfg,
    ExperimentCfg,
    IntRangeCfg,
    ObservablesCfg,
    PhysicsCfg,
    RewardsCfg,
    SigmoidCfg,
    StaticActionsCfg,
    SusceptibilityCfg,
    TypePerturbationsCfg,
    WorldCfg,
    WorldFieldCfg,
    WorldFieldPerturbationCfg,
    WorldFieldSolverCfg,
)
from biomarl.envs.adapter.marl_env import BioMAREnv


CostMetricName = Literal[
    "flops",
    "bytes_accessed",
    "bytes_accessed_out",
    "transcendentals",
    "temp_size_in_bytes",
]

PRIMARY_COST_METRICS: tuple[CostMetricName, ...] = (
    "flops",
    "bytes_accessed",
    "bytes_accessed_out",
    "transcendentals",
    "temp_size_in_bytes",
)


@dataclass(frozen=True)
class MarlEnvRegressionCase:
    name: str
    num_types: int = 4
    max_agents_per_type: int = 512
    init_alive_per_type: int = 256
    tf_dim: int = 4
    death_prob: float = 0.3
    proliferation_prob: float = 0.3
    enable_differentiate: bool = True
    surface_channels: int = 0
    secreted_channels: int = 0
    secreted_initial_internal: float = 0.0
    secreted_release_value: float = 0.0
    field_endocytosis_value: float = 0.0
    field_substep_duration: float | None = None
    field_substep_unit: str = "hour"
    enable_field_perturbation: bool = False
    field_perturb_scale: float = 0.5
    field_perturb_interval_steps: int = 1
    enable_surface_susceptibility: bool = False
    contact_radius: float = 0.0
    neighbor_limit: int = 512
    susceptibility_midpoint: float = 1000.0
    susceptibility_steepness: float = 1.0
    world_dim: int = 0
    world_size: float = 64.0
    grid_size: int = 64
    enable_contact_observables: bool = False
    adhesion_pad: float = 0.0
    k_repulsion: float = 0.0
    k_adhesion: float = 0.0
    runtime_layout: Literal["random", "separated", "clustered"] = "random"
    warmup_steps: int = 3
    measure_steps: int = 10
    seed: int = 0


@dataclass(frozen=True)
class MarlEnvCompiledCost:
    case_name: str
    backend: str
    flops: float
    bytes_accessed: float
    bytes_accessed_out: float
    transcendentals: float
    temp_size_in_bytes: int
    argument_size_in_bytes: int
    output_size_in_bytes: int
    lower_time_ms: float = 0.0
    compile_time_ms: float = 0.0

    def metric_dict(self) -> Dict[str, float]:
        return {
            "flops": float(self.flops),
            "bytes_accessed": float(self.bytes_accessed),
            "bytes_accessed_out": float(self.bytes_accessed_out),
            "transcendentals": float(self.transcendentals),
            "temp_size_in_bytes": float(self.temp_size_in_bytes),
            "argument_size_in_bytes": float(self.argument_size_in_bytes),
            "output_size_in_bytes": float(self.output_size_in_bytes),
            "lower_time_ms": float(self.lower_time_ms),
            "compile_time_ms": float(self.compile_time_ms),
        }


@dataclass(frozen=True)
class MarlEnvCostBudget:
    case_name: str
    backend: str
    expected_metrics: Mapping[CostMetricName, float]
    warn_ratio: float = 0.05
    fail_ratio: float = 0.10


@dataclass(frozen=True)
class MarlEnvMetricComparison:
    metric_name: CostMetricName
    actual: float
    expected: float
    warn_limit: float
    fail_limit: float

    @property
    def over_ratio(self) -> float:
        if self.expected <= 0.0:
            return 0.0
        return (self.actual / self.expected) - 1.0

    @property
    def status(self) -> Literal["pass", "warn", "fail"]:
        if self.actual > self.fail_limit:
            return "fail"
        if self.actual > self.warn_limit:
            return "warn"
        return "pass"


@dataclass(frozen=True)
class MarlEnvCostEvaluation:
    case_name: str
    backend: str
    status: Literal["pass", "warn", "fail"]
    comparisons: tuple[MarlEnvMetricComparison, ...]

    def offenders(self) -> tuple[MarlEnvMetricComparison, ...]:
        return tuple(cmp for cmp in self.comparisons if cmp.status != "pass")

    def summary(self) -> str:
        offenders = self.offenders()
        if not offenders:
            return f"{self.case_name}@{self.backend} is within compiled-cost budget"
        parts = [
            f"{cmp.metric_name} +{cmp.over_ratio * 100.0:.1f}% "
            f"({cmp.actual:.0f} vs {cmp.expected:.0f})"
            for cmp in offenders
        ]
        return f"{self.case_name}@{self.backend} {self.status}: " + ", ".join(parts)


@dataclass(frozen=True)
class MarlEnvRuntimeMeasurement:
    case_name: str
    backend: str
    mean_step_time_ms: float
    std_step_time_ms: float
    measured_steps: int
    warmup_steps: int
    initial_alive_agents: int
    final_alive_agents: int

    def metric_dict(self) -> Dict[str, float]:
        return {
            "mean_step_time_ms": float(self.mean_step_time_ms),
            "std_step_time_ms": float(self.std_step_time_ms),
            "measured_steps": float(self.measured_steps),
            "warmup_steps": float(self.warmup_steps),
            "initial_alive_agents": float(self.initial_alive_agents),
            "final_alive_agents": float(self.final_alive_agents),
        }


DEFAULT_MARL_ENV_REGRESSION_CASES: Dict[str, MarlEnvRegressionCase] = {
    "fixed_population_0d": MarlEnvRegressionCase(
        name="fixed_population_0d",
        num_types=2,
        max_agents_per_type=128,
        init_alive_per_type=128,
        death_prob=0.0,
        proliferation_prob=0.0,
        enable_differentiate=False,
        contact_radius=0.0,
        neighbor_limit=128,
    ),
    "turnover_only": MarlEnvRegressionCase(
        name="turnover_only",
        contact_radius=0.0,
        neighbor_limit=512,
    ),
    "cache_heavy_0d_sus": MarlEnvRegressionCase(
        name="cache_heavy_0d_sus",
        surface_channels=4,
        enable_surface_susceptibility=True,
        contact_radius=1.0,
        neighbor_limit=512,
    ),
    "spatial_dense_2x32_heavy_contact": MarlEnvRegressionCase(
        name="spatial_dense_2x32_heavy_contact",
        num_types=2,
        max_agents_per_type=32,
        init_alive_per_type=32,
        enable_differentiate=False,
        death_prob=0.0,
        proliferation_prob=0.0,
        surface_channels=1,
        contact_radius=2.0,
        neighbor_limit=64,
        world_dim=2,
        world_size=64.0,
        grid_size=64,
        enable_contact_observables=True,
        adhesion_pad=1.0,
        k_repulsion=1.0,
        k_adhesion=0.1,
        runtime_layout="clustered",
    ),
    "spatial_2x64_heavy_contact": MarlEnvRegressionCase(
        name="spatial_2x64_heavy_contact",
        num_types=2,
        max_agents_per_type=64,
        init_alive_per_type=64,
        enable_differentiate=False,
        death_prob=0.0,
        proliferation_prob=0.0,
        surface_channels=1,
        contact_radius=2.0,
        neighbor_limit=128,
        world_dim=2,
        world_size=64.0,
        grid_size=64,
        enable_contact_observables=True,
        adhesion_pad=1.0,
        k_repulsion=1.0,
        k_adhesion=0.1,
        runtime_layout="clustered",
    ),
}

DEFAULT_MARL_ENV_COST_BUDGETS: Dict[str, Dict[str, MarlEnvCostBudget]] = {
    "cpu": {
        "fixed_population_0d": MarlEnvCostBudget(
            case_name="fixed_population_0d",
            backend="cpu",
            expected_metrics={
                "flops": 4_299.0,
                "bytes_accessed": 57_721.0,
                "bytes_accessed_out": 26_986.0,
                "transcendentals": 0.0,
                "temp_size_in_bytes": 1_280.0,
            },
        ),
        "turnover_only": MarlEnvCostBudget(
            case_name="turnover_only",
            backend="cpu",
            expected_metrics={
                "flops": 827_135.0,
                "bytes_accessed": 3_479_693.0,
                "bytes_accessed_out": 1_231_424.0,
                "transcendentals": 0.0,
                "temp_size_in_bytes": 151_040.0,
            },
        ),
        "cache_heavy_0d_sus": MarlEnvCostBudget(
            case_name="cache_heavy_0d_sus",
            backend="cpu",
            expected_metrics={
                "flops": 1_474_417.0,
                "bytes_accessed": 6_333_653.0,
                "bytes_accessed_out": 2_110_420.0,
                "transcendentals": 8_192.0,
                "temp_size_in_bytes": 225_024.0,
            },
        ),
        "spatial_dense_2x32_heavy_contact": MarlEnvCostBudget(
            case_name="spatial_dense_2x32_heavy_contact",
            backend="cpu",
            expected_metrics={
                "flops": 345_035.0,
                "bytes_accessed": 609_055.0,
                "bytes_accessed_out": 248_483.0,
                "transcendentals": 4_096.0,
                "temp_size_in_bytes": 33_664.0,
            },
        ),
        "spatial_2x64_heavy_contact": MarlEnvCostBudget(
            case_name="spatial_2x64_heavy_contact",
            backend="cpu",
            expected_metrics={
                "flops": 1_369_803.0,
                "bytes_accessed": 2_366_463.0,
                "bytes_accessed_out": 964_003.0,
                "transcendentals": 16_384.0,
                "temp_size_in_bytes": 132_288.0,
            },
        ),
    }
}


DEFAULT_CUSTOM_GEOMETRY_RUNTIME_CASES: Dict[str, MarlEnvRegressionCase] = {
    "custom_geometry_2x32_no_contact": MarlEnvRegressionCase(
        name="custom_geometry_2x32_no_contact",
        num_types=2,
        max_agents_per_type=32,
        init_alive_per_type=32,
        enable_differentiate=False,
        death_prob=0.0,
        proliferation_prob=0.0,
        surface_channels=1,
        contact_radius=0.0,
        neighbor_limit=64,
        world_dim=2,
        world_size=64.0,
        grid_size=64,
        adhesion_pad=0.0,
        k_repulsion=0.0,
        k_adhesion=0.0,
        runtime_layout="separated",
        warmup_steps=4,
        measure_steps=12,
    ),
    "custom_geometry_2x32_heavy_contact": MarlEnvRegressionCase(
        name="custom_geometry_2x32_heavy_contact",
        num_types=2,
        max_agents_per_type=32,
        init_alive_per_type=32,
        enable_differentiate=False,
        death_prob=0.0,
        proliferation_prob=0.0,
        surface_channels=1,
        contact_radius=2.0,
        neighbor_limit=64,
        world_dim=2,
        world_size=64.0,
        grid_size=64,
        enable_contact_observables=True,
        adhesion_pad=1.0,
        k_repulsion=1.0,
        k_adhesion=0.1,
        runtime_layout="clustered",
        warmup_steps=4,
        measure_steps=12,
    ),
    "custom_geometry_2x64_heavy_contact": MarlEnvRegressionCase(
        name="custom_geometry_2x64_heavy_contact",
        num_types=2,
        max_agents_per_type=64,
        init_alive_per_type=64,
        enable_differentiate=False,
        death_prob=0.0,
        proliferation_prob=0.0,
        surface_channels=1,
        contact_radius=2.0,
        neighbor_limit=128,
        world_dim=2,
        world_size=64.0,
        grid_size=64,
        enable_contact_observables=True,
        adhesion_pad=1.0,
        k_repulsion=1.0,
        k_adhesion=0.1,
        runtime_layout="clustered",
        warmup_steps=4,
        measure_steps=12,
    ),
}

DEFAULT_MARL_ENV_RUNTIME_CASES: Dict[str, MarlEnvRegressionCase] = {
    **DEFAULT_CUSTOM_GEOMETRY_RUNTIME_CASES,
    "proliferation_heavy_surface_0d": MarlEnvRegressionCase(
        name="proliferation_heavy_surface_0d",
        num_types=2,
        max_agents_per_type=128,
        init_alive_per_type=16,
        enable_differentiate=False,
        death_prob=0.0,
        proliferation_prob=1.0,
        surface_channels=4,
        enable_surface_susceptibility=True,
        contact_radius=0.0,
        neighbor_limit=128,
        world_dim=0,
        warmup_steps=1,
        measure_steps=3,
    ),
    "secreted_release_0d": MarlEnvRegressionCase(
        name="secreted_release_0d",
        num_types=1,
        max_agents_per_type=128,
        init_alive_per_type=128,
        enable_differentiate=False,
        death_prob=0.0,
        proliferation_prob=0.0,
        secreted_channels=1,
        secreted_initial_internal=1.0,
        secreted_release_value=1.0,
        contact_radius=0.0,
        neighbor_limit=128,
        world_dim=0,
        warmup_steps=1,
        measure_steps=3,
    ),
    "field_perturb_release_0d": MarlEnvRegressionCase(
        name="field_perturb_release_0d",
        num_types=1,
        max_agents_per_type=128,
        init_alive_per_type=128,
        enable_differentiate=False,
        death_prob=0.0,
        proliferation_prob=0.0,
        secreted_channels=1,
        secreted_initial_internal=1.0,
        secreted_release_value=1.0,
        enable_field_perturbation=True,
        field_perturb_scale=0.5,
        field_perturb_interval_steps=1,
        contact_radius=0.0,
        neighbor_limit=128,
        world_dim=0,
        warmup_steps=1,
        measure_steps=3,
    ),
    "field_substeps_release_endo_0d": MarlEnvRegressionCase(
        name="field_substeps_release_endo_0d",
        num_types=1,
        max_agents_per_type=128,
        init_alive_per_type=128,
        enable_differentiate=False,
        death_prob=0.0,
        proliferation_prob=0.0,
        secreted_channels=1,
        secreted_initial_internal=1.0,
        secreted_release_value=1.0,
        field_endocytosis_value=0.1,
        field_substep_duration=5.0,
        field_substep_unit="minute",
        contact_radius=0.0,
        neighbor_limit=128,
        world_dim=0,
        warmup_steps=1,
        measure_steps=3,
    ),
}


def _uniform_differentiate_probs(type_names: list[str], enabled: bool) -> StaticActionsCfg:
    del type_names, enabled
    return StaticActionsCfg()


def _make_type_cfg(
    case: MarlEnvRegressionCase,
    type_name: str,
    differentiate_static: StaticActionsCfg,
) -> AgentTypeCfg:
    surface_names = [f"lig{i}" for i in range(case.surface_channels)]
    secreted_names = [f"sec{i}" for i in range(case.secreted_channels)]
    observables = []
    if case.enable_contact_observables and case.world_dim > 0 and surface_names:
        observables = [
            f"contact:{surface_names[0]}:mean",
            f"contact:{surface_names[0]}:count",
        ]
        if case.world_dim >= 1:
            observables.append(f"contactdir:{surface_names[0]}:x")
        if case.world_dim >= 2:
            observables.append(f"contactdir:{surface_names[0]}:y")
    if case.enable_surface_susceptibility:
        susceptibility = SusceptibilityCfg(
            surface={
                name: SigmoidCfg(
                    midpoint=case.susceptibility_midpoint,
                    steepness=case.susceptibility_steepness,
                )
                for name in surface_names
            }
        )
    else:
        susceptibility = SusceptibilityCfg()

    return AgentTypeCfg(
        name=type_name,
        max_agents=case.max_agents_per_type,
        init_count=case.init_alive_per_type,
        physics=PhysicsCfg(
            stationary=False if case.world_dim > 0 else True,
            vmax=0.0,
            dt=1.0,
            cell_radius=(0.5 * case.contact_radius if case.world_dim > 0 else 0.0),
        ),
        biochem=BiochemChannelsCfg(
            surface=surface_names,
            secreted=secreted_names,
            receptors=[],
            tf_dim=case.tf_dim,
            tf_init_mode="random_by_agent",
        ),
        contact=ContactCfg(radius=case.contact_radius, neighbor_limit=case.neighbor_limit),
        observables=ObservablesCfg(features=observables),
        actions=ActionsCfg(
            differentiate=case.enable_differentiate,
            secreted_release_channels=secreted_names,
            field_endocytosis_channels=secreted_names
            if case.field_endocytosis_value > 0.0
            else [],
        ),
        susceptibility=susceptibility,
        perturbations=TypePerturbationsCfg(
            death_prob=case.death_prob,
            proliferation_prob=case.proliferation_prob,
        ),
        static_actions=differentiate_static,
    )


def build_marl_env_regression_env(case: MarlEnvRegressionCase) -> BioMAREnv:
    if case.num_types <= 0:
        raise ValueError("num_types must be positive")
    if case.max_agents_per_type <= 0:
        raise ValueError("max_agents_per_type must be positive")
    if not (0 <= case.init_alive_per_type <= case.max_agents_per_type):
        raise ValueError("init_alive_per_type must be in [0, max_agents_per_type]")
    if case.world_dim not in (0, 1, 2):
        raise ValueError("world_dim must be one of {0, 1, 2}")

    type_names = [f"T{i}" for i in range(case.num_types)]
    differentiate_static = _uniform_differentiate_probs(type_names, case.enable_differentiate)
    types = {
        name: _make_type_cfg(case, name, differentiate_static)
        for name in type_names
    }
    field_names = [f"sec{i}" for i in range(case.secreted_channels)]
    fields = {name: WorldFieldCfg(diffusion=0.0, decay=0.0, init="zero") for name in field_names}
    field_perturbation = None
    if case.enable_field_perturbation:
        if not field_names:
            raise ValueError("enable_field_perturbation requires at least one world field")
        field_perturbation = WorldFieldPerturbationCfg(
            enabled=True,
            interval_steps=IntRangeCfg(
                min=case.field_perturb_interval_steps,
                max=case.field_perturb_interval_steps,
            ),
            field_scales={name: case.field_perturb_scale for name in field_names},
        )
    field_solver = WorldFieldSolverCfg(
        method="explicit",
        substep_duration=case.field_substep_duration,
        substep_unit=case.field_substep_unit,
    )
    if case.world_dim == 0:
        world = WorldCfg(
            dim=0,
            size=[1.0],
            grid=[1],
            fields=fields,
            field_perturbation=field_perturbation,
            field_solver=field_solver,
        )
    elif case.world_dim == 1:
        world = WorldCfg(
            dim=1,
            size=[case.world_size],
            grid=[case.grid_size],
            fields=fields,
            field_perturbation=field_perturbation,
            field_solver=field_solver,
        )
    else:
        world = WorldCfg(
            dim=2,
            size=[case.world_size, case.world_size],
            grid=[case.grid_size, case.grid_size],
            fields=fields,
            field_perturbation=field_perturbation,
            field_solver=field_solver,
        )
    exp_cfg = ExperimentCfg(
        world=world,
        biophysics=BiophysicsCfg(
            adhesion_pad=case.adhesion_pad,
            k_repulsion=case.k_repulsion,
            k_adhesion=case.k_adhesion,
        ),
        types=types,
        rewards=RewardsCfg(terms={}),
    )
    return BioMAREnv(exp_cfg)


def _action_spans(ts) -> dict[str, slice]:
    order = (
        "surf_prod",
        "surf_decay",
        "sec_prod",
        "sec_decay",
        "sec_release",
        "rec_prod",
        "rec_decay",
        "field_endocytosis",
        "tf_dt",
        "tf_sigma",
        "p_birth",
        "p_differentiate",
        "p_die",
        "vel",
    )
    spans: dict[str, slice] = {}
    ofs = 0
    for key in order:
        dim = int(ts.action_dims.get(key, 0))
        spans[key] = slice(ofs, ofs + dim)
        ofs += dim
    return spans


def _benchmark_actions(env: BioMAREnv, case: MarlEnvRegressionCase) -> Dict[str, jnp.ndarray]:
    out: Dict[str, jnp.ndarray] = {}
    for type_name, ts in env.type_static.items():
        width = int(sum(ts.action_dims.values()))
        action = jnp.zeros((ts.N, width), dtype=jnp.float32)
        if case.secreted_release_value > 0.0 and int(ts.action_dims.get("sec_release", 0)) > 0:
            spans = _action_spans(ts)
            rel_width = int(ts.action_dims["sec_release"])
            rel_vals = jnp.full((ts.N, rel_width), case.secreted_release_value, dtype=jnp.float32)
            action = action.at[:, spans["sec_release"]].set(rel_vals)
        if case.field_endocytosis_value > 0.0 and int(ts.action_dims.get("field_endocytosis", 0)) > 0:
            spans = _action_spans(ts)
            endo_width = int(ts.action_dims["field_endocytosis"])
            endo_vals = jnp.full((ts.N, endo_width), case.field_endocytosis_value, dtype=jnp.float32)
            action = action.at[:, spans["field_endocytosis"]].set(endo_vals)
        out[type_name] = action
    return out


def _memory_stat(value: int | None) -> int:
    if value is None:
        return 0
    return int(value)


def _block_until_ready(tree) -> None:
    leaves = jax.tree_util.tree_leaves(tree)
    for leaf in leaves:
        block = getattr(leaf, "block_until_ready", None)
        if callable(block):
            block()


def _alive_agent_count(state) -> int:
    total = 0
    for pop in state.pops.values():
        total += int(jnp.sum(pop.alive.astype(jnp.int32)).item())
    return total


def _runtime_layout_positions(case: MarlEnvRegressionCase, total_agents: int) -> jnp.ndarray:
    if case.world_dim == 0 or total_agents <= 0:
        return jnp.zeros((total_agents, case.world_dim), dtype=jnp.float32)

    idx = jnp.arange(total_agents, dtype=jnp.float32)
    if case.world_dim == 1:
        if case.runtime_layout == "clustered":
            spacing = jnp.asarray(0.75, dtype=jnp.float32)
            center = jnp.asarray(0.5 * case.world_size, dtype=jnp.float32)
            offsets = (idx - 0.5 * jnp.asarray(total_agents - 1, dtype=jnp.float32)) * spacing
            pos = jnp.mod(center + offsets, case.world_size)
        else:
            spacing = jnp.asarray(4.0, dtype=jnp.float32)
            pos = jnp.mod(2.0 + idx * spacing, case.world_size)
        return pos[:, None]

    cols = int(np.ceil(np.sqrt(total_agents)))
    rows = int(np.ceil(total_agents / max(cols, 1)))
    col_idx = jnp.mod(idx, cols)
    row_idx = jnp.floor(idx / cols)
    if case.runtime_layout == "clustered":
        spacing = jnp.asarray(0.75, dtype=jnp.float32)
        center = jnp.asarray(0.5 * case.world_size, dtype=jnp.float32)
        y = center + (row_idx - 0.5 * jnp.asarray(rows - 1, dtype=jnp.float32)) * spacing
        x = center + (col_idx - 0.5 * jnp.asarray(cols - 1, dtype=jnp.float32)) * spacing
    else:
        spacing = jnp.asarray(4.0, dtype=jnp.float32)
        y = 2.0 + row_idx * spacing
        x = 2.0 + col_idx * spacing
    pos = jnp.stack([y, x], axis=1)
    return jnp.mod(pos, jnp.asarray(case.world_size, dtype=jnp.float32))


def _configure_runtime_state(env: BioMAREnv, state, case: MarlEnvRegressionCase):
    total_agents = sum(env.type_static[t].N for t in env.types)
    pops = dict(state.pops)
    pos_all = _runtime_layout_positions(case, total_agents) if case.world_dim > 0 else None
    cursor = 0
    for t in env.types:
        pop = pops[t]
        count = pop.pos.shape[0]
        if case.world_dim > 0 and pos_all is not None:
            pos = pos_all[cursor : cursor + count].astype(pop.pos.dtype)
            cursor += count
        else:
            pos = pop.pos
        bio = pop.biochem
        if bio.sec.shape[1] > 0 and case.secreted_initial_internal > 0.0:
            sec = jnp.full_like(bio.sec, case.secreted_initial_internal)
            bio = bio.replace(sec=sec)
        if pop.biochem.surf.shape[1] > 0:
            surf = jnp.ones_like(pop.biochem.surf)
            bio = bio.replace(surf=surf)
            pop = pop.replace(pos=pos, biochem=bio)
        else:
            pop = pop.replace(pos=pos, biochem=bio)
        pops[t] = pop
    return state.replace(pops=pops, cache=None)


def collect_marl_env_compiled_cost(case: MarlEnvRegressionCase) -> MarlEnvCompiledCost:
    env = build_marl_env_regression_env(case)
    _, state = env.reset(jax.random.PRNGKey(case.seed))
    state = _configure_runtime_state(env, state, case)
    state = env.rebuild_step_cache(state)
    actions = _benchmark_actions(env, case)
    start = time.perf_counter()
    lowered = jax.jit(lambda s, a: env.step_core_trusted(s, a)).lower(state, actions)
    lower_time_ms = (time.perf_counter() - start) * 1000.0
    start = time.perf_counter()
    compiled = lowered.compile()
    compile_time_ms = (time.perf_counter() - start) * 1000.0
    cost = compiled.cost_analysis()
    memory = compiled.memory_analysis()
    return MarlEnvCompiledCost(
        case_name=case.name,
        backend=jax.default_backend(),
        flops=float(cost.get("flops", 0.0)),
        bytes_accessed=float(cost.get("bytes accessed", 0.0)),
        bytes_accessed_out=float(cost.get("bytes accessedout{}", 0.0)),
        transcendentals=float(cost.get("transcendentals", 0.0)),
        temp_size_in_bytes=_memory_stat(memory.temp_size_in_bytes),
        argument_size_in_bytes=_memory_stat(memory.argument_size_in_bytes),
        output_size_in_bytes=_memory_stat(memory.output_size_in_bytes),
        lower_time_ms=lower_time_ms,
        compile_time_ms=compile_time_ms,
    )


def collect_marl_env_runtime(case: MarlEnvRegressionCase) -> MarlEnvRuntimeMeasurement:
    env = build_marl_env_regression_env(case)
    _, state = env.reset(jax.random.PRNGKey(case.seed))
    state = _configure_runtime_state(env, state, case)
    state = env.rebuild_step_cache(state)
    actions = _benchmark_actions(env, case)
    step_fn = jax.jit(lambda s, a: env.step_core_trusted(s, a))
    initial_alive_agents = _alive_agent_count(state)

    for _ in range(max(case.warmup_steps, 0)):
        state = step_fn(state, actions)
        _block_until_ready(state.step_idx)

    times_ms = []
    for _ in range(max(case.measure_steps, 0)):
        start = time.perf_counter()
        state = step_fn(state, actions)
        _block_until_ready(state.step_idx)
        times_ms.append((time.perf_counter() - start) * 1000.0)

    mean_ms = float(np.mean(times_ms)) if times_ms else 0.0
    std_ms = float(np.std(times_ms)) if len(times_ms) > 1 else 0.0
    return MarlEnvRuntimeMeasurement(
        case_name=case.name,
        backend=jax.default_backend(),
        mean_step_time_ms=mean_ms,
        std_step_time_ms=std_ms,
        measured_steps=max(case.measure_steps, 0),
        warmup_steps=max(case.warmup_steps, 0),
        initial_alive_agents=initial_alive_agents,
        final_alive_agents=_alive_agent_count(state),
    )


def get_default_marl_env_cost_budget(
    case_name: str,
    *,
    backend: str | None = None,
) -> MarlEnvCostBudget | None:
    budget_backend = jax.default_backend() if backend is None else backend
    return DEFAULT_MARL_ENV_COST_BUDGETS.get(budget_backend, {}).get(case_name)


def evaluate_marl_env_compiled_cost(
    cost: MarlEnvCompiledCost,
    budget: MarlEnvCostBudget,
) -> MarlEnvCostEvaluation:
    if cost.case_name != budget.case_name:
        raise ValueError("cost.case_name and budget.case_name must match")
    if cost.backend != budget.backend:
        raise ValueError("cost.backend and budget.backend must match")

    comparisons = []
    overall: Literal["pass", "warn", "fail"] = "pass"
    actual_metrics = cost.metric_dict()
    for metric_name, expected in budget.expected_metrics.items():
        actual = float(actual_metrics[metric_name])
        warn_limit = float(expected) * (1.0 + float(budget.warn_ratio))
        fail_limit = float(expected) * (1.0 + float(budget.fail_ratio))
        comparison = MarlEnvMetricComparison(
            metric_name=metric_name,
            actual=actual,
            expected=float(expected),
            warn_limit=warn_limit,
            fail_limit=fail_limit,
        )
        comparisons.append(comparison)
        if comparison.status == "fail":
            overall = "fail"
        elif comparison.status == "warn" and overall != "fail":
            overall = "warn"

    return MarlEnvCostEvaluation(
        case_name=cost.case_name,
        backend=cost.backend,
        status=overall,
        comparisons=tuple(comparisons),
    )
