# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0


from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List, Dict, Optional, Literal, Any, Union

if TYPE_CHECKING:
    from ..envs.core.so2 import SO2Layout


_TIME_UNITS = ("second", "minute", "hour", "day")

@dataclass
class BiochemChannelsCfg:
    surface: List[str] = field(default_factory=list)
    secreted: List[str] = field(default_factory=list)
    receptors: List[str] = field(default_factory=list)
    tf_dim: int = 4
    tf_init_mode: Literal[
        "orthogonal_by_type",
        "random_by_type",
        "random_by_agent",
        "maximally_spaced_by_agent",
        "proportional",
    ] = "orthogonal_by_type"
    tf_init_field: Optional[str] = None
    tf_init_state_count: Optional[int] = None
    tf_init_state_std: Optional[float] = None
    tf_update_alpha: float = 0.0

    def __post_init__(self):
        if isinstance(self.tf_init_field, str):
            self.tf_init_field = self.tf_init_field.strip()

@dataclass
class SigmoidCfg:
    """Sigmoidal induction function: sigmoid(steepness * (x - midpoint))."""
    midpoint: float = 0.0
    steepness: float = 1.0
    reducer: Literal["mean", "sum"] = "mean"

    def __post_init__(self):
        self.midpoint = float(self.midpoint)
        self.steepness = float(self.steepness)
        self.reducer = str(self.reducer)


@dataclass
class SusceptibilityCfg:
    """Per-channel death induction probabilities driven by local exposures."""
    surface: Dict[str, SigmoidCfg] = field(default_factory=dict)
    field: Dict[str, SigmoidCfg] = field(default_factory=dict)

    def __post_init__(self):
        if isinstance(self.surface, dict):
            self.surface = {
                k: (v if isinstance(v, SigmoidCfg) else SigmoidCfg(**v))
                for k, v in self.surface.items()
            }
        if isinstance(self.field, dict):
            self.field = {
                k: (v if isinstance(v, SigmoidCfg) else SigmoidCfg(**v))
                for k, v in self.field.items()
            }

@dataclass
class ContactCfg:
    radius: float = 25.0
    neighbor_limit: int = 64
    reducers: List[Literal["mean","max","sum","count","quantile"]] = field(default_factory=lambda: ["mean"])

@dataclass
class ObservablesCfg:
    features: List[str] = field(default_factory=list)
    directional_encoding: Literal["cartesian", "so2"] = "cartesian"

    def so2_layout(self, dim: int) -> Optional["SO2Layout"]:
        if self.directional_encoding == "cartesian":
            return None
        if self.directional_encoding != "so2" or dim != 2:
            raise ValueError(f"Unsupported directional_encoding={self.directional_encoding!r} in {dim}D")
        from ..envs.core.so2 import SO2Layout
        return SO2Layout.from_features(self.features)

@dataclass
class RelativeGaussianNoiseCfg:
    """Mean-preserving clipped Gaussian multiplicative noise with `scale = 2 * sigma`."""
    scale: float = 0.0

    def __post_init__(self):
        self.scale = float(self.scale)


@dataclass
class SpatialGaussianNoiseCfg:
    """Reset-sampled multiplicative Gaussian spatial noise, fixed within an episode.

    `kernel_size` is the odd Gaussian kernel width in grid cells.
    """
    scale: float = 0.0
    kernel_size: float = 1.0

    def __post_init__(self):
        self.scale = float(self.scale)
        self.kernel_size = float(self.kernel_size)


@dataclass
class SensingNoiseCfg:
    """Per-observable Gaussian multiplicative sensing noise."""
    feature_scales: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self):
        if isinstance(self.feature_scales, dict):
            self.feature_scales = {
                str(k): float(v)
                for k, v in self.feature_scales.items()
            }

@dataclass
class ActionsCfg:
    @dataclass
    class ProliferationCfg:
        enabled: bool = False
        min_division_time: float = 0.0
        min_division_time_unit: Literal["second", "minute", "hour", "day"] = "hour"

        def __post_init__(self):
            self.enabled = bool(self.enabled)
            self.min_division_time = float(self.min_division_time)
            self.min_division_time_unit = str(self.min_division_time_unit)

    @dataclass
    class DeathCfg:
        enabled: bool = False
        min_death_time: float = 0.0
        min_death_time_unit: Literal["second", "minute", "hour", "day"] = "hour"

        def __post_init__(self):
            self.enabled = bool(self.enabled)
            self.min_death_time = float(self.min_death_time)
            self.min_death_time_unit = str(self.min_death_time_unit)

    velocity: bool = False
    locomotion_mode: Literal["velocity","xy_step"] = "velocity"
    surface_prod_channels: List[str] = field(default_factory=list)
    surface_decay_channels: List[str] = field(default_factory=list)
    secreted_prod_channels: List[str] = field(default_factory=list)
    secreted_decay_channels: List[str] = field(default_factory=list)
    secreted_release_channels: List[str] = field(default_factory=list)
    field_endocytosis_channels: List[str] = field(default_factory=list)
    receptor_prod_channels: List[str] = field(default_factory=list)
    receptor_decay_channels: List[str] = field(default_factory=list)
    proliferation: Union[bool, "ActionsCfg.ProliferationCfg", Dict[str, Any]] = field(default_factory=ProliferationCfg)
    death: Union[bool, "ActionsCfg.DeathCfg", Dict[str, Any]] = field(default_factory=DeathCfg)
    differentiate: bool = False
    differentiate_targets: List[str] = field(default_factory=list)
    stem: bool = False
    clip_rates: Optional[float] = None
    # Gate active velocity on physical contact, without limiting steering cues.
    velocity_requires_contact: bool = False

    def __post_init__(self):
        if isinstance(self.proliferation, bool):
            self.proliferation = ActionsCfg.ProliferationCfg(enabled=self.proliferation)
        elif isinstance(self.proliferation, dict):
            self.proliferation = ActionsCfg.ProliferationCfg(**self.proliferation)
        if isinstance(self.death, bool):
            self.death = ActionsCfg.DeathCfg(enabled=self.death)
        elif isinstance(self.death, dict):
            self.death = ActionsCfg.DeathCfg(**self.death)

@dataclass
class StaticActionsCfg:
    """Fixed, non-trainable action values for an agent type.

    Applied each env step. When the type is untrainable (`trainable=False`),
    all configured action heads are replaced by these values (must be fully
    specified). When the type is trainable, only the provided channels are
    overridden; other actions follow the policy output.
    Channel names mirror the *_channels lists in ActionsCfg (including
    receptor_prod/receptor_decay).
    `random_move_scale` applies random velocity in [-scale*vmax, scale*vmax]
    each step (when movement is enabled), overriding policy movement when > 0.
    """
    surface_prod: Dict[str, float] = field(default_factory=dict)
    surface_decay: Dict[str, float] = field(default_factory=dict)
    secreted_prod: Dict[str, float] = field(default_factory=dict)
    secreted_decay: Dict[str, float] = field(default_factory=dict)
    secreted_release: Dict[str, float] = field(default_factory=dict)
    field_endocytosis: Dict[str, float] = field(default_factory=dict)
    receptor_prod: Dict[str, float] = field(default_factory=dict)
    receptor_decay: Dict[str, float] = field(default_factory=dict)
    # Optional differentiation probabilities (per child type).
    # Keys are agent type names; values must sum to 1 across the local child set.
    differentiate: Dict[str, float] = field(default_factory=dict)
    random_move_scale: float = 0.0

@dataclass
class MutationGroupCfg:
    """Defines channels that can mutate for a given biochemical set.

    Two probabilities are specified:
      per_agent_prob: probability that an (alive) agent is eligible for mutation per step.
      per_step_prob: probability (global) that this mutation process is considered this step.
      initialization_per_agent_prob / initialization_per_step_prob: optional
        reset-time overrides. Each omitted override falls back to its
        corresponding probability above.

    A mutation event pins the channel's value permanently. The value itself will be drawn
    from the channel's allowable range (derived at runtime) when mode is "sampled"; sampled
    from the lower 20% ("lower quintile") or upper 20% ("upper quintile") of that range when
    configured accordingly; set to zero when mode is "knockout"; or, for "one_hot", every
    candidate channel is pinned while exactly one is assigned ``active_value``.

    Timing options:
      - "initialized": apply once at environment reset.
      - "during": apply each step to any alive agent (subject to probabilities).
      - "growth": apply only to newly born agents on their first alive step.
        Set TypeMutationsCfg.apply_at_initialization to also apply growth
        mutations at reset.

    Remutation options:
      - allow_remutation: when True, channels already marked as mutated remain
        eligible for future mutation events in this group.
    """
    channels: List[str] = field(default_factory=list)
    per_agent_prob: float = 0.0
    per_step_prob: float = 0.0
    mode: Literal["sampled", "knockout", "lower quintile", "upper quintile", "one_hot"] = "sampled"
    timing: Literal["initialized", "during", "growth"] = "during"
    proliferation_only: bool = False
    allow_remutation: bool = False
    active_value: float = 1.0
    min_value: Optional[float] = None
    max_value: Optional[float] = None
    initialization_per_agent_prob: Optional[float] = None
    initialization_per_step_prob: Optional[float] = None

    def __post_init__(self):
        self.channels = [str(channel) for channel in self.channels]
        self.per_agent_prob = float(self.per_agent_prob)
        self.per_step_prob = float(self.per_step_prob)
        if self.initialization_per_agent_prob is not None:
            self.initialization_per_agent_prob = float(self.initialization_per_agent_prob)
        if self.initialization_per_step_prob is not None:
            self.initialization_per_step_prob = float(self.initialization_per_step_prob)
        self.mode = str(self.mode)
        self.timing = str(self.timing)
        self.proliferation_only = bool(self.proliferation_only)
        self.allow_remutation = bool(self.allow_remutation)
        self.active_value = float(self.active_value)
        if self.min_value is not None:
            self.min_value = float(self.min_value)
        if self.max_value is not None:
            self.max_value = float(self.max_value)

@dataclass
class ActionScaleMutationCfg:
    """Clone-persistent multiplicative scaling for selected rate action heads."""
    targets: Dict[str, List[str]] = field(default_factory=dict)
    std: float = 0.0
    per_agent_prob: float = 0.0
    per_step_prob: float = 0.0
    timing: Literal["initialized", "during", "growth"] = "during"
    proliferation_only: bool = False
    allow_remutation: bool = False
    initialization_per_agent_prob: Optional[float] = None
    initialization_per_step_prob: Optional[float] = None

    def __post_init__(self):
        if isinstance(self.targets, dict):
            self.targets = {
                str(head): [str(channel) for channel in channels]
                for head, channels in self.targets.items()
            }
        self.std = float(self.std)
        self.per_agent_prob = float(self.per_agent_prob)
        self.per_step_prob = float(self.per_step_prob)
        if self.initialization_per_agent_prob is not None:
            self.initialization_per_agent_prob = float(self.initialization_per_agent_prob)
        if self.initialization_per_step_prob is not None:
            self.initialization_per_step_prob = float(self.initialization_per_step_prob)
        self.timing = str(self.timing)
        self.proliferation_only = bool(self.proliferation_only)
        self.allow_remutation = bool(self.allow_remutation)


@dataclass
class TypeMutationsCfg:
    """Mutation settings for one agent type."""
    apply_at_initialization: bool = False
    surface: Optional[MutationGroupCfg] = None
    secreted: Optional[MutationGroupCfg] = None
    receptors: Optional[MutationGroupCfg] = None
    tf: Optional[MutationGroupCfg] = None
    observations: Optional["ObservationMutationCfg"] = None
    policy_mutation: Optional["PolicyMutationCfg"] = None
    lifecycle: Optional["LifecycleMutationCfg"] = None
    action_scale: Optional[ActionScaleMutationCfg] = None
    def __post_init__(self):
        self.apply_at_initialization = bool(self.apply_at_initialization)
        if isinstance(self.surface, dict): self.surface = MutationGroupCfg(**self.surface)
        if isinstance(self.secreted, dict): self.secreted = MutationGroupCfg(**self.secreted)
        if isinstance(self.receptors, dict): self.receptors = MutationGroupCfg(**self.receptors)
        if isinstance(self.tf, dict): self.tf = MutationGroupCfg(**self.tf)
        if isinstance(self.observations, dict): self.observations = ObservationMutationCfg(**self.observations)
        if isinstance(self.policy_mutation, dict): self.policy_mutation = PolicyMutationCfg(**self.policy_mutation)
        if isinstance(self.lifecycle, dict): self.lifecycle = LifecycleMutationCfg(**self.lifecycle)
        if isinstance(self.action_scale, dict): self.action_scale = ActionScaleMutationCfg(**self.action_scale)


@dataclass
class ObservationMutationCfg:
    """Per-observable clone-fixed observation mutations.

    Gaussian and lognormal feature scales are twice the unclipped gain standard deviation.
    Lognormal gains have mean one and preserve the observation's sign; scale
    mode instead uses each feature scale as a deterministic gain.
    """
    feature_scales: Dict[str, float] = field(default_factory=dict)
    mode: Literal["gaussian", "lognormal", "scale"] = "gaussian"
    per_agent_prob: float = 0.0
    per_step_prob: float = 0.0
    timing: Literal["initialized", "during", "growth"] = "during"
    proliferation_only: bool = False
    allow_remutation: bool = False
    initialization_per_agent_prob: Optional[float] = None
    initialization_per_step_prob: Optional[float] = None

    def __post_init__(self):
        self.feature_scales = {
            str(k): float(v)
            for k, v in self.feature_scales.items()
        }
        self.mode = str(self.mode)
        self.per_agent_prob = float(self.per_agent_prob)
        self.per_step_prob = float(self.per_step_prob)
        if self.initialization_per_agent_prob is not None:
            self.initialization_per_agent_prob = float(self.initialization_per_agent_prob)
        if self.initialization_per_step_prob is not None:
            self.initialization_per_step_prob = float(self.initialization_per_step_prob)
        self.proliferation_only = bool(self.proliferation_only)
        self.allow_remutation = bool(self.allow_remutation)


@dataclass
class PolicyMutationCfg:
    per_agent_prob: float = 0.0
    per_step_prob: float = 0.0
    timing: Literal["initialized", "during", "growth"] = "during"
    proliferation_only: bool = False
    allow_remutation: bool = False
    scale_min: float = 0.0
    scale_max: float = 0.0
    initialization_per_agent_prob: Optional[float] = None
    initialization_per_step_prob: Optional[float] = None

    def __post_init__(self):
        self.per_agent_prob = float(self.per_agent_prob)
        self.per_step_prob = float(self.per_step_prob)
        if self.initialization_per_agent_prob is not None:
            self.initialization_per_agent_prob = float(self.initialization_per_agent_prob)
        if self.initialization_per_step_prob is not None:
            self.initialization_per_step_prob = float(self.initialization_per_step_prob)
        self.proliferation_only = bool(self.proliferation_only)
        self.allow_remutation = bool(self.allow_remutation)
        self.scale_min = float(self.scale_min)
        self.scale_max = float(self.scale_max)

@dataclass
class LifecycleMutationCfg:
    per_agent_prob: float = 0.0
    per_step_prob: float = 0.0
    timing: Literal["initialized", "during", "growth", "introduction"] = "during"
    proliferation_only: bool = False
    allow_remutation: bool = False
    p_birth: Optional[float] = None
    p_die: Optional[float] = None
    initialization_per_agent_prob: Optional[float] = None
    initialization_per_step_prob: Optional[float] = None

    def __post_init__(self):
        self.per_agent_prob = float(self.per_agent_prob)
        self.per_step_prob = float(self.per_step_prob)
        if self.initialization_per_agent_prob is not None:
            self.initialization_per_agent_prob = float(self.initialization_per_agent_prob)
        if self.initialization_per_step_prob is not None:
            self.initialization_per_step_prob = float(self.initialization_per_step_prob)
        self.timing = str(self.timing)
        self.proliferation_only = bool(self.proliferation_only)
        self.allow_remutation = bool(self.allow_remutation)
        if self.p_birth is not None:
            self.p_birth = float(self.p_birth)
        if self.p_die is not None:
            self.p_die = float(self.p_die)

@dataclass
class SpontaneousBirthCfg:
    """Stochastic introduction of new agents without parent cloning."""
    probability: float = 0.0
    count: int = 0

@dataclass
class IntRangeCfg:
    """Closed integer range [min, max] (inclusive)."""
    min: int = 0
    max: int = 0

@dataclass
class FloatRangeCfg:
    """Uniform continuous range; equal endpoints specify a constant."""
    min: float
    max: float

@dataclass
class AliveClampCfg:
    """Clamp population size after a perturbation."""
    min_alive: int = 0
    max_alive: int = 0

@dataclass
class TransientPopulationPulseCfg:
    """Scheduled transient population pulse: kill and/or spawn agents on a single step.

    ``size`` samples a signed count delta; ``disc`` and ``rectangle`` remove
    every live cell whose physical disc overlaps a region in a 2-D world.
    Focal modes require zero delta and no clamp. Regions do not wrap periodically.
    """
    enabled: bool = False
    # Size mode only: negative => kill agents; positive => spawn agents.
    delta: IntRangeCfg = field(default_factory=IntRangeCfg)
    interval_steps: IntRangeCfg = field(default_factory=IntRangeCfg)
    clamp_after: Optional[AliveClampCfg] = None
    # Optional absolute step windows: exactly one pulse per ordered disjoint window.
    # Requires repeat=False; supersedes interval_steps when nonempty.
    step_windows: List[IntRangeCfg] = field(default_factory=list)
    # When false, the first scheduled pulse fires once and is then disabled.
    repeat: bool = True
    kind: Literal["size", "disc", "rectangle"] = "size"
    # Focal regions use explicit world coordinates, not internal (y, x) order.
    x: Optional[float] = None
    y: Optional[float] = None
    radius: Optional[float] = None
    width: Optional[float] = None
    height: Optional[float] = None
    # Rotate rectangle width from +x toward +y (clockwise in the renderer).
    angle_degrees: float = 0.0
    # Alternative to a fixed coordinate; independently sampled on each firing.
    x_range: Optional[FloatRangeCfg] = None
    y_range: Optional[FloatRangeCfg] = None
    # Equal nonempty groups share focal geometry and schedule across types.
    event_group: Optional[str] = None

    def __post_init__(self):
        if isinstance(self.delta, dict):
            self.delta = IntRangeCfg(**self.delta)
        if isinstance(self.interval_steps, dict):
            self.interval_steps = IntRangeCfg(**self.interval_steps)
        if isinstance(self.clamp_after, dict):
            self.clamp_after = AliveClampCfg(**self.clamp_after)
        if isinstance(self.x_range, dict):
            self.x_range = FloatRangeCfg(**self.x_range)
        if isinstance(self.y_range, dict):
            self.y_range = FloatRangeCfg(**self.y_range)
        self.step_windows = [IntRangeCfg(**w) if isinstance(w, dict) else w for w in self.step_windows]
        self.repeat = bool(self.repeat)

@dataclass
class TypePerturbationsCfg:
    """Non-policy perturbations applied each step.

    death_prob: per-agent per-step probability of death (gated by death timing).
    proliferation_prob: per-agent per-step probability to proliferate (gated by division timing).
    mutations: optional nested mutation configuration.
    spontaneous_births: optional per-step spawn of up to `count` agents when triggered.
    transient_population_pulse: optional scheduled one-step pulse of kills/spawns.
    """
    death_prob: float = 0.0
    proliferation_prob: float = 0.0
    mutations: TypeMutationsCfg = field(default_factory=TypeMutationsCfg)
    sensing_noise: Optional[SensingNoiseCfg] = None
    spontaneous_births: Optional[SpontaneousBirthCfg] = None
    transient_population_pulse: Optional[TransientPopulationPulseCfg] = None

    def __post_init__(self):
        self.death_prob = float(self.death_prob)
        self.proliferation_prob = float(self.proliferation_prob)
        if isinstance(self.mutations, dict): self.mutations = TypeMutationsCfg(**self.mutations)
        if isinstance(self.sensing_noise, dict): self.sensing_noise = SensingNoiseCfg(**self.sensing_noise)
        if isinstance(self.spontaneous_births, dict): self.spontaneous_births = SpontaneousBirthCfg(**self.spontaneous_births)
        if isinstance(self.transient_population_pulse, dict):
            self.transient_population_pulse = TransientPopulationPulseCfg(**self.transient_population_pulse)

@dataclass
class PhysicsCfg:
    stationary: bool = False
    vmax: float = 60.0
    drag: float = 0.1
    cell_radius: Optional[float] = None
    # Legacy constructor alias. Runtime uses experiment.time.step_duration.
    dt: Optional[float] = None
    # False disables both directions of cell contact forces, preserving sensing.
    contact_forces: bool = True

    def __post_init__(self):
        self.stationary = bool(self.stationary)
        self.contact_forces = bool(self.contact_forces)
        self.vmax = float(self.vmax)
        self.drag = float(self.drag)
        if self.cell_radius is not None:
            self.cell_radius = float(self.cell_radius)
        if self.dt is not None:
            self.dt = float(self.dt)


@dataclass
class ExperimentTimeCfg:
    step_duration: float = 1.0
    step_unit: Literal["second", "minute", "hour", "day"] = "hour"

    def __post_init__(self):
        self.step_duration = float(self.step_duration)
        self.step_unit = str(self.step_unit)


@dataclass
class BiophysicalConstraintCfg:
    scope: Literal["global", "type"] = "type"
    type: Optional[str] = None
    category: Literal["production", "decay", "secreted_flux", "endocytosis", "velocity", "cell_radius"] = "production"
    value: float = 0.0
    unit: str = ""

    def __post_init__(self):
        self.scope = str(self.scope)
        self.type = None if self.type is None else str(self.type)
        self.category = str(self.category)
        self.value = float(self.value)
        self.unit = str(self.unit)


@dataclass
class MachineryGroupCfg:
    enabled: bool = False
    capacity: Optional[float] = None
    per_type_capacity: Dict[str, float] = field(default_factory=dict)
    sharpness: float = 4.0
    interference_strength: float = 0.0
    channels: Optional[List[str]] = None

    def __post_init__(self):
        self.enabled = bool(self.enabled)
        if self.capacity is not None:
            self.capacity = float(self.capacity)
        if isinstance(self.per_type_capacity, dict):
            self.per_type_capacity = {
                str(k): float(v)
                for k, v in self.per_type_capacity.items()
            }
        self.sharpness = float(self.sharpness)
        self.interference_strength = float(self.interference_strength)
        if self.channels is not None:
            self.channels = [str(channel) for channel in self.channels]


@dataclass
class ProductionMachineryCfg(MachineryGroupCfg):
    pass


@dataclass
class MachineryStressCfg:
    family: Literal["surface", "secreted"] = "surface"
    channel: str = ""
    release_rate: float = 0.0
    field: Optional[str] = None

    def __post_init__(self):
        self.family = str(self.family)
        self.channel = str(self.channel)
        self.release_rate = float(self.release_rate)
        if self.field is not None:
            self.field = str(self.field)


@dataclass
class MachineryCfg:
    production: Union[ProductionMachineryCfg, Dict[str, Any]] = field(default_factory=ProductionMachineryCfg)
    secretion: Union[MachineryGroupCfg, Dict[str, Any]] = field(default_factory=MachineryGroupCfg)
    endocytosis: Union[MachineryGroupCfg, Dict[str, Any]] = field(default_factory=MachineryGroupCfg)
    stress: Dict[str, MachineryStressCfg] = field(default_factory=dict)

    def __post_init__(self):
        if isinstance(self.production, dict):
            self.production = ProductionMachineryCfg(**self.production)
        if isinstance(self.secretion, dict):
            self.secretion = MachineryGroupCfg(**self.secretion)
        if isinstance(self.endocytosis, dict):
            self.endocytosis = MachineryGroupCfg(**self.endocytosis)
        if isinstance(self.stress, dict):
            self.stress = {
                str(k): v if isinstance(v, MachineryStressCfg) else MachineryStressCfg(**v)
                for k, v in self.stress.items()
            }


@dataclass
class SurfaceMechanicsCfg:
    """Surface-channel affinities that modulate contact mechanics."""
    enabled: bool = False
    molecules: List[str] = field(default_factory=list)
    adhesion_affinity: Dict[str, Any] = field(default_factory=dict)
    repulsion_affinity: Dict[str, Any] = field(default_factory=dict)
    adhesion_scale: float = 1.0
    repulsion_scale: float = 1.0
    max_pair_strength: Optional[float] = None

    def __post_init__(self):
        self.enabled = bool(self.enabled)
        self.molecules = [str(name) for name in self.molecules]
        if isinstance(self.adhesion_affinity, dict):
            self.adhesion_affinity = {
                str(k): v
                for k, v in self.adhesion_affinity.items()
            }
        if isinstance(self.repulsion_affinity, dict):
            self.repulsion_affinity = {
                str(k): v
                for k, v in self.repulsion_affinity.items()
            }
        self.adhesion_scale = float(self.adhesion_scale)
        self.repulsion_scale = float(self.repulsion_scale)
        if self.max_pair_strength is not None:
            self.max_pair_strength = float(self.max_pair_strength)


@dataclass
class BiophysicsCfg:
    constraints: List[BiophysicalConstraintCfg] = field(default_factory=list)
    machinery: MachineryCfg = field(default_factory=MachineryCfg)
    adhesion_pad: float = 0.0
    k_repulsion: float = 1.0
    k_adhesion: float = 0.0
    surface_mechanics: SurfaceMechanicsCfg = field(default_factory=SurfaceMechanicsCfg)

    def __post_init__(self):
        if isinstance(self.constraints, list):
            self.constraints = [
                c if isinstance(c, BiophysicalConstraintCfg) else BiophysicalConstraintCfg(**c)
                for c in self.constraints
            ]
        if isinstance(self.machinery, dict):
            self.machinery = MachineryCfg(**self.machinery)
        if isinstance(self.surface_mechanics, dict):
            self.surface_mechanics = SurfaceMechanicsCfg(**self.surface_mechanics)
        self.adhesion_pad = float(self.adhesion_pad)
        self.k_repulsion = float(self.k_repulsion)
        self.k_adhesion = float(self.k_adhesion)

@dataclass
class InitialPlacementRegionCfg:
    mode: Literal["uniform", "box", "point", "annulus"] = "uniform"
    min: Optional[List[float]] = None
    max: Optional[List[float]] = None
    point: Optional[List[float]] = None
    center: Optional[List[float]] = None
    radius_min: Optional[float] = None
    radius_max: Optional[float] = None
    spacing: Literal["random", "equal", "hex"] = "random"
    fraction: Optional[float] = None

    def __post_init__(self):
        self.mode = str(self.mode)
        self.spacing = str(self.spacing)
        if self.min is not None:
            self.min = [float(v) for v in self.min]
        if self.max is not None:
            self.max = [float(v) for v in self.max]
        if self.point is not None:
            self.point = [float(v) for v in self.point]
        if self.center is not None:
            self.center = [float(v) for v in self.center]
        if self.radius_min is not None:
            self.radius_min = float(self.radius_min)
        if self.radius_max is not None:
            self.radius_max = float(self.radius_max)
        if self.fraction is not None:
            self.fraction = float(self.fraction)


@dataclass
class InitialPlacementCfg(InitialPlacementRegionCfg):
    placements: Optional[List[InitialPlacementRegionCfg]] = None

    def __post_init__(self):
        super().__post_init__()
        if self.placements is not None:
            self.placements = [
                p if isinstance(p, InitialPlacementRegionCfg) else InitialPlacementRegionCfg(**p)
                for p in self.placements
            ]

@dataclass
class AgentTypeCfg:
    name: str
    max_agents: int
    trainable: bool = True
    init_params_path: Optional[str] = None
    init_params_type: Optional[str] = None
    init_count: Optional[int] = None
    min_initial: Optional[int] = None
    max_initial: Optional[int] = None
    initial_placement: InitialPlacementCfg = field(default_factory=InitialPlacementCfg)
    physics: PhysicsCfg = field(default_factory=PhysicsCfg)
    biochem: BiochemChannelsCfg = field(default_factory=BiochemChannelsCfg)
    contact: ContactCfg = field(default_factory=ContactCfg)
    observables: ObservablesCfg = field(default_factory=ObservablesCfg)
    actions: ActionsCfg = field(default_factory=ActionsCfg)
    susceptibility: SusceptibilityCfg = field(default_factory=SusceptibilityCfg)
    perturbations: TypePerturbationsCfg = field(default_factory=TypePerturbationsCfg)
    static_actions: StaticActionsCfg = field(default_factory=StaticActionsCfg)
    policy: Dict[str, Any] = field(default_factory=dict)
    def __post_init__(self):
        if isinstance(self.physics, dict): self.physics = PhysicsCfg(**self.physics)
        if isinstance(self.initial_placement, dict): self.initial_placement = InitialPlacementCfg(**self.initial_placement)
        if isinstance(self.biochem, dict): self.biochem = BiochemChannelsCfg(**self.biochem)
        if isinstance(self.contact, dict): self.contact = ContactCfg(**self.contact)
        if isinstance(self.observables, dict): self.observables = ObservablesCfg(**self.observables)
        if isinstance(self.actions, dict): self.actions = ActionsCfg(**self.actions)
        if isinstance(self.susceptibility, dict): self.susceptibility = SusceptibilityCfg(**self.susceptibility)
        if isinstance(self.perturbations, dict): self.perturbations = TypePerturbationsCfg(**self.perturbations)
        if isinstance(self.static_actions, dict): self.static_actions = StaticActionsCfg(**self.static_actions)

@dataclass
class WorldFieldCfg:
    """A concentration-valued extracellular field.

    ``diffusion`` is expressed in squared world units per configured world
    time unit. The environment derives the grid-index solver coefficient from
    the physical voxel length. ``decay`` is inverse configured world time.
    """

    diffusion: float = 0.0
    decay: float = 0.0
    init: Literal["zero","one","random","proportional"] = "zero"
    init_min: Optional[float] = None
    init_max: Optional[float] = None
    init_integer: bool = False
    environment_noise: Optional[RelativeGaussianNoiseCfg] = None
    spatial_noise: Optional[SpatialGaussianNoiseCfg] = None

    def __post_init__(self):
        self.diffusion = float(self.diffusion)
        self.decay = float(self.decay)
        if self.init_min is not None:
            self.init_min = float(self.init_min)
        if self.init_max is not None:
            self.init_max = float(self.init_max)
        self.init_integer = bool(self.init_integer)
        if isinstance(self.environment_noise, dict):
            self.environment_noise = RelativeGaussianNoiseCfg(**self.environment_noise)
        if isinstance(self.spatial_noise, dict):
            self.spatial_noise = SpatialGaussianNoiseCfg(**self.spatial_noise)


@dataclass
class WorldFieldPerturbationCfg:
    """Scheduled multiplicative perturbation applied to configured world fields."""

    enabled: bool = False
    interval_steps: IntRangeCfg = field(default_factory=IntRangeCfg)
    field_scales: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self):
        self.enabled = bool(self.enabled)
        if isinstance(self.interval_steps, dict):
            self.interval_steps = IntRangeCfg(**self.interval_steps)
        self.field_scales = {str(name): float(scale) for name, scale in dict(self.field_scales).items()}


@dataclass
class WorldFieldSolverCfg:
    """Numerical integration policy for physical world-field transport."""

    method: Literal["explicit", "spectral_wrap", "implicit_lod", "spectral_neumann"] = "explicit"
    substep_duration: Optional[float] = None
    substep_unit: Literal["second", "minute", "hour", "day"] = "hour"

    def __post_init__(self):
        self.method = str(self.method).strip()
        if self.substep_duration is not None:
            self.substep_duration = float(self.substep_duration)
        self.substep_unit = str(self.substep_unit).strip()


@dataclass
class WorldCfg:
    """World geometry.

    Two-dimensional worlds require equal physical field-voxel lengths along
    both axes: ``size[0] / grid[0] == size[1] / grid[1]``.
    """

    dim: int = 2
    size: List[float] = field(default_factory=lambda: [128.0, 128.0])
    boundary: Literal["wrap","reflect","clamp"] = "wrap"
    grid: List[int] = field(default_factory=lambda: [128,128])
    fields: Dict[str, WorldFieldCfg] = field(default_factory=dict)
    field_perturbation: Optional[WorldFieldPerturbationCfg] = None
    field_solver: WorldFieldSolverCfg = field(default_factory=WorldFieldSolverCfg)
    symmetry: Optional[Literal["all","x","y"]] = None

    def __post_init__(self):
        if self.symmetry is not None:
            symmetry = str(self.symmetry).strip().lower()
            self.symmetry = symmetry or None
        if isinstance(self.fields, dict):
            self.fields = {k: (v if isinstance(v, WorldFieldCfg) else WorldFieldCfg(**v))
                           for k, v in self.fields.items()}
        if isinstance(self.field_perturbation, dict):
            self.field_perturbation = WorldFieldPerturbationCfg(**self.field_perturbation)
        if isinstance(self.field_solver, dict):
            self.field_solver = WorldFieldSolverCfg(**self.field_solver)


@dataclass
class ExogenousFunctionCfg:
    """Config for a single exogenous field function."""
    name: str = ""
    input_fields: List[str] = field(default_factory=list)
    output_field: str = ""
    output_fields: Optional[List[str]] = None
    mode: Literal["set","add"] = "set"
    surface_ligands: List[str] = field(default_factory=list)
    params: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.input_fields = [str(name) for name in self.input_fields]
        self.output_field = str(self.output_field)
        if self.output_fields is not None:
            self.output_fields = [str(name) for name in self.output_fields]
        self.surface_ligands = [str(name) for name in self.surface_ligands]
        self.params = dict(self.params)

@dataclass
class ExogenousSurfaceDensityCfg:
    """Controls surface-ligand pseudo-field computation."""
    enabled: bool = True
    include_self: bool = True
    gaussian_sigma_scale: float = 0.5
    normalize_kernel: bool = True
    normalize_by_occupancy: bool = False

@dataclass
class ExogenousCfg:
    # Installed providers are opt-in so task packages cannot alter an
    # environment merely by being present in the Python environment.
    providers: List[str] = field(default_factory=list)
    functions: List[ExogenousFunctionCfg] = field(default_factory=list)
    surface_density: ExogenousSurfaceDensityCfg = field(default_factory=ExogenousSurfaceDensityCfg)
    def __post_init__(self):
        self.providers = [str(name) for name in self.providers]
        if isinstance(self.functions, list):
            self.functions = [
                (f if isinstance(f, ExogenousFunctionCfg) else ExogenousFunctionCfg(**f))
                for f in self.functions
            ]
        if isinstance(self.surface_density, dict):
            self.surface_density = ExogenousSurfaceDensityCfg(**self.surface_density)

@dataclass
class CombinedRewardComponentCfg:
    term: str = ""
    types: List[str] = field(default_factory=list)

    def __post_init__(self):
        if isinstance(self.types, str):
            self.types = [self.types]

@dataclass
class RewardsTermCfg:
    # ``kind`` selects a registered implementation while the mapping key stays
    # the stable term instance/logging identifier.  Both are optional so every
    # historical flattened reward configuration remains valid.
    kind: Optional[str] = None
    params: Any = field(default_factory=dict)
    weight: float = 1.0
    weight_seasonal: Optional[float] = None
    weight_mean: Optional[float] = None
    weight_residual: Optional[float] = None
    weight_variance_excess: Optional[float] = None
    weight_mass_residual: Optional[float] = None
    weight_roughness: Optional[float] = None
    variance_excess_start_days: Optional[float] = None
    seasonal_penalty_fields: Optional[List[str]] = None
    variance_excess_fields: Optional[List[str]] = None
    roughness_fields: Optional[List[str]] = None
    baseline: Optional[Union[str, float]] = None
    weight_schedule: Optional["RewardWeightScheduleCfg"] = None
    burn_in_steps: Optional[int] = None
    scope: Optional[str] = None  # "individual" (default) or "global"
    field: Optional[str] = None
    field_aggregation: Optional[Literal["full"]] = None
    radius: Optional[float] = None
    same_radius: Optional[float] = None
    different_radius: Optional[float] = None
    heterotypic_weight: Optional[float] = None
    heterotypic_weight_schedule: Optional["RewardWeightScheduleCfg"] = None
    compatible_pairs: Optional[List[List[str]]] = None
    allow_unpaired_types: bool = False
    source_types: Optional[List[str]] = None
    numerator_types: Optional[List[str]] = None
    denominator_types: Optional[List[str]] = None
    include_self: Optional[bool] = True
    kernel: Optional[Literal["gaussian"]] = None
    predator_type: Optional[str] = None
    prey_type: Optional[str] = None
    target_type: Optional[str] = None
    periodic: Optional[bool] = None
    boundary_condition: Optional[Literal["min", "max", "either"]] = None
    threshold: Optional[float] = None
    surface: Optional[str] = None
    types: Optional[List[str]] = None
    target: Optional[Union[float, Dict[str, float]]] = None
    objective: Optional[Literal["steady", "divergent", "convergent"]] = None
    pair_targets: Optional[Dict[str, float]] = None
    capacity: Optional[float] = None
    species: Optional[
        Union[
            str,
            List[str],
            Dict[str, Union[str, List[str]]],
        ]
    ] = None
    species_group: Optional[Union[str, Dict[str, str]]] = None
    sensitivity: Optional[Union[float, Dict[str, float]]] = None
    permissivity: Optional[Union[float, Dict[str, float]]] = None
    window: Optional[int] = None
    embedding_dim: Optional[int] = None
    delay: Optional[int] = None
    prediction_horizon: Optional[int] = None
    theiler_window: Optional[int] = None
    top_k: Optional[int] = None
    normalization: Optional[Literal["none", "total_live"]] = None
    lambda_clip: Optional[float] = None
    eps: Optional[float] = None
    beta: Optional[Union[float, Dict[str, float]]] = None
    birth_cost: Optional[Union[float, Dict[str, float]]] = None
    state_a: Optional[Dict[str, Any]] = None
    state_b: Optional[Dict[str, Any]] = None
    terms: Optional[List[CombinedRewardComponentCfg]] = None
    
    def __post_init__(self):
        if self.kind is not None:
            self.kind = str(self.kind)
        if self.params is None:
            self.params = {}
        if isinstance(self.source_types, str):
            self.source_types = [self.source_types]
        if isinstance(self.numerator_types, str):
            self.numerator_types = [self.numerator_types]
        if isinstance(self.denominator_types, str):
            self.denominator_types = [self.denominator_types]
        if isinstance(self.seasonal_penalty_fields, str):
            self.seasonal_penalty_fields = [self.seasonal_penalty_fields]
        if isinstance(self.variance_excess_fields, str):
            self.variance_excess_fields = [self.variance_excess_fields]
        if isinstance(self.roughness_fields, str):
            self.roughness_fields = [self.roughness_fields]
        if self.compatible_pairs is not None:
            self.compatible_pairs = [
                [str(item) for item in pair]
                for pair in self.compatible_pairs
            ]
        if isinstance(self.weight_schedule, dict):
            self.weight_schedule = RewardWeightScheduleCfg(**self.weight_schedule)
        if isinstance(self.heterotypic_weight_schedule, dict):
            self.heterotypic_weight_schedule = RewardWeightScheduleCfg(**self.heterotypic_weight_schedule)
        if self.burn_in_steps is not None:
            self.burn_in_steps = int(self.burn_in_steps)
        if isinstance(self.pair_targets, dict):
            self.pair_targets = {
                str(k): float(v)
                for k, v in self.pair_targets.items()
            }
        for attr in ("window", "embedding_dim", "delay", "prediction_horizon", "theiler_window", "top_k"):
            value = getattr(self, attr)
            if value is not None:
                setattr(self, attr, int(value))
        if self.lambda_clip is not None:
            self.lambda_clip = float(self.lambda_clip)
        if self.eps is not None:
            self.eps = float(self.eps)
        if self.periodic is not None:
            self.periodic = bool(self.periodic)
        self.allow_unpaired_types = bool(self.allow_unpaired_types)
        if isinstance(self.terms, list):
            components: List[CombinedRewardComponentCfg] = []
            for entry in self.terms:
                if isinstance(entry, CombinedRewardComponentCfg):
                    components.append(entry)
                elif isinstance(entry, str):
                    components.append(CombinedRewardComponentCfg(term=entry))
                elif isinstance(entry, dict):
                    if "term" not in entry and "name" in entry:
                        entry = dict(entry)
                        entry["term"] = entry.pop("name")
                    components.append(CombinedRewardComponentCfg(**entry))
                else:
                    raise ValueError(
                        "combined_rewards terms entries must be strings or mappings with 'term' and 'types'"
                    )
            self.terms = components


@dataclass
class RewardWeightScheduleCfg:
    enabled: bool = False
    kind: Literal["linear", "cosine", "sigmoid"] = "linear"
    start: Optional[float] = None
    end: Optional[float] = None
    steps: Optional[int] = None
    midpoint: float = 0.5
    steepness: float = 3.0

    def __post_init__(self):
        if self.start is not None:
            self.start = float(self.start)
        if self.end is not None:
            self.end = float(self.end)
        if self.steps is not None:
            self.steps = int(self.steps)
        self.midpoint = float(self.midpoint)
        self.steepness = float(self.steepness)
        if self.midpoint < 0.0 or self.midpoint > 1.0:
            raise ValueError(f"reward weight schedule midpoint must lie in [0, 1], got {self.midpoint!r}")
        if self.steepness <= 0.0:
            raise ValueError(f"reward weight schedule steepness must be > 0, got {self.steepness!r}")

@dataclass
class RewardsCfg:
    terms: Dict[str, RewardsTermCfg] = field(default_factory=dict)
    burn_in_steps: int = 0
    providers: List[str] = field(default_factory=list)
    def __post_init__(self):
        if isinstance(self.providers, str):
            self.providers = [self.providers]
        self.providers = [str(provider) for provider in self.providers]
        if isinstance(self.terms, dict):
            self.terms = {k: (v if isinstance(v, RewardsTermCfg) else RewardsTermCfg(**v))
                          for k, v in self.terms.items()}

@dataclass
class ExperimentCfg:
    schema_version: int = 2
    time: ExperimentTimeCfg = field(default_factory=ExperimentTimeCfg)
    biophysics: BiophysicsCfg = field(default_factory=BiophysicsCfg)
    world: WorldCfg = field(default_factory=WorldCfg)
    types: Dict[str, AgentTypeCfg] = field(default_factory=dict)
    rewards: RewardsCfg = field(default_factory=RewardsCfg)
    exogenous: ExogenousCfg = field(default_factory=ExogenousCfg)
    def __post_init__(self):
        self.schema_version = int(self.schema_version)
        if isinstance(self.time, dict): self.time = ExperimentTimeCfg(**self.time)
        if isinstance(self.biophysics, dict): self.biophysics = BiophysicsCfg(**self.biophysics)
        if isinstance(self.world, dict): self.world = WorldCfg(**self.world)
        if isinstance(self.rewards, dict): self.rewards = RewardsCfg(**self.rewards)
        if isinstance(self.exogenous, dict): self.exogenous = ExogenousCfg(**self.exogenous)
        if isinstance(self.types, dict):
            self.types = {k: (v if isinstance(v, AgentTypeCfg) else AgentTypeCfg(**v))
                          for k, v in self.types.items()}
