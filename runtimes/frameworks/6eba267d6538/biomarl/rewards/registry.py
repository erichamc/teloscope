# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Public reward-extension contracts and the immutable built-in registry.

The registry is deliberately ordinary Python state.  It is resolved before an
environment is traced and is then captured by the environment as static
structure; registry values are never JAX pytrees or process-global mutation.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, is_dataclass
import hashlib
from importlib import metadata as importlib_metadata
import inspect
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any

from .terms.agent_reward import AGENT_TERM_HANDLERS, AGENT_TERM_PREFIX_HANDLERS
from .terms.common import term_scope
from .terms.global_reward import GLOBAL_TERM_HANDLERS, GLOBAL_TERM_PREFIX_HANDLERS


REWARD_PROVIDER_ENTRY_POINT_GROUP = "biomarl.reward_providers"
REWARD_PROVIDER_API_VERSION = 1
ALLOWED_REWARD_SCOPES = frozenset({"individual", "global"})

REWARD_SIGNAL_FIELD_VALUES = "field_values"
REWARD_SIGNAL_GRADIENTS = "gradients"
REWARD_SIGNAL_CONTACT_COUNTS = "contact_counts"
REWARD_SIGNAL_PREVIOUS_NEIGHBORS = "previous_neighbors"
REWARD_SIGNAL_POPULATION_FRACTIONS = "population_fractions"
REWARD_SIGNAL_VOCABULARY = frozenset(
    {
        REWARD_SIGNAL_FIELD_VALUES,
        REWARD_SIGNAL_GRADIENTS,
        REWARD_SIGNAL_CONTACT_COUNTS,
        REWARD_SIGNAL_PREVIOUS_NEIGHBORS,
        REWARD_SIGNAL_POPULATION_FRACTIONS,
    }
)

RewardValidator = Callable[[Any, str, Any, Any], None]
SignalRequirementResolver = Callable[[Any], Iterable[str]]
MinimumHorizonResolver = Callable[[Any, Any], int]


@dataclass(frozen=True)
class RewardDefinition:
    """One reward implementation and all metadata needed to execute it safely."""

    kind: str
    provider: str
    provider_api_version: int = REWARD_PROVIDER_API_VERSION
    supported_scopes: frozenset[str] = field(default_factory=frozenset)
    individual_handler: Callable[..., Any] | None = None
    global_handler: Callable[..., Any] | None = None
    episode_builder: Callable[..., Any] | None = None
    validator: RewardValidator | None = None
    signal_requirements: frozenset[str] | SignalRequirementResolver = field(
        default_factory=frozenset
    )
    minimum_horizon: int | MinimumHorizonResolver | None = None
    parameter_type: type[Any] | Callable[..., Any] | None = None
    aliases: tuple[str, ...] = ()
    semantic_version: str = "1"

    def __post_init__(self) -> None:
        object.__setattr__(self, "supported_scopes", frozenset(self.supported_scopes))
        object.__setattr__(self, "aliases", tuple(str(alias) for alias in self.aliases))
        if not callable(self.signal_requirements):
            object.__setattr__(
                self,
                "signal_requirements",
                frozenset(str(item) for item in self.signal_requirements),
            )
        if not self.kind or "." not in self.kind:
            raise ValueError(
                f"Reward kind '{self.kind}' must be namespaced (for example 'provider.name')"
            )
        if not self.provider:
            raise ValueError(f"Reward kind '{self.kind}' must declare a provider")
        if int(self.provider_api_version) != REWARD_PROVIDER_API_VERSION:
            raise ValueError(
                f"Reward kind '{self.kind}' uses provider API {self.provider_api_version}; "
                f"BioMARL supports API {REWARD_PROVIDER_API_VERSION}"
            )
        unsupported = set(self.supported_scopes) - ALLOWED_REWARD_SCOPES
        if unsupported:
            raise ValueError(
                f"Reward kind '{self.kind}' declares unsupported scopes {sorted(unsupported)}"
            )
        if "individual" in self.supported_scopes and self.individual_handler is None:
            raise ValueError(
                f"Reward kind '{self.kind}' supports individual scope but has no handler"
            )
        if "global" in self.supported_scopes and self.global_handler is None:
            raise ValueError(f"Reward kind '{self.kind}' supports global scope but has no handler")
        if self.minimum_horizon is not None and not callable(self.minimum_horizon):
            if int(self.minimum_horizon) < 1:
                raise ValueError(
                    f"Reward kind '{self.kind}' minimum_horizon must be positive"
                )
        requirements = self.signal_requirements
        if not callable(requirements):
            unknown = set(requirements) - REWARD_SIGNAL_VOCABULARY
            if unknown:
                raise ValueError(
                    f"Reward kind '{self.kind}' declares unknown signal requirements "
                    f"{sorted(unknown)}"
                )

    def requirements_for(self, term: Any) -> frozenset[str]:
        requirements = self.signal_requirements
        resolved = requirements(term) if callable(requirements) else requirements
        result = frozenset(str(item) for item in resolved)
        unknown = result - REWARD_SIGNAL_VOCABULARY
        if unknown:
            raise ValueError(
                f"Reward kind '{self.kind}' resolved unknown signal requirements "
                f"{sorted(unknown)}"
            )
        return result

    def minimum_horizon_for(self, experiment: Any, term: Any) -> int | None:
        """Return provider-declared fixed-horizon history required by ``term``."""
        requirement = self.minimum_horizon
        if requirement is None:
            return None
        resolved = requirement(experiment, term) if callable(requirement) else requirement
        result = int(resolved)
        if result < 1:
            raise ValueError(
                f"Reward kind '{self.kind}' declared invalid minimum horizon {result}"
            )
        return result


@dataclass(frozen=True)
class RewardProvider:
    """Value returned by an installed or programmatic reward provider factory."""

    name: str
    definitions: tuple[RewardDefinition, ...]
    api_version: int = REWARD_PROVIDER_API_VERSION
    version: str | None = None
    config_base: str | None = None
    asset_resolver: Callable[[str], Any] | None = None
    capabilities: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "definitions", tuple(self.definitions))
        object.__setattr__(self, "capabilities", tuple(sorted(set(self.capabilities))))
        if int(self.api_version) != REWARD_PROVIDER_API_VERSION:
            raise ValueError(
                f"Reward provider '{self.name}' uses API {self.api_version}; "
                f"BioMARL supports API {REWARD_PROVIDER_API_VERSION}"
            )
        for definition in self.definitions:
            if definition.provider != self.name:
                raise ValueError(
                    f"Reward provider '{self.name}' returned kind '{definition.kind}' owned by "
                    f"provider '{definition.provider}'"
                )


def reward_provider_provenance(provider: RewardProvider) -> dict[str, Any]:
    """Return a deterministic implementation identity without importing other providers."""
    objects: list[Any] = []
    for definition in provider.definitions:
        objects.extend(
            (
                definition.individual_handler,
                definition.global_handler,
                definition.episode_builder,
                definition.validator,
                definition.parameter_type,
                definition.minimum_horizon,
            )
        )
    if provider.asset_resolver is not None:
        objects.append(provider.asset_resolver)

    source_files: dict[str, str] = {}
    for value in objects:
        if value is None:
            continue
        try:
            source = inspect.getsourcefile(value) or inspect.getfile(value)
        except (TypeError, OSError):
            continue
        path = Path(source).resolve()
        if not path.is_file():
            continue
        source_files[f"{getattr(value, '__module__', '')}:{path.name}"] = (
            f"sha256:{hashlib.sha256(path.read_bytes()).hexdigest()}"
        )

    semantic_versions = {
        definition.kind: str(definition.semantic_version)
        for definition in sorted(provider.definitions, key=lambda item: item.kind)
    }
    identity_document = {
        "name": provider.name,
        "api_version": int(provider.api_version),
        "version": provider.version,
        "capabilities": list(provider.capabilities),
        "reward_semantic_versions": semantic_versions,
        "source_files": dict(sorted(source_files.items())),
    }
    encoded = json.dumps(identity_document, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return {
        **identity_document,
        "implementation_digest": f"sha256:{hashlib.sha256(encoded).hexdigest()}",
    }


def _term_value(term: Any, name: str, default: Any = None) -> Any:
    if hasattr(term, name):
        return getattr(term, name)
    if isinstance(term, Mapping):
        return term.get(name, default)
    return default


def _coerce_provider(value: Any, *, expected_name: str | None = None) -> RewardProvider:
    if isinstance(value, RewardProvider):
        provider = value
    else:
        if callable(value):
            value = value()
        if isinstance(value, RewardProvider):
            provider = value
        else:
            definitions = tuple(value)
            if not definitions:
                raise ValueError("Reward provider returned no definitions")
            provider_names = {definition.provider for definition in definitions}
            if len(provider_names) != 1:
                raise ValueError(
                    "Reward provider definitions must all declare the same provider"
                )
            provider = RewardProvider(
                name=next(iter(provider_names)),
                definitions=definitions,
            )
    if expected_name is not None and provider.name != expected_name:
        raise ValueError(
            f"Reward provider entry point '{expected_name}' returned provider '{provider.name}'"
        )
    return provider


class RewardRegistry:
    """Immutable lookup of reward kinds, aliases, providers, and legacy prefixes."""

    __slots__ = (
        "_definitions",
        "_aliases",
        "_providers",
        "_legacy_individual_prefixes",
        "_legacy_global_prefixes",
    )

    def __init__(
        self,
        definitions: Iterable[RewardDefinition] = (),
        *,
        providers: Iterable[RewardProvider] = (),
        legacy_individual_prefixes: Mapping[str, str] | None = None,
        legacy_global_prefixes: Mapping[str, str] | None = None,
    ) -> None:
        definitions_by_kind: dict[str, RewardDefinition] = {}
        aliases: dict[str, str] = {}
        for definition in definitions:
            if definition.kind in definitions_by_kind or definition.kind in aliases:
                raise ValueError(f"Duplicate reward kind '{definition.kind}'")
            definitions_by_kind[definition.kind] = definition
            for alias in definition.aliases:
                if alias in aliases or alias in definitions_by_kind:
                    raise ValueError(f"Duplicate reward alias '{alias}'")
                aliases[alias] = definition.kind

        providers_by_name: dict[str, RewardProvider] = {}
        for provider in providers:
            if provider.name in providers_by_name:
                raise ValueError(f"Duplicate reward provider '{provider.name}'")
            providers_by_name[provider.name] = provider

        for definition in definitions_by_kind.values():
            if definition.provider not in providers_by_name:
                provider_defs = tuple(
                    item
                    for item in definitions_by_kind.values()
                    if item.provider == definition.provider
                )
                providers_by_name[definition.provider] = RewardProvider(
                    name=definition.provider,
                    definitions=provider_defs,
                )

        self._definitions = MappingProxyType(definitions_by_kind)
        self._aliases = MappingProxyType(aliases)
        self._providers = MappingProxyType(providers_by_name)
        self._legacy_individual_prefixes = tuple(
            sorted(
                (legacy_individual_prefixes or {}).items(),
                key=lambda item: (-len(item[0]), item[0]),
            )
        )
        self._legacy_global_prefixes = tuple(
            sorted(
                (legacy_global_prefixes or {}).items(),
                key=lambda item: (-len(item[0]), item[0]),
            )
        )

    @property
    def definitions(self) -> Mapping[str, RewardDefinition]:
        return self._definitions

    @property
    def providers(self) -> Mapping[str, RewardProvider]:
        return self._providers

    def kinds(self) -> tuple[str, ...]:
        return tuple(sorted(self._definitions))

    def provider_names(self) -> tuple[str, ...]:
        return tuple(sorted(self._providers))

    def has_provider(self, name: str) -> bool:
        return name in self._providers

    def _kind_from_identifier(self, identifier: str) -> str | None:
        if identifier in self._definitions:
            return identifier
        return self._aliases.get(identifier)

    def _legacy_kind(self, instance_name: str, scope: str | None) -> str | None:
        exact = self._kind_from_identifier(instance_name)
        if exact is not None:
            return exact
        prefixes: tuple[tuple[str, str], ...]
        if scope == "global":
            prefixes = self._legacy_global_prefixes
        elif scope == "individual":
            prefixes = self._legacy_individual_prefixes
        else:
            prefixes = self._legacy_individual_prefixes + self._legacy_global_prefixes
        for prefix, kind in prefixes:
            if instance_name.startswith(prefix):
                return kind
        return None

    def resolve(self, instance_name: str, term: Any = None) -> RewardDefinition:
        explicit_kind = _term_value(term, "kind") if term is not None else None
        scope = term_scope(term) if term is not None else None
        identifier = str(explicit_kind) if explicit_kind else str(instance_name)
        kind = (
            self._kind_from_identifier(identifier)
            if explicit_kind
            else self._legacy_kind(identifier, scope)
        )
        if kind is None:
            if explicit_kind:
                raise ValueError(
                    f"Unsupported reward kind '{explicit_kind}' for term '{instance_name}'"
                )
            raise ValueError(f"Unsupported reward term '{instance_name}'")
        return self._definitions[kind]

    def handler(self, instance_name: str, term: Any, scope: str) -> Callable[..., Any] | None:
        definition = self.resolve(instance_name, term)
        explicit_kind = bool(_term_value(term, "kind"))
        if not explicit_kind and instance_name not in self._aliases:
            prefix_map = (
                self._legacy_global_prefixes if scope == "global" else self._legacy_individual_prefixes
            )
            if instance_name not in self._definitions:
                matched = any(
                    instance_name.startswith(prefix) and kind == definition.kind
                    for prefix, kind in prefix_map
                )
                if not matched:
                    return None
        if scope not in definition.supported_scopes:
            return None
        return (
            definition.individual_handler
            if scope == "individual"
            else definition.global_handler
        )

    def resolve_scope(self, instance_name: str, term: Any, *, context: str | None = None) -> str:
        scope = term_scope(term)
        label = context or f"reward term '{instance_name}'"
        if scope is None:
            raise ValueError(f"{label} scope must be provided")
        if scope not in ALLOWED_REWARD_SCOPES:
            allowed = "', '".join(sorted(ALLOWED_REWARD_SCOPES))
            raise ValueError(f"{label} scope must be one of '{allowed}'")
        if self.handler(instance_name, term, scope) is None:
            definition = self.resolve(instance_name, term)
            supported = tuple(
                item
                for item in ("individual", "global")
                if self.handler(instance_name, term, item) is not None
            )
            supported_fmt = ", ".join(f"'{item}'" for item in supported)
            if not supported_fmt:
                supported_fmt = "none"
            raise ValueError(
                f"{label}='{scope}' is not supported; supported scopes: {supported_fmt}"
            )
        return scope

    def coerce_parameters(self, instance_name: str, term: Any) -> Any:
        definition = self.resolve(instance_name, term)
        raw_params = _term_value(term, "params", {}) or {}
        parameter_type = definition.parameter_type
        if parameter_type is None:
            if raw_params:
                if definition.provider != "biomarl" or not hasattr(
                    term, "__dataclass_fields__"
                ):
                    raise ValueError(
                        f"Reward kind '{definition.kind}' does not accept a params mapping"
                    )
                if not isinstance(raw_params, Mapping):
                    raise ValueError(
                        f"rewards.terms.{instance_name}.params must be a mapping for kind "
                        f"'{definition.kind}'"
                    )
                reserved = {"kind", "params", "scope", "weight", "weight_schedule"}
                unknown = sorted(
                    str(key)
                    for key in raw_params
                    if key not in term.__dataclass_fields__ or key in reserved
                )
                if unknown:
                    raise ValueError(
                        f"Invalid params for reward term '{instance_name}' "
                        f"({definition.kind}): unknown or reserved fields {unknown}"
                    )
                for key, value in raw_params.items():
                    setattr(term, str(key), value)
                # Re-run the schema's existing coercions so new params follow
                # the same handler inputs as historical flattened fields.
                post_init = getattr(term, "__post_init__", None)
                if callable(post_init):
                    post_init()
            return raw_params
        if isinstance(parameter_type, type) and isinstance(raw_params, parameter_type):
            return raw_params
        if not isinstance(raw_params, Mapping):
            raise ValueError(
                f"rewards.terms.{instance_name}.params must be a mapping for kind "
                f"'{definition.kind}'"
            )
        try:
            return parameter_type(**dict(raw_params))
        except TypeError as exc:
            raise ValueError(
                f"Invalid params for reward term '{instance_name}' ({definition.kind}): {exc}"
            ) from exc

    def validate_term(self, experiment: Any, instance_name: str, term: Any) -> Any:
        definition = self.resolve(instance_name, term)
        params = self.coerce_parameters(instance_name, term)
        if hasattr(term, "params"):
            setattr(term, "params", params)
        if definition.validator is not None:
            definition.validator(experiment, instance_name, term, params)
        return params

    def signal_requirements(self, instance_name: str, term: Any) -> frozenset[str]:
        return self.resolve(instance_name, term).requirements_for(term)

    def extend(self, provider_or_definitions: RewardProvider | Iterable[RewardDefinition]) -> "RewardRegistry":
        provider = _coerce_provider(provider_or_definitions)
        if provider.name in self._providers:
            raise ValueError(f"Duplicate reward provider '{provider.name}'")
        definitions = tuple(self._definitions.values()) + provider.definitions
        providers = tuple(self._providers.values()) + (provider,)
        return RewardRegistry(
            definitions,
            providers=providers,
            legacy_individual_prefixes=dict(self._legacy_individual_prefixes),
            legacy_global_prefixes=dict(self._legacy_global_prefixes),
        )


def available_reward_providers() -> tuple[str, ...]:
    """List installed provider names without importing their packages."""
    entry_points = importlib_metadata.entry_points()
    selected = entry_points.select(group=REWARD_PROVIDER_ENTRY_POINT_GROUP)
    return tuple(sorted({entry_point.name for entry_point in selected}))


def load_reward_provider(name: str) -> RewardProvider:
    """Import exactly one explicitly requested installed reward provider."""
    entry_points = importlib_metadata.entry_points()
    matches = [
        entry_point
        for entry_point in entry_points.select(group=REWARD_PROVIDER_ENTRY_POINT_GROUP)
        if entry_point.name == name
    ]
    if not matches:
        available = available_reward_providers()
        suffix = f" Available providers: {', '.join(available)}" if available else ""
        raise ValueError(
            f"Reward provider '{name}' is not installed. Install the package that "
            f"publishes the '{name}' entry point or pass its registry programmatically."
            f"{suffix}"
        )
    if len(matches) > 1:
        raise ValueError(f"Multiple installed reward providers publish the name '{name}'")
    return _coerce_provider(matches[0].load(), expected_name=name)


def resolve_reward_registry(
    rewards_cfg: Any = None,
    *,
    reward_registry: RewardRegistry | None = None,
) -> RewardRegistry:
    """Return a registry containing only the providers explicitly requested by config."""
    registry = reward_registry or builtin_reward_registry
    requested = _term_value(rewards_cfg, "providers", ()) or ()
    for provider_name in requested:
        provider_name = str(provider_name)
        if provider_name == "biomarl" or registry.has_provider(provider_name):
            continue
        registry = registry.extend(load_reward_provider(provider_name))
    return registry


def _field_signal_requirements(term: Any) -> frozenset[str]:
    if _term_value(term, "field_aggregation") == "full":
        return frozenset()
    return frozenset({REWARD_SIGNAL_FIELD_VALUES})


def _builtin_signal_requirements(name: str) -> frozenset[str] | SignalRequirementResolver:
    if name in {"field", "field_exponential"}:
        return _field_signal_requirements
    if name == "chemotaxis":
        return frozenset({REWARD_SIGNAL_GRADIENTS})
    if name == "quorum":
        return frozenset({REWARD_SIGNAL_CONTACT_COUNTS})
    if name in {
        "global_ratio",
        "neighbor_damage_penalty",
        "neighbor_elimination_credit",
        "neighbor_state_ratio",
    }:
        return frozenset({REWARD_SIGNAL_PREVIOUS_NEIGHBORS})
    return frozenset()


def _build_builtin_reward_registry() -> RewardRegistry:
    from .episode import EPISODE_MINIMUM_HORIZONS, EPISODE_REWARD_BUILDERS

    exact_names = sorted(set(AGENT_TERM_HANDLERS) | set(GLOBAL_TERM_HANDLERS))
    definitions: list[RewardDefinition] = []
    for name in exact_names:
        individual_handler = AGENT_TERM_HANDLERS.get(name)
        global_handler = GLOBAL_TERM_HANDLERS.get(name)
        scopes = frozenset(
            scope
            for scope, handler in (
                ("individual", individual_handler),
                ("global", global_handler),
            )
            if handler is not None
        )
        definitions.append(
            RewardDefinition(
                kind=f"biomarl.{name}",
                provider="biomarl",
                supported_scopes=scopes,
                individual_handler=individual_handler,
                global_handler=global_handler,
                episode_builder=EPISODE_REWARD_BUILDERS.get(name),
                minimum_horizon=EPISODE_MINIMUM_HORIZONS.get(name),
                signal_requirements=_builtin_signal_requirements(name),
                aliases=(name,),
            )
        )

    definitions.append(
        RewardDefinition(
            kind="biomarl.combined_rewards",
            provider="biomarl",
            supported_scopes=frozenset({"individual"}),
            individual_handler=lambda *_args, **_kwargs: None,
            aliases=("combined_rewards",),
        )
    )

    prefix_only = {
        "efflux": AGENT_TERM_PREFIX_HANDLERS["efflux"],
        "field": AGENT_TERM_PREFIX_HANDLERS["field"],
    }
    for name, handler in prefix_only.items():
        definitions.append(
            RewardDefinition(
                kind=f"biomarl.{name}",
                provider="biomarl",
                supported_scopes=frozenset({"individual"}),
                individual_handler=handler,
                signal_requirements=_builtin_signal_requirements(name),
            )
        )

    individual_prefixes: dict[str, str] = {}
    for prefix, handler in AGENT_TERM_PREFIX_HANDLERS.items():
        matching_name = next(
            (
                name
                for name, exact_handler in AGENT_TERM_HANDLERS.items()
                if exact_handler is handler and prefix.startswith(f"{name}_")
            ),
            prefix.rstrip("_"),
        )
        individual_prefixes[prefix] = f"biomarl.{matching_name}"

    global_prefixes: dict[str, str] = {}
    for prefix, handler in GLOBAL_TERM_PREFIX_HANDLERS.items():
        matching_name = next(
            (
                name
                for name, exact_handler in GLOBAL_TERM_HANDLERS.items()
                if exact_handler is handler and prefix.startswith(f"{name}_")
            ),
            prefix.rstrip("_"),
        )
        global_prefixes[prefix] = f"biomarl.{matching_name}"

    provider = RewardProvider(name="biomarl", definitions=tuple(definitions), version="0.5.0")
    return RewardRegistry(
        definitions,
        providers=(provider,),
        legacy_individual_prefixes=individual_prefixes,
        legacy_global_prefixes=global_prefixes,
    )


builtin_reward_registry = _build_builtin_reward_registry()


def find_agent_handler(
    term_name: str,
    term: Any = None,
    *,
    reward_registry: RewardRegistry | None = None,
):
    registry = reward_registry or builtin_reward_registry
    try:
        return registry.handler(term_name, term, "individual")
    except ValueError:
        return None


def find_global_handler(
    term_name: str,
    term: Any = None,
    *,
    reward_registry: RewardRegistry | None = None,
):
    registry = reward_registry or builtin_reward_registry
    try:
        return registry.handler(term_name, term, "global")
    except ValueError:
        return None


def canonical_global_term_name(
    term_name: str,
    term: Any = None,
    *,
    reward_registry: RewardRegistry | None = None,
) -> str:
    registry = reward_registry or builtin_reward_registry
    try:
        definition = registry.resolve(term_name, term)
    except ValueError:
        return term_name
    return definition.kind.split(".", 1)[-1]


def supported_reward_scopes(
    term_name: str,
    term: Any = None,
    *,
    reward_registry: RewardRegistry | None = None,
) -> tuple[str, ...]:
    registry = reward_registry or builtin_reward_registry
    return tuple(
        scope
        for scope in ("individual", "global")
        if registry.handler(term_name, term, scope) is not None
    )


def resolve_reward_scope(
    term_name: str,
    term: Any,
    *,
    context: str | None = None,
    reward_registry: RewardRegistry | None = None,
) -> str:
    registry = reward_registry or builtin_reward_registry
    return registry.resolve_scope(term_name, term, context=context)


__all__ = [
    "ALLOWED_REWARD_SCOPES",
    "REWARD_PROVIDER_API_VERSION",
    "REWARD_PROVIDER_ENTRY_POINT_GROUP",
    "REWARD_SIGNAL_CONTACT_COUNTS",
    "REWARD_SIGNAL_FIELD_VALUES",
    "REWARD_SIGNAL_GRADIENTS",
    "REWARD_SIGNAL_PREVIOUS_NEIGHBORS",
    "REWARD_SIGNAL_VOCABULARY",
    "RewardDefinition",
    "RewardProvider",
    "RewardRegistry",
    "available_reward_providers",
    "builtin_reward_registry",
    "canonical_global_term_name",
    "find_agent_handler",
    "find_global_handler",
    "load_reward_provider",
    "reward_provider_provenance",
    "resolve_reward_registry",
    "resolve_reward_scope",
    "supported_reward_scopes",
]
