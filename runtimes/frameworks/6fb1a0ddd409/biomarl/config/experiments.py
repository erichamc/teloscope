# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Loading and source/provenance context for experiment configurations."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib.util
from pathlib import Path
from typing import Any, Mapping
from urllib.parse import urlparse

import yaml

from biomarl.config.schemas import ExperimentCfg
from biomarl.rewards.registry import (
    RewardRegistry,
    builtin_reward_registry,
    reward_provider_provenance,
    resolve_reward_registry,
)
from biomarl.utils.validate import _reject_legacy_lifecycle_config, validate_experiment


EXPERIMENT_SCHEMA_VERSION = 2


@dataclass(frozen=True)
class AssetProvenance:
    logical_reference: str
    resolved_path: Path | None
    digest: str | None
    provider: str | None = None
    exists: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "logical_reference": self.logical_reference,
            "resolved_path": str(self.resolved_path) if self.resolved_path else None,
            "digest": self.digest,
            "provider": self.provider,
            "exists": self.exists,
        }


@dataclass(frozen=True)
class LoadedExperiment:
    """A validated experiment together with the context needed to reproduce it."""

    config: ExperimentCfg
    reward_registry: RewardRegistry
    source_uri: str
    source_path: Path | None
    base_dir: Path | None
    content_digest: str
    task_name: str | None
    provider_provenance: tuple[Mapping[str, Any], ...]
    asset_root: Path | None = None

    def resolve_asset(
        self,
        reference: str | Path,
        *,
        legacy_asset_root: str | Path | None = None,
    ) -> AssetProvenance:
        logical = str(reference)
        parsed = urlparse(logical)
        provider_name: str | None = None
        resolved: Path | None = None

        # Task assets are a first-class concern. Reward-provider asset resolvers
        # remain a compatibility fallback for older capsules.
        from biomarl.task_assets import resolve_task_asset
        from biomarl.workspace import find_task_root

        task_root = find_task_root(self.source_path or self.base_dir)
        task_asset = (
            resolve_task_asset(logical, task_root=task_root, required=False)
            if task_root is not None
            else None
        )
        if task_asset is not None:
            return AssetProvenance(
                logical_reference=logical,
                resolved_path=task_asset.path,
                digest=task_asset.digest,
                provider="task-assets",
                exists=True,
            )

        if parsed.scheme and parsed.scheme != "file":
            provider_name = parsed.scheme
            provider = self.reward_registry.providers.get(provider_name)
            if provider is None or provider.asset_resolver is None:
                raise ValueError(
                    f"Asset '{logical}' requires provider '{provider_name}' with an asset resolver"
                )
            value = provider.asset_resolver(logical)
            resolved = Path(value).expanduser().resolve()
        else:
            path = Path(parsed.path if parsed.scheme == "file" else logical).expanduser()
            if path.is_absolute():
                resolved = path.resolve()
            else:
                candidate_roots = [
                    self.asset_root,
                    self.base_dir,
                    Path(legacy_asset_root).expanduser().resolve()
                    if legacy_asset_root is not None
                    else None,
                ]
                for root in candidate_roots:
                    if root is None:
                        continue
                    candidate = (root / path).resolve()
                    if candidate.exists():
                        resolved = candidate
                        break
                if resolved is None:
                    first_root = next((root for root in candidate_roots if root is not None), None)
                    resolved = (first_root / path).resolve() if first_root is not None else path.resolve()

        exists = bool(resolved is not None and resolved.exists())
        digest = _digest_path(resolved) if exists and resolved is not None else None
        return AssetProvenance(
            logical_reference=logical,
            resolved_path=resolved,
            digest=digest,
            provider=provider_name,
            exists=exists,
        )

    def configured_assets(
        self,
        *,
        legacy_asset_root: str | Path | None = None,
    ) -> tuple[AssetProvenance, ...]:
        assets = []
        for type_cfg in self.config.types.values():
            reference = getattr(type_cfg, "init_params_path", None)
            if reference:
                assets.append(
                    self.resolve_asset(reference, legacy_asset_root=legacy_asset_root)
                )
        return tuple(assets)


def _digest_path(path: Path) -> str:
    digest = hashlib.sha256()
    if path.is_file():
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        return f"sha256:{digest.hexdigest()}"
    if path.is_dir():
        for child in sorted(item for item in path.rglob("*") if item.is_file()):
            digest.update(child.relative_to(path).as_posix().encode("utf-8"))
            with child.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
        return f"sha256:{digest.hexdigest()}"
    raise FileNotFoundError(path)


def _normalise_experiment_mapping(data: Mapping[str, Any]) -> dict[str, Any]:
    normalized = dict(data)
    normalized.pop("runtime", None)
    normalized.pop("alg", None)
    _reject_legacy_lifecycle_config(normalized)
    schema_version = int(normalized.get("schema_version", EXPERIMENT_SCHEMA_VERSION))
    if schema_version > EXPERIMENT_SCHEMA_VERSION:
        raise ValueError(
            f"Experiment schema version {schema_version} is newer than supported version "
            f"{EXPERIMENT_SCHEMA_VERSION}"
        )
    normalized["schema_version"] = EXPERIMENT_SCHEMA_VERSION
    return normalized


def _provider_provenance(registry: RewardRegistry) -> tuple[Mapping[str, Any], ...]:
    return tuple(
        reward_provider_provenance(provider)
        for name, provider in sorted(registry.providers.items())
    )


def provider_config_base(provider: Any) -> tuple[str, Path] | None:
    """Resolve a provider's package config URI to a canonical filesystem base."""
    config_base = getattr(provider, "config_base", None)
    if not config_base or not str(config_base).startswith("pkg://"):
        return None
    package_name = str(config_base)[len("pkg://") :].strip("/").replace("/", ".")
    spec = importlib.util.find_spec(package_name)
    if spec is None:
        raise ValueError(
            f"Reward provider '{provider.name}' config package '{package_name}' is unavailable"
        )
    if spec.submodule_search_locations:
        base = Path(next(iter(spec.submodule_search_locations))).resolve()
    elif spec.origin:
        base = Path(spec.origin).resolve().parent
    else:  # pragma: no cover - defensive import-system guard
        raise ValueError(f"Config package '{package_name}' has no filesystem location")
    return str(config_base), base


def external_config_context(
    registry: RewardRegistry,
    *,
    experiment_choice: str | None,
) -> tuple[str, Path] | None:
    """Return the unique explicitly loaded external provider config context."""
    contexts = []
    for name, provider in sorted(registry.providers.items()):
        if name == "biomarl":
            continue
        context = provider_config_base(provider)
        if context is not None:
            contexts.append(context)
    unique = {(uri, str(path)): (uri, path) for uri, path in contexts}
    if not unique:
        return None
    if len(unique) > 1:
        raise ValueError(
            "Experiment loads multiple external config bases; use experiment_file= to "
            "select an unambiguous source context"
        )
    base_uri, base_path = next(iter(unique.values()))
    choice = experiment_choice or "anonymous"
    return f"{base_uri}/experiment/{choice}.yaml", base_path / "experiment"


def load_experiment(
    path: str | Path,
    *,
    reward_registry: RewardRegistry | None = None,
    task_name: str | None = None,
    asset_root: str | Path | None = None,
) -> LoadedExperiment:
    """Load a filesystem experiment and retain its canonical source context."""
    source_path = Path(path).expanduser().resolve()
    if not source_path.exists():
        raise FileNotFoundError(f"Experiment config not found: {source_path}")
    content = source_path.read_bytes()
    data = yaml.safe_load(content)
    if data is None:
        raise ValueError(f"Experiment config {source_path} is empty")
    if not isinstance(data, Mapping):
        raise ValueError(f"Experiment config {source_path} must contain a mapping")
    normalized = _normalise_experiment_mapping(data)
    config = ExperimentCfg(**normalized)
    effective_registry = resolve_reward_registry(
        config.rewards,
        reward_registry=reward_registry or builtin_reward_registry,
    )
    validate_experiment(config, reward_registry=effective_registry)
    resolved_asset_root = (
        Path(asset_root).expanduser().resolve() if asset_root is not None else None
    )
    return LoadedExperiment(
        config=config,
        reward_registry=effective_registry,
        source_uri=source_path.as_uri(),
        source_path=source_path,
        base_dir=source_path.parent,
        content_digest=f"sha256:{hashlib.sha256(content).hexdigest()}",
        task_name=task_name or source_path.stem,
        provider_provenance=_provider_provenance(effective_registry),
        asset_root=resolved_asset_root,
    )


def loaded_experiment_from_config(
    config: ExperimentCfg,
    *,
    reward_registry: RewardRegistry | None = None,
    source_uri: str = "memory://experiment",
    base_dir: str | Path | None = None,
    task_name: str | None = None,
) -> LoadedExperiment:
    """Attach reproducible context to an already constructed experiment config."""
    effective_registry = resolve_reward_registry(
        config.rewards,
        reward_registry=reward_registry or builtin_reward_registry,
    )
    validate_experiment(config, reward_registry=effective_registry)
    content = yaml.safe_dump(config, sort_keys=False) if isinstance(config, Mapping) else repr(config)
    resolved_base = Path(base_dir).expanduser().resolve() if base_dir is not None else None
    return LoadedExperiment(
        config=config,
        reward_registry=effective_registry,
        source_uri=source_uri,
        source_path=None,
        base_dir=resolved_base,
        content_digest=f"sha256:{hashlib.sha256(content.encode('utf-8')).hexdigest()}",
        task_name=task_name,
        provider_provenance=_provider_provenance(effective_registry),
    )


__all__ = [
    "AssetProvenance",
    "EXPERIMENT_SCHEMA_VERSION",
    "LoadedExperiment",
    "load_experiment",
    "loaded_experiment_from_config",
    "external_config_context",
    "provider_config_base",
]
