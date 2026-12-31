# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Dict, List, Literal, Sequence, Tuple

import flax.struct as struct
import jax
import jax.lax as lax
import jax.numpy as jnp
import numpy as np


LifecycleVariant = Literal["masked_freelist", "alive_index", "packed_prefix"]


@dataclass(frozen=True)
class LifecycleBenchmarkConfig:
    capacity_per_type: int
    num_types: int
    payload_dim: int = 64
    target_alive_fraction: float = 0.5
    turnover_fraction: float = 0.25
    differentiate_fraction: float = 0.5
    compute_repeats: int = 4
    warmup_steps: int = 2
    measure_steps: int = 8
    seed: int = 0


@dataclass
class LifecycleBenchmarkResult:
    config: LifecycleBenchmarkConfig
    variant: LifecycleVariant
    compile_time_s: float
    mean_step_time_s: float
    std_step_time_s: float
    per_step_times_s: List[float]
    final_alive_counts: Tuple[int, ...]

    def to_dict(self) -> Dict[str, object]:
        return {
            "config": asdict(self.config),
            "variant": self.variant,
            "compile_time_s": self.compile_time_s,
            "mean_step_time_s": self.mean_step_time_s,
            "std_step_time_s": self.std_step_time_s,
            "per_step_times_s": list(self.per_step_times_s),
            "final_alive_counts": list(self.final_alive_counts),
        }


@struct.dataclass
class _MaskedTypeState:
    payload: jnp.ndarray
    alive: jnp.ndarray
    freelist_stack: jnp.ndarray
    freelist_top: jnp.ndarray


@struct.dataclass
class _MaskedState:
    key: jnp.ndarray
    types: Tuple[_MaskedTypeState, ...]


@struct.dataclass
class _IndexedTypeState:
    payload: jnp.ndarray
    alive_idx: jnp.ndarray
    dead_idx: jnp.ndarray
    alive_count: jnp.ndarray


@struct.dataclass
class _IndexedState:
    key: jnp.ndarray
    types: Tuple[_IndexedTypeState, ...]


@struct.dataclass
class _PackedTypeState:
    payload: jnp.ndarray
    alive_count: jnp.ndarray


@struct.dataclass
class _PackedState:
    key: jnp.ndarray
    types: Tuple[_PackedTypeState, ...]


def _block_until_ready(tree) -> None:
    for leaf in jax.tree_util.tree_leaves(tree):
        block = getattr(leaf, "block_until_ready", None)
        if callable(block):
            block()


def _turnover_per_type(cfg: LifecycleBenchmarkConfig) -> int:
    target_alive = int(round(cfg.capacity_per_type * cfg.target_alive_fraction))
    target_alive = min(max(target_alive, 1), cfg.capacity_per_type)
    turnover = int(round(target_alive * cfg.turnover_fraction))
    return min(max(turnover, 0), target_alive)


def _compute_kernel(payload: jnp.ndarray, active_mask: jnp.ndarray, repeats: int, type_bias: float) -> jnp.ndarray:
    if repeats <= 0:
        return payload
    mask = active_mask[:, None]
    bias = jnp.asarray(type_bias, dtype=payload.dtype)

    def _body(i, arr):
        scale = jnp.asarray(1.01, dtype=arr.dtype) + jnp.asarray(0.01, dtype=arr.dtype) * i.astype(arr.dtype)
        updated = jnp.tanh(arr * scale + bias)
        return jnp.where(mask, updated, arr)

    return lax.fori_loop(0, repeats, _body, payload)


def _compact_values(values: jnp.ndarray, valid_mask: jnp.ndarray, out_len: int, fill_value: int = 0) -> jnp.ndarray:
    rank = jnp.cumsum(valid_mask.astype(jnp.int32)) - 1
    dest = jnp.where(valid_mask, rank, out_len)
    base = jnp.full((out_len,), jnp.asarray(fill_value, dtype=values.dtype), dtype=values.dtype)
    return base.at[dest].set(values, mode="drop")


def _compact_rows(rows: jnp.ndarray, valid_mask: jnp.ndarray, out_len: int) -> jnp.ndarray:
    rank = jnp.cumsum(valid_mask.astype(jnp.int32)) - 1
    dest = jnp.where(valid_mask, rank, out_len)
    base = jnp.zeros((out_len, rows.shape[1]), dtype=rows.dtype)
    return base.at[dest].set(rows, mode="drop")


def _append_prefix(base: jnp.ndarray, prefix_count: jnp.ndarray, values: jnp.ndarray, count: jnp.ndarray) -> jnp.ndarray:
    n = base.shape[0]
    rel = jnp.arange(values.shape[0], dtype=jnp.int32)
    dest = jnp.where(rel < count, prefix_count + rel, n)
    return base.at[dest].set(values, mode="drop")


def _scatter_rows(base: jnp.ndarray, row_indices: jnp.ndarray, row_values: jnp.ndarray) -> jnp.ndarray:
    return base.at[row_indices].set(row_values, mode="drop")


def _take_tail_prefix(values: jnp.ndarray, prefix_count: jnp.ndarray, take: jnp.ndarray, out_len: int, invalid: int) -> jnp.ndarray:
    if out_len == 0:
        return jnp.zeros((0,), dtype=jnp.int32)
    rel = jnp.arange(out_len, dtype=jnp.int32)
    start = prefix_count - take
    pos = jnp.clip(start + rel, 0, values.shape[0] - 1)
    gathered = jnp.take(values, pos, mode="clip")
    invalid_idx = jnp.asarray(invalid, dtype=gathered.dtype)
    return jnp.where(rel < take, gathered, invalid_idx)


def _select_exact_k(mask: jnp.ndarray, k: int, key: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
    scores = jax.random.uniform(key, mask.shape, dtype=jnp.float32)
    scores = jnp.where(mask, scores, jnp.asarray(2.0, dtype=scores.dtype))
    order = jnp.argsort(scores)
    ranks = jnp.argsort(order)
    take = jnp.minimum(jnp.asarray(k, dtype=jnp.int32), jnp.sum(mask.astype(jnp.int32)))
    selected = (ranks < take) & mask
    return selected, take


def _select_exact_k_prefix(count: jnp.ndarray, length: int, k: int, key: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
    prefix_mask = jnp.arange(length, dtype=jnp.int32) < count
    return _select_exact_k(prefix_mask, k, key)


def _sample_targets_full(length: int, self_idx: int, num_types: int, differentiate_fraction: float, key: jnp.ndarray) -> jnp.ndarray:
    if num_types <= 1 or differentiate_fraction <= 0.0:
        return jnp.full((length,), self_idx, dtype=jnp.int32)
    other_prob = differentiate_fraction / float(num_types - 1)
    probs = np.full((num_types,), other_prob, dtype=np.float32)
    probs[self_idx] = 1.0 - float(differentiate_fraction)
    logits = jnp.log(jnp.asarray(probs, dtype=jnp.float32))
    return jax.random.categorical(key, jnp.broadcast_to(logits[None, :], (length, num_types)), axis=-1).astype(jnp.int32)


def _sample_targets_dense(length: int, self_idx: int, num_types: int, differentiate_fraction: float, key: jnp.ndarray) -> jnp.ndarray:
    return _sample_targets_full(length, self_idx, num_types, differentiate_fraction, key)


def _init_masked_state(cfg: LifecycleBenchmarkConfig) -> _MaskedState:
    key = jax.random.PRNGKey(cfg.seed)
    target_alive = min(max(int(round(cfg.capacity_per_type * cfg.target_alive_fraction)), 1), cfg.capacity_per_type)
    type_states = []
    init_keys = jax.random.split(key, cfg.num_types + 1)
    next_key = init_keys[0]
    for type_idx, k in enumerate(init_keys[1:]):
        k_payload, k_perm = jax.random.split(k)
        payload = jax.random.normal(k_payload, (cfg.capacity_per_type, cfg.payload_dim), dtype=jnp.float32)
        perm = jax.random.permutation(k_perm, cfg.capacity_per_type)
        alive_slots = perm[:target_alive]
        alive = jnp.zeros((cfg.capacity_per_type,), dtype=jnp.bool_).at[alive_slots].set(True)
        dead_mask = ~alive
        dead_idx = jnp.nonzero(dead_mask, size=cfg.capacity_per_type, fill_value=0)[0].astype(jnp.int32)
        payload = jnp.where(alive[:, None], payload, 0.0)
        type_states.append(
            _MaskedTypeState(
                payload=payload,
                alive=alive,
                freelist_stack=dead_idx,
                freelist_top=jnp.asarray(cfg.capacity_per_type - target_alive, dtype=jnp.int32),
            )
        )
    return _MaskedState(key=next_key, types=tuple(type_states))


def _init_indexed_state(cfg: LifecycleBenchmarkConfig) -> _IndexedState:
    key = jax.random.PRNGKey(cfg.seed)
    target_alive = min(max(int(round(cfg.capacity_per_type * cfg.target_alive_fraction)), 1), cfg.capacity_per_type)
    type_states = []
    init_keys = jax.random.split(key, cfg.num_types + 1)
    next_key = init_keys[0]
    for k in init_keys[1:]:
        k_payload, k_perm = jax.random.split(k)
        payload = jax.random.normal(k_payload, (cfg.capacity_per_type, cfg.payload_dim), dtype=jnp.float32)
        perm = jax.random.permutation(k_perm, cfg.capacity_per_type)
        alive_idx = perm[:target_alive].astype(jnp.int32)
        dead_idx = perm[target_alive:].astype(jnp.int32)
        alive_pad = jnp.zeros((cfg.capacity_per_type,), dtype=jnp.int32).at[:target_alive].set(alive_idx)
        dead_pad = jnp.zeros((cfg.capacity_per_type,), dtype=jnp.int32).at[: cfg.capacity_per_type - target_alive].set(dead_idx)
        type_states.append(
            _IndexedTypeState(
                payload=payload,
                alive_idx=alive_pad,
                dead_idx=dead_pad,
                alive_count=jnp.asarray(target_alive, dtype=jnp.int32),
            )
        )
    return _IndexedState(key=next_key, types=tuple(type_states))


def _init_packed_state(cfg: LifecycleBenchmarkConfig) -> _PackedState:
    key = jax.random.PRNGKey(cfg.seed)
    target_alive = min(max(int(round(cfg.capacity_per_type * cfg.target_alive_fraction)), 1), cfg.capacity_per_type)
    type_states = []
    init_keys = jax.random.split(key, cfg.num_types + 1)
    next_key = init_keys[0]
    for k in init_keys[1:]:
        payload = jax.random.normal(k, (cfg.capacity_per_type, cfg.payload_dim), dtype=jnp.float32)
        type_states.append(
            _PackedTypeState(
                payload=payload,
                alive_count=jnp.asarray(target_alive, dtype=jnp.int32),
            )
        )
    return _PackedState(key=next_key, types=tuple(type_states))


def _masked_realize_births_current_style(
    child: _MaskedTypeState,
    parent_payload: jnp.ndarray,
    child_mask: jnp.ndarray,
) -> _MaskedTypeState:
    n = child.alive.shape[0]
    total_births = jnp.sum(child_mask.astype(jnp.int32))
    available = child.freelist_top
    take = jnp.minimum(available, total_births)
    start = available - take
    births_rank = jnp.cumsum(child_mask.astype(jnp.int32)) - 1
    realized = child_mask & (births_rank < take)

    pos = jnp.clip(start + births_rank, 0, n - 1)
    child_slots_parent = jnp.take(child.freelist_stack, pos, mode="clip")
    slot_one_hot = jax.nn.one_hot(child_slots_parent, n, dtype=jnp.bool_)
    slot_one_hot = slot_one_hot & realized[:, None]
    slot_parent_mask = jnp.any(slot_one_hot, axis=0)
    slot_parent_idx = jnp.argmax(slot_one_hot.astype(jnp.int32), axis=0).astype(jnp.int32)
    slot_parent_idx = jnp.clip(slot_parent_idx, 0, parent_payload.shape[0] - 1)

    parent_rows = parent_payload[slot_parent_idx]
    payload = jnp.where(slot_parent_mask[:, None], parent_rows, child.payload)
    alive = jnp.where(slot_parent_mask, True, child.alive)
    return child.replace(payload=payload, alive=alive, freelist_top=start)


def _masked_step(state: _MaskedState, cfg: LifecycleBenchmarkConfig) -> _MaskedState:
    turnover = _turnover_per_type(cfg)
    split_count = 1 + cfg.num_types * 3
    keys = jax.random.split(state.key, split_count)
    next_key = keys[0]
    type_keys = keys[1:]

    types = list(state.types)
    birth_masks: List[jnp.ndarray] = []
    birth_targets: List[jnp.ndarray] = []
    parent_payloads: List[jnp.ndarray] = []

    for type_idx in range(cfg.num_types):
        k_compute, k_die, k_birth = type_keys[type_idx * 3 : type_idx * 3 + 3]
        pop = types[type_idx]
        payload = _compute_kernel(pop.payload, pop.alive, cfg.compute_repeats, 0.03 * (type_idx + 1))
        die_mask, dead_count = _select_exact_k(pop.alive, turnover, k_die)
        dead_idx = jnp.nonzero(die_mask, size=cfg.capacity_per_type, fill_value=0)[0].astype(jnp.int32)
        payload_alive = jnp.where(pop.alive[:, None], payload, 0.0)
        freelist_stack = _append_prefix(pop.freelist_stack, pop.freelist_top, dead_idx, dead_count)
        freelist_top = pop.freelist_top + dead_count
        alive = pop.alive & ~die_mask
        birth_mask, _ = _select_exact_k(alive, turnover, k_birth)
        target_idx = _sample_targets_full(cfg.capacity_per_type, type_idx, cfg.num_types, cfg.differentiate_fraction, k_compute)

        updated = pop.replace(
            payload=payload_alive,
            alive=alive,
            freelist_stack=freelist_stack,
            freelist_top=freelist_top,
        )
        types[type_idx] = updated
        birth_masks.append(birth_mask)
        birth_targets.append(target_idx)
        parent_payloads.append(payload_alive)

    parent_snapshot = tuple(types)

    for parent_idx in range(cfg.num_types):
        parent_mask = birth_masks[parent_idx]
        target_idx = birth_targets[parent_idx]
        parent_payload = parent_payloads[parent_idx]
        for child_idx in range(cfg.num_types):
            child_mask = parent_mask & (target_idx == child_idx)
            types[child_idx] = _masked_realize_births_current_style(types[child_idx], parent_payload, child_mask)

    types = [
        pop.replace(payload=jnp.where(pop.alive[:, None], pop.payload, 0.0))
        for pop in types
    ]
    return _MaskedState(key=next_key, types=tuple(types))


def _sample_dense_birth_events(
    payload: jnp.ndarray,
    slots: jnp.ndarray,
    count: jnp.ndarray,
    birth_cap: int,
    num_types: int,
    self_idx: int,
    differentiate_fraction: float,
    key_parent: jnp.ndarray,
    key_target: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    pick_mask, picked = _select_exact_k_prefix(count, slots.shape[0], birth_cap, key_parent)
    selected_slots = _compact_values(slots, pick_mask, birth_cap, fill_value=0)
    valid = jnp.arange(birth_cap, dtype=jnp.int32) < picked
    selected_payload = payload[selected_slots]
    targets = _sample_targets_dense(birth_cap, self_idx, num_types, differentiate_fraction, key_target)
    return selected_payload, targets, valid


def _indexed_step(state: _IndexedState, cfg: LifecycleBenchmarkConfig) -> _IndexedState:
    turnover = _turnover_per_type(cfg)
    birth_cap = turnover
    split_count = 1 + cfg.num_types * 4
    keys = jax.random.split(state.key, split_count)
    next_key = keys[0]
    type_keys = keys[1:]

    types = list(state.types)
    birth_payloads: List[jnp.ndarray] = []
    birth_targets: List[jnp.ndarray] = []
    birth_valids: List[jnp.ndarray] = []

    for type_idx in range(cfg.num_types):
        k_compute, k_die, k_parent, k_target = type_keys[type_idx * 4 : type_idx * 4 + 4]
        pop = types[type_idx]
        n = pop.payload.shape[0]
        live_slots = pop.alive_idx
        live_mask = jnp.arange(n, dtype=jnp.int32) < pop.alive_count

        active_payload = pop.payload[live_slots]
        active_payload = _compute_kernel(active_payload, live_mask, cfg.compute_repeats, 0.03 * (type_idx + 1))
        payload = pop.payload.at[live_slots].set(active_payload)

        die_pos_mask, dead_count = _select_exact_k_prefix(pop.alive_count, n, turnover, k_die)
        dead_slots = _compact_values(live_slots, die_pos_mask, n, fill_value=0)
        survivor_mask = live_mask & ~die_pos_mask
        alive_idx = _compact_values(live_slots, survivor_mask, n, fill_value=0)
        dead_prefix = n - pop.alive_count
        dead_idx = _append_prefix(pop.dead_idx, dead_prefix, dead_slots, dead_count)
        alive_count = pop.alive_count - dead_count

        dense_payload, dense_targets, dense_valid = _sample_dense_birth_events(
            payload,
            alive_idx,
            alive_count,
            birth_cap,
            cfg.num_types,
            type_idx,
            cfg.differentiate_fraction,
            k_parent,
            k_target,
        )

        types[type_idx] = pop.replace(
            payload=payload,
            alive_idx=alive_idx,
            dead_idx=dead_idx,
            alive_count=alive_count,
        )
        birth_payloads.append(dense_payload)
        birth_targets.append(dense_targets)
        birth_valids.append(dense_valid)

    all_payloads = jnp.concatenate(tuple(birth_payloads), axis=0) if birth_payloads else jnp.zeros((0, cfg.payload_dim), dtype=jnp.float32)
    all_targets = jnp.concatenate(tuple(birth_targets), axis=0) if birth_targets else jnp.zeros((0,), dtype=jnp.int32)
    all_valid = jnp.concatenate(tuple(birth_valids), axis=0) if birth_valids else jnp.zeros((0,), dtype=jnp.bool_)
    total_events = all_targets.shape[0]

    for child_idx in range(cfg.num_types):
        pop = types[child_idx]
        candidate_mask = all_valid & (all_targets == child_idx)
        candidate_payloads = _compact_rows(all_payloads, candidate_mask, total_events)
        candidate_count = jnp.sum(candidate_mask.astype(jnp.int32))
        dead_count = cfg.capacity_per_type - pop.alive_count
        take = jnp.minimum(dead_count, candidate_count)
        child_slots = _take_tail_prefix(pop.dead_idx, dead_count, take, total_events, cfg.capacity_per_type)
        payload = _scatter_rows(pop.payload, child_slots, candidate_payloads)
        alive_idx = _append_prefix(pop.alive_idx, pop.alive_count, child_slots, take)
        types[child_idx] = pop.replace(
            payload=payload,
            alive_idx=alive_idx,
            dead_idx=pop.dead_idx,
            alive_count=pop.alive_count + take,
        )

    return _IndexedState(key=next_key, types=tuple(types))


def _packed_compact_survivors(payload: jnp.ndarray, survive_mask: jnp.ndarray) -> jnp.ndarray:
    n = payload.shape[0]
    rank = jnp.cumsum(survive_mask.astype(jnp.int32)) - 1
    dest = jnp.where(survive_mask, rank, n)
    return payload.at[dest].set(payload, mode="drop")


def _packed_step(state: _PackedState, cfg: LifecycleBenchmarkConfig) -> _PackedState:
    turnover = _turnover_per_type(cfg)
    birth_cap = turnover
    split_count = 1 + cfg.num_types * 4
    keys = jax.random.split(state.key, split_count)
    next_key = keys[0]
    type_keys = keys[1:]

    types = list(state.types)
    birth_payloads: List[jnp.ndarray] = []
    birth_targets: List[jnp.ndarray] = []
    birth_valids: List[jnp.ndarray] = []

    for type_idx in range(cfg.num_types):
        k_compute, k_die, k_parent, k_target = type_keys[type_idx * 4 : type_idx * 4 + 4]
        pop = types[type_idx]
        n = pop.payload.shape[0]
        live_mask = jnp.arange(n, dtype=jnp.int32) < pop.alive_count
        payload = _compute_kernel(pop.payload, live_mask, cfg.compute_repeats, 0.03 * (type_idx + 1))

        die_pos_mask, dead_count = _select_exact_k_prefix(pop.alive_count, n, turnover, k_die)
        survive_mask = live_mask & ~die_pos_mask
        payload = _packed_compact_survivors(payload, survive_mask)
        alive_count = pop.alive_count - dead_count

        slot_ids = jnp.arange(n, dtype=jnp.int32)
        dense_payload, dense_targets, dense_valid = _sample_dense_birth_events(
            payload,
            slot_ids,
            alive_count,
            birth_cap,
            cfg.num_types,
            type_idx,
            cfg.differentiate_fraction,
            k_parent,
            k_target,
        )

        types[type_idx] = pop.replace(payload=payload, alive_count=alive_count)
        birth_payloads.append(dense_payload)
        birth_targets.append(dense_targets)
        birth_valids.append(dense_valid)

    all_payloads = jnp.concatenate(tuple(birth_payloads), axis=0) if birth_payloads else jnp.zeros((0, cfg.payload_dim), dtype=jnp.float32)
    all_targets = jnp.concatenate(tuple(birth_targets), axis=0) if birth_targets else jnp.zeros((0,), dtype=jnp.int32)
    all_valid = jnp.concatenate(tuple(birth_valids), axis=0) if birth_valids else jnp.zeros((0,), dtype=jnp.bool_)
    total_events = all_targets.shape[0]

    for child_idx in range(cfg.num_types):
        pop = types[child_idx]
        candidate_mask = all_valid & (all_targets == child_idx)
        candidate_payloads = _compact_rows(all_payloads, candidate_mask, total_events)
        candidate_count = jnp.sum(candidate_mask.astype(jnp.int32))
        free = cfg.capacity_per_type - pop.alive_count
        take = jnp.minimum(free, candidate_count)
        rel = jnp.arange(total_events, dtype=jnp.int32)
        insert_pos = jnp.where(rel < take, pop.alive_count + rel, cfg.capacity_per_type)
        payload = pop.payload.at[insert_pos].set(candidate_payloads, mode="drop")
        types[child_idx] = pop.replace(payload=payload, alive_count=pop.alive_count + take)

    return _PackedState(key=next_key, types=tuple(types))


def _final_alive_counts(variant: LifecycleVariant, state) -> Tuple[int, ...]:
    if variant == "masked_freelist":
        return tuple(int(jnp.sum(t.alive.astype(jnp.int32))) for t in state.types)
    return tuple(int(t.alive_count) for t in state.types)


def run_lifecycle_benchmarks(
    configs: Sequence[LifecycleBenchmarkConfig],
    *,
    variants: Sequence[LifecycleVariant] = ("masked_freelist", "alive_index", "packed_prefix"),
) -> List[LifecycleBenchmarkResult]:
    results: List[LifecycleBenchmarkResult] = []
    variant_set = tuple(variants)
    for cfg in configs:
        if cfg.capacity_per_type <= 0:
            raise ValueError("capacity_per_type must be positive")
        if cfg.num_types <= 0:
            raise ValueError("num_types must be positive")
        if cfg.payload_dim <= 0:
            raise ValueError("payload_dim must be positive")
        if cfg.measure_steps <= 0:
            raise ValueError("measure_steps must be positive")
        if not (0.0 < cfg.target_alive_fraction <= 1.0):
            raise ValueError("target_alive_fraction must be in (0, 1]")
        if not (0.0 <= cfg.turnover_fraction <= 1.0):
            raise ValueError("turnover_fraction must be in [0, 1]")
        if not (0.0 <= cfg.differentiate_fraction <= 1.0):
            raise ValueError("differentiate_fraction must be in [0, 1]")

        for variant in variant_set:
            if variant == "masked_freelist":
                state = _init_masked_state(cfg)
                step_fn = jax.jit(lambda s: _masked_step(s, cfg))
            elif variant == "alive_index":
                state = _init_indexed_state(cfg)
                step_fn = jax.jit(lambda s: _indexed_step(s, cfg))
            elif variant == "packed_prefix":
                state = _init_packed_state(cfg)
                step_fn = jax.jit(lambda s: _packed_step(s, cfg))
            else:
                raise ValueError(f"Unknown lifecycle benchmark variant '{variant}'")

            start_compile = time.perf_counter()
            state = step_fn(state)
            _block_until_ready(state)
            compile_time = time.perf_counter() - start_compile

            for _ in range(cfg.warmup_steps):
                state = step_fn(state)
                _block_until_ready(state)

            times: List[float] = []
            for _ in range(cfg.measure_steps):
                start = time.perf_counter()
                state = step_fn(state)
                _block_until_ready(state)
                times.append(time.perf_counter() - start)

            results.append(
                LifecycleBenchmarkResult(
                    config=cfg,
                    variant=variant,
                    compile_time_s=float(compile_time),
                    mean_step_time_s=float(np.mean(times)) if times else 0.0,
                    std_step_time_s=float(np.std(times)) if len(times) > 1 else 0.0,
                    per_step_times_s=list(times),
                    final_alive_counts=_final_alive_counts(variant, state),
                )
            )
    return results
