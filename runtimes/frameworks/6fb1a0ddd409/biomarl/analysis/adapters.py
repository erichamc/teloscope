# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Protocol

import jax
import jax.numpy as jnp
from flax.errors import ScopeParamShapeError

from biomarl.agents.policies import so2_velocity
from biomarl.agents.policies.biopolicy import (
    PARAM_DTYPE,
    POLICY_DTYPE,
    BioPolicy,
    GenericPolicy,
    _bernoulli_entropy_from_logits,
    _bernoulli_logp_sum,
    _dirichlet_alpha,
    _dirichlet_entropy,
    _dirichlet_log_prob,
    _dirichlet_sample,
    _lognormal_exploration_entropy,
    _lognormal_logp_sum,
    _normal_logp_sum,
    _sample_logistic_normal,
    _sample_tanh_normal,
)
from biomarl.agents.policies.packer import RATE_ORDER, pack_actions, unpack_actions
from biomarl.envs.core.perturbations import PolicyMutationState


class PolicyAdapter(Protocol):
    def apply(
        self,
        params: Any,
        obs_vec: jnp.ndarray,
        tf: Optional[jnp.ndarray] = None,
        rec_conc: Optional[jnp.ndarray] = None,
        population_vec: Optional[jnp.ndarray] = None,
        policy_mutation: Optional[PolicyMutationState] = None,
        rng: Optional[jax.Array] = None,
    ) -> Dict[str, Any]:
        ...

    def intermediates(
        self,
        params: Any,
        obs_vec: jnp.ndarray,
        tf: Optional[jnp.ndarray] = None,
        rec_conc: Optional[jnp.ndarray] = None,
        population_vec: Optional[jnp.ndarray] = None,
        policy_mutation: Optional[PolicyMutationState] = None,
    ) -> Dict[str, Any]:
        ...

    def sample_actions(
        self,
        params: Any,
        obs_vec: jnp.ndarray,
        tf: Optional[jnp.ndarray] = None,
        rec_conc: Optional[jnp.ndarray] = None,
        population_vec: Optional[jnp.ndarray] = None,
        policy_mutation: Optional[PolicyMutationState] = None,
        rng: Optional[jax.Array] = None,
    ) -> Dict[str, Any]:
        ...


def _unwrap_params(params: Any) -> Any:
    if isinstance(params, Mapping) and "params" in params:
        return params["params"]
    return params


def _action_dim(dims: Mapping[str, int], move_dim: int) -> int:
    total = 0
    for name in RATE_ORDER:
        total += int(dims.get(name, 0))
    total += int(dims.get("p_birth", 0))
    total += int(dims.get("p_differentiate", 0))
    total += int(dims.get("p_die", 0))
    total += int(move_dim)
    return total


def _ensure_2d(arr: jnp.ndarray) -> jnp.ndarray:
    if arr.ndim == 1:
        return arr[:, None]
    return arr


def _population_pack_matrix(
    population_vec: Optional[jnp.ndarray],
    batch_size: int,
    dtype: jnp.dtype,
) -> jnp.ndarray:
    """Return a (batch_size, P) matrix encoding population features."""
    if population_vec is None:
        return jnp.zeros((batch_size, 0), dtype=dtype)

    pop = jnp.asarray(population_vec, dtype=dtype)
    if pop.ndim == 0:
        pop = pop[None]
    if pop.ndim == 1:
        feat_dim = int(pop.shape[0])
        return jnp.broadcast_to(pop[None, :], (batch_size, feat_dim))
    if pop.ndim == 2:
        rows, cols = int(pop.shape[0]), int(pop.shape[1])
        if rows == batch_size:
            return pop
        if rows == 1:
            return jnp.broadcast_to(pop, (batch_size, cols))
        if cols == batch_size:
            return jnp.swapaxes(pop, 0, 1)
        if cols == 0:
            return jnp.zeros((batch_size, 0), dtype=dtype)
        base = pop[:1, :]
        return jnp.broadcast_to(base, (batch_size, cols))

    flat = jnp.reshape(pop, (-1,))
    feat_dim = int(flat.shape[0])
    return jnp.broadcast_to(flat[None, :], (batch_size, feat_dim))


def _safe_zero_value_outputs(
    value_input: jnp.ndarray,
    *,
    batch_size: int,
    dtype: jnp.dtype,
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Fallback used when the probe value head input shape differs from saved params."""
    return value_input, jnp.zeros((batch_size, 1), dtype=dtype)


def _sample_fallback_value(value: jnp.ndarray) -> jnp.ndarray:
    value = jnp.asarray(value)
    if value.ndim == 2 and value.shape[-1] == 1:
        return value[:, 0]
    return value


def _apply_generic_value_head(
    policy: GenericPolicy,
    variables: Mapping[str, Any],
    value_input: jnp.ndarray,
) -> jnp.ndarray:
    def _value_forward(module, value_input):
        return module.value_fn(value_input)

    return policy.apply(variables, value_input, method=_value_forward)


def _generic_value_outputs(
    policy: GenericPolicy,
    variables: Mapping[str, Any],
    obs_vec: jnp.ndarray,
    tf: jnp.ndarray,
    population_vec: Optional[jnp.ndarray],
    policy_mutation: Optional[PolicyMutationState],
) -> tuple[jnp.ndarray, jnp.ndarray]:
    current_input = policy.apply(
        variables,
        obs_vec,
        tf,
        population_vec,
        policy_mutation,
        method=GenericPolicy._value_input,
    )
    current_value = _apply_generic_value_head(policy, variables, current_input)
    return jnp.asarray(current_input), jnp.asarray(current_value)


class BioPolicyAdapter:
    """Adapter exposing the CPI for :class:`BioPolicy`."""

    def __init__(self, policy: BioPolicy):
        self._policy = policy
        self._move_dim = int(getattr(policy, "move_dim", 0))
        self._action_dim = _action_dim(policy.dims, self._move_dim)

    def apply(
        self,
        params: Any,
        obs_vec: jnp.ndarray,
        tf: jnp.ndarray,
        rec_conc: jnp.ndarray,
        population_vec: Optional[jnp.ndarray] = None,
        policy_mutation: Optional[PolicyMutationState] = None,
        rng: Optional[jax.Array] = None,
    ) -> Dict[str, Any]:
        cid = self.intermediates(
            params,
            obs_vec,
            tf,
            rec_conc,
            population_vec,
            policy_mutation=policy_mutation,
        )
        heads: Dict[str, Any] = {}
        if cid["n1_mu"].shape[-1] > 0 or cid["bd_logits"].shape[-1] > 0 or cid.get("differentiate_logits", jnp.zeros(0)).shape[-1] > 0:
            heads["n1"] = {
                "mu": cid["n1_mu"],
                "log_std": cid["n1_ls"],
                "bd_logits": cid["bd_logits"],
                "differentiate_logits": cid.get("differentiate_logits", jnp.zeros_like(cid["bd_logits"])),
            }
        if cid["n4_mu"].shape[-1] > 0:
            heads["n4"] = {"mu": cid["n4_mu"], "log_std": cid["n4_ls"]}
        if cid["n5_mu"].shape[-1] > 0:
            heads["n5"] = {"mu": cid["n5_mu"], "log_std": cid["n5_ls"]}
        return {
            "heads": heads,
            "value": cid["value"],
            "value_latent": cid["value_latent"],
            "cid": cid,
        }

    def intermediates(
        self,
        params: Any,
        obs_vec: jnp.ndarray,
        tf: jnp.ndarray,
        rec_conc: jnp.ndarray,
        population_vec: Optional[jnp.ndarray] = None,
        policy_mutation: Optional[PolicyMutationState] = None,
    ) -> Dict[str, Any]:
        params = _unwrap_params(params)
        variables = {"params": params}
        batch_size = obs_vec.shape[0]
        dtype = obs_vec.dtype
        pop_features = _population_pack_matrix(population_vec, batch_size, dtype)

        rec_act, tf_post = self._policy.apply(
            variables, obs_vec, tf, rec_conc, method=BioPolicy._features
        )
        mu_rates, ls_rates, mu_endo, ls_endo, bd_logits, diff_logits, mu_move, ls_move = self._policy.apply(
            variables, tf, rec_act, method=BioPolicy._head_params
        )
        pop_dim = int(pop_features.shape[1])

        def _value_forward(module, obs_vec, tf, rec_conc, _population_vec):
            if pop_dim == 0:
                v_in = obs_vec
            else:
                v_in = jnp.concatenate([obs_vec, pop_features], axis=-1)
            return v_in, module.value_fn(v_in)

        try:
            value_features, value = self._policy.apply(
                variables,
                obs_vec,
                tf,
                rec_conc,
                population_vec,
                method=_value_forward,
            )
        except ScopeParamShapeError:
            if pop_dim == 0:
                fallback_input = obs_vec
            else:
                fallback_input = jnp.concatenate([obs_vec, pop_features], axis=-1)
            value_features, value = _safe_zero_value_outputs(
                fallback_input,
                batch_size=batch_size,
                dtype=dtype,
            )

        def _maybe(arr: Optional[jnp.ndarray]) -> jnp.ndarray:
            if arr is None:
                return jnp.zeros((batch_size, 0), dtype=dtype)
            return jnp.asarray(arr)

        if bd_logits is None:
            bd_logits_arr = jnp.zeros((batch_size, 0), dtype=dtype)
        else:
            bd_logits_arr = jnp.asarray(bd_logits)

        if diff_logits is None:
            diff_logits_arr = jnp.zeros((batch_size, 0), dtype=dtype)
        else:
            diff_logits_arr = jnp.asarray(diff_logits)

        if mu_move is None:
            mu_move_arr = jnp.zeros((batch_size, 0), dtype=dtype)
            ls_move_arr = jnp.zeros((batch_size, 0), dtype=dtype)
        else:
            mu_move_arr = jnp.asarray(mu_move)
            ls_move_arr = jnp.asarray(ls_move)

        if mu_endo is None:
            mu_endo_arr = jnp.zeros((batch_size, 0), dtype=dtype)
            ls_endo_arr = jnp.zeros((batch_size, 0), dtype=dtype)
        else:
            mu_endo_arr = jnp.asarray(mu_endo)
            ls_endo_arr = jnp.asarray(ls_endo)

        cid: Dict[str, jnp.ndarray] = {
            "obs": jnp.asarray(obs_vec),
            "tf_pre": jnp.asarray(tf),
            "tf_post": jnp.asarray(tf_post),
            "rec_conc": jnp.asarray(rec_conc),
            "rec_act": jnp.asarray(rec_act),
            "n1_mu": _maybe(mu_rates),
            "n1_ls": _maybe(ls_rates),
            "n5_mu": mu_endo_arr,
            "n5_ls": ls_endo_arr,
            "n4_mu": mu_move_arr,
            "n4_ls": ls_move_arr,
            "bd_logits": bd_logits_arr,
            "differentiate_logits": diff_logits_arr,
            "value_latent": jnp.asarray(value_features),
            "value": jnp.asarray(value),
            "population_pack": pop_features,
        }

        cid["logp"] = jnp.zeros((batch_size, 1), dtype=dtype)
        cid["entropy"] = jnp.zeros((batch_size, 1), dtype=dtype)
        cid["packed_action"] = jnp.zeros((batch_size, self._action_dim), dtype=dtype)
        return cid

    def sample_actions(
        self,
        params: Any,
        obs_vec: jnp.ndarray,
        tf: jnp.ndarray,
        rec_conc: jnp.ndarray,
        population_vec: Optional[jnp.ndarray] = None,
        policy_mutation: Optional[PolicyMutationState] = None,
        rng: Optional[jax.Array] = None,
    ) -> Dict[str, Any]:
        if rng is None:
            raise ValueError("sample_actions requires an RNG key.")
        params = _unwrap_params(params)
        cid = self.intermediates(
            params,
            obs_vec,
            tf,
            rec_conc,
            population_vec,
            policy_mutation=policy_mutation,
        )
        variables = {"params": params}
        try:
            packed_action, value, extras = self._policy.apply(
                variables,
                obs_vec,
                tf,
                rec_conc,
                population_vec=population_vec,
                rng=rng,
            )
        except ScopeParamShapeError:
            def _sample_without_value(module, obs_vec, tf, rec_conc, population_vec, rng):
                obs_vec = obs_vec.astype(POLICY_DTYPE)
                tf = tf.astype(POLICY_DTYPE)
                rec_conc = rec_conc.astype(POLICY_DTYPE)
                key_rates, key_move, key_bd, key_endo, key_diff, _, _ = jax.random.split(rng, 7)
                rec_act, tf_next = module._features(obs_vec, tf, rec_conc)
                mu_rates, ls_rates, mu_endo, ls_endo, bd_logits, diff_logits, mu_move, ls_move = module._head_params(tf, rec_act)

                components = {}
                logps = []
                entropies = []

                if module._rate_total > 0:
                    std = jnp.exp(ls_rates)
                    eps = jax.random.normal(key_rates, mu_rates.shape, dtype=POLICY_DTYPE)
                    rates = jnp.exp(mu_rates + eps * std)
                    if module._rate_cap_vector is not None:
                        rates = jnp.clip(rates, 0.0, module._rate_cap_vector)
                    logps.append(_lognormal_logp_sum(rates, mu_rates, ls_rates, cap=module._rate_cap_vector))
                    entropies.append(_lognormal_exploration_entropy(ls_rates, module._rate_total))
                    idx = 0
                    for name, size in zip(module._rate_names, module._rate_sizes):
                        components[name] = rates[..., idx:idx + size]
                        idx += size

                if module._endo_dim > 0:
                    std_endo = jnp.exp(ls_endo)
                    eps_endo = jax.random.normal(key_endo, mu_endo.shape, dtype=POLICY_DTYPE)
                    endo = jnp.exp(mu_endo + eps_endo * std_endo)
                    endo = jnp.clip(endo, 0.0, module._endocytosis_cap)
                    components["field_endocytosis"] = endo
                    logps.append(_lognormal_logp_sum(endo, mu_endo, ls_endo, cap=module._endocytosis_cap))
                    entropies.append(_lognormal_exploration_entropy(ls_endo, module._endo_dim))

                if module._bd_total > 0:
                    key_birth, key_die = jax.random.split(key_bd)
                    if module._has_birth:
                        birth_logits = bd_logits[..., :1]
                        birth_probs = jax.nn.sigmoid(jnp.asarray(birth_logits, dtype=PARAM_DTYPE))
                        sample_birth = jax.random.bernoulli(key_birth, p=birth_probs).astype(POLICY_DTYPE)
                        components["p_birth"] = sample_birth
                        logps.append(_bernoulli_logp_sum(sample_birth, birth_logits))
                        entropies.append(_bernoulli_entropy_from_logits(birth_logits))
                    if module._has_die:
                        die_logits = bd_logits[..., -1:]
                        die_probs = jax.nn.sigmoid(jnp.asarray(die_logits, dtype=PARAM_DTYPE))
                        sample_die = jax.random.bernoulli(key_die, p=die_probs).astype(POLICY_DTYPE)
                        components["p_die"] = sample_die
                        logps.append(_bernoulli_logp_sum(sample_die, die_logits))
                        entropies.append(_bernoulli_entropy_from_logits(die_logits))

                if module._has_differentiate:
                    alpha = _dirichlet_alpha(diff_logits)
                    probs = _dirichlet_sample(alpha, key_diff)
                    components["p_differentiate"] = probs
                    logps.append(_dirichlet_log_prob(probs, alpha))
                    entropies.append(_dirichlet_entropy(alpha))

                if module.move_dim > 0:
                    eps_move = jax.random.normal(key_move, mu_move.shape, dtype=POLICY_DTYPE)
                    move = mu_move + jnp.exp(ls_move) * eps_move
                    components["vel"] = move
                    logps.append(_normal_logp_sum(move, mu_move, ls_move))
                    entropies.append(0.5 * (1.0 + jnp.log(2 * jnp.pi)) * module.move_dim + jnp.sum(ls_move, axis=-1))

                packed_action = pack_actions(components, module.dims)
                total_logp = jnp.sum(jnp.stack(logps, axis=-1), axis=-1) if logps else jnp.zeros((obs_vec.shape[0],), dtype=POLICY_DTYPE)
                entropy = jnp.sum(jnp.stack(entropies, axis=-1), axis=-1) if entropies else jnp.zeros((obs_vec.shape[0],), dtype=POLICY_DTYPE)
                return packed_action, {
                    "logp": total_logp.astype(PARAM_DTYPE),
                    "entropy": entropy.astype(PARAM_DTYPE),
                    "tf_next": tf_next,
                    "rec_act": rec_act,
                }

            packed_action, extras = self._policy.apply(
                variables,
                obs_vec,
                tf,
                rec_conc,
                population_vec,
                rng,
                method=_sample_without_value,
            )
            value = _sample_fallback_value(cid["value"])
        logp = extras.get("logp")
        entropy = extras.get("entropy")
        if logp is None:
            logp_arr = jnp.zeros((packed_action.shape[0], 1), dtype=value.dtype)
        else:
            logp_arr = _ensure_2d(jnp.asarray(logp))
        if entropy is None:
            entropy_arr = jnp.zeros((packed_action.shape[0], 1), dtype=value.dtype)
        else:
            entropy_arr = _ensure_2d(jnp.asarray(entropy))

        cid.update(
            {
                "tf_post": jnp.asarray(extras.get("tf_next", cid["tf_post"])),
                "rec_act": jnp.asarray(extras.get("rec_act", cid["rec_act"])),
                "packed_action": jnp.asarray(packed_action),
                "logp": logp_arr,
                "entropy": entropy_arr,
                "value": jnp.asarray(value),
            }
        )

        components = unpack_actions(
            packed_action,
            self._policy.dims,
            self._move_dim,
            move_key="vel",
        )
        components = {k: jnp.asarray(v) for k, v in components.items()}
        return {
            "components": components,
            "packed_action": jnp.asarray(packed_action),
            "logp": logp_arr,
            "entropy": entropy_arr,
            "value": jnp.asarray(value),
            "cid": cid,
        }


class GenericPolicyAdapter:
    """Adapter exposing the CPI for :class:`GenericPolicy`."""

    def __init__(
        self,
        policy: GenericPolicy,
        *,
        individual_critic_input_profile: str = "existing",
    ):
        self._policy = policy
        self._move_dim = int(getattr(policy, "move_dim", 0))
        self._action_dim = _action_dim(policy.dims, self._move_dim)
        profile = str(individual_critic_input_profile or "existing").strip().lower()
        if profile not in {"existing", "compact_state"}:
            raise ValueError(
                "Unsupported individual critic input profile for policy "
                f"analysis: {profile!r}."
            )
        self._individual_critic_input_profile = profile

    def apply(
        self,
        params: Any,
        obs_vec: jnp.ndarray,
        tf: jnp.ndarray,
        rec_conc: jnp.ndarray,
        population_vec: Optional[jnp.ndarray] = None,
        policy_mutation: Optional[PolicyMutationState] = None,
        rng: Optional[jax.Array] = None,
    ) -> Dict[str, Any]:
        cid = self.intermediates(
            params,
            obs_vec,
            tf,
            rec_conc,
            population_vec,
            policy_mutation=policy_mutation,
        )
        heads: Dict[str, Any] = {}
        if cid["n1_mu"].shape[-1] > 0 or cid["bd_logits"].shape[-1] > 0 or cid.get("differentiate_logits", jnp.zeros(0)).shape[-1] > 0:
            heads["n1"] = {
                "mu": cid["n1_mu"],
                "log_std": cid["n1_ls"],
                "bd_logits": cid["bd_logits"],
                "differentiate_logits": cid.get("differentiate_logits", jnp.zeros_like(cid["bd_logits"])),
            }
        if cid["n4_mu"].shape[-1] > 0:
            heads["n4"] = {"mu": cid["n4_mu"], "log_std": cid["n4_ls"]}
        if cid["n5_mu"].shape[-1] > 0:
            heads["n5"] = {"mu": cid["n5_mu"], "log_std": cid["n5_ls"]}
        return {
            "heads": heads,
            "value": cid["value"],
            "value_latent": cid["value_latent"],
            "cid": cid,
        }

    def individual_value(
        self,
        params: Any,
        obs_vec: jnp.ndarray,
        tf: jnp.ndarray,
        population_vec: Optional[jnp.ndarray] = None,
        policy_mutation: Optional[PolicyMutationState] = None,
        rec_conc: Optional[jnp.ndarray] = None,
        critic_extras: Optional[jnp.ndarray] = None,
        time_to_go: Optional[jnp.ndarray] = None,
        critic_alive: Optional[jnp.ndarray] = None,
    ) -> jnp.ndarray:
        """Explicitly probe MAPPO's individual value input profile."""

        variables = {"params": _unwrap_params(params)}
        configured_compact = (
            self._individual_critic_input_profile == "compact_state"
        )

        def _individual_value_forward(
            module,
            obs_vec,
            tf,
            population_vec,
            policy_mutation,
            rec_conc,
            critic_extras,
            time_to_go,
            critic_alive,
        ):
            value_input = module._value_input(
                obs_vec,
                tf,
                population_vec,
                policy_mutation=policy_mutation,
            )
            compact = configured_compact or (
                critic_extras is not None
                or time_to_go is not None
                or critic_alive is not None
            )
            if compact and (
                rec_conc is None
                or critic_extras is None
                or time_to_go is None
                or critic_alive is None
            ):
                raise ValueError(
                    "Compact individual value probing requires rec_conc, "
                    "critic_extras, time_to_go, and critic_alive."
                )
            return module._individual_value(
                value_input,
                rec_conc,
                compact=compact,
                critic_extras=critic_extras,
                time_to_go=time_to_go,
                critic_alive=critic_alive,
            )

        return jnp.asarray(
            self._policy.apply(
                variables,
                obs_vec,
                tf,
                population_vec,
                policy_mutation,
                rec_conc,
                critic_extras,
                time_to_go,
                critic_alive,
                method=_individual_value_forward,
            )
        )

    def global_value(
        self,
        params: Any,
        obs_vec: jnp.ndarray,
        tf: jnp.ndarray,
        population_vec: Optional[jnp.ndarray] = None,
        policy_mutation: Optional[PolicyMutationState] = None,
        rec_conc: Optional[jnp.ndarray] = None,
        critic_extras: Optional[jnp.ndarray] = None,
        time_to_go: Optional[jnp.ndarray] = None,
        critic_alive: Optional[jnp.ndarray] = None,
    ) -> jnp.ndarray:
        """Explicitly probe the optional MAPPO agent-global value head."""
        if self._policy.global_value_hidden is None:
            raise ValueError("This GenericPolicy has no agent-global value head.")
        variables = {"params": _unwrap_params(params)}

        def _global_value_forward(
            module,
            obs_vec,
            tf,
            population_vec,
            policy_mutation,
            rec_conc,
            critic_extras,
            time_to_go,
            critic_alive,
        ):
            value_input = module._value_input(
                obs_vec,
                tf,
                population_vec,
                policy_mutation=policy_mutation,
            )
            if (
                critic_extras is not None
                or time_to_go is not None
                or critic_alive is not None
            ):
                if rec_conc is None:
                    raise ValueError(
                        "Compact agent-global value probing requires rec_conc."
                    )
                value_input = module._agent_global_value_input(
                    value_input,
                    rec_conc,
                    critic_extras=critic_extras,
                    time_to_go=time_to_go,
                    critic_alive=critic_alive,
                )
                return module._agent_global_value(
                    value_input,
                    time_to_go=time_to_go,
                    critic_alive=critic_alive,
                )
            return module.global_value_fn(value_input)

        return jnp.asarray(
            self._policy.apply(
                variables,
                obs_vec,
                tf,
                population_vec,
                policy_mutation,
                rec_conc,
                critic_extras,
                time_to_go,
                critic_alive,
                method=_global_value_forward,
            )
        )

    def intermediates(
        self,
        params: Any,
        obs_vec: jnp.ndarray,
        tf: jnp.ndarray,
        rec_conc: jnp.ndarray,
        population_vec: Optional[jnp.ndarray] = None,
        policy_mutation: Optional[PolicyMutationState] = None,
    ) -> Dict[str, Any]:
        params = _unwrap_params(params)
        variables = {"params": params}
        batch_size = obs_vec.shape[0]
        dtype = obs_vec.dtype
        latent, rec_act = self._policy.apply(
            variables,
            obs_vec,
            tf,
            rec_conc,
            policy_mutation=policy_mutation,
            method=GenericPolicy._actor_latent,
        )
        heads = self._policy.apply(
            variables, latent, method=GenericPolicy._actor_heads
        )
        (
            mu_rates,
            ls_rates,
            mu_endo,
            ls_endo,
            bd_logits,
            diff_logits,
            mu_move,
            ls_move,
        ) = heads

        try:
            value_input, value = _generic_value_outputs(
                self._policy,
                variables,
                obs_vec,
                tf,
                population_vec,
                policy_mutation,
            )
        except ScopeParamShapeError:
            if self._individual_critic_input_profile != "compact_state":
                raise
            # Actor-only analyses do not carry the environment state needed to
            # reconstruct compact critic extras. Preserve actor features here;
            # callers can evaluate the baseline through ``individual_value``.
            value_input = self._policy.apply(
                variables,
                obs_vec,
                tf,
                population_vec,
                policy_mutation,
                method=GenericPolicy._value_input,
            )
            value = jnp.zeros((batch_size,), dtype=dtype)

        def _maybe(arr: Optional[jnp.ndarray]) -> jnp.ndarray:
            if arr is None:
                return jnp.zeros((batch_size, 0), dtype=dtype)
            return jnp.asarray(arr)

        cid: Dict[str, jnp.ndarray] = {
            "obs": jnp.asarray(obs_vec),
            "tf_pre": jnp.asarray(tf),
            "tf_post": jnp.asarray(latent),
            "rec_conc": jnp.asarray(rec_conc),
            "rec_act": jnp.asarray(rec_act),
            "n1_mu": _maybe(mu_rates),
            "n1_ls": _maybe(ls_rates),
            "n5_mu": _maybe(mu_endo),
            "n5_ls": _maybe(ls_endo),
            "n4_mu": _maybe(mu_move),
            "n4_ls": _maybe(ls_move),
            "bd_logits": _maybe(bd_logits),
            "differentiate_logits": _maybe(diff_logits),
            "value_latent": jnp.asarray(value_input),
            "value": jnp.asarray(value),
            "population_pack": _population_pack_matrix(population_vec, batch_size, dtype),
        }
        if self._policy.steering_layout:
            law = so2_velocity.distribution(obs_vec, self._policy.steering_layout, mu_move, ls_move)
            cid["deterministic_velocity"] = so2_velocity.bound_velocity(law.mean, self._policy.vmax)

        cid["logp"] = jnp.zeros((batch_size, 1), dtype=dtype)
        cid["entropy"] = jnp.zeros((batch_size, 1), dtype=dtype)
        cid["packed_action"] = jnp.zeros((batch_size, self._action_dim), dtype=dtype)
        return cid

    def sample_actions(
        self,
        params: Any,
        obs_vec: jnp.ndarray,
        tf: jnp.ndarray,
        rec_conc: jnp.ndarray,
        population_vec: Optional[jnp.ndarray] = None,
        policy_mutation: Optional[PolicyMutationState] = None,
        rng: Optional[jax.Array] = None,
    ) -> Dict[str, Any]:
        if rng is None:
            raise ValueError("sample_actions requires an RNG key.")
        params = _unwrap_params(params)
        cid = self.intermediates(
            params,
            obs_vec,
            tf,
            rec_conc,
            population_vec,
            policy_mutation=policy_mutation,
        )
        variables = {"params": params}
        if self._individual_critic_input_profile == "compact_state":
            packed_action, extras = self._policy.apply(
                variables,
                obs_vec,
                tf,
                rec_conc,
                population_vec=population_vec,
                policy_mutation=policy_mutation,
                rng=rng,
                method=GenericPolicy.actor_sample,
            )
            value = cid["value"]
        else:
            packed_action, value, extras = self._policy.apply(
                variables,
                obs_vec,
                tf,
                rec_conc,
                population_vec=population_vec,
                policy_mutation=policy_mutation,
                rng=rng,
            )

        logp = extras.get("logp")
        entropy = extras.get("entropy")
        if logp is None:
            logp_arr = jnp.zeros((packed_action.shape[0], 1), dtype=value.dtype)
        else:
            logp_arr = _ensure_2d(jnp.asarray(logp))
        if entropy is None:
            entropy_arr = jnp.zeros((packed_action.shape[0], 1), dtype=value.dtype)
        else:
            entropy_arr = _ensure_2d(jnp.asarray(entropy))

        cid.update(
            {
                "tf_post": jnp.asarray(extras.get("tf_next", cid["tf_post"])),
                "rec_act": jnp.asarray(extras.get("rec_act", cid["rec_act"])),
                "packed_action": jnp.asarray(packed_action),
                "logp": logp_arr,
                "entropy": entropy_arr,
                "value": jnp.asarray(value),
            }
        )
        components = unpack_actions(
            packed_action,
            self._policy.dims,
            self._move_dim,
            move_key="vel",
        )
        components = {k: jnp.asarray(v) for k, v in components.items()}
        return {
            "components": components,
            "packed_action": jnp.asarray(packed_action),
            "logp": logp_arr,
            "entropy": entropy_arr,
            "value": jnp.asarray(value),
            "cid": cid,
        }
