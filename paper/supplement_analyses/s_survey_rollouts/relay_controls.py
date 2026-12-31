# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Score untrained and trained signal relay policies in 64 full episodes of 96 hours.

The training reward of signal relay pays increments of a score that is complete only at the end of an episode.
Its performance is therefore the final score of full episodes. The untrained policies are three random
initializations of the network of the first training seed. The scores of the three trained policies are recorded
in survey_trajectory_grid/selection.json. They were measured on another processor, and the program stops if the
mean score of a trained policy differs from the record by more than 0.001.
"""
import argparse
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
RUNS = REPO / "tasks/signal_relay/runs"
RECORD = HERE / "relay_controls.json"
SELECTION = HERE.parent / "survey_trajectory_grid/selection.json"
WORLDS = tuple(range(64))
TOLERANCE = 1e-3  # For the mean over worlds. Processors differ in rounding, and the score lies between 0 and 1.


def evaluate(artifact, params):
    """The final score of one policy in each world, and the length of an episode."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from biomarl.agents.policies.biopolicy import GenericPolicy
    from biomarl.agents.policies.constructor import build_policy_ctor
    from biomarl.agents.policies.rollout import (build_batched_policy_sampler, build_rollout_ops,
                                                 execute_batched_policy_step)
    from biomarl.envs.adapter.critic_features import build_agent_critic_feature_packer, build_agent_critic_feature_spec
    from biomarl.envs.adapter.marl_env import BioMAREnv
    from teloscope_signal_relay.correlation import correlation_rewards
    from teloscope_signal_relay.secretion import secretion_reader

    experiment = artifact.experiment_config
    env = BioMAREnv(experiment)
    term, = (t for t in experiment.rewards.terms.values()
             if t.scope == "global" and t.kind.endswith(".correlation_v1"))
    p = term.params
    policy_ctor = build_policy_ctor(artifact.metadata["extra"]["policy"])
    names = tuple(env.types)
    sampled = tuple(t for t in names if t in params)
    samplers = {t: build_batched_policy_sampler(
        policy_ctor(env, t).apply, use_policy_mutation=bool(env.type_static[t].has_policy_mutation),
        deterministic_birth_death=False, actor_only_method=GenericPolicy.actor_sample) for t in sampled}
    spec = build_agent_critic_feature_spec(env, p.type_name)
    pack = build_agent_critic_feature_packer(env, spec, jnp.float32)
    ops = build_rollout_ops(env, all_types=names, sampled_types=sampled)
    dims = {t: int(sum(env.type_static[t].action_dims.values())) for t in names}
    sources = [block.source for block in spec.blocks]
    before = spec.blocks[:sources.index("PopulationState.pos")]
    x = sum(block.width for block in before)  # Position across the tissue, scaled to [-1, 1]
    read = secretion_reader(experiment, p)
    seeds = jax.vmap(jax.random.PRNGKey)(jnp.asarray(WORLDS, dtype=jnp.uint32))
    action_keys, reset_keys = jnp.swapaxes(jax.vmap(jax.random.split)(seeds), 0, 1)
    _, states = jax.vmap(env.reset)(reset_keys)
    cue_keys = jax.vmap(lambda k: jax.random.fold_in(k, 0))(states.exo_key)

    def step(carry, _):
        state, keys = carry
        splits = jax.vmap(lambda k: jax.random.split(k, len(sampled) + 1))(keys)
        out = execute_batched_policy_step(
            state, ops=ops, types_all=names, sampled_types=sampled, action_dims=dims, samplers=samplers,
            params_by_type=params, keys_by_type={t: splits[:, i + 1] for i, t in enumerate(sampled)},
            dtype=jnp.float32)
        cells = state.pops[p.type_name]
        return (out["next_state"], splits[:, 0]), (
            jax.vmap(pack)(state), out["actions_pack"][p.type_name], cells.alive, cells.life_id)

    @jax.jit
    def run(states, keys):
        (final, _), (features, actions, alive, life) = jax.lax.scan(step, (states, keys), None, length=p.horizon)
        cells = SimpleNamespace(critic_extras=features, actions=actions, alive=alive, life_id=life)
        output = (features[..., x] >= .8) & alive
        values = read(cells)
        increments, scores, lags = correlation_rewards(values, output, cue_keys, p, global_scope=True)
        valid = ((final.step_idx == p.horizon) & jnp.all(alive & (life == life[:1]), axis=(0, 2))
                 & jnp.all(output.sum(axis=-1) == 10, axis=0))
        # The discounted sum of the training increments must return the final score.
        discount = jnp.power(p.discount, jnp.arange(p.horizon))[:, None]
        recovered = (increments * discount).sum(axis=0) / p.discount ** (p.horizon - 1)
        # The intermediate series are returned as well, because the compiler rounds differently without them.
        return scores[-1], recovered, valid, lags[-1], scores, increments, values, output, cue_keys

    final, recovered, valid, *_ = jax.device_get(run(states, action_keys))
    np.testing.assert_allclose(final, recovered, atol=2e-6, rtol=2e-5)
    if not (valid & np.isfinite(final)).all():
        raise ValueError("Incomplete relay episode")
    return final.astype(float).tolist(), p.horizon


def worker(output):
    """Runs in the framework version of the published runs."""
    import os
    import jax
    from biomarl.agents.policies.constructor import build_policy_ctor
    from biomarl.envs.adapter.marl_env import BioMAREnv
    from biomarl.utils.io import load_training_artifact
    from biomarl.utils.policy_initialization import initialize_random_policy_params

    options = {} if os.environ.get("BIOMARL_RELEASE_STRICT") == "1" else {"allow_framework_mismatch": True}
    trained = []
    for seed in range(3):
        artifact = load_training_artifact(RUNS / f"seed{seed}", load_params=True, load_train_state=False,
                                          compatibility_level="replay", **options)
        artifact.compatibility.require("replay")
        scores, horizon = evaluate(artifact, artifact.params_by_type)
        trained.append(scores)
        if seed == 0:
            env = BioMAREnv(artifact.experiment_config)
            policy_ctor = build_policy_ctor(artifact.metadata["extra"]["policy"])
            untrained = []
            for start in range(3):
                key, _ = jax.random.split(jax.random.PRNGKey(start))
                params = initialize_random_policy_params(env, artifact.experiment_config, policy_ctor, rng_key=key)
                untrained.append(evaluate(artifact, params)[0])
    Path(output).write_text(json.dumps(dict(horizon=horizon, trained=trained, untrained=untrained)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE, help="Folder for the scores (default: this one)")
    args = parser.parse_args()
    import numpy as np
    from biomarl.release_runtime import in_runtime

    with tempfile.TemporaryDirectory() as folder:
        output = Path(folder) / "scores.json"
        in_runtime(RUNS / "seed0", [Path(__file__), "--worker", output], cwd=folder,
                   environment={"JAX_PLATFORMS": "cpu"}).check_returncode()
        found = json.loads(output.read_text())
    recorded = {r["seed"]: r["training_global_reward"] for r in json.loads(SELECTION.read_text())["runs"]
                if r["survey"] == "110"}
    errors, shifts = [], []
    for seed, values in enumerate(found["trained"]):
        if recorded[seed]["episode_seeds"] != list(WORLDS):
            raise ValueError("The recorded scores belong to other worlds")
        errors.append(float(np.max(np.abs(np.subtract(values, recorded[seed]["episode_values"])))))
        shifts.append(abs(np.mean(values) - recorded[seed]["value"]))
        print(f"Trained policy {seed}: mean score {np.mean(values):.5f}. Difference from the record: "
              f"mean {shifts[-1]:.1e}, largest of the {len(WORLDS)} worlds {errors[-1]:.1e}")
    if max(shifts) > TOLERANCE:
        raise ValueError("A trained policy does not reproduce its recorded scores")
    rows = json.loads(RECORD.read_text())
    for row, values in zip(rows, found["untrained"], strict=True):
        change = float(np.max(np.abs(np.subtract(values, row["first"]))))
        print(f"Untrained policy {row['seed']}: mean score {np.mean(values):.5f}. "
              f"Largest difference from the record: {change:.1e}")
        row.update(first=values, world_seeds=list(WORLDS), horizon=found["horizon"],
                   trained_replay_max_abs_error=errors[0])
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / RECORD.name).write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(sys.argv[2])
    else:
        main()
