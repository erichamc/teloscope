# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Rod growth: the constants of the revised division decision, fitted to the trained (neural) policy.

    python pages/tools/sim.py 102 --study pages/analysis/fit_protuberance_formation.py --probe --out <raw>/aligned/fit

The division proposal of the neural policy is an exact probability (the Bernoulli head of the actor). It is
evaluated on 80,000 states and a logistic function of four sensed quantities is fitted to it by maximum
likelihood (cross-entropy with the neural probability as target):

    p_div = s(k1 A.B + k2 B.D + k3 |grad B| + k4 B + k0)

States. 20,000 recorded states of living cells from each of two tissues, the neural tissue
(<raw>/neural-native-<seed>.npz) and the tissue of the previous symbolic rule, refinements/rod_gradient.py
(<raw>/aligned/previous_rule/symbolic-native-<seed>.npz), worlds 67201 to 67212, hours 24 to 255 with hours from 100
drawn three times as often. Each state is used twice, as recorded and perturbed: every ligand level times a
factor between 0.8 and 1.2, every gradient size times a factor between 0.7 and 1.4, the B, C and D gradients
and the contact vector each turned by an angle drawn from a normal distribution with a standard deviation of
40 degrees. The perturbation separates inputs that vary together in the tissue.

Prints the constants and the fraction of deviance explained on each of the four sets, and writes them to
<out>/probe.npz. The same fit to the death decision explains too little on recorded states to replace the
death rule (see refinements/aligned_protuberance_formation.md).
"""
import importlib.util
from pathlib import Path
import sys

import jax
import jax.numpy as jnp
import numpy as np

spec = importlib.util.spec_from_file_location("study_protuberance_formation", Path(__file__).with_name("study_protuberance_formation.py"))
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)
RAW, PAIRS = study.RAW, study.PAIRS
COLUMNS = {"A.B": 21, "B.D": 25, "|grad B|": 9, "B": 3}


def vectors(obs):
    return np.asarray(study.vectors(jnp.asarray(obs)), float)


def encode(obs, vec):
    return np.asarray(study.encode(jnp.asarray(obs), jnp.asarray(vec)), float)


def recorded(folder, arm, rng):
    rows, hours = [], []
    for seed in range(67201, 67213):
        with np.load(folder/f"{arm}-native-{seed}.npz") as run:
            for hour in range(256):
                alive = run["alive"][hour]
                rows.append(run["obs"][hour][alive].astype(np.float32))
                hours.append(np.full(alive.sum(), hour))
    obs, hour = np.concatenate(rows), np.concatenate(hours)
    pick = rng.choice(len(obs), 40000, replace=False)
    return obs[pick].astype(float), hour[pick]


def sample(obs, hour, rng, n=20000):
    keep = (obs[:, 8] > 1e-3) & (hour >= 24)
    obs, hour = obs[keep], hour[keep]
    weight = np.where(hour >= 100, 3., 1.)
    return obs[rng.choice(len(obs), n, replace=False, p=weight/weight.sum())]


def perturb(obs, rng):
    n = len(obs)
    vec, new = vectors(obs), obs.copy()
    new[:, 2:6] *= rng.uniform(.8, 1.2, (n, 4))
    scale = np.exp(rng.uniform(-.35, .35, (n, 6)))
    scale[:, 0], scale[:, 1] = rng.uniform(.5, 1.5, n), 1.
    vec = vec*scale[:, :, None]
    vec[:, 0] *= np.minimum(1., 1./np.maximum(np.linalg.norm(vec[:, 0], axis=-1), 1e-9))[:, None]
    for i in (0, 3, 4, 5):
        angle = np.deg2rad(rng.normal(0, 40., n))
        c, s = np.cos(angle), np.sin(angle)
        v = vec[:, i].copy()
        vec[:, i, 0], vec[:, i, 1] = c*v[:, 0] - s*v[:, 1], s*v[:, 0] + c*v[:, 1]
    return encode(new, vec)


def logistic_fit(x, y):
    from scipy.optimize import minimize
    from scipy.special import expit
    design = np.c_[x, np.ones(len(x))]
    mean, sd = design.mean(0), design.std(0)
    mean[-1], sd[-1] = 0., 1.
    z = (design - mean)/sd

    def loss(w):
        t = z @ w
        return np.mean(np.logaddexp(0, t) - y*t), z.T @ (expit(t) - y)/len(y)

    w = minimize(loss, np.zeros(z.shape[1]), jac=True, method="L-BFGS-B").x
    out = w/sd
    out[-1] = w[-1] - np.sum(w[:-1]*mean[:-1]/sd[:-1])
    return out


def explained(x, y, w):
    """Fraction of the deviance of the neural probability that the logistic explains."""
    t = np.c_[x, np.ones(len(x))] @ w
    clip = np.clip(y, 1e-9, 1 - 1e-9)
    floor = -np.mean(clip*np.log(clip) + (1 - clip)*np.log(1 - clip))
    null = -np.mean(y*np.log(y.mean()) + (1 - y)*np.log(1 - y.mean()))
    return float(1 - (np.mean(np.logaddexp(0, t) - y*t) - floor)/(null - floor))


def probe(ctx):
    sim, worker = sys.modules["__main__"], sys.modules["page_worker"]
    info = sim.read(sim.AUDIT/"checkpoints.json")["clean-102"]
    art = worker.load_training_artifact(info["artifact"], load_params=True, load_train_state=False,
                                        compatibility_level="replay")
    train, options = art.training_config, art.metadata["extra"]["policy"]
    ctor = worker.build_policy_ctor(kind=options["kind"],
                                    params=worker.generic_policy_params_for_training(train, options["params"]))
    actor = worker.configure_generic_policy_for_mappo(ctor(ctx.env, "A"), train)
    tf0 = ctx.env.reset(jax.random.PRNGKey(0))[1].pops["A"].biochem.tf[0]

    @jax.jit
    def neural(o):
        tf, rec = jnp.broadcast_to(tf0, (len(o), tf0.shape[-1])), jnp.zeros((len(o), 0))
        packet = jnp.full((len(o), 18), .5).at[:, -2:].set(1.)
        return jnp.exp(actor.apply({"params": art.params_by_type["A"]}, o, tf, rec, packet,
                                   method=worker.GenericPolicy.log_prob, action_score_mask=jnp.arange(18) == study.BIRTH))

    first = np.random.default_rng(1020)
    pools = [recorded(RAW, "neural", first), recorded(RAW/"aligned"/"previous_rule", "symbolic", first)]
    second = np.random.default_rng(6)
    sets = {}
    for name, (obs, hour) in zip(("neural tissue", "previous-rule tissue"), pools):
        states = sample(obs, hour, second)
        sets[name + ", recorded"] = states
        sets[name + ", perturbed"] = perturb(states, second)
    target = {name: np.concatenate([np.asarray(neural(jnp.asarray(states[i:i + 10000], jnp.float32)), float)
                                    for i in range(0, len(states), 10000)]) for name, states in sets.items()}
    columns = list(COLUMNS.values())
    weights = logistic_fit(np.concatenate([s[:, columns] for s in sets.values()]), np.concatenate(list(target.values())))
    print("division:", dict(zip([*COLUMNS, "constant"], np.round(weights, 4))), flush=True)
    out = {"weights": weights}
    for name, states in sets.items():
        out["explained " + name] = explained(states[:, columns], target[name], weights)
        print(f"  deviance explained, {name}: {out['explained ' + name]:.3f}", flush=True)
    return out
