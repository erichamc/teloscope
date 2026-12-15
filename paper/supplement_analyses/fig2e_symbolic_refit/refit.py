# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026).
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Refit the target-12 response from the canonical naive checkpoint and replay panel E."""
from pathlib import Path
import json
import sys

import jax
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares
from scipy.special import expit

from biomarl.agents.policies.biopolicy import GenericPolicy
from biomarl.analysis.policy_probe import load_artifact, prepare_env_and_adapters
from biomarl.analysis.symbolic import (
    PolicyProfile, SymbolicPolicyAdapter, SymbolicPolicyResult, _build_action_slices, _evaluate_policy_profiles,
)
from biomarl.analysis.types import SymbolicModel
from biomarl.viz import plotting

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[2]
BIOMARL = Path(plotting.__file__).resolve().parents[2]
RUN = BIOMARL / "wandb/run-20260414_095345-3c3qu818"
OUT = BIOMARL / "plots/figure2/time_hours"
sys.path.insert(0, str(PROJECT / "experiments/population_size/archive/biomarl_scripts_experiments"))

SCALES = (1, 5, 10, 14, 18)
# Match the five color swatches already placed in the Illustrator key.
SWATCH_POSITIONS = (.15, .15+.85*4/29, .15+.85*9/29, .15+.85*19/29, 1.0)
EPISODES = 8
HOURS = 350


def configure(cfg):
    field = cfg.world.fields["target"]
    field.init_min = field.init_max = 12
    cfg.types["A"].max_agents = 256


def response(x, pars):
    value = np.full_like(x, pars[0])
    for gain, midpoint, slope in np.asarray(pars[1:]).reshape(-1, 3):
        value += gain * expit(slope * (np.log(np.maximum(x, 1e-12)) - np.log(midpoint)))
    return value


def fit(x, y, cap):
    # Select one or two Hill transitions by BIC against the constant fit.
    candidates = [np.array([y.mean()])]
    for centers in [(1,), (2,), (4,), (.9, 1.5), (1.5, 2.), (2., 6.), (1., 4.)]:
        guess = [y[0]]
        lower, upper = [-cap], [2*cap]
        for center in centers:
            guess.extend([(y[-1]-y[0])/len(centers), center, 4.])
            lower.extend([-2*cap, .02, .1])
            upper.extend([2*cap, 100., 120.])
        result = least_squares(lambda p: response(x, p)-y, guess, bounds=(lower, upper),
                               max_nfev=1600)
        candidates.append(result.x)
    def bic(p):
        return len(x)*np.log(max(np.mean((response(x,p)-y)**2), 1e-14))+len(p)*np.log(len(x))
    return min(candidates, key=bic)


def model(pars, scale):
    expr = str(float(pars[0]))
    for gain, midpoint, slope in np.asarray(pars[1:]).reshape(-1, 3):
        expr += f" + ({gain!s})*sigmoid(({slope!s})*(log(maximum(x,1e-12))-({np.log(midpoint*scale)!s})))"
    return SymbolicModel(expression=expr, params={"expression_sanitized":expr,
                         "sanitized_feature_names":["x"], "raw_feature_names":["obs[0]"]}, score=None)


def main():
    from run_summary import _run_policy_adapter_alive_rollout

    art = load_artifact(RUN, load_params=True)
    env, adapters, params, dims_meta, meta = prepare_env_and_adapters(art, exp_cfg_override=configure)
    dims, move_dim = dims_meta["A"]
    ts = env.type_static["A"]
    assert env.step_unit == "hour" and env.step_duration == 1
    assert (ts.N, ts.pulse_max_alive)==(256,24)

    def probe(x, seed):
        _, state = env.reset(jax.random.PRNGKey(seed))
        pop = state.pops["A"]
        idx = np.flatnonzero(np.asarray(pop.alive))[0]
        def repeat(row):
            return np.repeat(np.asarray(row)[None,:], len(x), axis=0)
        obs = repeat(env._observe_pack(state)["A"][idx])
        assert obs[0,1] == 12
        obs[:,0] = x
        return _evaluate_policy_profiles(adapters["A"], params["A"], ts, dims, move_dim, meta,
            obs, repeat(pop.biochem.tf[idx]), repeat(pop.biochem.rec[idx]), repeat(env.population_pack(state)))

    grid = np.unique(np.r_[np.linspace(0,4,513),np.geomspace(4,64,129)])
    validate = (grid[1:]+grid[:-1])/2
    train, test = probe(grid,11), probe(validate,31)
    coeff = {key:fit(grid, y, 1 if key.startswith("p_") else 10) for key,y in train.items()}
    errors = {key:{"rmse":float(np.mean((response(validate,p)-test[key])**2)**.5),
                   "max_abs":float(np.max(np.abs(response(validate,p)-test[key])))}
              for key,p in coeff.items()}
    print("Held-out errors",errors,flush=True)
    (HERE/"fit.json").write_text(json.dumps({"run":RUN.name,"target":12,"parameters":
        {k:p.tolist() for k,p in coeff.items()},"held_out":errors},indent=2)+"\n")

    def rollout(adapter):
        data = _run_policy_adapter_alive_rollout(env, {"A":adapter}, params, EPISODES, HOURS, HERE, seed=1)
        return np.stack([ep.tensors["A/alive"].sum(axis=1) for ep in data.episodes])

    series = []
    for scale in SCALES:
        profiles = {key:PolicyProfile(key, grid, train[key], model(p, scale if key.startswith("p_") else 1))
                    for key,p in coeff.items()}
        adapter = SymbolicPolicyAdapter.from_symbolic_result(SymbolicPolicyResult(RUN,"A",profiles,{}),
            dims=dims,move_dim=move_dim,rec_dim=ts.R,spatial_dim=ts.D,feature_names=["obs[0]"])
        counts = rollout(adapter)
        print(scale,"pre, post, late",counts[:,198:202].tolist(),counts[:,-32:].mean(),flush=True)
        series.append(counts)
    class CheckpointActor:
        # The April critic predates the current population metadata layout.
        # The saved actor needs only its original sensory inputs for this rollout.
        def __init__(self, scale):
            self.scale = scale

        def sample_actions(self, params, obs, tf, rec, population_vec, rng, policy_mutation):
            policy = adapters["A"]._policy
            def sample(cues):
                return policy.apply({"params":params}, cues, tf, rec,
                    population_vec=population_vec, policy_mutation=policy_mutation,
                    rng=rng, method=GenericPolicy.actor_sample)
            action, extra = sample(obs)
            if self.scale != 1:
                shifted, _ = sample(obs.at[:,0].divide(self.scale))
                for name in ("p_birth", "p_die"):
                    sl = _build_action_slices(dims, move_dim)[name]
                    action = action.at[:,sl].set(shifted[:,sl])
            return {"packed_action":action,
                    "cid":{"tf_post":extra.get("tf_next", tf), "rec_act":extra["rec_act"]}}

    learned = [rollout(CheckpointActor(scale)) for scale in SCALES]
    np.savez_compressed(HERE/"replays.npz",hours=np.arange(1,HOURS+1),scales=SCALES,
                        symbolic=series,learned=learned,probe_grid=grid,validation_grid=validate,
                        **{"actor_"+k:v for k,v in test.items()})
    render()


def draw_symbolic_replays(ax, data, colors, *, alpha=1):
    np.testing.assert_array_equal(data["scales"], SCALES)
    for color, series in zip(colors, data["symbolic"], strict=True):
        ax.plot(data["hours"], series[0], color=color, lw=.7, alpha=alpha)
    ax.set(xlabel="Time (hours)", ylabel="Cells", xlim=(0,HOURS), ylim=(0,256*1.05))


def render():
    plotting.apply_style()
    plotting.set_plot_params()
    fig,ax=plt.subplots(figsize=(1,.875),constrained_layout=True)
    with np.load(HERE/"replays.npz") as data:
        draw_symbolic_replays(ax, data, plt.cm.cool(SWATCH_POSITIONS), alpha=.8)
    plotting.conform_style(ax)
    plotting.save_figure(fig,OUT/"Fig2_E_canonical_symbolic_refit",dpi=400)


if __name__=="__main__":
    if sys.argv[1:2] == ["--figure2"]:
        import subprocess
        manuscript = PROJECT / "paper/main_figures/figure2/generate.py"
        subprocess.run([sys.executable, manuscript, "--panels", "E", *sys.argv[2:]], check=True)
        sys.exit(0)
    main()
