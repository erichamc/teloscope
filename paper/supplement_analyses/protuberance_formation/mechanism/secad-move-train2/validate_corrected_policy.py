# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Validate standalone Protuberance formation controllers with the archived replay interpreter.

Examples (run from the mechanism directory):
    python validate_corrected_policy.py rollouts --actor candidate:actions --start 2336 --count 1 --output /tmp/trial.json
    python validate_corrected_policy.py local --actor reference --actor candidate.py:actions --start 2336 --count 1 --output /tmp/local.json
    python validate_corrected_policy.py phenotypes --actor reference --actor candidate:actions --start 2240 --count 1 --output /tmp/phase.json

The source-only check is optional for controllers designed to change other heads.
"""
import argparse
from functools import partial
from hashlib import sha256
import importlib
import importlib.util
import inspect
import json
from pathlib import Path
import sys
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np

from feedback_source_curves import DELTA_A, HOUR, LONG_SCALES, SHORT_SCALES, conditions, extract, probe
from feedback_source_discovery import CHANNELS
from feedback_summary import estimate
from illustrated_rollouts import OUT, metrics
from replay import HERE, MANIFEST, build

sys.path.insert(0, str(OUT))
import source_mass

PUBLISHED_SHA = "ca787ff878a49ee092b415ead6b7c1d93a1bb0a53c1b4b0cb8f95a40d0890bd8"
CONTRASTS = (
    ("source_cut", "native"),
    ("cut_with_intact_total", "source_cut"),
    ("cut_with_intact_total", "native"),
    ("intact_with_cut_total", "native"),
    ("intact_with_cut_total", "source_cut"),
)
SUMMARY_KEYS = ("tall", "height", "score", "peak", "mean_population", "final_cells",
                "births", "deaths", "mean_mass", "mean_per_live", "delta_per_live",
                "hour96_delta_per_live", "mean_intact_cut_share_distance", "mean_share_distortion")
LOCAL_COUNTS = {"plus_one_full_short": "n_dose", "plus_one_quarter_short": "n_dose",
                "full_minus_quarter_short": "n_dose", "cut_minus_intact_poor": "n_poor",
                "cut_minus_intact_live": "n_live",
                "quarter_broad_minus_intact_poor": "n_poor"}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load_file(path):
    path = path.resolve()
    name = "validation_actor_" + sha256(str(path).encode()).hexdigest()[:16]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"Cannot import controller file {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(path.parent))
    return module


def published_actions():
    primary = HERE/"policy.py"
    files = [primary, *(p for p in HERE.rglob("*.py") if p != primary)]
    for path in files:
        if path.is_file() and digest(path) == PUBLISHED_SHA:
            return load_file(path).actions
    raise FileNotFoundError("Keep the historical published source in this directory, or pass its file via --published-path.")


def resolve_actor(name, historical):
    if name == "reference":
        return None
    if name == "published":
        return historical
    module_name, sep, function_name = name.rpartition(":")
    if not sep or not module_name or not function_name:
        raise ValueError(f"Expected reference, published or module:function, got {name!r}")
    module = load_file(Path(module_name)) if module_name.endswith(".py") else importlib.import_module(module_name)
    action = getattr(module, function_name)
    if not callable(action):
        raise TypeError(f"{name} is not callable")
    return action


def actor_source(name, action):
    if action is None:
        return {"artifact":json.loads(MANIFEST.read_text())["artifact"], "manifest":str(MANIFEST)}
    # A module may export a bound callable such as functools.partial or
    # jax.jit(actions). Record the entry file even when its value is wrapped.
    if name == "published":
        path = Path(inspect.getfile(action))
    else:
        entry = name.rpartition(":")[0]
        path = Path(entry) if entry.endswith(".py") else Path(importlib.import_module(entry).__file__)
    return {"file":str(path.resolve()), "sha256":digest(path)}


def make_run(action, **options):
    if action is None:
        return build("reference", True, **options)
    # replay.build captures the chosen callable when creating the sampler.
    with patch("policy.actions", action):
        return build("symbolic", True, **options)


def fidelity(historical):
    """Compare against fixed published-source and official-reward replay anchors."""
    result = {}
    for label, action in (("reference", None), ("symbolic", historical)):
        r = make_run(action)(3, "native", 0, 256)
        actual = metrics(r, 0)
        fixture = json.loads((OUT / f"{label}.json").read_text())["seeds"]["3"]["ordinary"]["0"]
        for key, value in fixture.items():
            np.testing.assert_allclose(actual[key], value, atol=1.e-6, rtol=0.)
        # For reference, the replay additionally verifies this seed against the
        # artifact's independently archived official reward mean and peak.
        result[label] = actual
    return result


def rollout_rows(actors, seeds, rows, recorder=None):
    initial = {}
    for name, action in actors.items():
        plain = make_run(action)
        sim = make_run(action, store_action_intervention=source_mass.intervene,
                       intervention_names=source_mass.NAMES)
        for seed, row in zip(seeds, rows):
            anchor = plain(seed, "native", 0, 256)
            if seed not in initial:
                initial[seed] = {k:anchor[k][0].copy() for k in ("prev", "life", "before", "obs", "store", "age")}
            arms = {}
            for arm in source_mass.ARMS:
                r = sim(seed, arm, 0, 256)
                for k,v in initial[seed].items():
                    np.testing.assert_array_equal(r[k][0],v)
                if arm == "native":
                    for k in ("pos", "alive", "flux", "base_flux", "action", "base_action",
                              "store", "birth", "death", "height", "reward"):
                        np.testing.assert_array_equal(r[k], anchor[k])
                # Reuse the existing physical-deposit accounting and tolerance
                # checks. Its per-hour arrays do not enter the output.
                arms[arm] = source_mass.analyze(r, arm)["metrics"]
                assert all(np.isfinite(v) for v in arms[arm].values())
                if recorder is not None:
                    recorder.record(name,seed,arm,r)
            row[name] = arms
            pulse = sim(seed, "source_cut", HOUR, HOUR+1)
            for k in ("before", "prev", "life", "store", "obs"):
                np.testing.assert_array_equal(anchor[k][:HOUR+1], pulse[k][:HOUR+1])
            outside = [i for i in range(14) if i not in CHANNELS]
            np.testing.assert_array_equal(anchor["action"][HOUR,:,outside],
                                          pulse["action"][HOUR,:,outside])
            np.testing.assert_array_equal(anchor["base_flux"][HOUR], pulse["base_flux"][HOUR])
            live = anchor["prev"][HOUR]
            intact, cut = pulse["store_record"][HOUR,live,:2].astype(float).T
            actual = pulse["flux"][HOUR,live,0].astype(float)
            np.testing.assert_allclose(anchor["flux"][HOUR,live,0],intact,rtol=2.e-6,atol=2.e-6)
            np.testing.assert_allclose(actual,cut,rtol=2.e-6,atol=2.e-6)
            row.setdefault("autonomous_fork_at_96", {})[name] = dict(
                live=int(live.sum()), intact_total=float(intact.sum()),
                forecast_cut_total=float(cut.sum()), actual_cut_total=float(actual.sum()),
                cut_minus_intact_per_live=float((cut-intact).sum()/max(live.sum(),1)),
            )
        print(f"{name}: verified {len(seeds)} complete paired rollout sets", flush=True)


def rollout_summary(actors, rows):
    out = {}
    for name in actors:
        values = {k:{arm:np.array([r[name][arm][k] for r in rows]) for arm in source_mass.ARMS}
                  for k in SUMMARY_KEYS}
        per_metric = {}
        for key, by_arm in values.items():
            info = {arm:estimate(v) for arm, v in by_arm.items()}
            for left, right in CONTRASTS:
                info[f"{left}_minus_{right}"] = estimate(by_arm[left]-by_arm[right])
            per_metric[key] = info
        out[name] = per_metric
    return out


def compare_rollouts(actors, rows, comparator):
    if comparator not in actors:
        return {}
    result = {}
    for name in actors:
        if name == comparator:
            continue
        delta = {}
        for key in ("tall", "height", "score"):
            for left, right in CONTRASTS:
                pair = [r[name][left][key] - r[name][right][key]
                        - r[comparator][left][key] + r[comparator][right][key] for r in rows]
                delta[f"{key}_{left}_minus_{right}"] = estimate(pair)
        result[name] = delta
    return result


@partial(jax.jit, static_argnames=("action",))
def local_controls(action, obs, key):
    sequence = conditions(obs[None])
    chosen = jax.vmap(lambda z: action(z[0], key, "A")[:, jnp.array(CHANNELS)])(sequence)
    return jnp.moveaxis(chosen, 0, 1)


@jax.jit
def hour_key(seed):
    root, _ = jax.random.split(jax.random.PRNGKey(seed))
    def advance(key, _):
        key, a, _ = jax.random.split(key, 3)
        return key, a
    return jax.lax.scan(advance, root, None, length=HOUR+1)[1][-1]


def local_measure(source, obs, live, store, recorded):
    m = extract(source, obs, live, store, recorded)
    sums = np.array(m["dose_sum"])[:,DELTA_A.index(1.)]
    full, quarter = (sums[SHORT_SCALES.index(x)] for x in (1.,.25))
    shortfall = np.array(m["shortage_sum"])[:,-1]
    zero, weak, intact = (shortfall[LONG_SCALES.index(x)] for x in (0.,.25,1.))
    return dict(n_dose=int(m["n_dose"]), n_poor=int(m["n_shortage"]), n_live=int(live.sum()),
                plus_one_full_short=float(full), plus_one_quarter_short=float(quarter),
                full_minus_quarter_short=float(full-quarter), cut_minus_intact_poor=float(zero-intact),
                cut_minus_intact_live=float(zero-intact), quarter_broad_minus_intact_poor=float(weak-intact))


def check_source_only(action, historical, r, key):
    for cell_type, obs_key in (("A","obs"), ("Base","base_obs")):
        obs = r[obs_key][HOUR]
        a = np.asarray(action(obs,key,cell_type))
        b = np.asarray(historical(obs,key,cell_type))
        if cell_type == "A":
            assert np.isfinite(a).all() and ((0 <= a[:,CHANNELS]) & (a[:,CHANNELS] <= 1)).all()
            a = np.delete(a, CHANNELS, axis=1)
            b = np.delete(b, CHANNELS, axis=1)
        np.testing.assert_array_equal(a,b)


def local_rows(actors,seeds,rows,historical,source_only):
    # Read out the learned source on the natural checkpoint state with exactly
    # its own sampling keys and runtime context. Every other controller gets
    # these same stores, chemical readings and a shared key across its probes.
    sim = build("reference",True,fate_probe=probe)
    actual_cut = source_mass.make_run("reference",True)
    for seed,row in zip(seeds,rows):
        r = sim(seed,"native",0,256)
        fork = actual_cut(seed,"source_cut",HOUR,HOUR+1)
        for k in ("before","prev","life","store","obs"):
            np.testing.assert_array_equal(r[k][:HOUR+1], fork[k][:HOUR+1])
        live = r["prev"][HOUR]
        obs = r["obs"][HOUR]
        np.testing.assert_array_equal(live, np.any(obs != 0,axis=1))
        store = r["store"][HOUR,:,0]
        native_flux = r["flux"][HOUR,:,0]
        observed = float((fork["flux"][HOUR,live,0]-native_flux[live]).sum(dtype=float))
        learned = local_measure(r["probe"][HOUR],obs,live,store,native_flux)
        np.testing.assert_allclose(learned["cut_minus_intact_live"], observed, rtol=2.e-5, atol=1.e-5)
        row["observed_checkpoint_cut_minus_intact_total"] = observed
        for name,action in actors.items():
            if action is None:
                row[name] = learned
            else:
                key = hour_key(seed)
                if source_only:
                    check_source_only(action,historical,r,key)
                values = np.asarray(local_controls(action,obs,key))
                row[name] = local_measure(values,obs,live,store,None)
    print(f"Verified physical hour-{HOUR} forecast on {len(seeds)} common checkpoint tissues",flush=True)


def local_summary(actors,rows):
    out = {}
    for name in actors:
        info = {}
        for metric,count in LOCAL_COUNTS.items():
            counts = [r[name][count] for r in rows]
            info[metric] = estimate([r[name][metric] for r in rows],counts) if sum(counts) else None
        info["counts"] = {k:sum(r[name][k] for r in rows) for k in set(LOCAL_COUNTS.values())}
        out[name] = info
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode",choices=("rollouts","local","phenotypes"))
    p.add_argument("--actor",action="append",help="Repeat for common seeds: reference, published or module:function (also file.py:function).")
    p.add_argument("--published-path",type=Path,help="Historical comparator file. Its native results must reproduce the archived calibration.")
    p.add_argument("--start",type=int,default=2336)
    p.add_argument("--count",type=int,default=1)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--replay-bank",type=Path,help="Optionally write viewer frames from these same rollouts.")
    p.add_argument("--source-only",action="store_true",help="In local mode, require exact historical Base and all growing-cell controls outside channels 4,6,8.")
    p.add_argument("--quarter-broad",action="store_true",help="In phenotypes, also retain 25% of the broad slope in the anchored source response for all 256 hours.")
    p.add_argument("--withdrawal-renewal",action="store_true",help="In phenotypes, count paired births, deaths and net living cells after the hour-128 source cut.")
    args = p.parse_args()
    if args.count < 1 or args.start < 0 or args.start+args.count > 2**32:
        p.error("The requested nonempty seed interval must fit in uint32.")
    if args.mode != "local" and args.source_only:
        p.error("--source-only compares decisions on shared tissue in local mode.")
    if args.mode != "phenotypes" and args.quarter_broad:
        p.error("--quarter-broad is an optional whole-episode phenotype.")
    if args.mode != "phenotypes" and args.withdrawal_renewal:
        p.error("--withdrawal-renewal uses the native and late-cut phenotype traces.")
    if args.mode != "rollouts" and args.replay_bank is not None:
        p.error("--replay-bank records autonomous rollouts.")
    if args.replay_bank is not None and args.output.resolve() == args.replay_bank.resolve():
        p.error("Use distinct output paths for the metrics and replay bank.")
    names = args.actor or ["reference","published"]
    if len(set(names)) != len(names):
        p.error("Provide each actor once.")
    if args.published_path:
        historical = load_file(args.published_path).actions
    else:
        historical = published_actions()
    actors = {n:resolve_actor(n,historical) for n in names}
    seeds = list(range(args.start,args.start+args.count))
    rows = [dict(seed=s) for s in seeds]
    controls = fidelity(historical)
    recorder = None
    if args.replay_bank is not None:
        from corrected_replay_media import Recorder
        recorder = Recorder()
    output = dict(mode=args.mode, seeds=seeds, actors=names,
                  published_sha256=digest(Path(inspect.getfile(historical))),
                  archived_published_sha256=PUBLISHED_SHA,
                  actor_sources={n:actor_source(n,a) for n,a in actors.items()},
                  calibration_seed_3=controls, confidence="Paired-seed percentile bootstrap, 16000 draws, RNG 119")
    if args.mode == "rollouts":
        rollout_rows(actors,seeds,rows,recorder)
        output.update(arms=source_mass.ARMS,hours=256,tall_threshold=4.05,
                      summary=rollout_summary(actors,rows),
                      difference_of_changes_vs_reference=compare_rollouts(actors,rows,"reference"))
    elif args.mode == "local":
        local_rows(actors,seeds,rows,historical,args.source_only)
        output.update(hour=HOUR,summary=local_summary(actors,rows),source_only_checked=args.source_only,
                      units="Episode fields are sums of changes in per-cell one-hour deposit; summary uses the indicated cell count. Predicting the native broad cut reuses the natural shortfall. The +1 test fixes perpendicular gradients at native or quarter short slope, below the live mean and within slope product [9,144).")
    else:
        import corrected_policy_phenotypes as phenotypes
        phenotypes.run(actors,seeds,rows,make_run,source_mass,quarter_broad=args.quarter_broad,
                       withdrawal=args.withdrawal_renewal)
        design = dict(phenotypes.DESIGN)
        if args.withdrawal_renewal:
            design["withdrawal_renewal"] = dict(hours_after_fork=list(phenotypes.WITHDRAWAL_HOURS),
                fork="Common native tissue after hour 128. The first affected update produces the hour-129 state.",
                contrast="Cumulative admitted daughters, executed deaths and change in living growing-cell count from the fork, late cut minus native. For every seed and hour, change in count equals births minus deaths.",
                cohorts="All seeds and seeds with native attached excess height >=4.05 at hour 128. Each actor defines its own pre-cut eligible set; empty subsets yield null intervals.")
        if args.quarter_broad:
            design["quarter_broad"] = dict(gain=.25,steps=[0,256],comparison=["native","both_cut"],
                transform="Multiply the broad gradient magnitude, dot and signed area by .25 only in the below-mean shortfall correction; retain native mean-reading anchor.")
        output.update(design=design, summary=phenotypes.summarize(actors,rows))
    output["episodes"] = rows
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(output,indent=1,allow_nan=False)+"\n")
    if recorder is not None:
        args.replay_bank.parent.mkdir(parents=True,exist_ok=True)
        recorder.write(args.replay_bank,output)


if __name__=="__main__":
    main()

