# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Time synchronized, individual, already-compiled Teloscope environment ticks."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import os
import platform
import random
import subprocess
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import jax
import jax.numpy as jnp
import jaxlib
import numpy as np

import biomarl
from biomarl.config.schemas import ExperimentCfg
from biomarl.envs.adapter.marl_env import BioMAREnv
from biomarl.rewards.registry import builtin_reward_registry

HERE = Path(__file__).resolve().parent
INPUTS = HERE / "inputs"
TASKS = {"023": "scale_invariant_morphogen",
         "025": "stem_proportioning"}
WARMUPS, REPEATS = 5, 11
SEEDS = (1231, 5237, 9173)


@dataclass(frozen=True)
class Case:
    task: str = "023"
    slots: int = 128  # Stem proportioning uses total capacity across types
    side: float = 10.0
    grid: int = 64
    fields: int = 4
    batch: int = 64
    occupancy: float = 1.0  # fraction of the occupied cells sampled at this capacity


BASE = Case()
OTHER = Case(task="025", slots=156)
SWEEPS = {
    "agents": [replace(BASE, slots=n) for n in (16, 32, 64, 128, 256, 512)],
    "area": [replace(BASE, side=n * 10 / 64, grid=n) for n in (48, 64, 96, 128, 256)],
    "fields": [replace(BASE, fields=n) for n in (1, 2, 4, 8, 16)],
    "batch": [replace(BASE, batch=n) for n in (1, 4, 16, 64, 128, 256)],
    "occupancy": [replace(BASE, occupancy=f) for f in (0.25, 0.5, 1.0)],
    "fixed_grid": [replace(BASE, side=x) for x in (7.5, 10.0, 40.0)],
    "stem-proportioning": [OTHER, replace(OTHER, slots=104), replace(OTHER, slots=312),
                  replace(OTHER, grid=128, side=20.0), replace(OTHER, fields=8),
                  replace(OTHER, batch=1), replace(OTHER, batch=256)],
}


def config(case):
    raw = json.loads((INPUTS / f"{case.task}.json").read_text())
    world = raw["world"]
    old = list(world["fields"])
    names = [*old, *(f"sec{i}" for i in range(5, case.fields + 1))][:case.fields]
    world.update(size=[case.side] * 2, grid=[case.grid] * 2,
                 fields={name: world["fields"][old[i % 4]] for i, name in enumerate(names)})
    total = sum(t["max_agents"] for t in raw["types"].values())
    for t in raw["types"].values():
        t["max_agents"] = round(t["max_agents"] * case.slots / total)
        t["biochem"]["secreted"] = names
        t["observables"]["features"] = [
            f for f in t["observables"]["features"] if not f.startswith(("field:", "grad:"))
        ] + [f for n in names for f in (f"field:{n}:mean", f"grad:{n}:x", f"grad:{n}:y")]
        for key in ("secreted_prod", "secreted_decay", "secreted_release"):
            t["actions"][key + "_channels"] = names
            values = t["static_actions"][key]
            t["static_actions"][key] = {n: values[old[i % 4]] for i, n in enumerate(names)
                                        if old[i % 4] in values}
    return ExperimentCfg(**raw)


def fixture(case, env, trace, seed):
    """Prepare explicit host inputs. The same batch prefix is used at every B."""
    batch_rows = []
    nframes = len(trace["frames"])
    fidx = np.arange(case.fields) % 4
    # Sample at physical voxel centers. The baseline maps exactly to the source pixels.
    x = ((np.arange(case.grid) + 0.5) / case.grid - 0.5) * case.side + 5.0
    u = np.floor(x * 6.4).astype(int)
    valid = (u >= 0) & (u < 64)
    u = np.clip(u, 0, 63)
    for b in range(case.batch):
        rng = np.random.default_rng([seed, b])
        frame = rng.integers(nframes)
        field = trace["fields"][frame, fidx][:, u][:, :, u].copy()
        field *= (valid[:, None] & valid[None, :])
        row = dict(key=np.array([seed, b], np.uint32), tick=trace["frames"][frame].astype(np.int32),
                   fields=field, types={}, actions={})
        for ti, (t, ts) in enumerate(env.type_static.items()):
            alive = trace[f"populations/{t}/alive"][frame]
            live = np.flatnonzero(alive)
            count = max(1, round(len(live) * ts.N / len(alive) * case.occupancy))
            ids = rng.permutation(live)[:count] if count < len(live) else live
            if count > len(live):
                ids = np.resize(live, count)
            src = np.resize(ids, ts.N)
            pop = {}
            for k in ("pos", "vel", "division_elapsed", "death_elapsed", "surf", "sec", "tf"):
                prefix = "biochem" if k in ("surf", "sec", "tf") else "populations"
                arr = trace[f"{prefix}/{t}/{k}"][frame, src].copy()
                if k == "pos":
                    arr += (case.side - 10.0) / 2
                    if count > len(live):
                        extra = arr[len(live):count]
                        extra += rng.uniform(-0.1, 0.1, (count - len(live), 2))
                        # Added cells on a periodic edge wrap just as native cells do.
                        extra %= case.side
                    if np.any((arr[:count] < 0) | (arr[:count] >= case.side)):
                        raise ValueError("The populated colony does not fit the area sweep")
                if k == "sec":
                    arr = arr[:, fidx]
                arr[count:] = 0
                pop[k] = arr
            pop["count"] = np.int32(count)
            row["types"][t] = pop
            # Fixed biochemical rates with real variation between cells and environments.
            # Use a separate RNG per head to keep rates paired when channels are added.
            heads = []
            for h, (head, width) in enumerate(ts.action_dims.items()):
                r = np.random.default_rng([seed, b, ti, h, 43])
                values = r.uniform(0.1, 0.5, (width, ts.N)).T.astype(np.float32)
                if head.startswith("p_"):
                    values.fill(0.0)
                heads.append(values)
            row["actions"][t] = np.concatenate(heads, axis=1)
        batch_rows.append(row)
    return jax.tree.map(lambda *xs: np.stack(xs), *batch_rows)


class Workload:
    def __init__(self, case):
        provider = importlib.import_module("teloscope_" + TASKS[case.task] + ".rewards")
        registry = builtin_reward_registry.extend(provider.reward_provider())
        self.env = env = BioMAREnv(config(case), reward_registry=registry)
        self.case = case
        with np.load(INPUTS / f"{case.task}.npz") as source:
            self.trace = dict(source)

        def prepare(row):
            counts = {t: v["count"] for t, v in row["types"].items()}
            state = env.reset(row["key"], initial_counts=counts)[1]
            pops = {}
            for t, v in row["types"].items():
                pop = state.pops[t]
                def cast(k, old):
                    return v[k].astype(old.dtype)
                biochem = pop.biochem.replace(**{k: cast(k, getattr(pop.biochem, k))
                                                 for k in ("surf", "sec", "tf")})
                pops[t] = pop.replace(biochem=biochem, **{k: cast(k, getattr(pop, k))
                    for k in ("pos", "vel", "division_elapsed", "death_elapsed")})
            return env.rebuild_step_cache(state.replace(pops=pops, fields=row["fields"].astype(state.fields.dtype),
                                                        step_idx=row["tick"]))

        def step(state, actions):
            next_state = env.step_core_trusted(state, actions)
            return (next_state, env._observe_pack(next_state),
                    env._compute_reward_stream_packs(next_state, schedule_step_idx=state.step_idx))

        self.prepare = jax.jit(jax.vmap(prepare))
        self.step = jax.jit(jax.vmap(step))

    def run(self, seed):
        host = fixture(self.case, self.env, self.trace, seed)
        hasher = hashlib.sha256()
        for x in jax.tree.leaves(host):
            hasher.update(x.tobytes())
        row = jax.device_put(host)
        actions = row.pop("actions")
        state = self.prepare(row)
        jax.block_until_ready((state, actions))
        for _ in range(WARMUPS):
            out = jax.block_until_ready(self.step(state, actions))
        nxt, obs, rewards = out
        for leaf in [nxt.fields, *jax.tree.leaves(obs), *jax.tree.leaves(rewards)]:
            if not np.isfinite(np.asarray(leaf)).all():
                raise ValueError("Nonfinite simulation output")
        if not np.array_equal(np.asarray(nxt.step_idx), host["tick"] + 1):
            raise ValueError("Each timed call must advance exactly one tick")
        flux = np.stack([np.asarray(v).sum(axis=1) for v in nxt.field_efflux.values()]).sum(axis=0)
        if not (flux > 0).all():
            raise ValueError("A requested field was not actively secreted")
        mass = np.asarray(nxt.fields).sum(axis=(-1, -2))
        if not (mass > 0).all():
            raise ValueError("A requested field has zero extracellular mass")
        counts = sum(np.asarray(p.alive_count) for p in state.pops.values())
        contact_mask = state.cache.geometry_mask
        contacts = float(np.asarray(contact_mask).sum() / counts.sum()) if contact_mask is not None else None
        del out, nxt, obs, rewards
        # One final synchronized warmup after host diagnostics.
        jax.block_until_ready(self.step(state, actions))
        samples = []
        for _ in range(REPEATS):
            start = time.perf_counter_ns()
            out = jax.block_until_ready(self.step(state, actions))
            samples.append((time.perf_counter_ns() - start) * 1e-6)
            del out
        return dict(seed=seed, case=asdict(self.case), input_sha256=hasher.hexdigest(),
                    samples_ms=samples, alive_mean=float(counts.mean()),
                    geometry_neighbors_per_live=contacts, min_field_efflux=float(flux.min()),
                    min_field_sum=float(mass.min()), field_dtype=str(state.fields.dtype))


def identity():
    device, = jax.devices()
    if device.platform == "cpu":
        hw = subprocess.check_output(["system_profiler", "SPHardwareDataType", "-detailLevel", "mini"], text=True)
        hardware = [s.strip() for s in hw.splitlines() if s.strip().startswith(("Chip:", "Memory:", "Total Number of Cores:"))]
    else:
        hardware = subprocess.check_output(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                                            "--format=csv,noheader"], text=True).strip().splitlines()
    return dict(device=device.device_kind, backend=device.platform, hardware=hardware,
                host=platform.node(), os=platform.platform(), python=platform.python_version(),
                jax=jax.__version__, jaxlib=jaxlib.__version__,
                packages={p:importlib.metadata.version(p) for p in ("numpy", "flax")},
                job_id=os.getenv("SLURM_JOB_ID"), qos=os.getenv("SLURM_JOB_QOS"),
                source_manifest_sha256=hashlib.sha256((INPUTS / "manifest.json").read_bytes()).hexdigest(),
                benchmark_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "h200"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    meta = identity()
    if (args.device == "h200" and (meta["backend"] != "gpu" or "H200" not in meta["device"])) or (
            args.device == "cpu" and meta["backend"] != "cpu"):
        raise RuntimeError(f"Wrong device: {meta}")
    if jax.__version__ != "0.7.2" or jaxlib.__version__ != "0.7.2":
        raise RuntimeError("Both devices require JAX and jaxlib 0.7.2")
    manifest = json.loads((INPUTS / "manifest.json").read_text())
    root = Path(biomarl.__file__).resolve().parents[1]
    for name, expected in manifest["sources"].items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f"Source mismatch: {name}")
    for task in TASKS:
        for ext, key in (("npz", "fixture_sha256"), ("json", "config_sha256")):
            if hashlib.sha256((INPUTS / f"{task}.{ext}").read_bytes()).hexdigest() != manifest[task][key]:
                raise RuntimeError(f"Input mismatch: {task}.{ext}")
    result = dict(metadata=meta, warmups=WARMUPS + 1, repeats=REPEATS, rows=[])
    jobs = {}
    cases = list(dict.fromkeys(c for sweep in SWEEPS.values() for c in sweep))
    for seed in SEEDS[:1] if args.pilot else SEEDS:
        others = [c for c in cases if c != BASE]
        random.Random(seed).shuffle(others)
        order = [BASE, *others, BASE] if not args.pilot else [BASE, replace(BASE, grid=48, side=7.5), OTHER]
        for i, case in enumerate(order):
            if case not in jobs:
                jobs[case] = Workload(case)
            row = jobs[case].run(seed)
            row.update(order=i, drift_anchor=case == BASE and i > 0)
            result["rows"].append(row)
            tmp = args.output.with_suffix(".tmp")
            tmp.write_text(json.dumps(result, indent=2) + "\n")
            tmp.replace(args.output)
            print(seed, i, case, round(float(np.median(row["samples_ms"])), 3), flush=True)


if __name__ == "__main__":
    main()
