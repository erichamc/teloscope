# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Cross-scale checks and provenance for the fixed survey comparison."""
import argparse
import csv
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
from replay import AUDIT, COMPARISON, HERE, module


def pole_modes(positions):
    """Steady deposition, diffusion and sampling on the actual fixed disk."""
    width, dx = 64, 10/64
    nodes = np.zeros((len(positions), width, width))
    for i, coords in enumerate(positions.astype(float)/dx - .5):
        y, x = np.floor(coords).astype(int)
        fy, fx = coords - np.floor(coords)
        nodes[i, y:y+2, x:x+2] = np.outer([1-fy, fy], [1-fx, fx])
    mu = 2 - 2*np.cos(2*np.pi*np.fft.fftfreq(width))
    def green(diffusivity):
        rate = .2 + diffusivity*(mu[:, None] + mu[None, :])/dx**2
        grid = np.fft.ifft2(np.fft.fft2(nodes) / np.expm1(rate)).real / dx**2
        return grid.reshape(len(nodes), -1) @ nodes.reshape(len(nodes), -1).T
    dist = np.linalg.norm(positions[:, None]-positions[None, :], axis=2)
    contact = np.where(dist > 0, np.maximum(0, 1-dist/.6), 0)
    contact /= contact.sum(1)[:, None]
    level = green(.02) - 1.9*green(.2)
    basis, _ = np.linalg.qr(positions-positions.mean(0))
    result = {}
    for name, op in [("intact", level + 14*contact), ("contact_removed", level)]:
        eigenvalues, vectors = np.linalg.eig(.36*.8/4*op)
        order = np.argsort(eigenvalues.real)[::-1][:3]
        result[name] = dict(gains=eigenvalues[order].real.tolist(),
                            coordinate_share=(abs(basis.T @ vectors[:,order])**2).sum(0).tolist())
    return result


def phase_forecast(raw):
    sys.path.insert(0, str(AUDIT / "resolution/108"))
    balance = module("phase_balance", AUDIT / "resolution/108/balance.py").balance
    out = {}
    for arm in ("network", "refined"):
        points = []
        for spacing in (3, 8):
            rows = []
            for path in sorted((raw / "imprints").glob(f"108-{arm}-imprint_{spacing}-*.npz")):
                with np.load(path) as data:
                    archive = io.BytesIO()
                    np.savez(archive, pos=data["A_pos"], qA=data["A_flux"][:,:,0])
                    archive.seek(0)
                    rows.append(balance(archive))
            if len(rows) != 4:
                raise ValueError("Expected four development world pairs for the phase forecast")
            points.append([float(np.median([r[k] for r in rows])) for k in ("k", "slope_local")])
        (k1, v1), (k2, v2) = points
        stable = v1 < 0 < v2 and k1 > k2
        pred = 2*np.pi*(v2-v1)/(k1*v2-k2*v1) if stable else None
        out[arm] = dict(k_and_rate=points, restoring=stable, wavelength=pred)
    return out


def verify_cohorts(raw):
    """Require each frozen arm and exact seed coverage, including failed revisions."""
    axis_arms = ["native", "initial_Aplus", "initial_Bplus", "D_off_early"]
    design = [
        ("009", "first_confirmation", 79401, "first", axis_arms),
        ("009", "second_axis", 79501, "licensed", [*axis_arms, "D_rescue8"]),
        ("009", "final_axis", 79601, "refined", [*axis_arms, "D_rescue8"]),
        ("014", "first_confirmation", 79401, "refined", ["native", "no_slope"]),
        ("108", "first_confirmation", 79401, "refined", ["native", "supply", "cut_Dg_P", "cut_Dg_R"]),
    ]
    checked = 0
    for case, folder, first, candidate, conditions in design:
        for arm in ("survey", "network", candidate):
            for condition in (["native"] if arm == "survey" else conditions):
                path = raw/folder/f"{case}-{arm}-{condition}-{first}.csv"
                with path.open() as f:
                    rows = list(csv.DictReader(f))
                seeds = [int(r["seed"]) for r in rows]
                if seeds != list(range(first, first+32)):
                    raise ValueError(f"Incomplete cohort in {path}")
                for seed, row in zip(seeds, rows):
                    with np.load(path.with_name(f"{case}-{arm}-{condition}-{seed}.npz")) as data:
                        rewards = data["global_reward"]
                        if rewards.shape != (192,) or abs(rewards.astype(float).mean()-float(row["score"])) > 1.e-10:
                            raise ValueError(f"Episode ledger differs from native score for {path}/{seed}")
                    checked += 1
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    args = parser.parse_args()
    raw = args.raw
    with np.load(raw / "final_axis/009-network-native-79601.npz") as data:
        modes = pole_modes(data["A_pos"][0])
    registry = json.loads((AUDIT / "checkpoints.json").read_text())
    report = dict(verified_confirmation_episodes=verify_cohorts(raw), axis=modes, wave=phase_forecast(raw), checkpoints={}, published_replay_max_error={})
    for case in ("009", "014", "108"):
        info = registry["clean-"+case]
        report["checkpoints"][case] = dict(artifact=Path(info["artifact"]).name, training_seed=info["training_seed"],
                                           package_digest=info["package_digest"], artifact_sha256=info["artifact_sha256"])
        for arm, folder, stem in [("network","results","checkpoint"),("survey","feedback/results","updated")]:
            saved = json.loads((COMPARISON/folder/case/(stem+".json")).read_text())["records"]
            with (raw/"published"/f"{case}-{arm}-native-67201.csv").open() as f:
                replay = {int(r["seed"]):r for r in csv.DictReader(f)}
            if {r["seed"] for r in saved} != set(replay) or len(replay) != 24:
                raise ValueError("Published world IDs do not match")
            error = max(abs(float(replay[r["seed"]][k])-v) for r in saved
                        for k,v in dict(score=r["score"], **r["endpoints"]).items())
            # Endpoints include percentages. Require agreement within half a
            # unit in the third decimal place across all world-level values.
            if error > .0005:
                raise ValueError(f"{case}/{arm} differs from the published measurement by {error}")
            report["published_replay_max_error"][f"{case}-{arm}"] = error
    report["source_sha256"] = {f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in [
        *(HERE/name for name in ("axis.py", "axis_initial.py", "axis_licensed.py", "organizer.py", "wave.py")),
        AUDIT/"checkpoint_worker.py", COMPARISON/"endpoints.py"]}
    (HERE/"model_checks.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
