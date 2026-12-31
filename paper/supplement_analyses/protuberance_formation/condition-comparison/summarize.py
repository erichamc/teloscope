# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Tabulate the replays of replay_components.py by rollout, policy and condition, for Extended Data Fig. 5A.

Each trained policy has equal weight within its condition. The four train_ columns, the mean reward during
training, come from training logs outside this repository. They are taken over from the saved policies.tsv.

    uv run --locked --group paper python paper/supplement_analyses/protuberance_formation/condition-comparison/summarize.py
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from replay_components import REPO, policies as trained

HERE = Path(__file__).resolve().parent
TRAINING = ["train_first_quarter", "train_last_quarter", "train_last_100", "train_slope_per_100_updates"]
LABELS = {
    "Full signaling": {
        "contact-v01": "Contact v01",
        "contact-nobasesec": "No base secretion",
        "base-adha-ppo-mb32768": "No movement",
        "contact-noadha-basesec": "No learned A–A adhesion",
        "no-motility-noadha-basesec": "No movement or learned A–A adhesion",
        "corrected-reward": "No base secretion, movement or learned A–A adhesion¹",
    },
    "Secreted signals only": {
        "v01-sec4-only": "secA–D",
        "secad-move": "secA + secD",
        "secad-nomove": "secA + secD, no movement",
        "secad-move-noadha": "secA + secD, no learned A–A adhesion",
        "secad-nomove-noadha": "secA + secD, neither action",
        "v01-sec1-only": "secA",
    },
    "Surface signaling": {
        "v01-contact4-only": "surfA–D",
        "v01-contact1-only": "surfA",
        "seca-surfa-move": "secA + surfA",
        "seca-surfa-nomove": "secA + surfA, no movement",
    },
    "Fixed base secD · growing cells produce": {
        "basefixd-seca-move": "secA",
        "basefixd-seca-surfa-move": "secA + surfA",
        "basefixd-surfa-surfb-move": "surfA + surfB",
    },
    "Dynamic transcription factors": {
        "seca-tf005": "secA",
        "surfa-tf005": "surfA",
        "seca-surfa-tf005": "secA + surfA",
    },
}
METRICS = ["score", "viability", "height_credit", "rod_credit", "extinction", "peak_height", "peak_hour"]
COMPONENTS = ["viability", "height_credit", "rod_credit", "extinction"]
ARM = {"": "Clean", "-noise": "Inherited gain variation", "-ko": "Inherited sensing KO"}


def condition_names():
    rows = []
    for family, group in LABELS.items():
        for key, label in group.items():
            arms = ARM.items() if family == "Full signaling" else [("", "Clean")]
            for suffix, arm in arms:
                rows.append(dict(condition=key + suffix, parent=key, family=family, label=label, sensing=arm))
    return pd.DataFrame(rows).set_index("condition")


def interfaces(row):
    config_dir = REPO / row["artifact"] / "configs"
    cfg = json.loads((config_dir / "experiment.json").read_text())
    train = json.loads((config_dir / "training.json").read_text())
    growing = cfg["types"]["A"]
    base = cfg["types"]["Base"]
    def channels(labels):
        return ", ".join(labels) or "none"
    def observed(cell, prefix):
        return channels(v.split(":")[1] for v in cell["observables"]["features"] if v.startswith(prefix + ":"))
    assert all(c["static_actions"]["surface_prod"].get(anchor) == 1
               for c, anchor in [(growing, "anchorA"), (base, "anchorBase")])
    assert growing["actions"]["proliferation"]["enabled"] and growing["actions"]["death"]["enabled"]
    return dict(growing_secreted=channels(growing["actions"]["secreted_release_channels"]),
                growing_senses_fields=observed(growing, "field"), growing_senses_surface=observed(growing, "contact"),
                base_secreted=channels(base["actions"]["secreted_release_channels"]),
                base_senses_surface=observed(base, "contact"), base_trainable=base["trainable"],
                movement=growing["actions"]["velocity"],
                learned_AA="adhA" in growing["actions"]["surface_prod_channels"],
                A_tf_update_alpha=growing["biochem"]["tf_update_alpha"],
                base_tf_update_alpha=base["biochem"]["tf_update_alpha"],
                ppo_minibatch=train["minibatch_size"], target_kl=train["target_kl"])



def summarize(replays, out):
    manifest = trained()
    expected = {(r["condition"], r["seed"]):r for r in manifest}
    data = pd.concat([pd.read_csv(p, sep="\t") for p in sorted(replays.glob("*.tsv"))],
                     ignore_index=True).sort_values(["condition", "training_seed", "rollout_seed"])
    keys = ["condition", "training_seed"]
    assert len(data) == len(manifest)*16
    assert data[["score","peak_height","peak_hour"]].notna().all().all()
    assert data[COMPONENTS].notna().all().all()
    assert not data.duplicated(keys + ["rollout_seed"]).any()
    assert np.allclose(data.score, data[COMPONENTS].sum(axis=1), rtol=0, atol=1e-12)
    data["reward_decomposed"] = True
    data["source"] = "checkpoint replay"
    assert (data.loc[data.peak_height == 0, "peak_hour"] == 0).all()
    groups = data.groupby(keys)
    assert set(groups.groups) == set(expected)
    for key, g in groups:
        assert g.rollout_seed.tolist() == list(range(16))
    policies = groups[METRICS].mean()
    policies["component_rollouts"] = groups.reward_decomposed.sum()
    policies["rollout_score_sd"] = groups.score.std()
    policies["rollout_score_se"] = policies.rollout_score_sd / 4
    policies["best_rollout_seed"] = data.loc[groups.score.idxmax()].set_index(keys).rollout_seed
    policies["best_rollout_score"] = groups.score.max()
    policies["artifact"] = [expected[key]["artifact"] for key in policies.index]
    policies = policies.join(pd.read_csv(HERE/"policies.tsv", sep="\t").set_index(keys)[TRAINING])
    reference = policies.loc[("v01-sec4-only", 2), "score"]
    target = reference * .9
    policies["reaches_target"] = policies.score >= target
    policies["rollouts_at_target"] = (data.set_index(keys).score >= target).groupby(level=keys).sum()
    g = policies.groupby(level="condition")
    conditions = condition_names().join(g[METRICS].mean(), validate="one_to_one")
    assert set(conditions.index) == set(policies.index.get_level_values("condition"))
    specs = {}
    for row in manifest:
        props = interfaces(row)
        assert props == specs.setdefault(row["condition"], props)
    conditions = conditions.join(pd.DataFrame.from_dict(specs, orient="index"))
    conditions = conditions.join(g[TRAINING].mean())
    conditions["component_rollouts"] = g.component_rollouts.sum()
    conditions["n_training"] = g.size()
    conditions["score_se"] = g.score.sem()
    conditions["min_policy_score"] = g.score.min()
    conditions["max_policy_score"] = g.score.max()
    conditions["best_training_seed"] = [g.score.idxmax()[k][1] for k in conditions.index]
    conditions["n_reaches_target"] = g.reaches_target.sum()
    conditions["rollouts_at_target"] = g.rollouts_at_target.sum()
    conditions["n_rollouts"] = 16 * conditions.n_training
    out.mkdir(parents=True, exist_ok=True)
    for name, table in [("rollouts",data), ("policies",policies.reset_index()),
                        ("conditions",conditions.reset_index())]:
        table.to_csv(out/(name+".tsv"), index=False, sep="\t", float_format="%.9g")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--replays", type=Path, default=HERE / "cache", help="Folder written by replay_components.py")
    parser.add_argument("--out", type=Path, default=HERE, help="Folder of the written tables")
    args = parser.parse_args()
    summarize(args.replays, args.out)
