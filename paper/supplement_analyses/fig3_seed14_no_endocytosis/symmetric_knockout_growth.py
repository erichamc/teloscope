# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Evaluate the two seed-14 receivers against the archived probe measurements."""
import csv
import gzip
import json

import numpy as np
from scipy.special import expit
ROUNDING = 5e-6             # single precision differs between processors by up to 2e-6 in these probabilities
from replay import CACHE as FIELD_ROOT, checkpoint

def learned_receiver(path, t):
    """Forward evaluation of the stored fixed-type, two-hidden-layer action head."""
    config = json.loads((path / "configs/experiment.json").read_text())
    metadata = json.loads((path / "metadata.json").read_text())
    cell = config["types"][t]
    params = metadata["extra"]["policy"]["params"]
    assert list(params["policy_hidden"]) == [16, 16] and not params["receptor_gate"]
    assert cell["observables"]["features"] == ["field:secA:mean", "field:secB:mean"]
    assert cell["biochem"]["tf_init_mode"] == "orthogonal_by_type"
    assert cell["biochem"]["tf_update_alpha"] == 0
    with np.load(path / "params" / f"{t}_params.npz") as record:
        layers = dict(record)
    identity = np.eye(cell["biochem"]["tf_dim"])[metadata["environment"]["type_order"].index(t)]

    def evaluate(doses):
        x = np.column_stack((doses, np.tile(identity, (len(doses), 1))))
        for i in (0, 3):
            prefix = f"actor_net/layers_{i}/"
            x = x @ layers[prefix + "kernel"] + layers[prefix + "bias"]
            x = (x - x.mean(1, keepdims=True)) / np.sqrt(x.var(1, keepdims=True) + 1e-6)
            norm = f"actor_net/layers_{i+1}/"
            x = np.tanh(x * layers[norm + "scale"] + layers[norm + "bias"])
        return expit(x @ layers["bd_logits/kernel"] + layers["bd_logits/bias"])

    return evaluate


LEVELS = np.linspace(0, 2, 201)


def response(condition, cell, *, cross=False):
    policy = f"constraints-distinct2-{condition}-e0-t0-seed14"
    with gzip.open(FIELD_ROOT / policy / "receiver_native_h128.csv.gz", "rt") as stream:
        rows = [r for r in csv.DictReader(stream) if r["receiver"] == "reference"
                and r["intervention"] == "native" and r["cell_type"] == cell and r["N"] == "24"]
    run_id, = {r["run_id"] for r in rows}
    folder, _ = checkpoint(condition)
    assert f"distinct2-{condition}-e0-t0-p100-seed14-" in run_id
    import yaml
    assert yaml.safe_load((folder / "run.yaml").read_text())["source_run"] == run_id
    evaluate = learned_receiver(folder, cell)
    # Validate both heads, including the two knockout edges, against native probes.
    for probe, gains in [("native_fields", (1, 1)), ("KO_0", (0, 1)), ("KO_1", (1, 0))]:
        probes = [r for r in rows if r["probe"] == probe]
        assert len(probes) == 20
        fields = np.array([[float(r["L0"]), float(r["L1"])] for r in probes])
        expected = [[float(r["birth"]), float(r["death"])] for r in probes]
        np.testing.assert_allclose(evaluate(fields * gains), expected, rtol=0, atol=ROUNDING)
    balanced = [r for r in rows if r["probe"] == "native_fields" and float(r["x"]) == .5]
    assert len(balanced) == 4 and len({r["rep"] for r in balanced}) == 4
    doses = np.stack(np.meshgrid(LEVELS, LEVELS), axis=-1).reshape(-1, 2)
    outputs = np.mean([evaluate(doses * [float(r["L0"]), float(r["L1"])])
                       for r in balanced], axis=0).reshape(len(LEVELS), len(LEVELS), 2)
    middle, = np.flatnonzero(LEVELS == 1)
    vary_a = (cell == "A") != cross
    section = outputs[middle, :, :] if vary_a else outputs[:, middle, :]
    zero_probe = "KO_0" if vary_a else "KO_1"
    archived_zero = [[float(r["birth"]), float(r["death"])] for r in rows
                     if r["probe"] == zero_probe and float(r["x"]) == .5]
    assert len(archived_zero) == 4
    np.testing.assert_allclose(section[0], np.mean(archived_zero, axis=0), rtol=0, atol=ROUNDING)
    return outputs[..., 0] - outputs[..., 1], section
