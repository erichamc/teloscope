# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Test the task contribution of slope dependence in the short-level response."""
import argparse
import json

import jax
import jax.numpy as jnp
import numpy as np

from feedback_source_discovery import CHANNELS
from feedback_summary import arm_summary
from feedback_tests import metrics
from replay import HERE, build

NAMES = ("short_slope_response", "long_slope_response", "no_local_response")


def replace_response(index, action, obs, choose, live, key, log_odds, weak_gain=.25):
    a = obs[..., 0]
    mean = jnp.sum(jnp.where(live, a, 0.)) / jnp.maximum(1, live.sum())
    poor = a < mean
    ch = jnp.array(CHANNELS)
    common = obs.at[..., 0].set(mean)
    at_mean = choose(common)[..., ch]
    # The dot and signed area scale by the same factor when either vector
    # is shortened. Gradient directions and the other vector are preserved.
    weaker = obs.at[..., 2].multiply(jnp.where(index == 0, weak_gain, 1.))
    weaker = weaker.at[..., 3].multiply(jnp.where(index == 1, weak_gain, 1.))
    weaker = weaker.at[..., 4:6].multiply(weak_gain)
    varied = choose(weaker)[..., ch]
    center = choose(weaker.at[..., 0].set(mean))[..., ch]
    if log_odds:
        def logit(value):
            p = jnp.clip(value, 1e-6, 1-1e-6)
            return jnp.log(p) - jnp.log1p(-p)
        composed = jax.nn.sigmoid(logit(at_mean) + (logit(varied) - logit(center)))
    else:
        composed = jnp.clip(at_mean + (varied-center), 0., 1.)
    raw = jnp.where(index == 2, at_mean, composed)
    on = (index >= 0) & poor & live
    result = jnp.where(on[..., None], raw, action[..., ch])
    return action.at[..., ch].set(result)


def main(log_odds, cross_cohort):
    from functools import partial
    intervene = partial(replace_response, log_odds=log_odds)
    simulate = build("reference", True, action_intervention=intervene, intervention_names=NAMES)
    simulate(3, "native", 0, 256)
    rows = []
    first = 1904 if log_odds != cross_cohort else 1872
    for seed in range(first, first+32):
        arms = {}
        for name in ("native", *NAMES):
            r = simulate(seed, name, 0, 256)
            arms[name] = metrics(r)
            live = r["prev"]
            a = r["obs"][:, :, 0]
            mean = np.where(live, a, 0.).sum(1) / np.maximum(live.sum(1), 1)
            selected = live & (a < mean[:, None])
            commands = r["action"][selected][:, CHANNELS]
            # Includes native saturation. A bound on how often clipping can
            # influence the assembled response, observable in every arm.
            arms[name]["at_boundary"] = float(((commands <= 0) | (commands >= 1)).mean())
        rows.append(dict(seed=seed, arms=arms))
    report = arm_summary(rows, "native")
    stem = "feedback-source-interaction-log-odds" if log_odds else "feedback-source-interaction"
    if cross_cohort:
        stem += "-cross"
    dest = HERE/f"evidence/{stem}.json"
    dest.write_text(json.dumps(dict(episodes=rows, summary=report), indent=1) + "\n")
    for name in report:
        print(name, report[name]["fraction_half"], report[name]["score"])


def one_hour(log_odds):
    """At the fork verify the flux change in the actual low-signal cells."""
    from functools import partial
    simulate = build("reference", True, action_intervention=partial(replace_response, log_odds=log_odds),
                     intervention_names=NAMES)
    rows = []
    for seed in range(1872, 1904):
        native = simulate(seed, "native", 0, 256)
        live = native["prev"][96]
        a = native["obs"][96, :, 0]
        poor = live & (a < a[live].mean())
        other = [k for k in range(14) if k not in CHANNELS]
        row = dict(seed=seed, cells=int(poor.sum()))
        for name in NAMES:
            changed = simulate(seed, name, 96, 97)
            np.testing.assert_array_equal(native["before"][:97], changed["before"][:97])
            np.testing.assert_array_equal(native["action"][96, :, other], changed["action"][96, :, other])
            np.testing.assert_array_equal(native["action"][96, live & ~poor], changed["action"][96, live & ~poor])
            ordinary = native["flux"][96, :, 0]
            row[name] = float((changed["flux"][96, poor, 0] - ordinary[poor]).sum(dtype=float))
        rows.append(row)
    from feedback_summary import estimate
    report = {name: estimate([row[name] for row in rows], [row["cells"] for row in rows]) for name in NAMES}
    suffix = "-log-odds" if log_odds else ""
    (HERE/f"evidence/feedback-source-interaction-fork{suffix}.json").write_text(
        json.dumps(dict(episodes=rows, summary=report), indent=1) + "\n")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log-odds", action="store_true")
    parser.add_argument("--cross-cohort", action="store_true",
                        help="Use the other 32-seed cohort to compare both conventions on shared starts")
    parser.add_argument("--one-hour", action="store_true", help="Measure deposits on the original tissue at hour 96")
    args = parser.parse_args()
    if args.one_hour:
        one_hour(args.log_odds)
    else:
        main(args.log_odds, args.cross_cohort)
