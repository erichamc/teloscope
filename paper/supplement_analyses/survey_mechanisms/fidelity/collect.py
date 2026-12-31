# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""R² of intervention effects and of response functions, one of each per task, for page 1 of Fig. S_survey_mechanisms.

    python paper/supplement_analyses/survey_mechanisms/fidelity/collect.py

writes data.json beside this file (about half a minute, no simulation)

Interventions. Every cut or dose change in pages/data/NNN_worlds.csv that ran on both policies. Its effect is the
paired change in task score from the same policy's intact tissue, over the neural policy's intact score.
Developmental zonation has no score in that table, so minus its fate-count error is used. Conditions that give the
two policies different edits are left out (EXCLUDE). R² = 1 - sum (n - s)²/sum n², so 0 is the
prediction that no intervention has an effect.

Response functions. The R² of a task is the mean over its response panels, with the R² of a panel floored at 0, so
that it reads as the share of variance explained. A response panel gives the mean action of the neural policy (points)
and of the symbolic rule (dashed curve) against one sensed input, over the range the panel plots. The curves are read
from the drawn page, so they are the ones a reader sees. R² = 1 - sum (n - s)²/sum (n - mean n)² over
the plotted neural points, each weighted equally. In a panel with several curves the sums run over all of them, each
about its own mean. 0 is no better than a constant at the neural mean, or worse
than it: the value before the floor is kept as "raw". Panels that also draw a reduced model (dotted)
are predictions for the tissue and are not response panels.
"""
import importlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as student

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from atlas import ENDPOINTS, task_slug
from pages import kit

EXCLUDE = ("exchange_", "model_")     # swap a part of one policy for the other's, or replace a gate by a model
CROSSED = {("017", "Spot marker evicts a spot")}      # its page draws the two neural curves in the reverse order of the rule's


def interventions(case):
    d = pd.read_csv(HERE.parent/f"pages/data/{case}_worlds.csv", dtype={"condition": str})
    value, sign = ("score", 1) if "score" in d else ("error", -1)
    table = {arm: sign*d[d.arm == arm].pivot_table(index="seed", columns="condition", values=value) for arm in ("neural", "symbolic")}
    scale = abs(table["neural"]["native"].mean())
    rows = []
    for name in table["neural"]:
        if name == "native" or name.startswith(EXCLUDE) or name not in table["symbolic"]:
            continue
        row = dict(condition=name)
        for arm, runs in table.items():
            change = (runs[name] - runs["native"]).dropna()/scale
            assert len(change) >= 12, (case, name, arm)
            row[arm] = round(change.mean(), 5)
            row[arm + "_half"] = round(student.ppf(.975, len(change) - 1)*change.std(ddof=1)/np.sqrt(len(change)), 5)
            row[arm + "_worlds"] = len(change)
        rows.append(row)
    n, s = (np.array([r[arm] for r in rows]) for arm in ("neural", "symbolic"))
    return dict(r2=float(1 - ((n - s)**2).sum()/(n**2).sum()), measure=value, effects=rows)


def is_style(line, dash):
    pattern = line._unscaled_dash_pattern[1]
    return bool(pattern) and np.allclose(pattern, dash)


def responses(case, first):
    """The response panels on the pages of one task, the first of which has page number first."""
    built = importlib.import_module(f"pages.task_{task_slug(case)}").build(first)
    panels = []
    for number, page in enumerate(built if isinstance(built, (list, tuple)) else [built], first):
        words = [(*text.get_position(), text.get_text().replace("\n", " "), text) for text in page.fig.texts]
        letters = [(x, y, word) for x, y, word, text in words if len(word) == 1 and word.isupper() and text.get_fontsize() == kit.LETTER]
        for ax in page.plots:
            free = [line for line in ax.lines if line.get_marker() in ("None", None, "")]
            rule = [line for line in free if is_style(line, kit.STYLE["symbolic"]["ls"][1])]
            points = [line for line in ax.lines if line.get_marker() == "o" and line.get_linestyle() == "None"]
            if not rule or not points or any(is_style(line, kit.STYLE["theory"]["ls"][1]) for line in free):
                continue
            box = ax.get_position()
            heading = " ".join(word for x, y, word, _ in words if abs(x - box.x0 - box.width/2) < .02 and 0 < y - box.y1 < .03 and len(word) > 1)
            letter = min((l for l in letters if l[1] > box.y1 and l[0] < box.x0 + .01), key=lambda l: np.hypot(l[0] - box.x0, l[1] - box.y1))[2]
            assert len(rule) == len(points), (case, heading)
            if (case, heading) in CROSSED:
                points = points[::-1]
            curves = []
            for dashed, dots in zip(rule, points):
                x, n = (np.asarray(v, float) for v in dots.get_data())
                grid, s = (np.asarray(v, float) for v in dashed.get_data())
                if len(set(s)) > 1:
                    at = abs(grid[:, None] - x).argmin(axis=0)
                    assert np.allclose(grid[at], x), (case, heading)
                    s = s[at]
                else:                                             # a level line across the panel
                    s = np.full(len(x), s[0])
                assert np.isfinite(n).all() and np.isfinite(s).all(), (case, heading)
                curves.append(dict(x=x.tolist(), neural=n.tolist(), symbolic=s.tolist()))
            miss = sum(((np.array(c["neural"]) - c["symbolic"])**2).sum() for c in curves)
            spread = sum(np.var(c["neural"])*len(c["x"]) for c in curves)
            panels.append(dict(page=number, letter=letter, heading=heading, input=ax.get_xlabel().replace("\n", " "),
                               action=ax.get_ylabel().replace("\n", " "), r2=float(max(0, 1 - miss/spread)), raw=float(1 - miss/spread), curves=curves))
        plt.close(page.fig)
    assert len({(p["page"], p["letter"]) for p in panels}) == len(panels), case
    return dict(r2=float(np.mean([p["r2"] for p in panels])), panels=panels)


if __name__ == "__main__":
    kit.setup()
    first = {case: pages[0] for case, pages in json.loads((HERE.parent/"page_index.json").read_text()).items()}
    data = {case: dict(interventions=interventions(case), responses=responses(case, first[case])) for case in ENDPOINTS}
    (HERE/"data.json").write_text(json.dumps(data))
    cuts = pd.DataFrame([dict(task=ENDPOINTS[c][0], cuts=len(d["interventions"]["effects"]), r2=d["interventions"]["r2"]) for c, d in data.items()])
    print(cuts.sort_values("r2").round(3).to_string(), "\n", cuts.r2.describe().round(3).to_dict(), cuts.cuts.sum())
    units = pd.DataFrame([dict(task=ENDPOINTS[c][0], panel=f"{p['page']}{p['letter']}", heading=p["heading"], curves=len(p["curves"]), r2=p["r2"], raw=p["raw"])
                          for c, d in data.items() for p in d["responses"]["panels"]]).sort_values("raw")
    print(units.round(4).to_string(), "\n", units.r2.describe().round(3).to_dict(), "tasks", units.task.nunique(),
          "above 0.9:", (units.r2 > .9).sum(), "at the floor:", (units.raw < 0).sum())
    tasks = pd.DataFrame([dict(task=ENDPOINTS[c][0], panels=len(d["responses"]["panels"]), r2=d["responses"]["r2"])
                          for c, d in data.items()]).sort_values("r2")
    print(tasks.round(3).to_string(), "\n", tasks.r2.describe().round(3).to_dict(), "above 0.9:", (tasks.r2 > .9).sum())
