# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Render the full-page configuration companion to the progression triptychs."""
import hashlib
import json
from pathlib import Path
import string
import sys

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from biomarl.viz import plotting
from biomarl.viz import task_diagram as d
from draw import MAX_WIDTH_PT, released_field_rates, text_width, wrap
from survey_behavior import FILLS, SHORT, spatial, trajectory
from survey_panels import PANELS

HERE = Path(__file__).resolve().parent
GRID = HERE.parent
sys.path.insert(0, str(GRID))
from generate_time_layouts import PROGRESSION_ROWS

OUT = HERE / "survey_configurations"
PW, PH = MAX_WIDTH_PT, 792
TOP = 20
ROW = 188
DYNAMIC = {"001", "025", "032", "105", "108", "110", "123"}


def read_inputs():
    manifest = json.loads((GRID / "survey_task_grid_centered.json").read_text())
    overrides = json.loads((GRID / "progression_frames.json").read_text())
    entries = {r["survey"]: r for r in manifest["panels"] if not r.get("placeholder")}
    order = [k for row in PROGRESSION_ROWS for k in row if k]
    if len(set(order)) != len(order) or set(order) != entries.keys() or entries.keys() != PANELS.keys() or entries.keys() != overrides.keys():
        raise ValueError("The supplement must cover each selected progression task exactly once")
    families = {k: f for f in manifest["settings"]["categories"] for k in f["members"]}
    for key in order:
        entry = entries[key]
        selection = entry["selection"]
        artifact = Path(selection["local_artifact"])
        data = (artifact / "configs/experiment.json").read_bytes()
        digest = entry["rollout_provenance"]["identity"]["files"]["configs/experiment.json"]
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Saved experiment differs from the plotted run for {key}")
        config = json.loads(data)
        scopes = {t["scope"] for t in config["rewards"]["terms"].values()}
        if scopes != ({"individual", "global"} if PANELS[key].individual else {"global"}):
            raise ValueError(f"Reward scope mismatch for {key}")
        title = overrides[key].get("label", entry["label"])
        start = {}
        if key not in DYNAMIC:
            source = GRID / "cache/rollouts" / Path(entry["frame_provenance"]["rollout"]).name
            with np.load(source) as archive:
                for name in config["types"]:
                    alive = archive[f"populations/{name}/alive"][0].astype(bool)
                    start[name] = archive[f"populations/{name}/pos"][0][alive]
        yield key, (title, families[key], config, start)


def canvas(fig, x, y, width, height):
    ax = fig.add_axes([x/PW, 1-(y+height)/PH, width/PW, height/PH])
    d.canvas(ax, width, height)
    return ax


def sensing(config):
    groups = [(n,t["observables"]["features"]) for n,t in config["types"].items() if t["trainable"]]
    features = set(groups[0][1])
    if any(set(fs) != features for _,fs in groups):
        raise ValueError("Describe different sensing interfaces separately")
    prefix = (groups[0][0]+" senses ") if len(groups) < len(config["types"]) else ""
    cues = []
    produced = {field for t in config["types"].values() for field in t["actions"]["secreted_release_channels"]}
    for fn in config["exogenous"].get("functions", []):
        field = fn["output_field"]
        if f"field:{field}:mean" in features:
            cues.append(("cue" if field == "cue" else field)+" level"+(" and gradient" if f"grad:{field}:x" in features else ""))
    channels = sorted(field for field in produced if f"field:{field}:mean" in features)
    field_text = channels[0]+"–"+channels[-1][-1]+" levels"
    if all(f"grad:{field}:x" in features for field in channels):
        field_text += " and gradients"
    contact = "contact ligand amounts"
    if any(f.startswith("contactdir:") for f in features):
        contact += " and directions"
    items = [*cues, field_text, contact]
    s = prefix + ", ".join(items[:-1]) + ", and "+items[-1]+"."
    return s.replace("cue level", "Cue level", 1) if s.startswith("cue level") else s


def details(ax, panel, config):
    # Center the complete block, accounting for wrapping, single- and dual-scope rewards.
    width = ax.get_xlim()[1] - ax.get_xlim()[0]
    lines = []
    def prose(heading, value):
        for i, line in enumerate(wrap(ax, value, width-55, d.BODY_SIZE)):
            lines.append((heading if i == 0 else "", line, "prose", 9))
        lines.append(("", "", "", 3.1))
    prose("Initialization", panel.initialization)
    if panel.perturbation:
        prose("Perturbation", panel.perturbation)
    prose("Sense", sensing(config))
    prose("Objective", panel.objective)
    rewards = [("Reward", "$R="+panel.reward+"$")] if not panel.individual else [
        ("Individual", "$R_i="+panel.individual+"$"), ("Global", "$R_g="+panel.reward+"$")]
    for heading, equation in rewards:
        if text_width(ax, equation, d.BODY_SIZE) > width - 52:
            lines.append((heading, "", "", 10))
            heading = ""
        lines.append((heading, equation, "equation", 13.2))
    for definition in panel.definitions.splitlines():
        for line in wrap(ax, definition, width-2, d.BODY_SIZE):
            lines.append(("", line, "definition", 8.6))
    h = sum(line[3] for line in lines)
    if h > ROW - 36:
        raise ValueError(f"Text block exceeds panel height: {panel.objective} ({h:g} pt)")
    y = (ROW-h)/2
    for heading, value, kind, advance in lines:
        if heading:
            d.label(ax, (0,y), heading, align="left", weight="bold")
        if kind:
            offset = 0 if kind=="definition" or (kind=="equation" and not heading) else 52
            d.label(ax, (offset, y), value, align="left",
                    color=d.MUTED if kind=="definition" else d.INK)
        y += advance


def processes(ax, key, config, fields, maximum):
    """Compose the labeled action column, reserving a lower tier for cell fates."""
    types = config["types"]
    positions = {1: [82], 2: [47, 117], 3: [23, 82, 141]}
    if key == "025":
        # Center the stem cell over its division and death branches.
        xs = {"A": 23, "SC": 82, "B": 141}
    elif key == "101":
        xs = {"S": 13, "A": 40, "B": 67, "SC1": 94, "SC2": 134}
    elif key == "109":
        xs = {"A": 48, "emitter": 127}
    else:
        xs = dict(zip(types, positions[len(types)], strict=True))
    y = 74
    producers = {}
    surfaces = {}
    for name in xs:
        t = types[name]
        x = xs[name]
        d.cell(ax, (x,y), fill=FILLS[name], radius=8.5, trainable=t["trainable"])
        glyph = SHORT.get(name,name)
        d.label(ax, (x,y), glyph, weight="bold", zorder=4)
        actions = t["actions"]
        released = tuple(actions["secreted_release_channels"])
        if released:
            producers.setdefault(released, []).append(name)
        fixed = (t.get("static_actions") or {}).get("surface_prod", {})
        expressed = tuple(s for s in actions["surface_prod_channels"] if fixed.get(s,1) != 0)
        if expressed:
            surfaces.setdefault(expressed, []).append(name)

    for released, group in producers.items():
        center = np.mean([xs[name] for name in group])
        d.secreted_signals(ax, (center,36), released)
        # Converge on the shared field marks; preserve each producer's own shaft.
        ends = [center] if len(group)==1 else np.linspace(center-10,center+10,len(group))
        paths = [((xs[name], y-11), (end, 43), types[name]["actions"]["field_endocytosis_channels"])
                 for name, end in zip(group, ends, strict=True)]
        if len(group) > 2:
            # The middle producer has a vertical shaft and the others fan around it.
            verb_xy = (center+47,45)
        elif len(group) == 2:
            verb_xy = (center,58)
        else:
            verb_xy = (center+20,53)
        d.field_exchange(ax, paths, released=released, label_xy=verb_xy)

    if key == "109":
        d.label(ax,(xs["emitter"],91),"Fixed emitter")

    if key in {"017", "123"}:
        # Distinct repertoires share a caption. A ligand name appears in the
        # interaction description only when it explains the task (ligK in P).
        sites = [((xs[name], y), 8.5, ligands)
                 for ligands, group in surfaces.items() for name in group]
        if key == "017":
            d.surface_ligands(ax, sites, label_xy=(82, 97), qualifier="on each type (fixed)")
        else:
            d.surface_ligands(ax, sites, label_xy=(82, 110),
                              caption="Surface ligands\nA: 1    B: 3    C: 1")
    else:
        for ligands, group in surfaces.items():
            sites = [((xs[name], y), 8.5, ligands) for name in group]
            center = np.mean([xs[name] for name in group])
            if key in {"025", "101"}:
                # Leave the vertical branches beneath the participating cells clear.
                d.surface_ligands(ax, sites, label_xy=(xs["A" if key == "025" else "S"], 104), compact=True,
                                  qualifier="\non each type")
            else:
                d.surface_ligands(ax, sites, label_xy=(center, 95))

    for name, x in xs.items():
        t = types[name]
        random_move = (t.get("static_actions") or {}).get("random_move_scale",0) > 0
        if t["actions"]["velocity"] or random_move:
            direction = -1 if key in {"003","004"} and name=="A" else 1
            start = (x+direction*11,y)
            end = (x+direction*24,y)
            if key=="123":
                verb_xy = (x+3,y-16) if random_move else (x+24,y+7)
            elif key == "101":
                verb_xy = (end[0]-1, y-7)
            else:
                verb_xy = (end[0]+direction*12,y)
            d.action(ax,"Move randomly" if random_move else "Move",[(start,end)],label_xy=verb_xy)

    if key in {"014","017"}:
        a, b = xs["A"], xs["B"]
        arrows = [((a+11,y-2),(b-11,y-2)), ((b-11,y+2),(a+11,y+2))]
        d.action(ax,"Switch fate",arrows,label_xy=((a+b)/2,y+10))

    for name, x in xs.items():
        actions = types[name]["actions"]
        verbs = [verb for verb, field in (("Divide", "proliferation"), ("Die", "death"))
                 if actions[field]["enabled"]]
        for verb in verbs:
            side = (-1 if verb == "Divide" else 1) if len(verbs) == 2 else 0
            if len(types) == 1:
                start = (x + 10*side, y + 3)
                target = (x + 59*side, 102)
            elif key == "123":
                # Fan around the B-cell ligand names between the two branches.
                start = (x + 8*side, y + 5)
                target = (x + 39*side, 118)
            else:
                start = (x + 2*side, y + 9)
                target = (x + 13*side, 115)
            d.lifecycle_action(ax, verb, start, target, fill=FILLS[name])

    if key in {"025","101"}:
        # Stem cells choose their daughter's fate upon division.
        fate = ("SC daughters: SC, A or B" if key=="025" else
                "SC1 daughters: SC1, SC2, A, B   ·   SC2: SC2, A, B")
        d.label(ax,(82,138),fate)
    if key == "123":
        d.label(ax,(82,138),"B’s ligK can kill A or C on contact")
    for cue in config["exogenous"].get("functions", []):
        name = cue["output_field"]
        if name in {"cue","fieldX"} and key != "017":
            d.stepped_cue(ax,(25,y))
            title = "External cue" if name=="cue" else "External fieldX pulses"
        else:
            high_left = cue["params"].get("high_at_min",False)
            ax.fill([25,47,25 if high_left else 47],[122,122,116],color=d.MUTED,lw=0)
            title = f"External {name} gradient"
        if key in {"001", "110"}:
            d.label(ax, (25, y-13), title)
        else:
            d.label(ax, (54, 119), title, align="left")
    table_y = d.content_bounds(ax).y1 + 12
    d.field_rates(ax, (0, table_y), fields, max_diffusion=maximum[0], max_decay=maximum[1])


def main():
    d.apply_style()
    entries = dict(read_inputs())
    fields = {k:released_field_rates(c) for k, (_,_,c,_) in entries.items()}
    maximum = tuple(max(f[i] for fs in fields.values() for f in fs) for i in (1,2))
    OUT.mkdir(exist_ok=True)
    with PdfPages(OUT / "survey_configurations.pdf", metadata={"Title":"Survey task configurations"}) as pdf:
        index = 0
        for page, row in enumerate(PROGRESSION_ROWS, 1):
            fig = plt.figure(figsize=(PW/72, PH/72), dpi=144)
            frame = canvas(fig,0,0,PW,PH)
            columns = []
            for slot,key in enumerate(row):
                if key is None:
                    continue
                title, family, config, start = entries[key]
                panel = PANELS[key]
                y = TOP + slot*ROW
                if slot:
                    frame.plot([8,PW-8],[y-4,y-4],color="#b9c3c6",lw=.48)
                d.label(frame,(8,y+7),string.ascii_uppercase[index],size=12,weight="bold",color="#000000",align="left")
                title_baseline = y + 23
                d.label(frame,(PW/2,title_baseline),title,size=10.5,weight="bold",valign="baseline")
                d.label(frame,(PW-16,title_baseline),family["name"],align="right",
                        valign="baseline",color=d.MUTED)
                frame.plot([PW-10,PW-10],[title_baseline-7,title_baseline+1],color=family["color"],lw=2)
                # Give the multi-type action drawings in O and P wider gutters.
                left_x, middle_x, right_x = (5, 168, 350) if key in {"101", "123"} else (8, 164, 335)
                left = canvas(fig,left_x,y,152,ROW)
                d.label(left,(76,25),"Intended behavior",weight="bold")
                if key in DYNAMIC:
                    trajectory(left,key)
                else:
                    spatial(left,key,config,start)
                caption_y = d.content_bounds(left).y1 + 11
                for i,line in enumerate(wrap(left,panel.caption,151,d.BODY_SIZE)):
                    d.label(left,(76,caption_y+9*i),line,color=d.MUTED)
                middle = canvas(fig,middle_x,y,165,ROW)
                right = canvas(fig,right_x,y,PW-8-right_x,ROW)
                processes(middle,key,config,fields[key],maximum)
                details(right,panel,config)
                columns.append((left, middle, right))
                index += 1
            fig.draw_without_rendering()
            for row_columns in columns:
                for column in row_columns:
                    d.center_column(column, top=31, bottom=ROW-9)
                d.balance_column_gaps(*row_columns)
            pdf.savefig(fig)
            plotting.save_figure(fig,OUT/f"survey_configurations_{page:02d}",
                                 formats=("pdf","svg","png"),transparent=False)


if __name__ == "__main__":
    main()
