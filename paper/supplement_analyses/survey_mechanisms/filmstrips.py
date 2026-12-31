# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Render and place synchronized survey rollouts using the manuscript grid settings."""
import argparse
from collections import deque
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

from common import HERE, NEURAL, SYMBOLIC, MUTED, label, panel, read
from refined_replays import fingerprint

GRID = HERE.parent/"survey_task_grid"
ASSETS = HERE/"filmstrips"
KEPT = {"102"}              # protuberance formation: its replayed run is not published, so the saved strip stays
ARMS = ("checkpoint", "symbolic")
# Hours since reset. Slow processes span the episode. Rapid field changes are
# sampled closely enough to resolve successive phases, at the same times in both arms.
HOURS = {
    "001": (0, 54, 112, 188, 220, 250),
    "002": (0, 8, 24, 64, 128, 256),
    "003": (0, 8, 32, 64, 128, 256),
    "004": (0, 8, 16, 48, 96, 192),
    "009": (0, 4, 8, 12, 24, 48),
    "014": (0, 8, 24, 40, 64, 192),
    "017": (0, 2, 8, 32, 128, 256),
    "020": (0, 8, 32, 64, 128, 256),
    "023": (0, 12, 32, 55, 128, 256),
    "025": (0, 32, 64, 128, 256, 512),
    "032": (0, 16, 40, 64, 128, 256),
    "101": (0, 32, 64, 128, 256, 512),
    "102": (0, 64, 104, 132, 160, 256),
    "104": (0, 16, 32, 64, 128, 256),
    "105": (68, 71, 74, 77, 80, 83),
    "108": (140, 143, 146, 149, 152, 155),
    "109": (0, 16, 32, 56, 128, 256),
    "110": (0, 8, 14, 20, 26, 30),
    "123": (0, 57, 68, 79, 87, 128),
}

# Direct the eye to the visible cell identities or field for each task.
VIEWS = {
    "001": "Cell grouping as the external cue changes",
    "002": "Formation and persistence of small groups",
    "003": "Separation and merger of like-type groups",
    "004": "Assembly of a core and its surrounding shell",
    "009": "Emergence of a pole in the A field",
    "014": "Organizer cells appear on two rings",
    "017": "Emergence and spacing of spot cells",
    "020": "Extracellular concentrations of A, B and C",
    "023": "The central A domain as the colony grows",
    "025": "Expansion of two differentiated lineages",
    "032": "Approach to the target population size",
    "101": "Cell fate across a growing tissue",
    "102": "Expansion, pruning and regrowth of the colony",
    "104": "The A gradient as the tissue expands",
    "105": "Tissue-wide oscillations in secreted A",
    "108": "Movement of the A signal across the sheet",
    "109": "Movement of the cell group toward the emitter",
    "110": "Passage of the signal from inlet to outlet",
    "123": "Target appearance and clearance during sentinel patrol",
}


FILM_KEYS = {
    "001": "Orange cells. The uniform cue rises between 188 and 220 h.",
    "002": "Orange cells. The surrounding fields mark local ligand accumulation.",
    "003": "Orange, type A cells. Blue, type B cells.",
    "004": "Orange, core cells. Blue, shell cells.",
    "009": "Red field, secreted A. Brighter regions have more A.",
    "014": "Blue cells are organizers. Orange cells retain the starting fate.",
    "017": "Blue cells are spots. Orange cells are non-spots.",
    "020": "Red, blue and green fields show markers A, B and C. The positional cue ends at 64 h.",
    "023": "Red field, secreted A. Brighter regions have more A.",
    "025": "Green, stem cells. Orange and blue, the two daughter fates.",
    "032": "Orange cells. The target is 64 living cells.",
    "101": "Blue and green, stem types. Gold and purple, differentiated A and B cells.",
    "102": "Orange, living cells. Compare the surviving tissue at 160 and 256 h.",
    "104": "Red field, secreted A. The cell layer expands from the source at left.",
    "105": "Red field, secreted A. Columns sample the established tissue every three hours.",
    "108": "Red field, secreted A. Columns sample the established tissue every three hours.",
    "109": "Orange, migrating cells. Blue, emitter. Cells within two length units count as near the source.",
    "110": "Red field, imposed inlet cue. Blue field, secreted relay signal A.",
    "123": "Orange, healthy cells. Blue, sentinels. Magenta, targets.",
}


def script(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    obj = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(obj)
    return obj


def render(case, raw, out):
    from biomarl.viz.renderer import FrameSpec, TrajectoryRenderer
    grid = script("manuscript_render_settings", GRID/"generate.py")
    settings = read(GRID/"settings.json")
    task = settings["tasks"][case]
    config_values = grid.merge(settings["render"], task.get("render", {}))
    progression = read(GRID/"progression_frames.json")[case]
    config_values["extra_args"] = config_values.get("extra_args", []) + progression.get("extra_render_args", [])
    records = {}
    fields = {}
    populations = {}
    hours = HOURS[case]
    for arm in ARMS:
        path = raw/f"{case}-{arm}.npz"
        records[arm] = read(path.with_suffix(".json"))
        with np.load(path, allow_pickle=False) as arrays:
            fields[arm] = arrays["fields"]
            pops = [{} for _ in fields[arm]]
            for key in arrays.files:
                if key == "fields":
                    continue
                typ, attr = key.split("/")
                for pop, value in zip(pops, arrays[key], strict=True):
                    pop.setdefault(typ, {})[attr] = value
            populations[arm] = pops
        assert len(pops) == records[arm]["horizon"]+1 and max(hours) < len(pops)
    a, b = (records[arm] for arm in ARMS)
    for key in ("spec", "reset_sha256", "seed", "boundary", "horizon", "checkpoint"):
        assert a[key] == b[key], (case, key)
    assert a["seed"] == 67201
    np.testing.assert_array_equal(fields["checkpoint"][0], fields["symbolic"][0])
    for t, pop in populations["checkpoint"][0].items():
        for key, value in pop.items():
            np.testing.assert_array_equal(value, populations["symbolic"][0][t][key])

    centered = config_values.get("center_wrapped") and a["boundary"] == "wrap"
    renderer_class = script("manuscript_periodic_view", GRID/"periodic_view.py").PeriodicRenderer if centered else TrajectoryRenderer
    config = grid.render_config(config_values)
    alpha, gamma = config.fields.alpha, config.fields.gamma
    renderer = renderer_class(FrameSpec(**a["spec"]), config)
    renderer.config.fields.alpha, renderer.config.fields.gamma = alpha, gamma
    assert not renderer.config.layers.ligands and not renderer.config.layers.trails
    assert not any(renderer.spec.receptor_channels.values())
    # Apply the manuscript's full-episode percentile procedure to both arms
    # together, after discarding the same burn-in from each trajectory.
    burn = renderer.config.fields.scale_burn_in
    renderer.config.fields.scale_burn_in = 0
    renderer._prepare_field_scale([f for arm in ARMS for f in fields[arm][burn:]])
    renderer.config.fields.scale_burn_in = burn
    render_frame = renderer.render_centered_frame if centered else renderer.render_frame
    n = config_values["pixels"]
    mosaic = Image.new("RGB", (n*len(hours), n*2))
    for j, arm in enumerate(ARMS):
        history = populations[arm]
        contexts = renderer._prepare_frame_contexts(history)
        for i, hour in enumerate(hours):
            trails = {t:deque(maxlen=1) for t in renderer.spec.agent_types}
            frame = render_frame(history[hour], {}, fields[arm][hour], t=hour,
                                 trail_histories=trails, frame_context=contexts[hour])
            tile = Image.fromarray(frame[0] if centered else frame).convert("RGB")
            if task.get("flip_vertical"):
                tile = tile.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            assert tile.size == (n,n)
            mosaic.paste(tile,(i*n,j*n))
    dest = out/(case+".png")
    mosaic.save(dest)
    return dict(hours=hours, seed=a["seed"], reset_sha256=a["reset_sha256"], checkpoint=a["checkpoint"],
                policy_sha256=b["policy_sha256"], native_scores={arm:rec["score"] for arm,rec in records.items()},
                centered=bool(centered), backend=renderer.backend_active, sha256=fingerprint(dest))


def draw(fig, case, top=.911):
    manifest = read(ASSETS/"manifest.json")[case]
    path = ASSETS/(case+".png")
    assert tuple(manifest["hours"]) == HOURS[case] and fingerprint(path) == manifest["sha256"]
    with Image.open(path) as im:
        tiles = np.asarray(im)
    h = tiles.shape[0]//2
    assert tiles.shape[:2] == (2*h,6*h)
    panel(fig,.055,top,"A",VIEWS[case])
    width, gap, start = .131, .0045, .140
    height = width*fig.get_figwidth()/fig.get_figheight()
    y = top - .059
    for i,hour in enumerate(HOURS[case]):
        x = start + i*(width+gap)
        label(fig,x+width/2,top-.034,f"{hour} h",8.5,ha="center")
        for j in range(2):
            ax = fig.add_axes([x,y-height*(j+1)-gap*j,width,height])
            ax.imshow(tiles[j*h:(j+1)*h,i*h:(i+1)*h],interpolation="lanczos")
            ax.set_axis_off()
    for j,(name,color) in enumerate((("Neural",NEURAL),("Symbolic",SYMBOLIC))):
        label(fig,.128,y-(j+.5)*height-j*gap+.007,name,8.8,ha="right",color=color)
    bottom = y - 2*height - gap
    label(fig,.055,bottom-.012,FILM_KEYS[case]+" Both rows start from the same world.",8.4,color=MUTED)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", nargs="*", help="Task numbers (default: all but protuberance formation)")
    parser.add_argument("--raw", type=Path, default=Path(os.environ.get("TELOSCOPE_REPLAYS", HERE/"pages/cache"))/"filmstrips",
                        help="Replays written by film_replay.py")
    parser.add_argument("--out", type=Path, default=ASSETS)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    path = args.out/"manifest.json"
    records = read(path) if path.exists() else {}
    if set(args.cases) - HOURS.keys():
        parser.error("Unknown film case")
    for case in args.cases or [c for c in HOURS if c not in KEPT]:
        records[case] = render(case,args.raw,args.out)
        print(case, records[case]["backend"],flush=True)
    (args.out/"manifest.json").write_text(json.dumps(records,indent=2)+"\n")


if __name__ == "__main__":
    main()
