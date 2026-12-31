# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Build one or more paper figures from this checkout, or the full set by default. Name `submission` or `videos` to build those.

    uv run --locked --group paper python paper/build.py                 # draw every figure from the saved measurements
    uv run --locked --group paper python paper/build.py 4               # draw one figure
    uv run --locked --group paper python paper/build.py 4 --measure     # repeat its analyses first, then draw it

--measure replays the published trained and symbolic policies and replaces the saved measurements by the new ones. It
does not train a policy or fit a mechanism. The analyses of the full set take many hours.
"""
import argparse
import os
from pathlib import Path
import subprocess
import sys

PAPER = Path(__file__).resolve().parent
SUPPLEMENT = "supplement_analyses"
FIGURES = {
    **{str(n): (f"main_figures/figure{n}/build_page.py",) for n in range(1, 6)},
    "environment": (f"{SUPPLEMENT}/s_environment/build_page.py",),
    "sizecontrol": (f"{SUPPLEMENT}/s_sizecontrol/generate.py",),
    "ratio": (f"{SUPPLEMENT}/s_ratio/generate.py",),
    "spatial_optimization": (f"{SUPPLEMENT}/s_spatial_optimization/draw.py",),
    "bud": (f"{SUPPLEMENT}/s_bud/generate.py",),
    "survey_configs": (f"{SUPPLEMENT}/s_survey_configs/generate.py",),
    "survey_rollouts": (f"{SUPPLEMENT}/s_survey_rollouts/generate.py",),
    "mechanisms": (f"{SUPPLEMENT}/survey_mechanisms/generate.py",),
    "supplement": (f"{SUPPLEMENT}/assemble_supplement.py",),
}

SUBMISSION = {     # Built from the figures and only when named.
    "submission": ("submission/build.py",),
    "videos": ("submission/videos.py",),
}

MECHANISMS = f"{SUPPLEMENT}/survey_mechanisms"
# The analyses that write the saved measurements of each figure, in the order in which they run. The two constraint
# screens replay hundreds of policies and are left out: see "Repeating the analyses" in figures_manifest.md.
REPLAYS = (f"{SUPPLEMENT}/survey_task_grid/rollout_store.py",)
BUD = f"{SUPPLEMENT}/protuberance_formation"
BUD_MECHANISM = f"{BUD}/mechanism/secad-move-train2"
BUD_SCORES = (f"{BUD}/movies/two-signal/best-rollouts/score_rollouts.py",)
SIZE = (("main_figures/figure1/population_size/replay.py",),
        (f"{SUPPLEMENT}/fig2e_symbolic_refit/replay.py",))
SIZE_RESPONSES = ("main_figures/figure2/replay_population_size.py",)
SEED14 = f"{SUPPLEMENT}/fig3_seed14_no_endocytosis"
RATIO = ((f"{SEED14}/replay.py",),
         (f"{SEED14}/mutant.py",),
         (f"{SEED14}/mutant.py", "--off-diagonal", "small"),
         (f"{SEED14}/mutant.py", "--off-diagonal", "large"),
         (f"{SEED14}/receiver.py",),
         (f"{SEED14}/clean_model/model.py",),
         (f"{SEED14}/clean_model/validate.py",))
MEASURE = {
    "1": (*SIZE, SIZE_RESPONSES),
    "2": (SIZE_RESPONSES, *RATIO),
    "3": (BUD_SCORES,
          ("main_figures/figure3/build_page.py", "--frames", "paper/main_figures/figure3/frames"),
          (f"{BUD_MECHANISM}/evidence/seca-growth-response/four_input/probe_checkpoint.py",),
          (f"{BUD_MECHANISM}/evidence/seca-growth-response/four_input/measure_edge_cells.py",),
          (f"{BUD_MECHANISM}/evidence/lattice-link-protection/panel_h.py",),
          (f"{BUD_MECHANISM}/evidence/lattice-link-protection/sample_geometry.py",)),
    "4": (REPLAYS,
          (f"{MECHANISMS}/pages/analysis/measure.py", "--replays", "noisy_migration", "spot_spacing", "immune_surveillance"),
          ("main_figures/figure4/mechanism_scenes.py",)),
    "spatial_optimization": (BUD_SCORES,),
    "bud": (BUD_SCORES,
            (f"{BUD_MECHANISM}/evidence/spatial-turnover/measure.py",),
            (f"{BUD_MECHANISM}/feedback_renewal.py",),
            (f"{SUPPLEMENT}/s_bud/training_geometry.py",),
            (f"{SUPPLEMENT}/s_bud/measure_fate.py",),
            (f"{SUPPLEMENT}/s_bud/measure_pruning.py",),
            (f"{SUPPLEMENT}/s_bud/measure_steering.py",)),
    "sizecontrol": (*SIZE, (f"{SUPPLEMENT}/s_sizecontrol/replay.py",), (f"{SUPPLEMENT}/s_sizecontrol/replay_mutants.py",)),
    "ratio": (*RATIO, (f"{SEED14}/ko_model/native_check.py",), (f"{SUPPLEMENT}/s_ratio/analyze.py",)),
    "environment": ((f"{SUPPLEMENT}/s_environment/build_page.py", "--simulate"),),
    "survey_rollouts": (REPLAYS,
                        (f"{SUPPLEMENT}/survey_trajectory_grid/generate.py",),
                        (f"{SUPPLEMENT}/survey_reward_normalization/generate.py",),
                        (f"{SUPPLEMENT}/s_survey_rollouts/relay_controls.py",),
                        (f"{SUPPLEMENT}/s_survey_rollouts/measure_worlds.py",)),
    "mechanisms": ((f"{MECHANISMS}/pages/analysis/measure.py",),
                   (f"{MECHANISMS}/refined_replays.py",),
                   (f"{MECHANISMS}/measurements/current_figures/measure_worlds.py",),
                   (f"{MECHANISMS}/measurements/measure_clearance.py",),
                   (f"{MECHANISMS}/film_replay.py",),
                   (f"{MECHANISMS}/filmstrips.py",)),
}


def run(script, *args):
    print("Building", script, *args, flush=True)
    subprocess.run([sys.executable, PAPER / script, *args], cwd=PAPER.parent, check=True,
                   env=dict(os.environ, MPLBACKEND="Agg", PYTHONPATH="", WANDB_MODE="disabled"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("figures", nargs="*", help=", ".join([*FIGURES, *SUBMISSION]))
    parser.add_argument("--measure", action="store_true", help="Repeat the analyses of the figures before drawing them")
    args = parser.parse_args()
    names = args.figures or list(FIGURES)
    unknown = set(names) - FIGURES.keys() - SUBMISSION.keys()
    if unknown:
        parser.error(f"Unknown names: {sorted(unknown)}")
    if args.measure:
        for command in dict.fromkeys(command for name in names for command in MEASURE.get(name, ())):
            run(*command)
    for name in names:
        if name == "survey_rollouts":
            run(f"{SUPPLEMENT}/s_survey_rollouts/render_films.py")
        run(*(FIGURES | SUBMISSION)[name])


if __name__ == "__main__":
    main()
