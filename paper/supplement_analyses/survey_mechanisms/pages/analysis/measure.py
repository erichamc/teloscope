# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Replay everything the task pages measure, and write the page data (pages/data).

    uv run --locked --group paper python pages/analysis/measure.py                          # all 18 tasks
    uv run --locked --group paper python pages/analysis/measure.py group_sizing --jobs 4    # one task, four processes

The trained policy and the symbolic policy of each task are simulated in matched worlds, intact and with single inputs,
actions or signals changed, and are probed cell by cell. No policy is trained, fitted or changed. TASKS lists every
replay: the conditions are defined in study_<task>.py. Replays are kept in pages/cache (TELOSCOPE_REPLAYS names another
folder) and are not repeated when they are already there. model_<task>.py then turns them into pages/data. --replays stops before
that step, and --plan prints the commands. All 18 tasks need about 11 GB and several hours on a laptop.
"""
import argparse
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tools"))
from sim import CASES, REPLAYS, RUNS, case_number

BOTH, NEURAL, SYMBOLIC = ("neural", "symbolic"), ("neural",), ("symbolic",)
Replay = namedtuple("Replay", "conditions worlds arms start steps study out policy environment first",
                    defaults=(BOTH, 67201, None, None, "", None, {}, False))
CHUNK = 6          # conditions of one process


def script(name, *args):
    return (str(HERE / name), *map(str, args))


# Replays of each task: conditions, number of worlds, policies ("arms") and first world. first=True marks replays that
# the probe of the task reads.
TASKS = {
    "cued_aggregation": [
        Replay("native hide_C_motor hide_D_motor hide_CD_motor flip_cue_motor C_level_0_motor undamp_D_motor release_C_off "
               "release_D_off release_off chem_cue_low no_drift step_cue_motor hide_D_high_motor hide_C_low_motor square "
               "square+hide_C_motor square+hide_D_motor square+hide_CD_motor square+C_level_0_motor square+undamp_D_motor "
               "square+chem_cue_low square+chem_cue_high square+speed_x0.25 square+speed_x0.5 square+speed_x0.75 "
               "square+no_drift square+hide_D_high_motor square+drift_x0.5 square+drift_x1.5 square+Cgain_x0.1 "
               "square+Cgain_x0.25 square+Cgain_x0.5 square+Cgain_x2 square+Cgain_x4 square+Dgain_x0.1 square+Dgain_x0.25 "
               "square+Dgain_x0.5 square+Dgain_x2 square+Dgain_x4 level0 level0.1 level0.2 level0.3 level0.4 level0.45 "
               "level0.5 level0.55 level0.6 level0.7 level0.8 level0.9 level1", 24),
        Replay("square+hide_AB_motor", 24, NEURAL)],
    "group_sizing": [
        Replay("native release_off release_AB_off release_CD_off release_A_off no_grad_A no_grad_C no_grad_D no_grad_CD "
               "chem_hold motor_hold release_x0.25 release_x0.5 release_x0.75 release_x1.5 read_x0.5 read_x0.75 read_x1.5 "
               "read_x2", 12),
        Replay("motor_isotropic iso_release_A_off iso_release_CD_off iso_no_grad_A iso_no_grad_C iso_no_grad_D iso_no_grad_CD "
               "iso_no_contact iso_motor_hold iso_motor_A_hold no_contact chem_A_hold motor_A_hold", 12, NEURAL),
        Replay("isopull_N1 isopull_N2 isopull_N3 isopull_N4 isopull_N6 isopull_N8 isopull_N10", 6, NEURAL, steps=112),
        Replay("static_N1 static_N2 static_N3 static_N4 static_N6 static_N8 static_N12 static_N20 pull_N1 pull_N2 pull_N3 "
               "pull_N4 pull_N6 pull_N8 pull_N10 pair_N4_d1.6 pair_N4_d2 pair_N4_d2.5 pair_N4_d3 pair_N6_d1.6 pair_N6_d2 "
               "pair_N6_d2.5 pair_N6_d3 pair_N8_d1.6 pair_N8_d2 pair_N8_d2.5 pair_N8_d3", 6, steps=112)],
    "partner_sorting": [
        Replay("native contact_x1 contact_x0 contact_x0.25 contact_x0.5 contact_x2 contact_x4 hide_A hide_pref hide_D_at_cyan "
               "hide_Dx_at_cyan hide_Dy_at_cyan level_x0 no_heading hide_A_at_cyan hide_A_at_mauve hide_C_at_mauve", 24)],
    "core_shell_assembly": [
        Replay("native S_noAlevel S_holdA3.1 S_noAgrad S_noBgrad S_noCgrad S_noDgrad C_noCgrad gap gap+S_noAlevel "
               "gap+S_noAgrad radius1.3 radius1.6 radius2.2 radius2.6 radius3.0 radius3.5 S_push0.02 S_push0.04 S_push0.06 "
               "S_push0.08 S_push0.1 S_push0.14 S_holdA0.5 S_holdA1 S_holdA1.5 S_holdA2 S_holdA2.5 S_holdA4 S_holdA5 "
               "S_Dgradx0.5 S_Dgradx2 S_Cgradx0.5 S_Cgradx2 S_noAgrad+S_noCgrad C_noDgrad C_noCgrad+C_noDgrad S_meanA "
               "S_meanAgrad", 12),
        Replay("S_noCrelease S_noBrelease+C_noBrelease S_holdB5.7 S_holdC1.33 S_holdD2.95 S_meanB S_meanBgrad "
               "S_meanB+S_meanBgrad", 12, NEURAL)],
    "noisy_migration": [
        Replay("native relocate blind_uptake low_D_uptake high_D_uptake no_B_uptake no_grad_D no_grad_B no_grad no_A_uptake "
               "uptake_x0 uptake_x0.003 uptake_x0.01 uptake_x0.03 uptake_x0.1 uptake_x0.3 uptake_x3 uptake_x10 uptake_x30 "
               "source_x0 source_x0.1 source_x0.25 source_x0.5 source_x2 source_x4 source_x8", 12),
        Replay("no_grad_Dx no_grad_Dy no_contact_sum no_contact_dir", 12, study="align_noisy_migration.py", out="axis"),
        Replay("uptake_no_Dy chem_no_y", 12, NEURAL, study="align_noisy_migration.py", out="axis")],
    "axis_selection": [
        Replay("native", 24, start=81125, first=True),
        Replay("native flat_A flat_C flat_contact flat_contactA flat_contactB flat_D contact_x0.25 contact_x0.5 contact_x0.75 "
               "contact_x1.5 hold_D_0.3 hold_D_1 hold_D_2.5 hold_D_5 hold_D_8 D_off_early D_rescue8 only_surface_scale_D_0.5 "
               "hold_C_0 hold_C_1.5 scale_D_0.25 scale_D_0.5 scale_D_2 scale_D_4 hold_B_0 dsource_hold_A_0 dsource_hold_D_0 "
               "dsource_flat_A", 24, start=81101)],
    "organizer_election": [
        Replay("native", 24, NEURAL, environment={"PAGE014_FULL": "1"}, first=True),
        Replay("native", 24, SYMBOLIC),
        Replay("slope_x0 slope_x0.5 slope_x1.5 slope_x2 slope_x3 claim_D0 claim_noD source_x0 source_x0.5 source_x2 "
               "quit_hold_contact keep_noD keep_even keep_blind uptake_low", 24),
        Replay("fate_blind_A fate_blind_B fate_blind_C fate_blind_contact release_only_D", 12, NEURAL)],
    "spot_spacing": [
        Replay("native", 6, NEURAL, out="obs", environment={"STUDY017_OBS": "1"}, first=True),
        Replay("native", 24),
        Replay("claim_blind withdraw_blind support_x0.5 support_x0.25 support_x0.1 support_x0.03 support_x0.01 support_x0 "
               "late_no_claim no_secretion evict_mature boost_blind q0_0 q0_0.005 q0_0.015 q0_0.05 q0_0.15 q0_0.4 "
               "blindq0_0.05 blindq0_0.15 claim_x0.1 claim_x0.25 claim_x0.5 claim_x2 claim_x4", 12)],
    "positional_domains": [
        Replay("native", 4, first=True),
        Replay("mask_all mask_middle", 2, first=True),
        Replay("native cue_shift_-0.08 cue_shift_-0.04 cue_shift_0.04 cue_shift_0.08 cue_first_0.08 cue_later_0.08 "
               "cue_first_-0.08 cue_later_-0.08 cue_off_1 uptake_x0 uptake_x0.01 uptake_x0.03 uptake_x0.1 uptake_x0.2 "
               "uptake_x0.3 uptake_x0.5 late_A late_B late_C mask_all mask_middle mask_right mask_block_A", 12,
               out="light", environment={"PAGE_020_LIGHT": "1"})],
    "scale_invariant_morphogen": [
        Replay("native hide_B hide_D slope_x0 slope_x0.5 slope_x2 hold_A relay_off C_fixed wash_A D_half_B cap_8 cap_16 cap_24 "
               "cap_32 cap_48 cap_64 cap_96 wash_hold_A hide_C C_x0 C_x0.5 C_x2 B_x0.6 B_x0.8 B_x0.9 B_x1.1 B_x1.25 B_x1.5 "
               "B_x2 D_x0.5 D_x0.7 D_x0.8 D_x0.9 D_x1.1 D_x1.25 D_x1.5", 12)],
    "scale_dependent_gradient": [
        Replay("native fbA_x0 fbA_x0.5 fbA_x2 pulse_A fbA_x0_pulse fbA_x0.5_pulse fbA_x2_pulse pulse_D flat_D_to_D flat_D_to_A "
               "flat_A_to_D flat_Dlevel_to_D flat_Dslope_to_D flat_Dlevel_to_A flat_Dslope_to_A place_0.5 place_1 place_1.5 "
               "place_2 place_2.5 source_A_off source_D_off source_off flat_B flat_C flat_BC old_B old_C flat_Bslope_to_D", 12)],
    "stem_proportioning": [
        Replay("native", 24),
        Replay("hide_B_div hide_C_div hide_D_div Dx0.8_div Dx0.9_div Dx1.1_div Dx1.25_div Dx1.5_div fate_D0 fate_D13 "
               "Bx0.5_div Bx0.75_div Bx0.9_div Bx1.1_div Bx1.25_div Cx0.5_div Cx1.5_div remove_half remove_half_hold_C "
               "remove_A24 remove_B24 pulse_B pulse_D pulse_pair wave terminal_B_off terminal_D_off stem_B_off stem_D_off "
               "all_C_off", 12),
        Replay("physical_bath", 8, NEURAL, start=2101, study="bath_stem_proportioning.py")],
    "population_control": [
        Replay("native", 16, environment={"STUDY_032_CELLS": "1"}, first=True),
        Replay("hide_D_birth hide_D_death hide_C_death hide_A_death hide_contact_death D_release_off hold_D_release "
               "hold_D_synthesis hide_C_birth hide_B_birth supply_x0.25 supply_x0.5 supply_x0.75 supply_x1.25 supply_x1.5 "
               "supply_x2", 16)],
    "developmental_zonation": [
        Replay("native", 24),
        Replay("fate_D1 fate_D10 fate_B2 fate_B16 fate_flat divide_D5 divide_B6 divide_C0 no_outward no_mobile mobile_D1 "
               "mobile_B2 mobile_B16 dprod_x0.5 dprod_x0.7 dprod_x1.4 dprod_x2 injury wash injury_wash", 12),
        Replay("native", 1, study="film_developmental_zonation.py", out="film")],
    "synchronized_oscillation": [
        Replay("native hold_D_at_A hold_A_at_D_synthesis hold_D_at_D_synthesis hold_A_at_D_release hold_A_at_D_uptake "
               "uptake_x0 uptake_x0.02 uptake_x0.05 uptake_x0.1 uptake_x0.25 uptake_x0.5 uptake_x0.75 uptake_x1.25", 12),
        Replay("only_A_and_D", 12, NEURAL)],
    "traveling_waves": [
        Replay("native cut_Dg_P cut_Dg_R cut_Dg_PR hold_A_at_D hold_A_at_Dall hold_A_at_Dall+flat_A_at_Dall hold_A_at_P "
               "hold_A_at_R hold_C supply supply+hold_C imprint_3 imprint_8 supply_x0.5 supply_x0.6 supply_x0.7 supply_x0.8 "
               "supply_x0.9", 12),
        Replay("supply+flat_D_at_Dall supply+cut_Dg_D supply+hold_A_at_Dall", 12, NEURAL),
        Replay("native cut_Dg_P cut_Dg_R", 12, SYMBOLIC, out="graded_D", policy="aligned_traveling_waves_graded_D.py")],
    "signal_relay": [
        Replay("native no_cue no_arrival no_return outlet_no_return early quiet early+mute6 early+mute8 early+x0.1 early+x0.15 "
               "early+x0.2 early+x0.25 early+x0.3 early+x0.4 early+x0.5 early+x0.7 early+x1.5 early+x2 early+x3 cue1 cue2 "
               "cue4 cue6 cue18 cue24 cue36", 12),
        Replay("only_A early+only_A quiet+only_A early+level_A early+only_A+x0.15 early+only_A+x0.2 early+only_A+x0.4 "
               "early+only_A+x0.7 early+only_A+x2 early+only_A+mute6 level_export no_return+level_export "
               "outlet_no_return+level_export only_A+no_return early+level_export early+level_store", 12, NEURAL)],
    "immune_surveillance": [
        Replay("native patrol_x0 patrol_x0.25 patrol_x0.5 patrol_x0.75 patrol_x1.5", 24),
        Replay("no_pursuit no_arming no_restraint arming_free no_division no_spacing no_slopes no_healthy_turn "
               "exchange_heading exchange_patrol exchange_pursuit no_slope_A no_slope_B no_slope_C no_slope_AB no_slope_BD "
               "only_slope_B only_slope_D only_slope_BD effector_x0.5 effector_x0.75 effector_x1.25 effector_x1.5 effector_x2 "
               "effector_x3", 12)],
}
# Episodes recorded with every cell's inputs before the replays, beyond the one that a probe records itself.
EPISODES = {"stem_proportioning": (*range(9), 10, 13, 17), "synchronized_oscillation": (1,)}
# Assays that change the medium or follow single molecules, and films.
WORLDS = lambda first, count: range(first, first + count)
ASSAYS = {
    "noisy_migration": [script("tags_noisy_migration.py")],
    "spot_spacing": [script("exchange_spot_spacing.py")],
    "synchronized_oscillation": [
        *(script("run_synchronized_oscillation.py", "--arm", arm, "--seeds", *WORLDS(33321, 12), *wall)
          for arm in BOTH for wall in ((), ("--wall",))),
        *(script("run_synchronized_oscillation.py", "--arm", "neural", "--seeds", *WORLDS(2161, 12), *wall) for wall in ((), ("--wall",))),
        (str(HERE.parents[1] / "film_replay.py"), "synchronized_oscillation")],
    "traveling_waves": [script("run_traveling_waves.py", "--arm", arm, "--diffusion-D", d, "--seeds", *WORLDS(67201, 12))
                        for arm in BOTH for d in (.05, .1, .3, .4)],
}
SECOND_PROBE = {"noisy_migration": ("align_noisy_migration.py", "axis")}
EXTRA_TABLES = {"noisy_migration": ["fields_noisy_migration.py"], "immune_surveillance": ["encounter_immune_surveillance.py"]}


def commands(task):
    """The commands of a task in three stages that follow each other: replays read by the probes, everything else, the tables."""
    case, tool = case_number(task), str(HERE.parent / "tools/sim.py")
    folder, study = REPLAYS / case, lambda name=None: ("--study", str(HERE / (name or f"study_{task}.py")))
    before, main = [], []
    if task in EPISODES:
        before += [((tool, task, "--record", str(seed)), {}) for seed in EPISODES[task]]
    for replay in TASKS[task]:
        seeds = [str(replay.start + i) for i in range(replay.worlds)]
        conditions = replay.conditions.split()
        for arm in replay.arms:
            for i in range(0, len(conditions), CHUNK):
                # A single condition is split over its worlds instead.
                parts = [seeds] if len(conditions) > 1 else [seeds[j:j + 12] for j in range(0, len(seeds), 12)]
                for part in parts:
                    line = (tool, task, *study(replay.study), "--arm", arm, "--conditions", *conditions[i:i + CHUNK],
                            "--seeds", *part, "--out", str(folder / replay.out))
                    if replay.steps:
                        line += ("--steps", str(replay.steps))
                    if replay.policy:
                        line += ("--policy", str(HERE.parents[1] / "refinements" / replay.policy))
                    (before if replay.first else main).append((line, replay.environment))
    probes = [(None, ""), *([SECOND_PROBE[task]] if task in SECOND_PROBE else [])]
    main = [((tool, task, *study(name), "--probe", "--out", str(folder / out)), {}) for name, out in probes] + main
    main += [(line, {}) for line in ASSAYS.get(task, [])]
    return before, main, [((str(HERE / name),), {}) for name in (f"model_{task}.py", *EXTRA_TABLES.get(task, []))]


def execute(item):
    line, environment = item
    probe = "--probe" in line and Path(line[line.index("--out") + 1], "probe.npz")
    if probe and probe.is_file():
        return
    settings = dict(os.environ, TELOSCOPE_REPLAYS=str(REPLAYS), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                    VECLIB_MAXIMUM_THREADS="1", **environment)
    result = subprocess.run([sys.executable, *line], env=settings, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.returncode:
        raise SystemExit(f"{' '.join(line)}\n{result.stdout}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tasks", nargs="*", help=f"Default: all of {', '.join(TASKS)}")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) // 2), help="Processes at a time (default: half the cores)")
    parser.add_argument("--replays", action="store_true", help="Leave pages/data as it is")
    parser.add_argument("--plan", action="store_true", help="Print the commands and stop")
    args = parser.parse_args()
    tasks = [RUNS[case_number(name)][0] for name in args.tasks or TASKS]
    stages = [[item for task in tasks for item in commands(task)[i]] for i in range(2 if args.replays else 3)]
    if args.plan:
        for line, environment in (item for stage in stages for item in stage):
            print(*(f"{k}={v}" for k, v in environment.items()), "python", *line)
        return
    for name, stage in zip(("first replays", "replays and probes", "page data"), stages):
        print(f"{name}: {len(stage)} commands", flush=True)
        with ThreadPoolExecutor(args.jobs) as pool:
            for i, _ in enumerate(pool.map(execute, stage), 1):
                if i % 25 == 0 or i == len(stage):
                    print(f"  {i} of {len(stage)}", flush=True)


assert list(TASKS) == [RUNS[case][0] for case in CASES]
if __name__ == "__main__":
    main()
