# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
import copy

import pytest
import yaml

from biomarl.config.schemas import ExperimentCfg
from biomarl.utils.validate import validate_experiment_file

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs" / "experiment"
FIXTURE_CONFIG_DIR = Path(__file__).resolve().parent / "fixtures" / "experiment_configs"
DESIGN_TO_BUILD_TASK_CONFIG = (
    FIXTURE_CONFIG_DIR
    / "design_to_build_population_size_control_2d.yaml"
)


def _base_config() -> dict:
    return {
        "time": {
            "step_duration": 1.0,
            "step_unit": "hour",
        },
        "world": {
            "dim": 2,
            "size": [128.0, 128.0],
            "grid": [128, 128],
            "fields": {
                "secA": {"diffusion": 0.2, "decay": 0.01, "init": "zero"},
            },
        },
        "types": {
            "A": {
                "name": "A",
                "max_agents": 8,
                "min_initial": 2,
                "max_initial": 6,
                "physics": {"stationary": False, "vmax": 1.0, "drag": 0.1},
                "biochem": {
                    "surface": ["ligA"],
                    "secreted": ["secA"],
                    "receptors": ["rec1"],
                    "tf_dim": 2,
                    "tf_init_mode": "random_by_agent",
                },
                "contact": {"radius": 10.0, "neighbor_limit": 8, "reducers": ["mean"]},
                "observables": {"features": []},
                "actions": {
                    "velocity": False,
                    "surface_prod_channels": ["ligA"],
                    "surface_decay_channels": ["ligA"],
                    "secreted_prod_channels": ["secA"],
                    "secreted_decay_channels": ["secA"],
                    "secreted_release_channels": ["secA"],
                    "receptor_prod_channels": ["rec1"],
                    "receptor_decay_channels": ["rec1"],
                    "proliferation": {
                        "enabled": False,
                        "min_division_time": 0.0,
                        "min_division_time_unit": "hour",
                    },
                    "death": {
                        "enabled": False,
                        "min_death_time": 0.0,
                        "min_death_time_unit": "hour",
                    },
                },
            }
        },
        "rewards": {"terms": {}},
    }


def _write_config(tmp_path, data) -> Path:
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


@pytest.mark.parametrize("gate", [False, True])
def test_contact_movement_gate_loads_from_config(tmp_path, gate):
    cfg = _base_config()
    cfg["types"]["A"]["actions"].update(velocity=True, velocity_requires_contact=gate)
    exp = validate_experiment_file(_write_config(tmp_path, cfg))
    assert exp.types["A"].actions.velocity_requires_contact is gate


def test_contact_movement_gate_rejects_zero_dimensional_world(tmp_path):
    cfg = _base_config()
    cfg["world"].update(dim=0, size=[1.0], grid=[1])
    cfg["types"]["A"]["actions"]["velocity_requires_contact"] = True
    with pytest.raises(ValueError, match="velocity_requires_contact requires a spatial world"):
        validate_experiment_file(_write_config(tmp_path, cfg))


def _differentiate_config() -> dict:
    cfg = _base_config()
    template = copy.deepcopy(cfg["types"]["A"])
    for type_name in ("B", "C"):
        type_cfg = copy.deepcopy(template)
        type_cfg["name"] = type_name
        cfg["types"][type_name] = type_cfg
    cfg["types"]["A"]["actions"]["proliferation"]["enabled"] = True
    cfg["types"]["A"]["actions"]["differentiate"] = True
    cfg["types"]["A"]["actions"]["stem"] = True
    return cfg


def test_validate_experiment_file_valid_config():
    for cfg_path in (
        CONFIG_DIR / "proliferation.yaml",
        FIXTURE_CONFIG_DIR / "growth_rate_detection_ligand_split.yaml",
    ):
        exp = validate_experiment_file(cfg_path)
        assert isinstance(exp, ExperimentCfg)


def test_validate_experiment_file_accepts_rectangular_world_with_square_voxels(tmp_path):
    cfg = _base_config()
    cfg["world"]["size"] = [64.0, 128.0]
    cfg["world"]["grid"] = [128, 256]

    exp = validate_experiment_file(_write_config(tmp_path, cfg))

    assert exp.world.size == [64.0, 128.0]
    assert exp.world.grid == [128, 256]


def test_validate_experiment_file_rejects_unequal_physical_voxel_lengths(tmp_path):
    cfg = _base_config()
    cfg["world"]["size"] = [64.0, 128.0]
    cfg["world"]["grid"] = [128, 128]

    with pytest.raises(ValueError, match="equal physical voxel lengths"):
        validate_experiment_file(_write_config(tmp_path, cfg))


def test_validate_experiment_file_accepts_surface_mechanics(tmp_path):
    cfg = _base_config()
    cfg["biophysics"] = {
        "surface_mechanics": {
            "enabled": True,
            "molecules": ["ligA"],
            "adhesion_affinity": {"ligA": {"ligA": 0.5}},
            "repulsion_affinity": {"ligA": [0.25]},
            "max_pair_strength": 2.0,
        }
    }
    path = _write_config(tmp_path, cfg)

    exp = validate_experiment_file(path)

    assert exp.biophysics.surface_mechanics.enabled is True
    assert exp.biophysics.surface_mechanics.molecules == ["ligA"]


def test_validate_experiment_file_rejects_surface_mechanics_unknown_molecule(tmp_path):
    cfg = _base_config()
    cfg["biophysics"] = {
        "surface_mechanics": {
            "enabled": True,
            "molecules": ["missing"],
            "adhesion_affinity": {"missing": {"missing": 1.0}},
        }
    }
    path = _write_config(tmp_path, cfg)

    with pytest.raises(ValueError, match="surface_mechanics.molecules references unknown surface channels"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_surface_mechanics_negative_affinity(tmp_path):
    cfg = _base_config()
    cfg["biophysics"] = {
        "surface_mechanics": {
            "enabled": True,
            "molecules": ["ligA"],
            "adhesion_affinity": {"ligA": {"ligA": -1.0}},
        }
    }
    path = _write_config(tmp_path, cfg)

    with pytest.raises(ValueError, match="adhesion_affinity\\['ligA'\\]\\['ligA'\\] must be >= 0"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_mismatched_release(tmp_path):
    cfg = _base_config()
    cfg["types"]["A"]["actions"]["secreted_release_channels"] = []
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="secreted_release_channels"):
        validate_experiment_file(path)


def test_validate_experiment_file_accepts_secreted_stress_without_release_head(tmp_path):
    cfg = _base_config()
    cfg["world"]["fields"]["stress"] = {"diffusion": 0.0, "decay": 0.0, "init": "zero"}
    cfg["types"]["A"]["biochem"]["secreted"] = ["secA", "stress"]
    cfg["types"]["A"]["actions"]["secreted_prod_channels"] = ["secA"]
    cfg["types"]["A"]["actions"]["secreted_decay_channels"] = ["secA"]
    cfg["types"]["A"]["actions"]["secreted_release_channels"] = ["secA"]
    cfg["biophysics"] = {
        "machinery": {
            "production": {"enabled": True, "capacity": 10.0},
            "stress": {
                "A": {
                    "family": "secreted",
                    "channel": "stress",
                    "release_rate": 0.2,
                    "field": "stress",
                }
            },
        }
    }
    path = _write_config(tmp_path, cfg)
    exp = validate_experiment_file(path)
    assert exp.biophysics.machinery.stress["A"].channel == "stress"


def test_validate_experiment_file_rejects_stress_action_conflict(tmp_path):
    cfg = _base_config()
    cfg["types"]["A"]["biochem"]["surface"] = ["ligA", "stress"]
    cfg["types"]["A"]["actions"]["surface_prod_channels"] = ["ligA", "stress"]
    cfg["types"]["A"]["actions"]["surface_decay_channels"] = ["ligA"]
    cfg["biophysics"] = {
        "machinery": {
            "production": {"enabled": True, "capacity": 10.0},
            "stress": {"A": {"family": "surface", "channel": "stress"}},
        }
    }
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="reporter-only"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_secreted_stress_missing_release_field(tmp_path):
    cfg = _base_config()
    cfg["types"]["A"]["biochem"]["secreted"] = ["secA", "stress"]
    cfg["types"]["A"]["actions"]["secreted_prod_channels"] = ["secA"]
    cfg["types"]["A"]["actions"]["secreted_decay_channels"] = ["secA"]
    cfg["types"]["A"]["actions"]["secreted_release_channels"] = ["secA"]
    cfg["biophysics"] = {
        "machinery": {
            "production": {"enabled": True, "capacity": 10.0},
            "stress": {
                "A": {
                    "family": "secreted",
                    "channel": "stress",
                    "release_rate": 0.2,
                    "field": "missing",
                }
            },
        }
    }
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="must exist in world.fields"):
        validate_experiment_file(path)


def test_validate_experiment_file_accepts_scoped_production_and_secretion_interference(tmp_path):
    cfg = _base_config()
    cfg["biophysics"] = {
        "machinery": {
            "production": {
                "enabled": True,
                "capacity": 10.0,
                "sharpness": 4.0,
                "interference_strength": 4.0,
                "channels": ["secA"],
            },
            "secretion": {
                "enabled": True,
                "capacity": 10.0,
                "sharpness": 4.0,
                "interference_strength": 4.0,
                "channels": ["secA"],
            },
        }
    }
    path = _write_config(tmp_path, cfg)

    exp = validate_experiment_file(path)

    assert exp.biophysics.machinery.production.channels == ["secA"]
    assert exp.biophysics.machinery.production.interference_strength == pytest.approx(4.0)
    assert exp.biophysics.machinery.secretion.channels == ["secA"]
    assert exp.biophysics.machinery.secretion.interference_strength == pytest.approx(4.0)


@pytest.mark.parametrize("group", ["production", "secretion"])
def test_validate_experiment_file_rejects_unknown_scoped_machinery_channel(tmp_path, group):
    cfg = _base_config()
    cfg["biophysics"] = {
        "machinery": {
            group: {
                "enabled": True,
                "capacity": 10.0,
                "channels": ["missing"],
            }
        }
    }
    path = _write_config(tmp_path, cfg)

    with pytest.raises(ValueError, match=f"{group} action channels"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_unknown_observable(tmp_path):
    cfg = _base_config()
    cfg["types"]["A"]["observables"]["features"] = ["field:missing"]
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="unknown field 'missing'"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_negative_tf_update_alpha(tmp_path):
    cfg = _base_config()
    cfg["types"]["A"]["biochem"]["tf_update_alpha"] = -0.1
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="biochem.tf_update_alpha must be >= 0"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_legacy_physics_dt(tmp_path):
    cfg = _base_config()
    cfg["types"]["A"]["physics"]["dt"] = 1.0
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="physics.dt is no longer supported"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_legacy_boolean_lifecycle_actions(tmp_path):
    cfg = _base_config()
    cfg["types"]["A"]["actions"]["proliferation"] = True
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="actions.proliferation must be a mapping"):
        validate_experiment_file(path)


def test_validate_experiment_file_accepts_lifecycle_probabilities(tmp_path):
    cfg = _base_config()
    cfg["types"]["A"]["perturbations"] = {
        "proliferation_prob": 0.1,
        "death_prob": 0.2,
    }
    path = _write_config(tmp_path, cfg)
    exp = validate_experiment_file(path)
    assert isinstance(exp, ExperimentCfg)
    assert exp.types["A"].perturbations.proliferation_prob == pytest.approx(0.1)
    assert exp.types["A"].perturbations.death_prob == pytest.approx(0.2)


def test_validate_experiment_file_accepts_clamp_boundary_and_initial_placement(tmp_path):
    cfg = _base_config()
    cfg["world"]["boundary"] = "clamp"
    cfg["types"]["A"]["initial_placement"] = {
        "mode": "box",
        "min": [1.0, 2.0],
        "max": [3.0, 4.0],
    }

    path = _write_config(tmp_path, cfg)
    exp = validate_experiment_file(path)

    assert isinstance(exp, ExperimentCfg)
    assert exp.world.boundary == "clamp"
    assert exp.types["A"].initial_placement.mode == "box"


def test_validate_experiment_file_rejects_invalid_world_boundary(tmp_path):
    cfg = _base_config()
    cfg["world"]["boundary"] = "periodic"

    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="world.boundary"):
        validate_experiment_file(path)


def test_validate_experiment_file_accepts_spectral_wrap_field_solver(tmp_path):
    cfg = _base_config()
    cfg["world"]["boundary"] = "wrap"
    cfg["world"]["field_solver"] = {"method": "spectral_wrap"}

    path = _write_config(tmp_path, cfg)
    exp = validate_experiment_file(path)

    assert isinstance(exp, ExperimentCfg)
    assert exp.world.field_solver.method == "spectral_wrap"


def test_validate_experiment_file_accepts_implicit_lod_nonwrap_field_solver(tmp_path):
    cfg = _base_config()
    cfg["world"]["boundary"] = "reflect"
    cfg["world"]["field_solver"] = {"method": "implicit_lod"}

    path = _write_config(tmp_path, cfg)
    exp = validate_experiment_file(path)

    assert isinstance(exp, ExperimentCfg)
    assert exp.world.field_solver.method == "implicit_lod"


def test_validate_experiment_file_accepts_spectral_neumann_nonwrap_field_solver(tmp_path):
    cfg = _base_config()
    cfg["world"]["boundary"] = "reflect"
    cfg["world"]["field_solver"] = {"method": "spectral_neumann"}

    path = _write_config(tmp_path, cfg)
    exp = validate_experiment_file(path)

    assert isinstance(exp, ExperimentCfg)
    assert exp.world.field_solver.method == "spectral_neumann"


def test_validate_experiment_file_accepts_field_solver_substep_duration(tmp_path):
    cfg = _base_config()
    cfg["time"] = {"step_duration": 1.0, "step_unit": "day"}
    cfg["world"]["field_solver"] = {
        "method": "explicit",
        "substep_duration": 5.0,
        "substep_unit": "minute",
    }

    path = _write_config(tmp_path, cfg)
    exp = validate_experiment_file(path)

    assert isinstance(exp, ExperimentCfg)
    assert exp.world.field_solver.substep_duration == 5.0
    assert exp.world.field_solver.substep_unit == "minute"


def test_validate_experiment_file_rejects_non_divisible_field_solver_substep_duration(tmp_path):
    cfg = _base_config()
    cfg["time"] = {"step_duration": 1.0, "step_unit": "hour"}
    cfg["world"]["field_solver"] = {
        "method": "explicit",
        "substep_duration": 7.0,
        "substep_unit": "minute",
    }

    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="integer multiple"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_spectral_wrap_nonwrap_boundary(tmp_path):
    cfg = _base_config()
    cfg["world"]["boundary"] = "reflect"
    cfg["world"]["field_solver"] = {"method": "spectral_wrap"}

    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="spectral_wrap"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_implicit_lod_wrap_boundary(tmp_path):
    cfg = _base_config()
    cfg["world"]["boundary"] = "wrap"
    cfg["world"]["field_solver"] = {"method": "implicit_lod"}

    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="implicit_lod"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_spectral_neumann_wrap_boundary(tmp_path):
    cfg = _base_config()
    cfg["world"]["boundary"] = "wrap"
    cfg["world"]["field_solver"] = {"method": "spectral_neumann"}

    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="spectral_neumann"):
        validate_experiment_file(path)


@pytest.mark.parametrize("symmetry", ["all", "x", "y"])
def test_validate_experiment_file_accepts_world_symmetry_modes(tmp_path, symmetry):
    cfg = _base_config()
    cfg["world"]["symmetry"] = symmetry

    path = _write_config(tmp_path, cfg)
    exp = validate_experiment_file(path)

    assert exp.world.symmetry == symmetry


def test_validate_experiment_file_rejects_invalid_world_symmetry(tmp_path):
    cfg = _base_config()
    cfg["world"]["symmetry"] = "horizontal"

    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="world.symmetry"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_y_symmetry_in_1d(tmp_path):
    cfg = _base_config()
    cfg["world"]["dim"] = 1
    cfg["world"]["size"] = [128.0]
    cfg["world"]["grid"] = [128]
    cfg["world"]["symmetry"] = "y"

    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="world.symmetry='y' requires a 2D world"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_initial_placement_out_of_bounds(tmp_path):
    cfg = _base_config()
    cfg["types"]["A"]["initial_placement"] = {
        "mode": "point",
        "point": [1.0, 129.0],
    }

    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="initial_placement.point\\[1\\]"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_inverted_initial_placement_box(tmp_path):
    cfg = _base_config()
    cfg["types"]["A"]["initial_placement"] = {
        "mode": "box",
        "min": [4.0, 2.0],
        "max": [3.0, 4.0],
    }

    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="initial_placement.max\\[0\\]"):
        validate_experiment_file(path)


def test_validate_experiment_file_accepts_annulus_initial_placement(tmp_path):
    cfg = _base_config()
    cfg["types"]["A"]["initial_placement"] = {
        "mode": "annulus",
        "center": [64.0, 64.0],
        "radius_min": 10.0,
        "radius_max": 20.0,
    }

    path = _write_config(tmp_path, cfg)
    exp = validate_experiment_file(path)

    assert exp.types["A"].initial_placement.mode == "annulus"
    assert exp.types["A"].initial_placement.radius_min == pytest.approx(10.0)


def test_validate_experiment_file_accepts_equal_spaced_box_initial_placement(tmp_path):
    cfg = _base_config()
    cfg["types"]["A"]["initial_placement"] = {
        "mode": "box",
        "min": [1.0, 2.0],
        "max": [3.0, 4.0],
        "spacing": "equal",
    }

    path = _write_config(tmp_path, cfg)
    exp = validate_experiment_file(path)

    assert exp.types["A"].initial_placement.spacing == "equal"


def test_validate_experiment_file_accepts_hex_packed_annulus_initial_placement(tmp_path):
    cfg = _base_config()
    cfg["types"]["A"]["initial_placement"] = {
        "mode": "annulus",
        "center": [64.0, 64.0],
        "radius_min": 0.0,
        "radius_max": 12.0,
        "spacing": "hex",
    }

    path = _write_config(tmp_path, cfg)
    exp = validate_experiment_file(path)

    assert exp.types["A"].initial_placement.spacing == "hex"


def test_validate_experiment_file_rejects_hex_spacing_outside_filled_annulus(tmp_path):
    cfg = _base_config()
    cfg["types"]["A"]["initial_placement"] = {
        "mode": "annulus",
        "center": [64.0, 64.0],
        "radius_min": 1.0,
        "radius_max": 12.0,
        "spacing": "hex",
    }

    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="requires radius_min=0"):
        validate_experiment_file(path)


def test_validate_experiment_file_accepts_multiple_initial_placements(tmp_path):
    cfg = _base_config()
    cfg["types"]["A"]["initial_placement"] = {
        "placements": [
            {
                "mode": "box",
                "min": [0.0, 2.0],
                "max": [3.0, 4.0],
                "fraction": 0.5,
                "spacing": "equal",
            },
            {
                "mode": "box",
                "min": [5.0, 2.0],
                "max": [8.0, 4.0],
                "fraction": 0.5,
                "spacing": "equal",
            },
        ]
    }

    path = _write_config(tmp_path, cfg)
    exp = validate_experiment_file(path)

    placements = exp.types["A"].initial_placement.placements
    assert placements is not None
    assert len(placements) == 2
    assert placements[0].fraction == pytest.approx(0.5)


def test_validate_experiment_file_rejects_bad_initial_placement_fractions(tmp_path):
    cfg = _base_config()
    cfg["types"]["A"]["initial_placement"] = {
        "placements": [
            {"mode": "box", "min": [0.0, 2.0], "max": [3.0, 4.0], "fraction": 0.75},
            {"mode": "box", "min": [5.0, 2.0], "max": [8.0, 4.0], "fraction": 0.75},
        ]
    }

    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="fractions must sum to 1.0"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_bad_annulus_initial_placement(tmp_path):
    cfg = _base_config()
    cfg["types"]["A"]["initial_placement"] = {
        "mode": "annulus",
        "center": [64.0, 64.0],
        "radius_min": 20.0,
        "radius_max": 10.0,
    }

    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="radius_max must be >= initial_placement.radius_min"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_legacy_lifecycle_hazard_fields(tmp_path):
    cfg = _base_config()
    cfg["types"]["A"]["perturbations"] = {"basal_division_hazard": 0.1}
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="basal_division_hazard is no longer supported"):
        validate_experiment_file(path)


def test_validate_experiment_file_accepts_biophysical_constraints(tmp_path):
    cfg = _base_config()
    cfg["types"]["A"]["actions"]["velocity"] = True
    cfg["biophysics"] = {
        "constraints": [
            {
                "scope": "global",
                "category": "production",
                "value": 1.0e6,
                "unit": "molecule/hour",
            },
            {
                "scope": "type",
                "type": "A",
                "category": "velocity",
                "value": 20.0,
                "unit": "micron/hour",
            },
        ]
    }
    path = _write_config(tmp_path, cfg)
    exp = validate_experiment_file(path)
    assert isinstance(exp, ExperimentCfg)
    assert exp.biophysics.constraints[0].scope == "global"
    assert exp.biophysics.constraints[1].type == "A"


def test_validate_experiment_file_accepts_cell_radius_biophysical_constraint(tmp_path):
    cfg = _base_config()
    cfg["biophysics"] = {
        "constraints": [
            {
                "scope": "type",
                "type": "A",
                "category": "cell_radius",
                "value": 8.0,
                "unit": "micron",
            }
        ]
    }
    path = _write_config(tmp_path, cfg)
    exp = validate_experiment_file(path)
    assert isinstance(exp, ExperimentCfg)
    assert exp.biophysics.constraints[0].category == "cell_radius"


def test_validate_experiment_file_rejects_unmatched_global_biophysical_constraint(tmp_path):
    cfg = _base_config()
    cfg["biophysics"] = {
        "constraints": [
            {
                "scope": "global",
                "category": "velocity",
                "value": 20.0,
                "unit": "micron/hour",
            }
        ]
    }
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="applies to no agent types"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_extraneous_type_on_global_biophysical_constraint(tmp_path):
    cfg = _base_config()
    cfg["biophysics"] = {
        "constraints": [
            {
                "scope": "global",
                "type": "A",
                "category": "production",
                "value": 1.0,
                "unit": "molecule/hour",
            }
        ]
    }
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="must be omitted when scope='global'"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_incompatible_biophysical_unit(tmp_path):
    cfg = _base_config()
    cfg["types"]["A"]["actions"]["velocity"] = True
    cfg["biophysics"] = {
        "constraints": [
            {
                "scope": "type",
                "type": "A",
                "category": "velocity",
                "value": 20.0,
                "unit": "molecule/hour",
            }
        ]
    }
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="must use prefix 'micron'"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_incompatible_cell_radius_unit(tmp_path):
    cfg = _base_config()
    cfg["biophysics"] = {
        "constraints": [
            {
                "scope": "type",
                "type": "A",
                "category": "cell_radius",
                "value": 8.0,
                "unit": "micron/hour",
            }
        ]
    }
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="must be 'micron'"):
        validate_experiment_file(path)


def test_validate_design_to_build_population_size_control_2d_mean_only_observables():
    exp = validate_experiment_file(DESIGN_TO_BUILD_TASK_CONFIG)
    features = exp.types["A"].observables.features

    assert features == [
        "field:drug:mean",
        "field:Auxin:mean",
        "contact:lig1:mean",
        "contact:lig2:mean",
        "contact:lig3:mean",
    ]
    assert all(feature.endswith(":mean") for feature in features)
    assert not any(feature.startswith("grad:") for feature in features)
    assert not any(feature.startswith("contactdir:") for feature in features)


def test_validate_experiment_file_rejects_unknown_exogenous_input(tmp_path):
    cfg = _base_config()
    cfg["exogenous"] = {
        "functions": [
            {
                "name": "abs_deviation",
                "input_fields": ["missing"],
                "output_field": "secA",
                "mode": "set",
                "surface_ligands": [],
                "params": {"mode": "constant", "value": 0.0},
            }
        ]
    }
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="input_fields"):
        validate_experiment_file(path)


def test_validate_experiment_file_accepts_exogenous_random_steps(tmp_path):
    cfg = _base_config()
    cfg["exogenous"] = {
        "functions": [
            {
                "name": "abs_deviation",
                "input_fields": ["secA"],
                "output_field": "secA",
                "mode": "set",
                "surface_ligands": [],
                "params": {
                    "mode": "random_steps",
                    "k": 5,
                    "min_value": 0.0,
                    "max_value": 5.0,
                    "min_interval": 2,
                    "max_interval": 6,
                    "seed": 17,
                    "reducer": "mean",
                },
            }
        ]
    }
    path = _write_config(tmp_path, cfg)
    exp = validate_experiment_file(path)
    assert isinstance(exp, ExperimentCfg)


def test_validate_experiment_file_accepts_exogenous_sine_daily_noise(tmp_path):
    cfg = _base_config()
    cfg["world"]["fields"]["seasonal_input"] = {
        "diffusion": 0.0,
        "decay": 0.0,
        "init": "zero",
    }
    cfg["exogenous"] = {
        "functions": [
            {
                "name": "time_signal",
                "output_field": "seasonal_input",
                "mode": "set",
                "params": {
                    "mode": "sine_daily_noise",
                    "base": 1.0,
                    "amp": 0.2,
                    "period": 360.0,
                    "phase": 0.0,
                    "noise_scale": 1.0,
                    "noise_interval": 1.0,
                    "noise_seed": 17,
                },
            }
        ]
    }
    path = _write_config(tmp_path, cfg)
    exp = validate_experiment_file(path)
    assert isinstance(exp, ExperimentCfg)


def test_validate_experiment_file_accepts_abs_deviation_target_input_field(tmp_path):
    cfg = _base_config()
    cfg["world"]["fields"]["ligH_target"] = {
        "diffusion": 0.0,
        "decay": 0.0,
        "init": "zero",
    }
    cfg["exogenous"] = {
        "functions": [
            {
                "name": "abs_deviation",
                "input_fields": ["secA", "ligH_target"],
                "output_field": "secA",
                "mode": "set",
                "surface_ligands": [],
                "params": {"target_field": "ligH_target", "reducer": "first"},
            }
        ]
    }
    path = _write_config(tmp_path, cfg)
    exp = validate_experiment_file(path)
    assert isinstance(exp, ExperimentCfg)


def test_validate_experiment_file_rejects_abs_deviation_target_not_in_inputs(tmp_path):
    cfg = _base_config()
    cfg["world"]["fields"]["ligH_target"] = {
        "diffusion": 0.0,
        "decay": 0.0,
        "init": "zero",
    }
    cfg["exogenous"] = {
        "functions": [
            {
                "name": "abs_deviation",
                "input_fields": ["secA"],
                "output_field": "secA",
                "mode": "set",
                "surface_ligands": [],
                "params": {"target_field": "ligH_target", "reducer": "first"},
            }
        ]
    }
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="target_field"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_unknown_differentiate_target(tmp_path):
    cfg = _differentiate_config()
    cfg["types"]["A"]["actions"]["differentiate_targets"] = ["missing"]
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="actions.differentiate_targets references unknown types"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_duplicate_differentiate_targets(tmp_path):
    cfg = _differentiate_config()
    cfg["types"]["A"]["actions"]["differentiate_targets"] = ["C", "C"]
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="actions.differentiate_targets contains duplicates"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_differentiate_targets_when_disabled(tmp_path):
    cfg = _differentiate_config()
    cfg["types"]["A"]["actions"]["differentiate"] = False
    cfg["types"]["A"]["actions"]["stem"] = False
    cfg["types"]["A"]["actions"]["differentiate_targets"] = ["C"]
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="actions.differentiate_targets requires actions.differentiate"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_static_differentiate_outside_allowed_targets(tmp_path):
    cfg = _differentiate_config()
    cfg["types"]["A"]["actions"]["differentiate_targets"] = ["C"]
    cfg["types"]["A"]["static_actions"] = {"differentiate": {"B": 1.0}}
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="static_actions.differentiate\\[B\\] is not allowed"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_stem_without_differentiate(tmp_path):
    cfg = _base_config()
    cfg["types"]["A"]["actions"]["stem"] = True
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="actions.stem requires actions.differentiate"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_stem_without_proliferation(tmp_path):
    cfg = _base_config()
    cfg["types"]["A"]["actions"]["differentiate"] = True
    cfg["types"]["A"]["actions"]["stem"] = True
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="actions.stem requires actions.proliferation"):
        validate_experiment_file(path)


def test_validate_experiment_file_accepts_static_differentiate_self_key(tmp_path):
    cfg = _differentiate_config()
    cfg["types"]["A"]["actions"]["differentiate_targets"] = ["C"]
    cfg["types"]["A"]["static_actions"] = {"differentiate": {"A": 0.5, "C": 0.5}}
    path = _write_config(tmp_path, cfg)
    exp = validate_experiment_file(path)
    assert isinstance(exp, ExperimentCfg)


def test_validate_experiment_file_rejects_static_differentiate_when_disabled(tmp_path):
    cfg = _base_config()
    cfg["types"]["A"]["static_actions"] = {"differentiate": {"A": 1.0}}
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="static_actions.differentiate requires actions.differentiate"):
        validate_experiment_file(path)


def test_validate_experiment_file_accepts_valid_count_ratio_reward(tmp_path):
    cfg = _base_config()
    cfg["types"]["B"] = copy.deepcopy(cfg["types"]["A"])
    cfg["types"]["B"]["name"] = "B"
    cfg["rewards"]["terms"] = {
        "count_ratio": {
            "scope": "global",
            "weight": 1.0,
            "target": 0.5,
            "permissivity": 0.2,
            "numerator_types": ["A"],
            "denominator_types": ["A", "B"],
        }
    }

    path = _write_config(tmp_path, cfg)
    exp = validate_experiment_file(path)
    assert isinstance(exp, ExperimentCfg)


def test_validate_experiment_file_accepts_full_field_aggregation(tmp_path):
    cfg = _base_config()
    cfg["rewards"]["terms"] = {
        "field_exponential": {
            "scope": "global",
            "weight": 2.0,
            "field": "secA",
            "field_aggregation": "full",
            "target": 0.0,
            "permissivity": 0.5,
            "types": ["A"],
        }
    }

    path = _write_config(tmp_path, cfg)
    exp = validate_experiment_file(path)

    term = exp.rewards.terms["field_exponential"]
    assert term.scope == "global"
    assert term.field_aggregation == "full"


def test_validate_experiment_file_accepts_secreted_production_target(tmp_path):
    cfg = _base_config()
    cfg["rewards"]["terms"] = {
        "secreted_production_target": {
            "scope": "individual",
            "weight": 1.0,
            "species": ["secA"],
            "target": 8.4,
            "types": ["A"],
        }
    }

    path = _write_config(tmp_path, cfg)
    exp = validate_experiment_file(path)

    term = exp.rewards.terms["secreted_production_target"]
    assert term.species == ["secA"]
    assert term.target == pytest.approx(8.4)


def test_validate_experiment_file_rejects_unknown_secreted_production_target_species(
    tmp_path,
):
    cfg = _base_config()
    cfg["rewards"]["terms"] = {
        "secreted_production_target": {
            "scope": "individual",
            "weight": 1.0,
            "species": ["missing"],
            "target": 8.4,
            "types": ["A"],
        }
    }

    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="unknown secreted species"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_nonpositive_secreted_production_target(
    tmp_path,
):
    cfg = _base_config()
    cfg["rewards"]["terms"] = {
        "secreted_production_target": {
            "scope": "individual",
            "weight": 1.0,
            "species": ["secA"],
            "target": 0.0,
            "types": ["A"],
        }
    }

    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="target must be > 0"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_missing_per_type_secreted_production_target(
    tmp_path,
):
    cfg = _base_config()
    cfg["types"]["B"] = copy.deepcopy(cfg["types"]["A"])
    cfg["types"]["B"]["name"] = "B"
    cfg["rewards"]["terms"] = {
        "secreted_production_target": {
            "scope": "individual",
            "weight": 1.0,
            "species": ["secA"],
            "target": {"A": 8.4},
            "types": ["A", "B"],
        }
    }

    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match=r"target\.B must be provided"):
        validate_experiment_file(path)


def test_validate_experiment_file_accepts_default_secreted_production_target(
    tmp_path,
):
    cfg = _base_config()
    cfg["types"]["B"] = copy.deepcopy(cfg["types"]["A"])
    cfg["types"]["B"]["name"] = "B"
    cfg["rewards"]["terms"] = {
        "secreted_production_target": {
            "scope": "individual",
            "weight": 1.0,
            "species": ["secA"],
            "target": {"default": 8.4},
            "types": ["A", "B"],
        }
    }

    path = _write_config(tmp_path, cfg)
    exp = validate_experiment_file(path)

    assert exp.rewards.terms["secreted_production_target"].target == {
        "default": pytest.approx(8.4)
    }


def test_validate_experiment_file_rejects_duplicate_secreted_production_species(
    tmp_path,
):
    cfg = _base_config()
    cfg["rewards"]["terms"] = {
        "secreted_production_target": {
            "scope": "individual",
            "weight": 1.0,
            "species": ["secA", "secA"],
            "target": 8.4,
            "types": ["A"],
        }
    }

    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="species must not contain duplicates"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_full_field_aggregation_for_non_field_reward(tmp_path):
    cfg = _base_config()
    cfg["rewards"]["terms"] = {
        "proliferation": {
            "scope": "global",
            "weight": 1.0,
            "field_aggregation": "full",
            "target": {"A": 4.0},
            "permissivity": {"A": 1.0},
            "types": ["A"],
        }
    }

    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="field_aggregation is only supported"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_full_field_aggregation_for_individual_reward(tmp_path):
    cfg = _base_config()
    cfg["rewards"]["terms"] = {
        "field_exponential": {
            "scope": "individual",
            "weight": 2.0,
            "field": "secA",
            "field_aggregation": "full",
            "target": 0.0,
            "permissivity": 0.5,
            "types": ["A"],
        }
    }

    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="field_aggregation='full' requires scope='global'"):
        validate_experiment_file(path)


def test_validate_experiment_file_accepts_named_count_ratio_reward_aliases(tmp_path):
    cfg = _base_config()
    cfg["types"]["B"] = copy.deepcopy(cfg["types"]["A"])
    cfg["types"]["B"]["name"] = "B"
    cfg["types"]["C"] = copy.deepcopy(cfg["types"]["A"])
    cfg["types"]["C"]["name"] = "C"
    cfg["rewards"]["terms"] = {
        "count_ratio_ab": {
            "scope": "global",
            "weight": 1.0,
            "target": 0.5,
            "permissivity": 0.2,
            "numerator_types": ["A"],
            "denominator_types": ["A", "B"],
        },
        "count_ratio_c": {
            "scope": "global",
            "weight": 1.0,
            "target": 0.33,
            "permissivity": 0.2,
            "numerator_types": ["C"],
            "denominator_types": ["C", "A"],
        },
    }

    path = _write_config(tmp_path, cfg)
    exp = validate_experiment_file(path)
    assert isinstance(exp, ExperimentCfg)


def test_validate_experiment_file_rejects_count_ratio_missing_numerator_types(tmp_path):
    cfg = _base_config()
    cfg["types"]["B"] = copy.deepcopy(cfg["types"]["A"])
    cfg["types"]["B"]["name"] = "B"
    cfg["rewards"]["terms"] = {
        "count_ratio": {
            "scope": "global",
            "weight": 1.0,
            "target": 0.5,
            "permissivity": 0.2,
            "denominator_types": ["A", "B"],
        }
    }

    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="numerator_types must be non-empty"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_count_ratio_unknown_type(tmp_path):
    cfg = _base_config()
    cfg["types"]["B"] = copy.deepcopy(cfg["types"]["A"])
    cfg["types"]["B"]["name"] = "B"
    cfg["rewards"]["terms"] = {
        "count_ratio": {
            "scope": "global",
            "weight": 1.0,
            "target": 0.5,
            "permissivity": 0.2,
            "numerator_types": ["A"],
            "denominator_types": ["A", "missing"],
        }
    }

    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="denominator_types references unknown agent types"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_count_ratio_numerator_not_subset(tmp_path):
    cfg = _base_config()
    cfg["types"]["B"] = copy.deepcopy(cfg["types"]["A"])
    cfg["types"]["B"]["name"] = "B"
    cfg["rewards"]["terms"] = {
        "count_ratio": {
            "scope": "global",
            "weight": 1.0,
            "target": 0.5,
            "permissivity": 0.2,
            "numerator_types": ["A"],
            "denominator_types": ["B"],
        }
    }

    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="must be a subset of denominator_types"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_count_ratio_invalid_target_or_permissivity(tmp_path):
    cfg = _base_config()
    cfg["types"]["B"] = copy.deepcopy(cfg["types"]["A"])
    cfg["types"]["B"]["name"] = "B"
    cfg["rewards"]["terms"] = {
        "count_ratio": {
            "scope": "global",
            "weight": 1.0,
            "target": 1.5,
            "permissivity": 0.0,
            "numerator_types": ["A"],
            "denominator_types": ["A", "B"],
        }
    }

    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="target must be in \\[0, 1\\]"):
        validate_experiment_file(path)

    cfg["rewards"]["terms"]["count_ratio"]["target"] = 0.5
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="permissivity must be > 0"):
        validate_experiment_file(path)


def test_validate_experiment_file_accepts_valid_individual_count_ratio_reward(tmp_path):
    cfg = _base_config()
    cfg["types"]["B"] = copy.deepcopy(cfg["types"]["A"])
    cfg["types"]["B"]["name"] = "B"
    cfg["rewards"]["terms"] = {
        "count_ratio": {
            "scope": "individual",
            "weight": 1.0,
            "target": 0.5,
            "permissivity": 0.2,
            "numerator_types": ["A"],
            "denominator_types": ["A", "B"],
            "types": ["A"],
        }
    }

    path = _write_config(tmp_path, cfg)
    exp = validate_experiment_file(path)
    assert isinstance(exp, ExperimentCfg)


def test_validate_experiment_file_rejects_count_ratio_unknown_target_type(tmp_path):
    cfg = _base_config()
    cfg["types"]["B"] = copy.deepcopy(cfg["types"]["A"])
    cfg["types"]["B"]["name"] = "B"
    cfg["rewards"]["terms"] = {
        "count_ratio": {
            "scope": "individual",
            "weight": 1.0,
            "target": 0.5,
            "permissivity": 0.2,
            "numerator_types": ["A"],
            "denominator_types": ["A", "B"],
            "types": ["missing"],
        }
    }

    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="count_ratio.types references unknown agent types"):
        validate_experiment_file(path)


def test_validate_experiment_file_accepts_valid_local_density_ratio_reward(tmp_path):
    cfg = _base_config()
    cfg["types"]["B"] = copy.deepcopy(cfg["types"]["A"])
    cfg["types"]["B"]["name"] = "B"
    cfg["types"]["C"] = copy.deepcopy(cfg["types"]["A"])
    cfg["types"]["C"]["name"] = "C"
    cfg["rewards"]["terms"] = {
        "local_density_ratio": {
            "scope": "individual",
            "weight": 1.0,
            "types": ["A", "B", "C"],
            "numerator_types": ["A"],
            "denominator_types": ["A", "B"],
            "kernel": "gaussian",
            "radius": 3.0,
            "target": 0.5,
            "permissivity": 0.2,
        }
    }

    path = _write_config(tmp_path, cfg)
    exp = validate_experiment_file(path)
    assert isinstance(exp, ExperimentCfg)


def test_validate_experiment_file_accepts_global_spatial_density_deviation_reward(
    tmp_path,
):
    cfg = _base_config()
    cfg["rewards"]["terms"] = {
        "global_spatial_density_deviation": {
            "scope": "global",
            "weight": 1.0,
            "types": ["A"],
            "source_types": ["A"],
            "kernel": "gaussian",
            "radius": 3.0,
            "target": 0.25,
        }
    }

    path = _write_config(tmp_path, cfg)
    exp = validate_experiment_file(path)

    assert isinstance(exp, ExperimentCfg)


def test_validate_experiment_file_rejects_invalid_global_spatial_density_deviation(
    tmp_path,
):
    cfg = _base_config()
    term = {
        "scope": "global",
        "weight": 1.0,
        "types": ["A"],
        "source_types": ["missing"],
        "radius": 0.0,
        "target": {"A": 0.25},
    }
    cfg["rewards"]["terms"] = {"global_spatial_density_deviation": term}

    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="source_types references unknown agent types"):
        validate_experiment_file(path)

    term["source_types"] = ["A"]
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="radius must be > 0"):
        validate_experiment_file(path)

    term["radius"] = 3.0
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="target must be a numeric scalar, not a mapping"):
        validate_experiment_file(path)

    term["target"] = -0.1
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="target must be >= 0"):
        validate_experiment_file(path)


def test_validate_experiment_file_accepts_valid_global_local_density_ratio_reward(tmp_path):
    cfg = _base_config()
    cfg["types"]["B"] = copy.deepcopy(cfg["types"]["A"])
    cfg["types"]["B"]["name"] = "B"
    cfg["rewards"]["terms"] = {
        "global_local_density_ratio": {
            "scope": "global",
            "weight": 1.0,
            "types": ["A", "B"],
            "numerator_types": ["A"],
            "denominator_types": ["A", "B"],
            "radius": 3.0,
            "target": 0.5,
            "permissivity": 0.2,
        }
    }

    path = _write_config(tmp_path, cfg)
    exp = validate_experiment_file(path)
    assert isinstance(exp, ExperimentCfg)


def test_validate_experiment_file_rejects_invalid_local_density_ratio_reward(tmp_path):
    cfg = _base_config()
    cfg["types"]["B"] = copy.deepcopy(cfg["types"]["A"])
    cfg["types"]["B"]["name"] = "B"
    cfg["rewards"]["terms"] = {
        "local_density_ratio": {
            "scope": "individual",
            "weight": 1.0,
            "types": ["A"],
            "numerator_types": ["A"],
            "denominator_types": ["B"],
            "radius": 0.0,
            "target": 1.5,
            "permissivity": 0.0,
        }
    }

    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="numerator_types must be a subset of denominator_types"):
        validate_experiment_file(path)

    cfg["rewards"]["terms"]["local_density_ratio"]["denominator_types"] = ["A", "B"]
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="radius must be > 0"):
        validate_experiment_file(path)

    cfg["rewards"]["terms"]["local_density_ratio"]["radius"] = 3.0
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="target must be in \\[0, 1\\]"):
        validate_experiment_file(path)

    cfg["rewards"]["terms"]["local_density_ratio"]["target"] = 0.5
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="permissivity must be > 0"):
        validate_experiment_file(path)


def test_validate_experiment_file_accepts_valid_global_fraction_near_target_reward(tmp_path):
    cfg = _base_config()
    cfg["types"]["target"] = copy.deepcopy(cfg["types"]["A"])
    cfg["types"]["target"]["name"] = "target"
    cfg["rewards"]["terms"] = {
        "global_fraction_near_target": {
            "scope": "global",
            "weight": 1.0,
            "types": ["A"],
            "target_type": "target",
            "radius": 2.0,
            "target": 0.75,
            "permissivity": 0.05,
        }
    }

    path = _write_config(tmp_path, cfg)
    exp = validate_experiment_file(path)
    assert isinstance(exp, ExperimentCfg)


def test_validate_experiment_file_rejects_bad_global_fraction_near_target_reward(tmp_path):
    cfg = _base_config()
    cfg["types"]["target"] = copy.deepcopy(cfg["types"]["A"])
    cfg["types"]["target"]["name"] = "target"
    cfg["rewards"]["terms"] = {
        "global_fraction_near_target": {
            "scope": "global",
            "weight": 1.0,
            "types": ["A"],
            "target_type": "target",
            "radius": 0.0,
            "target": 1.5,
            "permissivity": 0.0,
        }
    }

    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="radius must be > 0"):
        validate_experiment_file(path)

    cfg["rewards"]["terms"]["global_fraction_near_target"]["radius"] = 2.0
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="target must be in \\[0, 1\\]"):
        validate_experiment_file(path)

    cfg["rewards"]["terms"]["global_fraction_near_target"]["target"] = 0.75
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="permissivity must be > 0"):
        validate_experiment_file(path)


def test_validate_experiment_file_accepts_valid_capacity_count_ratio_reward(tmp_path):
    cfg = _base_config()
    cfg["types"]["B"] = copy.deepcopy(cfg["types"]["A"])
    cfg["types"]["B"]["name"] = "B"
    cfg["rewards"]["terms"] = {
        "capacity_count_ratio": {
            "scope": "global",
            "weight": 1.0,
            "target": 0.5,
            "capacity": 12.0,
            "permissivity": 0.2,
            "numerator_types": ["A"],
            "denominator_types": ["A", "B"],
        }
    }

    path = _write_config(tmp_path, cfg)
    exp = validate_experiment_file(path)
    assert isinstance(exp, ExperimentCfg)


def test_validate_experiment_file_rejects_capacity_count_ratio_missing_capacity(tmp_path):
    cfg = _base_config()
    cfg["types"]["B"] = copy.deepcopy(cfg["types"]["A"])
    cfg["types"]["B"]["name"] = "B"
    cfg["rewards"]["terms"] = {
        "capacity_count_ratio": {
            "scope": "global",
            "weight": 1.0,
            "target": 0.5,
            "permissivity": 0.2,
            "numerator_types": ["A"],
            "denominator_types": ["A", "B"],
        }
    }

    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="rewards.terms.capacity_count_ratio.capacity must be provided"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_capacity_count_ratio_invalid_scalars(tmp_path):
    cfg = _base_config()
    cfg["types"]["B"] = copy.deepcopy(cfg["types"]["A"])
    cfg["types"]["B"]["name"] = "B"
    cfg["rewards"]["terms"] = {
        "capacity_count_ratio": {
            "scope": "global",
            "weight": 1.0,
            "target": 1.5,
            "capacity": 0.0,
            "permissivity": 0.0,
            "numerator_types": ["A"],
            "denominator_types": ["A", "B"],
        }
    }

    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="target must be in \\[0, 1\\]"):
        validate_experiment_file(path)

    cfg["rewards"]["terms"]["capacity_count_ratio"]["target"] = 0.5
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="capacity must be > 0"):
        validate_experiment_file(path)

    cfg["rewards"]["terms"]["capacity_count_ratio"]["capacity"] = 12.0
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="permissivity must be > 0"):
        validate_experiment_file(path)


def test_validate_experiment_file_accepts_valid_variable_capacity_count_ratio_reward(tmp_path):
    cfg = _base_config()
    cfg["types"]["B"] = copy.deepcopy(cfg["types"]["A"])
    cfg["types"]["B"]["name"] = "B"
    cfg["world"]["fields"]["target_ratio"] = {
        "diffusion": 0.0,
        "decay": 0.0,
        "init": "zero",
        "init_min": 0.1,
        "init_max": 0.9,
    }
    cfg["rewards"]["terms"] = {
        "variable_capacity_count_ratio": {
            "scope": "global",
            "weight": 1.0,
            "field": "target_ratio",
            "capacity": 12.0,
            "permissivity": 0.2,
            "numerator_types": ["A"],
            "denominator_types": ["A", "B"],
        }
    }

    path = _write_config(tmp_path, cfg)
    exp = validate_experiment_file(path)
    assert isinstance(exp, ExperimentCfg)


def test_validate_experiment_file_rejects_variable_capacity_count_ratio_missing_or_unknown_field(tmp_path):
    cfg = _base_config()
    cfg["types"]["B"] = copy.deepcopy(cfg["types"]["A"])
    cfg["types"]["B"]["name"] = "B"
    cfg["rewards"]["terms"] = {
        "variable_capacity_count_ratio": {
            "scope": "global",
            "weight": 1.0,
            "capacity": 12.0,
            "permissivity": 0.2,
            "numerator_types": ["A"],
            "denominator_types": ["A", "B"],
        }
    }

    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="field must be a field name"):
        validate_experiment_file(path)

    cfg["world"]["fields"]["target_ratio"] = {"diffusion": 0.0, "decay": 0.0, "init": "zero"}
    cfg["rewards"]["terms"]["variable_capacity_count_ratio"]["field"] = "missing"
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="field references unknown world field"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_variable_capacity_count_ratio_target_or_bad_scalars(tmp_path):
    cfg = _base_config()
    cfg["types"]["B"] = copy.deepcopy(cfg["types"]["A"])
    cfg["types"]["B"]["name"] = "B"
    cfg["world"]["fields"]["target_ratio"] = {"diffusion": 0.0, "decay": 0.0, "init": "zero"}
    cfg["rewards"]["terms"] = {
        "variable_capacity_count_ratio": {
            "scope": "global",
            "weight": 1.0,
            "field": "target_ratio",
            "target": 0.5,
            "capacity": 0.0,
            "permissivity": 0.0,
            "numerator_types": ["A"],
            "denominator_types": ["A", "B"],
        }
    }

    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="target is not supported; use field"):
        validate_experiment_file(path)

    cfg["rewards"]["terms"]["variable_capacity_count_ratio"].pop("target")
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="capacity must be > 0"):
        validate_experiment_file(path)

    cfg["rewards"]["terms"]["variable_capacity_count_ratio"]["capacity"] = 12.0
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="permissivity must be > 0"):
        validate_experiment_file(path)


def test_validate_experiment_file_accepts_valid_variable_count_ratio_reward(tmp_path):
    cfg = _base_config()
    cfg["types"]["B"] = copy.deepcopy(cfg["types"]["A"])
    cfg["types"]["B"]["name"] = "B"
    cfg["world"]["fields"]["target_ratio"] = {
        "diffusion": 0.0,
        "decay": 0.0,
        "init": "zero",
        "init_min": 0.1,
        "init_max": 0.9,
    }
    cfg["rewards"]["terms"] = {
        "variable_count_ratio": {
            "scope": "global",
            "weight": 1.0,
            "field": "target_ratio",
            "permissivity": 0.2,
            "numerator_types": ["A"],
            "denominator_types": ["A", "B"],
        }
    }

    path = _write_config(tmp_path, cfg)
    exp = validate_experiment_file(path)
    assert isinstance(exp, ExperimentCfg)


def test_validate_experiment_file_rejects_variable_count_ratio_missing_or_unknown_field(tmp_path):
    cfg = _base_config()
    cfg["types"]["B"] = copy.deepcopy(cfg["types"]["A"])
    cfg["types"]["B"]["name"] = "B"
    cfg["rewards"]["terms"] = {
        "variable_count_ratio": {
            "scope": "global",
            "weight": 1.0,
            "permissivity": 0.2,
            "numerator_types": ["A"],
            "denominator_types": ["A", "B"],
        }
    }

    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="field must be a field name"):
        validate_experiment_file(path)

    cfg["world"]["fields"]["target_ratio"] = {"diffusion": 0.0, "decay": 0.0, "init": "zero"}
    cfg["rewards"]["terms"]["variable_count_ratio"]["field"] = "missing"
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="field references unknown world field"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_variable_count_ratio_target_or_bad_permissivity(tmp_path):
    cfg = _base_config()
    cfg["types"]["B"] = copy.deepcopy(cfg["types"]["A"])
    cfg["types"]["B"]["name"] = "B"
    cfg["world"]["fields"]["target_ratio"] = {"diffusion": 0.0, "decay": 0.0, "init": "zero"}
    cfg["rewards"]["terms"] = {
        "variable_count_ratio": {
            "scope": "global",
            "weight": 1.0,
            "field": "target_ratio",
            "target": 0.5,
            "permissivity": 0.2,
            "numerator_types": ["A"],
            "denominator_types": ["A", "B"],
        }
    }

    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="target is not supported; use field"):
        validate_experiment_file(path)

    cfg["rewards"]["terms"]["variable_count_ratio"].pop("target")
    cfg["rewards"]["terms"]["variable_count_ratio"]["permissivity"] = 0.0
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="permissivity must be > 0"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_reward_missing_scope(tmp_path):
    cfg = _base_config()
    cfg["rewards"]["terms"] = {
        "homeostasis": {
            "weight": 1.0,
            "threshold": 3.0,
            "target": {"A": 6.0},
        }
    }

    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="rewards.terms.homeostasis.scope must be provided"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_reward_unsupported_scope(tmp_path):
    cfg = _base_config()
    cfg["rewards"]["terms"] = {
        "homeostasis": {
            "scope": "global",
            "weight": 1.0,
            "threshold": 3.0,
            "target": {"A": 6.0},
        }
    }

    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="rewards.terms.homeostasis.scope='global' is not supported"):
        validate_experiment_file(path)


def test_validate_experiment_file_accepts_valid_directional_drift_reward(tmp_path):
    cfg = _base_config()
    cfg["types"]["A"]["actions"]["velocity"] = True
    cfg["rewards"]["terms"] = {
        "directional_drift": {
            "scope": "individual",
            "weight": 1.0,
            "types": ["A"],
        }
    }

    path = _write_config(tmp_path, cfg)
    exp = validate_experiment_file(path)

    assert isinstance(exp, ExperimentCfg)


def test_validate_experiment_file_rejects_directional_drift_unknown_type(tmp_path):
    cfg = _base_config()
    cfg["rewards"]["terms"] = {
        "directional_drift": {
            "scope": "individual",
            "weight": 1.0,
            "types": ["missing"],
        }
    }

    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="directional_drift.types references unknown agent types"):
        validate_experiment_file(path)


def test_validate_experiment_file_accepts_valid_homotypic_aggregation_reward(tmp_path):
    cfg = _base_config()
    cfg["types"]["B"] = copy.deepcopy(cfg["types"]["A"])
    cfg["types"]["B"]["name"] = "B"
    cfg["rewards"]["terms"] = {
        "homotypic_aggregation": {
            "scope": "individual",
            "weight": 1.0,
            "types": ["A", "B"],
            "same_radius": 4.0,
            "different_radius": 5.0,
            "heterotypic_weight": 1.2,
            "heterotypic_weight_schedule": {
                "enabled": True,
                "kind": "linear",
                "start": 0.0,
                "end": 1.2,
                "steps": 512,
            },
            "periodic": True,
        }
    }

    path = _write_config(tmp_path, cfg)
    exp = validate_experiment_file(path)

    assert isinstance(exp, ExperimentCfg)


def test_validate_experiment_file_rejects_invalid_homotypic_aggregation_reward(tmp_path):
    cfg = _base_config()
    cfg["types"]["B"] = copy.deepcopy(cfg["types"]["A"])
    cfg["types"]["B"]["name"] = "B"
    cfg["rewards"]["terms"] = {
        "homotypic_aggregation": {
            "scope": "individual",
            "weight": 1.0,
            "types": ["A"],
            "same_radius": 4.0,
        }
    }

    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="must include at least two types"):
        validate_experiment_file(path)

    cfg["rewards"]["terms"]["homotypic_aggregation"]["types"] = ["A", "B"]
    cfg["rewards"]["terms"]["homotypic_aggregation"]["same_radius"] = 0.0
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="same_radius must be > 0"):
        validate_experiment_file(path)

    cfg["rewards"]["terms"]["homotypic_aggregation"]["same_radius"] = 4.0
    cfg["rewards"]["terms"]["homotypic_aggregation"]["heterotypic_weight"] = -0.1
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="heterotypic_weight must be >= 0"):
        validate_experiment_file(path)


def test_validate_experiment_file_accepts_valid_global_homotypic_aggregation_reward(tmp_path):
    cfg = _base_config()
    cfg["types"]["B"] = copy.deepcopy(cfg["types"]["A"])
    cfg["types"]["B"]["name"] = "B"
    cfg["rewards"]["terms"] = {
        "global_homotypic_aggregation": {
            "scope": "global",
            "weight": 1.0,
            "types": ["A", "B"],
            "same_radius": 4.0,
            "different_radius": 5.0,
            "heterotypic_weight": 1.2,
            "periodic": True,
        }
    }

    path = _write_config(tmp_path, cfg)
    exp = validate_experiment_file(path)

    assert isinstance(exp, ExperimentCfg)


def test_validate_experiment_file_rejects_invalid_global_homotypic_aggregation_reward(tmp_path):
    cfg = _base_config()
    cfg["types"]["B"] = copy.deepcopy(cfg["types"]["A"])
    cfg["types"]["B"]["name"] = "B"
    cfg["rewards"]["terms"] = {
        "global_homotypic_aggregation": {
            "scope": "global",
            "weight": 1.0,
            "types": ["A"],
            "same_radius": 4.0,
        }
    }

    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="must include at least two types"):
        validate_experiment_file(path)

    cfg["rewards"]["terms"]["global_homotypic_aggregation"]["types"] = ["A", "B"]
    cfg["rewards"]["terms"]["global_homotypic_aggregation"]["different_radius"] = 0.0
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="different_radius must be > 0"):
        validate_experiment_file(path)


def test_validate_experiment_file_accepts_valid_paired_aggregation_reward(tmp_path):
    cfg = _base_config()
    for type_name in ["B", "C", "D"]:
        cfg["types"][type_name] = copy.deepcopy(cfg["types"]["A"])
        cfg["types"][type_name]["name"] = type_name
    cfg["rewards"]["terms"] = {
        "paired_aggregation": {
            "scope": "individual",
            "weight": 1.0,
            "types": ["A", "B", "C", "D"],
            "compatible_pairs": [["A", "C"], ["B", "D"]],
            "same_radius": 4.0,
            "different_radius": 5.0,
            "heterotypic_weight": 1.2,
            "periodic": True,
        }
    }

    path = _write_config(tmp_path, cfg)
    exp = validate_experiment_file(path)

    assert isinstance(exp, ExperimentCfg)


def test_validate_experiment_file_accepts_paired_aggregation_unpaired_distractor(tmp_path):
    cfg = _base_config()
    for type_name in ["B", "C"]:
        cfg["types"][type_name] = copy.deepcopy(cfg["types"]["A"])
        cfg["types"][type_name]["name"] = type_name
    cfg["rewards"]["terms"] = {
        "paired_aggregation": {
            "scope": "individual",
            "weight": 1.0,
            "types": ["A", "B", "C"],
            "compatible_pairs": [["A", "B"]],
            "allow_unpaired_types": True,
            "same_radius": 3.0,
            "different_radius": 3.0,
            "heterotypic_weight": 0.0,
            "heterotypic_weight_schedule": {
                "enabled": True,
                "kind": "linear",
                "start": 0.0,
                "end": 0.5,
                "steps": 1024,
            },
            "periodic": True,
        },
        "global_paired_aggregation": {
            "scope": "global",
            "weight": 0.5,
            "types": ["A", "B", "C"],
            "compatible_pairs": [["A", "B"]],
            "allow_unpaired_types": True,
            "same_radius": 3.0,
            "different_radius": 3.0,
            "heterotypic_weight": 0.0,
            "heterotypic_weight_schedule": {
                "enabled": True,
                "kind": "linear",
                "start": 0.0,
                "end": 0.5,
                "steps": 1024,
            },
            "periodic": True,
        },
    }

    path = _write_config(tmp_path, cfg)
    exp = validate_experiment_file(path)

    assert exp.rewards.terms["paired_aggregation"].allow_unpaired_types is True


def test_validate_experiment_file_rejects_invalid_paired_aggregation_reward(tmp_path):
    cfg = _base_config()
    for type_name in ["B", "C", "D"]:
        cfg["types"][type_name] = copy.deepcopy(cfg["types"]["A"])
        cfg["types"][type_name]["name"] = type_name
    cfg["rewards"]["terms"] = {
        "paired_aggregation": {
            "scope": "individual",
            "weight": 1.0,
            "types": ["A", "B", "C", "D"],
            "compatible_pairs": [["A", "C"]],
            "same_radius": 4.0,
        }
    }

    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="compatible_pairs must include every configured type"):
        validate_experiment_file(path)

    cfg["rewards"]["terms"]["paired_aggregation"]["compatible_pairs"] = [["A", "missing"], ["B", "D"]]
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="references unknown or unconfigured agent types"):
        validate_experiment_file(path)

    cfg["rewards"]["terms"]["paired_aggregation"]["compatible_pairs"] = [["A", "C"], ["B", "D"]]
    cfg["rewards"]["terms"]["paired_aggregation"]["heterotypic_weight"] = -0.1
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="heterotypic_weight must be >= 0"):
        validate_experiment_file(path)

    cfg["rewards"]["terms"]["paired_aggregation"]["heterotypic_weight"] = 1.0
    cfg["rewards"]["terms"]["paired_aggregation"]["heterotypic_weight_schedule"] = {
        "enabled": True,
        "kind": "linear",
        "start": -0.1,
        "end": 1.0,
        "steps": 512,
    }
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="heterotypic_weight_schedule.start must be >= 0"):
        validate_experiment_file(path)


def test_validate_experiment_file_accepts_valid_global_paired_aggregation_reward(tmp_path):
    cfg = _base_config()
    for type_name in ["B", "C", "D"]:
        cfg["types"][type_name] = copy.deepcopy(cfg["types"]["A"])
        cfg["types"][type_name]["name"] = type_name
    cfg["rewards"]["terms"] = {
        "global_paired_aggregation": {
            "scope": "global",
            "weight": 1.0,
            "types": ["A", "B", "C", "D"],
            "compatible_pairs": [["A", "C"], ["B", "D"]],
            "same_radius": 4.0,
            "different_radius": 5.0,
            "heterotypic_weight": 1.2,
            "heterotypic_weight_schedule": {
                "enabled": True,
                "kind": "linear",
                "start": 0.0,
                "end": 1.2,
                "steps": 512,
            },
            "periodic": True,
        }
    }

    path = _write_config(tmp_path, cfg)
    exp = validate_experiment_file(path)

    assert isinstance(exp, ExperimentCfg)


def test_validate_experiment_file_accepts_valid_boundary_reward(tmp_path):
    cfg = _base_config()
    cfg["rewards"]["terms"] = {
        "boundary": {
            "scope": "global",
            "weight": 1.0,
            "types": ["A"],
            "boundary_condition": "either",
        }
    }

    path = _write_config(tmp_path, cfg)
    exp = validate_experiment_file(path)
    assert isinstance(exp, ExperimentCfg)


def test_validate_experiment_file_accepts_population_band_reward(tmp_path):
    cfg = _base_config()
    cfg["rewards"]["terms"] = {
        "population_band": {
            "scope": "global",
            "weight": 1.0,
            "types": ["A"],
            "target": {"A": 116},
            "permissivity": {"A": 29},
        }
    }

    path = _write_config(tmp_path, cfg)
    exp = validate_experiment_file(path)

    assert isinstance(exp, ExperimentCfg)


def test_validate_experiment_file_accepts_population_damage_hinge_reward(tmp_path):
    cfg = _base_config()
    cfg["rewards"]["terms"] = {
        "population_damage_hinge": {
            "scope": "global",
            "weight": 2.0,
            "types": ["A"],
            "target": {"A": 29},
            "threshold": 6,
            "capacity": 23,
        }
    }

    path = _write_config(tmp_path, cfg)
    exp = validate_experiment_file(path)

    assert isinstance(exp, ExperimentCfg)


def test_validate_experiment_file_rejects_nonpositive_damage_hinge_normalization(
    tmp_path,
):
    cfg = _base_config()
    cfg["rewards"]["terms"] = {
        "population_damage_hinge": {
            "scope": "global",
            "weight": 2.0,
            "types": ["A"],
            "target": {"A": 29},
            "threshold": 6,
            "capacity": 0,
        }
    }

    path = _write_config(tmp_path, cfg)
    with pytest.raises(
        ValueError,
        match=r"rewards\.terms\.population_damage_hinge\.capacity must be > 0",
    ):
        validate_experiment_file(path)


def test_validate_experiment_file_accepts_one_shot_introduction_mutation(tmp_path):
    cfg = _base_config()
    cfg["types"]["A"]["actions"]["proliferation"]["enabled"] = True
    cfg["types"]["A"]["actions"]["death"]["enabled"] = True
    cfg["types"]["A"]["perturbations"] = {
        "mutations": {
            "lifecycle": {
                "per_agent_prob": 1.0,
                "per_step_prob": 1.0,
                "timing": "introduction",
                "p_birth": 0.1,
                "p_die": 0.0,
            }
        },
        "transient_population_pulse": {
            "enabled": True,
            "delta": {"min": 1, "max": 1},
            "interval_steps": {"min": 24, "max": 48},
            "clamp_after": {"min_alive": 0, "max_alive": 8},
            "repeat": False,
        },
    }

    path = _write_config(tmp_path, cfg)
    exp = validate_experiment_file(path)

    assert exp.types["A"].perturbations.transient_population_pulse.repeat is False
    assert exp.types["A"].perturbations.mutations.lifecycle.timing == "introduction"


def test_validate_experiment_file_rejects_introduction_mutation_without_pulse(tmp_path):
    cfg = _base_config()
    cfg["types"]["A"]["actions"]["proliferation"]["enabled"] = True
    cfg["types"]["A"]["perturbations"] = {
        "mutations": {
            "lifecycle": {
                "per_agent_prob": 1.0,
                "per_step_prob": 1.0,
                "timing": "introduction",
                "p_birth": 0.1,
            }
        },
    }

    path = _write_config(tmp_path, cfg)
    with pytest.raises(
        ValueError,
        match="timing 'introduction' requires an enabled transient_population_pulse",
    ):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_nonpositive_population_band_width(
    tmp_path,
):
    cfg = _base_config()
    cfg["rewards"]["terms"] = {
        "population_band": {
            "scope": "global",
            "weight": 1.0,
            "types": ["A"],
            "target": {"A": 116},
            "permissivity": {"A": 0},
        }
    }

    path = _write_config(tmp_path, cfg)
    with pytest.raises(
        ValueError,
        match=r"rewards\.terms\.population_band\.permissivity\.A must be > 0",
    ):
        validate_experiment_file(path)


def test_validate_experiment_file_accepts_valid_individual_boundary_reward(tmp_path):
    cfg = _base_config()
    cfg["rewards"]["terms"] = {
        "boundary": {
            "scope": "individual",
            "weight": 1.0,
            "types": ["A"],
            "boundary_condition": "max",
        }
    }

    path = _write_config(tmp_path, cfg)
    exp = validate_experiment_file(path)
    assert isinstance(exp, ExperimentCfg)


def test_validate_experiment_file_accepts_individual_boundary_alias_with_global_boundary(tmp_path):
    cfg = _base_config()
    cfg["rewards"]["terms"] = {
        "boundary": {
            "scope": "global",
            "weight": 1.0,
            "types": ["A"],
            "boundary_condition": "max",
        },
        "boundary_individual": {
            "scope": "individual",
            "weight": 1.0,
            "types": ["A"],
            "boundary_condition": "max",
        },
    }

    path = _write_config(tmp_path, cfg)
    exp = validate_experiment_file(path)
    assert isinstance(exp, ExperimentCfg)


def test_validate_experiment_file_rejects_invalid_boundary_reward(tmp_path):
    cfg = _base_config()
    cfg["rewards"]["terms"] = {
        "boundary": {
            "scope": "global",
            "weight": 1.0,
            "types": ["missing"],
            "boundary_condition": "outside",
        }
    }

    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="types references unknown agent types"):
        validate_experiment_file(path)

    cfg["rewards"]["terms"]["boundary"]["types"] = ["A"]
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="boundary_condition must be one of 'min', 'max', or 'either'"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_invalid_exogenous_random_steps_interval(tmp_path):
    cfg = _base_config()
    cfg["exogenous"] = {
        "functions": [
            {
                "name": "abs_deviation",
                "input_fields": ["secA"],
                "output_field": "secA",
                "mode": "set",
                "surface_ligands": [],
                "params": {
                    "mode": "random_steps",
                    "k": 3,
                    "min_value": 0.0,
                    "max_value": 5.0,
                    "min_interval": 0,
                    "max_interval": 4,
                    "reducer": "mean",
                },
            }
        ]
    }
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="min_interval"):
        validate_experiment_file(path)


def test_validate_experiment_file_requires_min_max_pair(tmp_path):
    cfg = _base_config()
    cfg["types"]["A"].pop("max_initial")
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="max_initial"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_world_field_partial_init_range(tmp_path):
    cfg = _base_config()
    cfg["world"]["fields"]["secA"]["init_min"] = 4.0
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="init_min and init_max"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_world_field_descending_init_range(tmp_path):
    cfg = _base_config()
    cfg["world"]["fields"]["secA"]["init_min"] = 16.0
    cfg["world"]["fields"]["secA"]["init_max"] = 4.0
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="init_min <= init_max"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_negative_environment_noise_scale(tmp_path):
    cfg = _base_config()
    cfg["world"]["fields"]["secA"]["environment_noise"] = {"scale": -0.1}
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="environment_noise.scale"):
        validate_experiment_file(path)


def test_validate_experiment_file_accepts_valid_spatial_field_noise(tmp_path):
    cfg = _base_config()
    cfg["world"]["fields"]["secA"]["spatial_noise"] = {
        "scale": 0.25,
        "kernel_size": 5,
    }
    path = _write_config(tmp_path, cfg)
    exp = validate_experiment_file(path)

    assert exp.world.fields["secA"].spatial_noise is not None
    assert exp.world.fields["secA"].spatial_noise.scale == pytest.approx(0.25)
    assert exp.world.fields["secA"].spatial_noise.kernel_size == pytest.approx(5.0)


def test_validate_experiment_file_rejects_bad_spatial_field_noise(tmp_path):
    cfg = _base_config()
    cfg["world"]["fields"]["secA"]["spatial_noise"] = {
        "scale": -0.1,
        "kernel_size": 1.0,
    }
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="spatial_noise.scale"):
        validate_experiment_file(path)

    cfg["world"]["fields"]["secA"]["spatial_noise"] = {
        "scale": 0.1,
        "kernel_size": 0.0,
    }
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="spatial_noise.kernel_size"):
        validate_experiment_file(path)

    cfg["world"]["fields"]["secA"]["spatial_noise"] = {
        "scale": 0.1,
        "kernel_size": 4,
    }
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="spatial_noise.kernel_size"):
        validate_experiment_file(path)

    cfg["world"]["dim"] = 0
    cfg["world"]["grid"] = [1]
    cfg["world"]["size"] = [1.0]
    cfg["world"]["fields"]["secA"]["spatial_noise"] = {
        "scale": 0.1,
        "kernel_size": 1.0,
    }
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="spatial_noise requires a spatial world"):
        validate_experiment_file(path)


def test_validate_experiment_file_accepts_valid_world_field_perturbation(tmp_path):
    cfg = _base_config()
    cfg["world"]["field_perturbation"] = {
        "enabled": True,
        "interval_steps": {"min": 3, "max": 7},
        "field_scales": {"secA": 0.5},
    }
    path = _write_config(tmp_path, cfg)
    exp = validate_experiment_file(path)

    assert isinstance(exp, ExperimentCfg)
    assert exp.world.field_perturbation is not None
    assert exp.world.field_perturbation.enabled is True
    assert exp.world.field_perturbation.interval_steps.min == 3
    assert exp.world.field_perturbation.interval_steps.max == 7
    assert exp.world.field_perturbation.field_scales == pytest.approx({"secA": 0.5})


def test_validate_experiment_file_rejects_world_field_perturbation_bad_scale_or_unknown_field(tmp_path):
    cfg = _base_config()
    cfg["world"]["field_perturbation"] = {
        "enabled": True,
        "interval_steps": {"min": 2, "max": 4},
        "field_scales": {"missing": 0.5},
    }
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="unknown world field"):
        validate_experiment_file(path)

    cfg["world"]["field_perturbation"]["field_scales"] = {"secA": 1.5}
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="must be <= 1"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_integer_init_range_with_non_integers(tmp_path):
    cfg = _base_config()
    cfg["world"]["fields"]["secA"]["init_min"] = 4.5
    cfg["world"]["fields"]["secA"]["init_max"] = 16.0
    cfg["world"]["fields"]["secA"]["init_integer"] = True
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="init_integer requires integer-valued"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_init_integer_without_range(tmp_path):
    cfg = _base_config()
    cfg["world"]["fields"]["secA"]["init_integer"] = True
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="init_integer requires init_min/init_max"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_unknown_tf_init_mode(tmp_path):
    cfg = _base_config()
    cfg["types"]["A"]["biochem"]["tf_init_mode"] = "unsupported_mode"
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="tf_init_mode"):
        validate_experiment_file(path)


def test_validate_experiment_file_allows_proportional_tf_init_with_source_field(tmp_path):
    cfg = _base_config()
    cfg["world"]["fields"]["secA"]["init_min"] = 0.0
    cfg["world"]["fields"]["secA"]["init_max"] = 4.0
    cfg["types"]["A"]["biochem"]["tf_init_mode"] = "proportional"
    cfg["types"]["A"]["biochem"]["tf_init_field"] = "secA"
    path = _write_config(tmp_path, cfg)
    exp = validate_experiment_file(path)
    assert isinstance(exp, ExperimentCfg)


def test_validate_experiment_file_rejects_proportional_tf_init_without_source_field(tmp_path):
    cfg = _base_config()
    cfg["types"]["A"]["biochem"]["tf_init_mode"] = "proportional"
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="tf_init_field is required"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_proportional_tf_init_unknown_source_field(tmp_path):
    cfg = _base_config()
    cfg["types"]["A"]["biochem"]["tf_init_mode"] = "proportional"
    cfg["types"]["A"]["biochem"]["tf_init_field"] = "missing"
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="unknown world field"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_proportional_tf_init_source_without_init_max(tmp_path):
    cfg = _base_config()
    cfg["types"]["A"]["biochem"]["tf_init_mode"] = "proportional"
    cfg["types"]["A"]["biochem"]["tf_init_field"] = "secA"
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="requires source world field init_min/init_max"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_proportional_tf_init_nonpositive_init_max(tmp_path):
    cfg = _base_config()
    cfg["world"]["fields"]["secA"]["init_min"] = -1.0
    cfg["world"]["fields"]["secA"]["init_max"] = 0.0
    cfg["types"]["A"]["biochem"]["tf_init_mode"] = "proportional"
    cfg["types"]["A"]["biochem"]["tf_init_field"] = "secA"
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="init_max > 0"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_tf_init_field_without_proportional_mode(tmp_path):
    cfg = _base_config()
    cfg["world"]["fields"]["secA"]["init_min"] = 0.0
    cfg["world"]["fields"]["secA"]["init_max"] = 4.0
    cfg["types"]["A"]["biochem"]["tf_init_field"] = "secA"
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="only valid when tf_init_mode is proportional"):
        validate_experiment_file(path)


def test_validate_experiment_file_allows_random_tf_init_with_small_tf_dim(tmp_path):
    cfg = _base_config()
    cfg["types"]["A"]["biochem"]["tf_dim"] = 1
    cfg["types"]["A"]["biochem"]["tf_init_mode"] = "random_by_type"
    cfg["types"]["B"] = copy.deepcopy(cfg["types"]["A"])
    cfg["types"]["B"]["name"] = "B"
    path = _write_config(tmp_path, cfg)
    exp = validate_experiment_file(path)
    assert isinstance(exp, ExperimentCfg)


def test_validate_experiment_file_allows_maximally_spaced_tf_init(tmp_path):
    cfg = _base_config()
    cfg["types"]["A"]["biochem"].update(
        {
            "tf_init_mode": "maximally_spaced_by_agent",
            "tf_init_state_count": 3,
            "tf_init_state_std": 0.05,
        }
    )
    path = _write_config(tmp_path, cfg)

    exp = validate_experiment_file(path)

    assert isinstance(exp, ExperimentCfg)
    assert exp.types["A"].biochem.tf_init_state_count == 3
    assert exp.types["A"].biochem.tf_init_state_std == pytest.approx(0.05)


def test_validate_experiment_file_rejects_maximally_spaced_tf_init_without_count(tmp_path):
    cfg = _base_config()
    cfg["types"]["A"]["biochem"].update(
        {
            "tf_init_mode": "maximally_spaced_by_agent",
            "tf_init_state_std": 0.05,
        }
    )
    path = _write_config(tmp_path, cfg)

    with pytest.raises(ValueError, match="tf_init_state_count must be a positive integer"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_maximally_spaced_tf_init_without_std(tmp_path):
    cfg = _base_config()
    cfg["types"]["A"]["biochem"].update(
        {
            "tf_init_mode": "maximally_spaced_by_agent",
            "tf_init_state_count": 3,
        }
    )
    path = _write_config(tmp_path, cfg)

    with pytest.raises(ValueError, match="tf_init_state_std is required"):
        validate_experiment_file(path)


@pytest.mark.parametrize("state_count", [0, -1, 2.5, True])
def test_validate_experiment_file_rejects_invalid_tf_init_state_count(tmp_path, state_count):
    cfg = _base_config()
    cfg["types"]["A"]["biochem"].update(
        {
            "tf_init_mode": "maximally_spaced_by_agent",
            "tf_init_state_count": state_count,
            "tf_init_state_std": 0.05,
        }
    )
    path = _write_config(tmp_path, cfg)

    with pytest.raises(ValueError, match="tf_init_state_count must be a positive integer"):
        validate_experiment_file(path)


@pytest.mark.parametrize("state_std", [-0.01, float("inf"), float("nan")])
def test_validate_experiment_file_rejects_invalid_tf_init_state_std(tmp_path, state_std):
    cfg = _base_config()
    cfg["types"]["A"]["biochem"].update(
        {
            "tf_init_mode": "maximally_spaced_by_agent",
            "tf_init_state_count": 3,
            "tf_init_state_std": state_std,
        }
    )
    path = _write_config(tmp_path, cfg)

    with pytest.raises(ValueError, match="tf_init_state_std"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_tf_state_settings_for_other_modes(tmp_path):
    cfg = _base_config()
    cfg["types"]["A"]["biochem"].update(
        {
            "tf_init_state_count": 3,
            "tf_init_state_std": 0.05,
        }
    )
    path = _write_config(tmp_path, cfg)

    with pytest.raises(ValueError, match="only valid when tf_init_mode is maximally_spaced_by_agent"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_orthogonal_tf_init_with_small_tf_dim(tmp_path):
    cfg = _base_config()
    cfg["types"]["A"]["biochem"]["tf_dim"] = 1
    cfg["types"]["A"]["biochem"]["tf_init_mode"] = "orthogonal_by_type"
    cfg["types"]["B"] = copy.deepcopy(cfg["types"]["A"])
    cfg["types"]["B"]["name"] = "B"
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="orthogonal TF-init types"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_mutation_partial_min_max_pair(tmp_path):
    cfg = _base_config()
    cfg["types"]["A"]["perturbations"] = {
        "mutations": {
            "surface": {
                "channels": ["ligA"],
                "per_agent_prob": 0.5,
                "per_step_prob": 0.5,
                "mode": "sampled",
                "timing": "during",
                "min_value": 0.1,
            }
        }
    }
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="min_value and max_value must be provided together"):
        validate_experiment_file(path)


def test_validate_experiment_file_accepts_mutation_apply_at_initialization_flag(tmp_path):
    cfg = _base_config()
    cfg["types"]["A"]["perturbations"] = {
        "mutations": {
            "apply_at_initialization": True,
            "surface": {
                "channels": ["ligA"],
                "per_agent_prob": 0.5,
                "per_step_prob": 0.5,
                "mode": "sampled",
                "timing": "growth",
            },
        }
    }
    path = _write_config(tmp_path, cfg)
    exp = validate_experiment_file(path)
    assert exp.types["A"].perturbations.mutations.apply_at_initialization is True


def test_validate_experiment_file_accepts_initialization_mutation_probability_overrides(tmp_path):
    cfg = _base_config()
    cfg["types"]["A"]["perturbations"] = {
        "mutations": {
            "apply_at_initialization": True,
            "surface": {
                "channels": ["ligA"],
                "per_agent_prob": 0.2,
                "per_step_prob": 0.3,
                "initialization_per_agent_prob": 0.8,
                "initialization_per_step_prob": 0.9,
                "mode": "sampled",
                "timing": "growth",
            },
        }
    }
    path = _write_config(tmp_path, cfg)
    exp = validate_experiment_file(path)
    surface = exp.types["A"].perturbations.mutations.surface

    assert surface.per_agent_prob == pytest.approx(0.2)
    assert surface.per_step_prob == pytest.approx(0.3)
    assert surface.initialization_per_agent_prob == pytest.approx(0.8)
    assert surface.initialization_per_step_prob == pytest.approx(0.9)


@pytest.mark.parametrize(
    "field",
    [
        "initialization_per_agent_prob",
        "initialization_per_step_prob",
    ],
)
def test_validate_experiment_file_rejects_invalid_initialization_mutation_probability(
    tmp_path,
    field,
):
    cfg = _base_config()
    cfg["types"]["A"]["perturbations"] = {
        "mutations": {
            "apply_at_initialization": True,
            "surface": {
                "channels": ["ligA"],
                "per_agent_prob": 0.2,
                "per_step_prob": 0.3,
                field: 1.1,
                "mode": "sampled",
                "timing": "growth",
            },
        }
    }
    path = _write_config(tmp_path, cfg)

    with pytest.raises(ValueError, match=field):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_unknown_sensing_noise_feature(tmp_path):
    cfg = _base_config()
    cfg["types"]["A"]["observables"]["features"] = ["field:secA"]
    cfg["types"]["A"]["perturbations"] = {
        "sensing_noise": {
            "feature_scales": {
                "field:missing": 0.5,
            }
        }
    }
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="sensing noise"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_unknown_observation_mutation_feature(tmp_path):
    cfg = _base_config()
    cfg["types"]["A"]["observables"]["features"] = ["field:secA"]
    cfg["types"]["A"]["perturbations"] = {
        "mutations": {
            "observations": {
                "feature_scales": {
                    "field:missing": 0.5,
                },
                "per_agent_prob": 0.5,
                "per_step_prob": 0.5,
                "timing": "during",
            }
        }
    }
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="observation mutation"):
        validate_experiment_file(path)


@pytest.mark.parametrize("mode", ["scale", "gaussian", "lognormal"])
@pytest.mark.parametrize("scale", [0.0, 0.4])
def test_validate_experiment_file_accepts_observation_mutation_modes(tmp_path, mode, scale):
    cfg = _base_config()
    cfg["types"]["A"]["observables"]["features"] = ["field:secA"]
    cfg["types"]["A"]["perturbations"] = {
        "mutations": {
            "observations": {
                "mode": mode,
                "feature_scales": {
                    "field:secA": scale,
                },
                "per_agent_prob": 0.5,
                "per_step_prob": 0.5,
                "timing": "during",
            }
        }
    }
    path = _write_config(tmp_path, cfg)
    validate_experiment_file(path)


def test_validate_experiment_file_rejects_unknown_observation_mutation_mode(tmp_path):
    cfg = _base_config()
    cfg["types"]["A"]["observables"]["features"] = ["field:secA"]
    cfg["types"]["A"]["perturbations"] = {
        "mutations": {
            "observations": {
                "mode": "mystery",
                "feature_scales": {
                    "field:secA": 0.5,
                },
                "per_agent_prob": 0.5,
                "per_step_prob": 0.5,
                "timing": "during",
            }
        }
    }
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="observation mutation mode"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_mutation_descending_min_max(tmp_path):
    cfg = _base_config()
    cfg["types"]["A"]["perturbations"] = {
        "mutations": {
            "surface": {
                "channels": ["ligA"],
                "per_agent_prob": 0.5,
                "per_step_prob": 0.5,
                "mode": "sampled",
                "timing": "during",
                "min_value": 0.6,
                "max_value": 0.2,
            }
        }
    }
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="max_value must be >= min_value"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_policy_mutation_descending_scale_range(tmp_path):
    cfg = _base_config()
    cfg["types"]["A"]["perturbations"] = {
        "mutations": {
            "policy_mutation": {
                "per_agent_prob": 1.0,
                "per_step_prob": 1.0,
                "timing": "during",
                "scale_min": 0.6,
                "scale_max": 0.2,
            }
        }
    }
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="policy mutation scale_max must be >= scale_min"):
        validate_experiment_file(path)


def test_validate_experiment_file_accepts_lifecycle_mutation(tmp_path):
    cfg = _base_config()
    cfg["types"]["A"]["actions"]["proliferation"]["enabled"] = True
    cfg["types"]["A"]["actions"]["death"]["enabled"] = True
    cfg["types"]["A"]["perturbations"] = {
        "mutations": {
            "lifecycle": {
                "per_agent_prob": 1.0,
                "per_step_prob": 1.0,
                "timing": "initialized",
                "p_birth": 1.0,
                "p_die": 0.0,
            }
        }
    }
    path = _write_config(tmp_path, cfg)
    exp = validate_experiment_file(path)
    lifecycle = exp.types["A"].perturbations.mutations.lifecycle
    assert lifecycle.p_birth == pytest.approx(1.0)
    assert lifecycle.p_die == pytest.approx(0.0)


def test_validate_experiment_file_rejects_lifecycle_mutation_without_target(tmp_path):
    cfg = _base_config()
    cfg["types"]["A"]["actions"]["proliferation"]["enabled"] = True
    cfg["types"]["A"]["perturbations"] = {
        "mutations": {
            "lifecycle": {
                "per_agent_prob": 1.0,
                "per_step_prob": 1.0,
            }
        }
    }
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="at least one of p_birth or p_die"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_lifecycle_mutation_for_disabled_head(tmp_path):
    cfg = _base_config()
    cfg["types"]["A"]["actions"]["proliferation"]["enabled"] = False
    cfg["types"]["A"]["perturbations"] = {
        "mutations": {
            "lifecycle": {
                "per_agent_prob": 1.0,
                "per_step_prob": 1.0,
                "p_birth": 1.0,
            }
        }
    }
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="requires actions.proliferation.enabled"):
        validate_experiment_file(path)


def test_validate_experiment_file_accepts_action_scale_mutation(tmp_path):
    cfg = _base_config()
    cfg["types"]["A"]["perturbations"] = {
        "mutations": {
            "action_scale": {
                "targets": {"surface_prod": ["ligA"]},
                "std": 0.2,
                "per_agent_prob": 1.0,
                "per_step_prob": 1.0,
                "timing": "initialized",
            }
        }
    }
    path = _write_config(tmp_path, cfg)
    exp = validate_experiment_file(path)
    action_scale = exp.types["A"].perturbations.mutations.action_scale
    assert action_scale.targets == {"surface_prod": ["ligA"]}
    assert action_scale.std == pytest.approx(0.2)


def test_validate_experiment_file_rejects_action_scale_unknown_head(tmp_path):
    cfg = _base_config()
    cfg["types"]["A"]["perturbations"] = {
        "mutations": {
            "action_scale": {
                "targets": {"velocity": ["x"]},
                "std": 0.2,
            }
        }
    }
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="action scale mutation target head"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_action_scale_unknown_channel(tmp_path):
    cfg = _base_config()
    cfg["types"]["A"]["perturbations"] = {
        "mutations": {
            "action_scale": {
                "targets": {"surface_prod": ["missing"]},
                "std": 0.2,
            }
        }
    }
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="action scale mutation targets.surface_prod"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_action_scale_missing_targets(tmp_path):
    cfg = _base_config()
    cfg["types"]["A"]["perturbations"] = {
        "mutations": {
            "action_scale": {
                "std": 0.2,
            }
        }
    }
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="action scale mutation targets must specify at least one target"):
        validate_experiment_file(path)


def test_validate_experiment_file_rejects_action_scale_negative_std(tmp_path):
    cfg = _base_config()
    cfg["types"]["A"]["perturbations"] = {
        "mutations": {
            "action_scale": {
                "targets": {"surface_prod": ["ligA"]},
                "std": -0.1,
            }
        }
    }
    path = _write_config(tmp_path, cfg)
    with pytest.raises(ValueError, match="action scale mutation std"):
        validate_experiment_file(path)
