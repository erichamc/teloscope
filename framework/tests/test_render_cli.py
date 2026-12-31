# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from biomarl.viz.render_cli import build_render_config
from biomarl.viz import animate as run_animate
from scripts import run_random_animate


def _render_args(**overrides):
    base = dict(
        backend="cpu",
        preset="balanced",
        background_color="black",
        layers=None,
        disable_layers=None,
        field_channels="all",
        field_name=None,
        field_normalize="global",
        field_percentile_low=0.0,
        field_percentile_high=99.0,
        field_gamma=0.8,
        field_alpha=0.72,
        field_colors=None,
        field_scale_burn_in=16,
        field_smooth_strength=0.35,
        field_smooth_pass=True,
        trail_length=None,
        annotation_scale=None,
        body_radius_scale=1.0,
        body_alpha=None,
        highlight_mutants=False,
        cell_type_colors=None,
        contact_ring_thickness=None,
        velocity_vectors=False,
        labels=False,
        highlight_agent=None,
        dashboard=False,
        dashboard_width=360,
        dashboard_rows=5,
        dashboard_metrics=None,
        stream=True,
        codec="libx264",
        crf=20,
        bitrate=None,
        scientific=False,
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def test_build_render_config_respects_exact_layer_selection():
    args = _render_args(layers="background,fields,agent_bodies,ligands")

    config = build_render_config(args, width=512)

    assert config.width == 512
    assert config.height is None
    assert config.backend == "cpu"
    assert config.preset == "balanced"
    assert config.background_color == "black"
    assert config.layers.background is True
    assert config.layers.fields is True
    assert config.layers.agent_bodies is True
    assert config.layers.ligands is True
    assert config.layers.trails is False
    assert config.layers.dashboard is False
    assert config.fields.percentile_clip == pytest.approx((0.0, 99.0))
    assert config.fields.scale_burn_in == 16
    assert config.agents.body_radius_scale == pytest.approx(1.0)


def test_build_render_config_scientific_mode_overrides_visual_defaults():
    args = _render_args(scientific=True)

    config = build_render_config(args, width=256, height=128)

    assert config.width == 256
    assert config.height == 128
    assert config.fields.gamma == pytest.approx(1.0)
    assert config.fields.percentile_clip == pytest.approx((0.0, 100.0))
    assert config.fields.smooth_pass is False
    assert config.layers.trails is False
    assert config.layers.field_contours is False
    assert config.layers.contact_rings is True


def test_build_render_config_accepts_white_background_color():
    args = _render_args(background_color="white")

    config = build_render_config(args, width=128)

    assert config.background_color == "white"


def test_build_render_config_accepts_single_field_layer_name():
    args = _render_args(field_name="secB")

    config = build_render_config(args, width=128)

    assert config.fields.field_name == "secB"
    assert config.fields.channels is None


def test_build_render_config_rejects_single_field_layer_with_field_channels():
    args = _render_args(field_name="secB", field_channels="secA")

    with pytest.raises(ValueError, match="field name cannot be combined"):
        build_render_config(args, width=128)


def test_build_render_config_accepts_field_scale_burn_in():
    args = _render_args(field_scale_burn_in=24)

    config = build_render_config(args, width=128)

    assert config.fields.scale_burn_in == 24


def test_build_render_config_accepts_custom_field_colors():
    args = _render_args(
        field_channels="sec_red,sec_green,sec_blue",
        field_colors="ff0000,#00ff00,0000ff",
    )

    config = build_render_config(args, width=128)

    assert config.fields.colors == (
        (255, 0, 0),
        (0, 255, 0),
        (0, 0, 255),
    )


def test_build_render_config_rejects_invalid_custom_field_color():
    args = _render_args(field_colors="ff0000,nothex")

    with pytest.raises(ValueError, match="Invalid hex color"):
        build_render_config(args, width=128)


def test_build_render_config_rejects_negative_field_scale_burn_in():
    args = _render_args(field_scale_burn_in=-1)

    with pytest.raises(ValueError, match="field scale burn-in"):
        build_render_config(args, width=128)


def test_build_render_config_accepts_custom_cell_type_colors():
    args = _render_args(cell_type_colors="91d3f0,#c35ea4")

    config = build_render_config(args, width=128)

    assert config.style.agent_colors == ((145, 211, 240), (195, 94, 164))


def test_build_render_config_accepts_body_alpha():
    args = _render_args(body_alpha=0.25)

    config = build_render_config(args, width=128)

    assert config.agents.body_alpha_override == pytest.approx(0.25)


@pytest.mark.parametrize("body_alpha", [-0.01, 1.01])
def test_build_render_config_rejects_body_alpha_outside_unit_interval(body_alpha):
    args = _render_args(body_alpha=body_alpha)

    with pytest.raises(ValueError, match="body alpha must be in"):
        build_render_config(args, width=128)


def test_build_render_config_accepts_highlight_mutants_flag():
    args = _render_args(highlight_mutants=True)

    config = build_render_config(args, width=128)

    assert config.agents.highlight_mutants is True


def test_build_render_config_rejects_invalid_custom_cell_type_color():
    args = _render_args(cell_type_colors="91d3f0,nothex")

    with pytest.raises(ValueError, match="Invalid hex color"):
        build_render_config(args, width=128)


def test_animation_parsers_accept_background_color_flag():
    artifact_args = run_animate.parse_args(["artifact-dir", "--background-color", "white"])
    random_args = run_random_animate.parse_args(["experiment.yaml", "--background-color", "white"])

    assert artifact_args.background_color == "white"
    assert random_args.background_color == "white"


def test_animation_parsers_accept_cell_type_color_flag():
    artifact_args = run_animate.parse_args(["artifact-dir", "--cell-type-colors", "91d3f0,c35ea4"])
    random_args = run_random_animate.parse_args(["experiment.yaml", "--agent-colors", "91d3f0,c35ea4"])

    assert artifact_args.cell_type_colors == "91d3f0,c35ea4"
    assert random_args.cell_type_colors == "91d3f0,c35ea4"


def test_animation_parsers_accept_body_alpha_flag():
    artifact_args = run_animate.parse_args(["artifact-dir", "--body-alpha", "0.25"])
    random_args = run_random_animate.parse_args(["experiment.yaml", "--body-alpha", "0.25"])

    assert artifact_args.body_alpha == pytest.approx(0.25)
    assert random_args.body_alpha == pytest.approx(0.25)


def test_animation_parsers_accept_field_color_flag():
    artifact_args = run_animate.parse_args(
        ["artifact-dir", "--field-colors", "ff0000,00ff00,0000ff"]
    )
    random_args = run_random_animate.parse_args(
        ["experiment.yaml", "--field-colors", "ff0000,00ff00,0000ff"]
    )

    assert artifact_args.field_colors == "ff0000,00ff00,0000ff"
    assert random_args.field_colors == "ff0000,00ff00,0000ff"


def test_animation_parsers_accept_highlight_mutants_flag():
    artifact_args = run_animate.parse_args(["artifact-dir", "--highlight-mutants"])
    random_args = run_random_animate.parse_args(["experiment.yaml", "--highlight-mutants"])

    assert artifact_args.highlight_mutants is True
    assert random_args.highlight_mutants is True


def test_animation_parsers_accept_field_scale_burn_in_flag():
    artifact_args = run_animate.parse_args(["artifact-dir", "--field-scale-burn-in", "24"])
    random_args = run_random_animate.parse_args(["experiment.yaml", "--field-scale-burn-in", "24"])

    assert artifact_args.field_scale_burn_in == 24
    assert random_args.field_scale_burn_in == 24


def test_animation_parsers_accept_single_field_layer_name():
    artifact_args = run_animate.parse_args(["artifact-dir", "--field-layer", "secA"])
    alias_args = run_animate.parse_args(["artifact-dir", "--field-name", "secA"])
    random_args = run_random_animate.parse_args(["experiment.yaml", "--field-layer", "secA"])

    assert artifact_args.field_name == "secA"
    assert alias_args.field_name == "secA"
    assert random_args.field_name == "secA"

    with pytest.raises(SystemExit):
        run_animate.parse_args(["artifact-dir", "--field-layer", "secA", "--field-channels", "secB"])


def test_run_animate_parser_accepts_random_initialized_policy_mode():
    args = run_animate.parse_args(["artifact-dir", "--random-policy"])
    alias_args = run_animate.parse_args(["artifact-dir", "--random-init-policy"])
    random_action_args = run_animate.parse_args(["artifact-dir", "--random-actions"])

    assert args.random_policy is True
    assert args.random_actions is False
    assert alias_args.random_policy is True
    assert random_action_args.random_actions is True

    with pytest.raises(SystemExit):
        run_animate.parse_args(["artifact-dir", "--random-policy", "--random-actions"])


def test_ensure_repo_root_on_syspath_inserts_once():
    paths = ["/tmp/example"]

    run_random_animate._ensure_repo_root_on_syspath(paths)
    run_random_animate._ensure_repo_root_on_syspath(paths)

    assert paths[0] == str(run_random_animate.ROOT)
    assert paths.count(str(run_random_animate.ROOT)) == 1


def test_parse_policy_params_supports_dotlist_values():
    params = run_random_animate._parse_policy_params(
        [
            "receptor_gate=true",
            "activation_mode=hill",
            "policy_hidden=[64,64]",
            "nested.scale=0.5",
        ]
    )

    assert params == {
        "receptor_gate": True,
        "activation_mode": "hill",
        "policy_hidden": [64, 64],
        "nested": {"scale": 0.5},
    }


def test_random_render_defaults_to_generic_policy():
    assert run_random_animate.parse_args(["experiment.yaml"]).policy_kind == "generic"


def test_random_render_rejects_retired_policy():
    with pytest.raises(SystemExit):
        run_random_animate.parse_args(["experiment.yaml", "--policy-kind", "biopolicy"])


def test_initialize_policy_params_targets_trainable_and_init_path_types():
    calls = []

    class DummyPolicy:
        def __init__(self, label):
            self.label = label

        def init(self, key, obs0, tf0, rec0, **kwargs):
            calls.append(
                {
                    "label": self.label,
                    "obs_shape": obs0.shape,
                    "tf_shape": tf0.shape,
                    "rec_shape": rec0.shape,
                    "has_population_vec": "population_vec" in kwargs,
                    "policy_mutation": kwargs.get("policy_mutation"),
                }
            )
            return {"params": {"label": self.label}}

    env = SimpleNamespace(
        types=("A", "B", "C"),
        population_feature_dim=3,
        type_static={
            "A": SimpleNamespace(N=4, obs_spec=("o1", "o2"), tf_dim=2, R=1, trainable=True, has_policy_mutation=False),
            "B": SimpleNamespace(N=5, obs_spec=("o1",), tf_dim=3, R=0, trainable=False, has_policy_mutation=True),
            "C": SimpleNamespace(N=6, obs_spec=(), tf_dim=1, R=2, trainable=False, has_policy_mutation=False),
        },
    )
    experiment = SimpleNamespace(
        types={
            "A": SimpleNamespace(init_params_path=None),
            "B": SimpleNamespace(init_params_path="frozen_params.npz"),
            "C": SimpleNamespace(init_params_path=None),
        }
    )

    def policy_ctor(_env, type_name):
        return DummyPolicy(type_name)

    params_by_type = run_random_animate._initialize_policy_params(
        env,
        experiment,
        policy_ctor,
        rng_key=run_random_animate.jax.random.PRNGKey(0),
    )

    assert params_by_type == {
        "A": {"label": "A"},
        "B": {"label": "B"},
    }
    assert [call["label"] for call in calls] == ["A", "B"]
    assert calls[0]["obs_shape"] == (4, 2)
    assert calls[0]["tf_shape"] == (4, 2)
    assert calls[0]["rec_shape"] == (4, 1)
    assert calls[0]["has_population_vec"] is True
    assert calls[0]["policy_mutation"] is None
    assert calls[1]["obs_shape"] == (5, 1)
    assert calls[1]["tf_shape"] == (5, 3)
    assert calls[1]["rec_shape"] == (5, 0)
    assert calls[1]["policy_mutation"] is not None


def test_run_random_animate_main_uses_policy_rollout_defaults(monkeypatch, tmp_path, capsys):
    captures = {}

    class FakeTrajectory:
        def summary_inputs(self):
            return (["pops"], ["bio"], ["fields"])

    class FakeRenderer:
        def __init__(self, spec, config):
            captures["spec"] = spec
            captures["render_config"] = config
            self.backend_active = "cpu"

    def fake_load_experiment_cfg(path):
        captures["config_path"] = Path(path)
        return "experiment"

    def fake_env_ctor(experiment):
        captures["experiment"] = experiment
        return "env"

    def fake_build_policy_ctor(kind, params):
        captures["policy_kind"] = kind
        captures["policy_cfg"] = params
        return "policy_ctor"

    def fake_initialize_policy_params(env, experiment, policy_ctor, *, rng_key):
        captures["init_env"] = env
        captures["init_experiment"] = experiment
        captures["init_policy_ctor"] = policy_ctor
        captures["init_rng_key"] = rng_key
        return {"A": {"weights": 1}}

    def fake_run_trajectory(
        env,
        *,
        steps,
        policy_ctor,
        policy_params,
        rng,
        deterministic_birth_death,
        record_rewards,
    ):
        captures["env"] = env
        captures["steps"] = steps
        captures["policy_ctor"] = policy_ctor
        captures["policy_params"] = policy_params
        captures["rng"] = rng
        captures["deterministic_birth_death"] = deterministic_birth_death
        captures["record_rewards"] = record_rewards
        return FakeTrajectory()

    def fake_build_frame_spec(env, experiment):
        captures["frame_env"] = env
        captures["frame_experiment"] = experiment
        return SimpleNamespace(world_size=(64, 64), dim=2)

    def fake_write_trajectory_movie(
        renderer,
        populations,
        biochem,
        fields,
        *,
        output_path,
        fps,
        stream,
        codec,
        crf,
        bitrate,
    ):
        captures["renderer"] = renderer
        captures["populations"] = populations
        captures["biochem"] = biochem
        captures["fields"] = fields
        captures["output_path"] = output_path
        captures["fps"] = fps
        captures["stream"] = stream
        captures["codec"] = codec
        captures["crf"] = crf
        captures["bitrate"] = bitrate
        return 257

    monkeypatch.setattr(run_random_animate, "load_experiment_cfg", fake_load_experiment_cfg)
    monkeypatch.setattr(run_random_animate, "BioMAREnv", fake_env_ctor)
    monkeypatch.setattr(run_random_animate, "_build_policy_ctor", fake_build_policy_ctor)
    monkeypatch.setattr(run_random_animate, "_initialize_policy_params", fake_initialize_policy_params)
    monkeypatch.setattr(run_random_animate, "run_trajectory", fake_run_trajectory)
    monkeypatch.setattr(run_random_animate, "build_frame_spec", fake_build_frame_spec)
    monkeypatch.setattr(run_random_animate, "TrajectoryRenderer", FakeRenderer)
    monkeypatch.setattr(run_random_animate, "write_trajectory_movie", fake_write_trajectory_movie)

    config_path = tmp_path / "toy_env.yaml"
    config_path.write_text("world: {}\n")

    run_random_animate.main(
        [
            str(config_path),
            "--pixels",
            "512",
            "--layers",
            "background,fields,agent_bodies,ligands",
            "--field-percentile-high",
            "99",
            "--policy-kind",
            "generic",
            "--policy-param",
            "receptor_gate=true",
            "--policy-param",
            "policy_hidden=[64,64]",
            "--seed",
            "123",
        ]
    )

    assert captures["config_path"] == config_path
    assert captures["experiment"] == "experiment"
    assert captures["env"] == "env"
    assert captures["policy_kind"] == "generic"
    assert captures["policy_cfg"] == {
        "receptor_gate": True,
        "policy_hidden": [64, 64],
    }
    assert captures["init_env"] == "env"
    assert captures["init_experiment"] == "experiment"
    assert captures["init_policy_ctor"] == "policy_ctor"
    assert captures["steps"] == 256
    assert captures["policy_ctor"] == "policy_ctor"
    assert captures["policy_params"] == {"A": {"weights": 1}}
    np.testing.assert_array_equal(
        np.asarray(captures["rng"]),
        np.asarray(run_random_animate.jax.random.PRNGKey(123)),
    )
    expected_init_key, _ = run_random_animate.jax.random.split(
        run_random_animate.jax.random.PRNGKey(123)
    )
    np.testing.assert_array_equal(
        np.asarray(captures["init_rng_key"]),
        np.asarray(expected_init_key),
    )
    assert captures["deterministic_birth_death"] is False
    assert captures["record_rewards"] is False
    assert captures["render_config"].width == 512
    assert captures["output_path"] == tmp_path / "toy_env_random_rollout.mp4"
    assert captures["fps"] == 24
    assert captures["stream"] is True
    assert captures["codec"] == "libx264"
    assert captures["crf"] == 20
    assert captures["bitrate"] is None

    stdout = capsys.readouterr().out
    assert "toy_env_random_rollout.mp4" in stdout
    assert "backend=cpu" in stdout
    assert "policy=generic" in stdout


def test_run_animate_random_policy_initializes_from_artifact_metadata(monkeypatch, tmp_path, capsys):
    captures = {}
    artifact_dir = tmp_path / "artifact"
    artifact_dir.mkdir()
    artifact = SimpleNamespace(
        path=artifact_dir,
        metadata={
            "extra": {
                "policy": {
                    "kind": "generic",
                    "params": {"receptor_gate": True},
                },
                "run": {
                    "steps": 42,
                    "seed": 123,
                },
                "biophysics": {
                    "resolved": {"step_duration": 1.0},
                },
            },
        },
        experiment_config="experiment",
        training_config=SimpleNamespace(
            horizon=999,
            seed=999,
            deterministic_birth_death=True,
            individual_critic_input_profile="compact_state",
        ),
        params_by_type={"A": {"trained": 1}},
    )

    class FakeTrajectory:
        def summary_inputs(self):
            return (["pops"], ["bio"], ["fields"])

    class FakeRenderer:
        def __init__(self, spec, config):
            captures["spec"] = spec
            captures["render_config"] = config
            self.backend_active = "cpu"

    def fake_load_training_artifact(
        path,
        *,
        load_params,
        load_train_state,
        compatibility_level,
    ):
        captures["artifact_path"] = Path(path)
        captures["load_params"] = load_params
        captures["load_train_state"] = load_train_state
        captures["compatibility_level"] = compatibility_level
        return artifact

    def fake_env_ctor(experiment, *, policy_params, resolved_biophysics):
        captures["experiment"] = experiment
        captures["env_policy_params"] = policy_params
        captures["resolved_biophysics"] = resolved_biophysics
        return "env"

    def fake_policy_ctor_from_metadata(loaded_artifact):
        captures["policy_artifact"] = loaded_artifact
        return "policy_ctor"

    def fake_initialize_random_policy_params(env, experiment, policy_ctor, *, rng_key):
        captures["init_env"] = env
        captures["init_experiment"] = experiment
        captures["init_policy_ctor"] = policy_ctor
        captures["init_rng_key"] = rng_key
        return {"A": {"random": 1}}

    def fake_run_trajectory(
        env,
        *,
        steps,
        policy_ctor,
        policy_params,
        rng,
        deterministic_birth_death,
        actor_only_policy_eval,
        record_rewards,
    ):
        captures["env"] = env
        captures["steps"] = steps
        captures["policy_ctor"] = policy_ctor
        captures["policy_params"] = policy_params
        captures["rng"] = rng
        captures["deterministic_birth_death"] = deterministic_birth_death
        captures["actor_only_policy_eval"] = actor_only_policy_eval
        captures["record_rewards"] = record_rewards
        return FakeTrajectory()

    def fake_build_frame_spec(env, experiment):
        captures["frame_env"] = env
        captures["frame_experiment"] = experiment
        return SimpleNamespace(world_size=(64, 64), dim=2)

    def fake_write_trajectory_movie(
        renderer,
        populations,
        biochem,
        fields,
        *,
        output_path,
        fps,
        stream,
        codec,
        crf,
        bitrate,
    ):
        captures["renderer"] = renderer
        captures["populations"] = populations
        captures["biochem"] = biochem
        captures["fields"] = fields
        captures["output_path"] = output_path
        captures["fps"] = fps
        captures["stream"] = stream
        captures["codec"] = codec
        captures["crf"] = crf
        captures["bitrate"] = bitrate
        return 43

    monkeypatch.setattr(run_animate, "load_training_artifact", fake_load_training_artifact)
    monkeypatch.setattr(run_animate, "BioMAREnv", fake_env_ctor)
    monkeypatch.setattr(run_animate, "_policy_ctor_from_metadata", fake_policy_ctor_from_metadata)
    monkeypatch.setattr(run_animate, "initialize_random_policy_params", fake_initialize_random_policy_params)
    monkeypatch.setattr(run_animate, "run_trajectory", fake_run_trajectory)
    monkeypatch.setattr(run_animate, "build_frame_spec", fake_build_frame_spec)
    monkeypatch.setattr(run_animate, "TrajectoryRenderer", FakeRenderer)
    monkeypatch.setattr(run_animate, "write_trajectory_movie", fake_write_trajectory_movie)

    run_animate.main([str(artifact_dir), "--random-policy", "--pixels", "512"])

    assert captures["artifact_path"] == artifact_dir
    assert captures["load_params"] is True
    assert captures["load_train_state"] is False
    assert captures["compatibility_level"] == "replay"
    assert captures["experiment"] == "experiment"
    assert captures["env_policy_params"] == {"receptor_gate": True}
    assert captures["resolved_biophysics"] == {"step_duration": 1.0}
    assert captures["policy_artifact"] is artifact
    assert captures["init_env"] == "env"
    assert captures["init_experiment"] == "experiment"
    assert captures["init_policy_ctor"] == "policy_ctor"
    assert captures["steps"] == 42
    assert captures["policy_ctor"] == "policy_ctor"
    assert captures["policy_params"] == {"A": {"random": 1}}
    np.testing.assert_array_equal(
        np.asarray(captures["rng"]),
        np.asarray(run_animate.jax.random.PRNGKey(123)),
    )
    expected_init_key, _ = run_animate.jax.random.split(
        run_animate.jax.random.PRNGKey(123)
    )
    np.testing.assert_array_equal(
        np.asarray(captures["init_rng_key"]),
        np.asarray(expected_init_key),
    )
    assert captures["deterministic_birth_death"] is True
    assert captures["actor_only_policy_eval"] is True
    assert captures["record_rewards"] is False
    assert captures["render_config"].width == 512
    assert captures["output_path"] == artifact_dir / "animation.mp4"
    assert captures["fps"] == 24
    assert captures["stream"] is True
    assert captures["codec"] == "libx264"
    assert captures["crf"] == 20
    assert captures["bitrate"] is None

    stdout = capsys.readouterr().out
    assert "animation.mp4" in stdout
    assert "backend=cpu" in stdout
    assert "policy=random-initialized" in stdout


@pytest.mark.parametrize("parse_args, source", [(run_animate.parse_args, "artifact-dir"), (run_random_animate.parse_args, "experiment.yaml")])
def test_animation_parsers_accept_field_channels_list(parse_args, source):
    args = parse_args([source, "--field-channels", "secB,secA"])
    config = build_render_config(args, width=128)
    assert config.fields.channels == ("secB", "secA")
    assert config.fields.field_name is None
    assert config.fields.blend_mode == "scaled-additive"


def test_animation_parser_retains_legacy_additive_and_channels():
    args = run_animate.parse_args(["artifact-dir", "--field-channels", "secB,secA", "--field-blend", "additive"])
    config = build_render_config(args, width=128)
    assert config.fields.channels == ("secB", "secA")
    assert config.fields.blend_mode == "additive"
