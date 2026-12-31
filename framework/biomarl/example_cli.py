# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""``biomarl-example``: a short path through the starter examples in ``examples/``.

Each subcommand prints the ordinary BioMARL command it stands for, so the
examples lead into ``biomarl-train`` and ``biomarl-animate`` instead of
replacing them.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
from typing import Any, List, Mapping, Optional, Sequence, Tuple

import yaml

FRAMEWORK_ROOT = Path(__file__).resolve().parents[1]
# Without --pixels a movie is as many pixels wide as the world is wide in its
# own units, which makes a 10-unit world a 10-pixel movie.
_MOVIE_PIXELS = 512
_RESERVED_TASK_FILE_NAME = "task.yaml"
# Routine start-up and checkpoint messages that `train` hides unless --verbose.
_QUIET_LOGGING = (
    "hydra.job_logging.root.level=WARNING",
    "+hydra.job_logging.loggers.absl.level=ERROR",
)
# JAX warns whenever a multithreaded process starts a helper program; the movie
# encoder is such a helper and the warning has no bearing on the result.
_FORK_WARNING_FILTER = "ignore:os.fork() was called:RuntimeWarning"


class ExampleError(Exception):
    """A problem the user can act on; printed without a traceback."""


@dataclass(frozen=True)
class Example:
    name: str
    root: Path
    order: int
    title: str
    question: str
    world: str
    output: str
    task_file: Path
    trained_dir: Optional[Path]
    watch_steps: int
    watch_seed: int
    train_updates: int
    train_time: str
    train_seed: int
    train_overrides: Tuple[str, ...]
    quick_updates: int
    quick_time: str


def examples_dir() -> Path:
    configured = os.environ.get("BIOMARL_EXAMPLES_DIR")
    root = Path(configured).expanduser() if configured else FRAMEWORK_ROOT / "examples"
    if not root.is_dir():
        raise ExampleError(
            f"No examples folder at {root}. The starter examples ship with the BioMARL "
            "source checkout: clone the repository and run `uv sync` there, or point "
            "BIOMARL_EXAMPLES_DIR at a copy of its examples/ folder."
        )
    return root


def _load_example(root: Path) -> Example:
    document = yaml.safe_load((root / "example.yaml").read_text(encoding="utf-8")) or {}
    watch = document.get("watch") or {}
    train = document.get("train") or {}
    quick = document.get("quick") or {}
    trained = document.get("trained")
    return Example(
        name=root.name,
        root=root,
        order=int(document.get("order", 100)),
        title=str(document["title"]),
        question=str(document["question"]),
        world=str(document.get("world", "")),
        output=str(document.get("output", "")),
        task_file=root / str(document["task_file"]),
        trained_dir=(root / str(trained)) if trained else None,
        watch_steps=int(watch.get("steps", 256)),
        watch_seed=int(watch.get("seed", 0)),
        train_updates=int(train["updates"]),
        train_time=str(train.get("time", "")),
        train_seed=int(train.get("seed", 0)),
        train_overrides=tuple(str(item) for item in train.get("overrides", ())),
        quick_updates=int(quick.get("updates", train["updates"])),
        quick_time=str(quick.get("time", "")),
    )


def load_examples() -> List[Example]:
    found = [
        _load_example(path.parent)
        for path in sorted(examples_dir().glob("*/example.yaml"))
    ]
    return sorted(found, key=lambda example: (example.order, example.name))


def get_example(name: str) -> Example:
    examples = {example.name: example for example in load_examples()}
    if name not in examples:
        raise ExampleError(
            f"No example called '{name}'. Available: {', '.join(examples) or 'none'}."
        )
    return examples[name]


def _display(path: Path) -> str:
    """Show a path relative to the working directory when that is shorter."""
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(resolved)


def _console_command(script: str, module_call: str) -> List[str]:
    """Return the argv prefix that runs one of BioMARL's console commands."""
    beside_python = Path(sys.executable).with_name(script)
    if beside_python.is_file():
        return [str(beside_python)]
    return [sys.executable, "-c", module_call]


def _command_prefix() -> str:
    """Return what must precede a BioMARL command typed into the user's shell."""
    if os.environ.get("UV_RUN_RECURSION_DEPTH"):
        # Started with `uv run`, so the commands are not on the user's PATH.
        return "uv run "
    return "" if shutil.which("biomarl-example") else "uv run "


def _run(command: Sequence[str], *, shown: Sequence[str]) -> None:
    shown_text = " ".join(shlex.quote(str(part)) for part in shown)
    print(f"\nThis runs:\n  {_command_prefix()}{shown_text}\n", flush=True)
    environment = dict(os.environ)
    filters = [item for item in (environment.get("PYTHONWARNINGS"), _FORK_WARNING_FILTER) if item]
    environment["PYTHONWARNINGS"] = ",".join(filters)
    completed = subprocess.run([str(part) for part in command], env=environment)
    if completed.returncode != 0:
        raise ExampleError(f"The command above stopped with exit status {completed.returncode}.")


# ---------------------------------------------------------------- describing a task

_ACTION_LISTS = (
    ("surface_prod_channels", "makes surface molecule"),
    ("surface_decay_channels", "removes surface molecule"),
    ("secreted_prod_channels", "makes signal"),
    ("secreted_decay_channels", "breaks down its own signal"),
    ("secreted_release_channels", "releases signal"),
    ("field_endocytosis_channels", "takes up signal"),
    ("receptor_prod_channels", "makes receptor"),
    ("receptor_decay_channels", "removes receptor"),
)


def _learned_actions(type_cfg: Any) -> List[str]:
    actions = type_cfg.actions
    learned: List[str] = []
    if bool(getattr(actions, "velocity", False)):
        learned.append("movement")
    static = getattr(type_cfg, "static_actions", None)
    for attribute, label in _ACTION_LISTS:
        # A channel given a fixed rate under static_actions is not learned.
        fixed = getattr(static, attribute.removesuffix("_channels"), None) or {}
        channels = [
            channel
            for channel in (getattr(actions, attribute, ()) or ())
            if channel not in fixed
        ]
        if channels:
            learned.append(f"{label} {', '.join(channels)}")
    proliferation = getattr(actions, "proliferation", None)
    if bool(getattr(proliferation, "enabled", False)):
        wait = float(getattr(proliferation, "min_division_time", 0.0) or 0.0)
        unit = str(getattr(proliferation, "min_division_time_unit", "") or "step")
        learned.append(f"division (at least {wait:g} {unit}s apart)" if wait > 0 else "division")
    if bool(getattr(getattr(actions, "death", None), "enabled", False)):
        learned.append("death")
    if bool(getattr(actions, "differentiate", False)):
        targets = ", ".join(getattr(actions, "differentiate_targets", ()) or ())
        learned.append(f"change of type{' to ' + targets if targets else ''}")
    return learned


def _count_text(type_cfg: Any) -> str:
    low = type_cfg.min_initial if type_cfg.min_initial is not None else type_cfg.init_count
    high = type_cfg.max_initial if type_cfg.max_initial is not None else type_cfg.init_count
    if low is None or high is None:
        start = f"up to {type_cfg.max_agents} cells"
    elif int(low) == int(high):
        start = f"starts with {int(low)} cell{'s' if int(low) != 1 else ''}"
    else:
        start = f"starts with {int(low)} to {int(high)} cells"
    if type_cfg.max_agents and (high is None or int(high) != int(type_cfg.max_agents)):
        start += f" (room for {int(type_cfg.max_agents)})"
    return start


_REWARD_WORDS = {
    "variable_population_size": "closeness of the number of living cells to the target held in a signal",
    "proliferation": "closeness of the number of living cells to a fixed target",
    "population_band": "1 while the number of living cells is inside the target band, else 0",
    "count_ratio": "closeness of the ratio between cell types to a fixed target",
    "variable_count_ratio": "closeness of the ratio between cell types to the target held in a signal",
    "global_proximity": "closeness of the cells to the nearest cell of the target type",
    "quorum": "number of neighbours in contact",
    "survival": "1 for every step a cell stays alive",
    "energy": "a cost for moving (minus the squared speed)",
}
_REWARD_SETTINGS = ("types", "target_type", "field", "target", "radius", "permissivity")


def _senses_in_words(features: Sequence[str]) -> List[str]:
    """Say each sense in plain words, with the task file's spelling beside it."""
    described: List[str] = []
    gradients: dict[str, List[str]] = {}
    for feature in features:
        parts = str(feature).split(":")
        if len(parts) == 3 and parts[0] == "field" and parts[2] == "mean":
            described.append(f"level of {parts[1]} ({feature})")
        elif len(parts) == 3 and parts[0] == "grad":
            if parts[1] not in gradients:
                gradients[parts[1]] = []
                described.append(f"grad:{parts[1]}")  # placeholder keeps the file's order
            gradients[parts[1]].append(str(feature))
        else:
            described.append(str(feature))
    return [
        f"which way {item[5:]} rises ({', '.join(gradients[item[5:]])})"
        if item.startswith("grad:") and item[5:] in gradients and item.count(":") == 1
        else item
        for item in described
    ]


def _signal_text(field: Any, *, dim: int) -> str:
    parts: List[str] = []
    diffusion, decay = float(field.diffusion), float(field.decay)
    if dim > 0:
        parts.append(f"spreads (diffusion {diffusion:g})" if diffusion > 0 else "does not spread")
    parts.append(f"fades (decay {decay:g})" if decay > 0 else "does not fade")
    if field.init_min is not None and field.init_max is not None:
        parts.append(f"starts between {float(field.init_min):g} and {float(field.init_max):g}")
    noise = getattr(field, "environment_noise", None)
    if noise is not None:
        scale = getattr(noise, "scale", None)
        parts.append(f"sensing noise {float(scale):g}" if scale is not None else "sensing noise")
    return ", ".join(parts)


def _movement_text(type_cfg: Any) -> str:
    physics = type_cfg.physics
    if bool(physics.stationary) or float(physics.vmax) <= 0:
        return "does not move"
    return f"can move (top speed vmax {float(physics.vmax):g})"


def _placement_text(type_cfg: Any) -> str:
    placement = getattr(type_cfg, "initial_placement", None)
    if placement is None:
        return ""
    if placement.mode == "annulus" and placement.center is not None:
        centre = ", ".join(f"{float(value):g}" for value in placement.center)
        low, high = float(placement.radius_min or 0.0), float(placement.radius_max or 0.0)
        if low <= 0:
            return f"starts within {high:g} units of [{centre}]"
        return f"starts {low:g} to {high:g} units from [{centre}], in a random direction"
    return f"starts: {placement.mode}"


def _range_text(bounds: Any) -> str:
    low, high = int(bounds.min), int(bounds.max)
    return f"{low}" if low == high else f"{low} to {high}"


def _disturbance_text(type_cfg: Any) -> str:
    pulse = getattr(getattr(type_cfg, "perturbations", None), "transient_population_pulse", None)
    if pulse is None or not bool(getattr(pulse, "enabled", False)):
        return ""
    return (
        f"every {_range_text(pulse.interval_steps)} steps the number of cells changes by "
        f"{_range_text(pulse.delta)}"
    )


def _reward_text(term_name: str, term: Any) -> str:
    scope = "whole group" if str(term.scope or "individual") == "global" else "each cell"
    kind = str(term.kind or term_name)
    text = f"  {term_name}{f' [{kind}]' if kind != term_name else ''}: weight {float(term.weight):g}, scored for {scope}"
    if kind in _REWARD_WORDS:
        text += f"\n      {_REWARD_WORDS[kind]}"
    settings = [
        f"{name}={value}"
        for name in _REWARD_SETTINGS
        if (value := getattr(term, name, None)) not in (None, [], {}, ())
    ]
    if settings:
        text += f"\n      settings: {', '.join(settings)}"
    return text


def describe_experiment(experiment: Any) -> str:
    """Summarize a validated experiment in the words of its task file."""
    world = experiment.world
    time_cfg = experiment.time
    dim = int(world.dim)
    if dim == 0:
        world_text = "well mixed (no positions; every cell sees the same signal levels)"
    else:
        size = " x ".join(f"{float(value):g}" for value in list(world.size)[:dim])
        edges = {"wrap": "edges wrap around", "clamp": "walled", "reflect": "reflecting walls"}
        world_text = f"{dim}-D, {size} units, {edges.get(str(world.boundary), str(world.boundary))}"
    lines = [
        f"World:   {world_text}; one step is {float(time_cfg.step_duration):g} {time_cfg.step_unit}",
        "Signals:" if world.fields else "Signals: none",
        *[
            f"  {name}: {_signal_text(field, dim=dim)}"
            for name, field in world.fields.items()
        ],
        "Cell types:",
    ]
    for type_name, type_cfg in experiment.types.items():
        learned = _learned_actions(type_cfg)
        trained = bool(type_cfg.trainable) and bool(learned)
        role = "learns its behavior" if trained else "follows fixed rules (nothing is learned)"
        lines.append(f"  {type_name}: {_count_text(type_cfg)}; {role}")
        if dim > 0:
            where = [item for item in (_placement_text(type_cfg), _movement_text(type_cfg)) if item]
            lines.append(f"    space:    {'; '.join(where)}")
        features = list(type_cfg.observables.features or ())
        if features:
            lines.append(f"    senses:   {'; '.join(_senses_in_words(features))}")
        if trained:
            lines.append(f"    controls: {'; '.join(learned)}")
        disturbance = _disturbance_text(type_cfg)
        if disturbance:
            lines.append(f"    disturbance: {disturbance}")
    terms = experiment.rewards.terms
    if terms:
        lines.append("Reward (what training tries to raise):")
        for term_name, term in terms.items():
            lines.append(_reward_text(term_name, term))
        burn_in = int(getattr(experiment.rewards, "burn_in_steps", 0) or 0)
        if burn_in:
            lines.append(f"  the first {burn_in} steps of a run are not scored")
    else:
        lines.append("Reward:  none defined, so training would have nothing to improve")
    return "\n".join(lines)


def _resolve_task(target: str) -> Tuple[Path, Tuple[str, ...], Optional[Example]]:
    """Accept an example name or a path to a task file."""
    candidate = Path(target).expanduser()
    if candidate.suffix in {".yaml", ".yml"} or candidate.exists():
        if not candidate.is_file():
            raise ExampleError(f"No task file at {candidate}.")
        return candidate.resolve(), (), None
    example = get_example(target)
    return example.task_file, example.train_overrides, example


def _validated_experiment(task_file: Path, overrides: Sequence[str]) -> Any:
    from biomarl.config.runner_validation import compose_and_validate_runner_config

    try:
        result = compose_and_validate_runner_config(
            [f"experiment_file={task_file}", "logging=off", *overrides]
        )
    except Exception as exc:  # the validator raises many types; all mean "fix the file"
        detail = str(exc).strip() or type(exc).__name__
        raise ExampleError(f"Problem in {_display(task_file)}:\n  {detail}") from exc
    return result.experiment


# ---------------------------------------------------------------- subcommands


def cmd_list(_: argparse.Namespace) -> None:
    examples = load_examples()
    print("Starter examples\n")
    for example in examples:
        print(f"  {example.name}")
        print(f"      {example.question}")
        details = [item for item in (example.world, example.output) if item]
        if example.train_time:
            details.append(f"full training: {example.train_time}")
        if example.quick_time:
            details.append(f"quick training: {example.quick_time}")
        details.append("trained policy included" if _has_trained(example) else "no trained policy included")
        print(f"      {'; '.join(details)}")
    first = examples[0].name if examples else "<name>"
    command = f"{_command_prefix()}biomarl-example"
    print(
        "\nNext:\n"
        f"  {command} watch {first}          see the included trained cells\n"
        f"  {command} watch {first} --untrained   the same task before any training\n"
        f"  {command} check {first}          what the task contains\n"
        f"  {command} train {first} --quick  train it yourself\n"
        f"  {command} copy {first} my_task.yaml   start a task of your own"
    )


def cmd_show(args: argparse.Namespace) -> None:
    example = get_example(args.name)
    card = example.root / "README.md"
    print(card.read_text(encoding="utf-8") if card.is_file() else f"{example.title}\n\n{example.question}")


def cmd_check(args: argparse.Namespace) -> None:
    task_file, overrides, _ = _resolve_task(args.target)
    experiment = _validated_experiment(task_file, overrides)
    print(f"{_display(task_file)} is a valid task.\n")
    print(describe_experiment(experiment))


def _has_trained(example: Example) -> bool:
    return example.trained_dir is not None and (example.trained_dir / "metadata.json").is_file()


def _require_trained(example: Example) -> Path:
    if not _has_trained(example):
        raise ExampleError(
            f"The example '{example.name}' has no trained policy included. Train one with "
            f"`biomarl-example train {example.name}`, then run `biomarl-animate` on the "
            "run folder it reports."
        )
    return example.trained_dir


def cmd_watch(args: argparse.Namespace) -> None:
    example = get_example(args.name)
    trained = _require_trained(example)
    steps = int(args.steps) if args.steps is not None else example.watch_steps
    seed = int(args.seed) if args.seed is not None else example.watch_seed
    label = "untrained" if args.untrained else "trained"
    well_mixed = _is_well_mixed(example.task_file)
    output = (
        Path(args.output)
        if args.output is not None
        else Path("runs") / "examples" / example.name / f"{label}.{'png' if well_mixed else 'mp4'}"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    arguments = [str(trained), "--steps", str(steps), "--seed", str(seed), "--output", str(output)]
    if args.untrained:
        arguments.append("--random-policy")
    arguments.extend(args.extra if well_mixed else _with_movie_size(args.extra))
    print(
        "The policy included with an example was trained on an earlier build of the code, so\n"
        "the replay may warn that exact replay compatibility was not established. That is\n"
        "expected: tests/test_examples.py checks that it still behaves as its card describes."
    )
    _run(
        [*_console_command("biomarl-animate", "from biomarl.viz.artifact_runtime import animate_main as m; raise SystemExit(m())"), *arguments],
        shown=["biomarl-animate", *[_display(Path(a)) if a == str(trained) else a for a in arguments]],
    )
    if not args.untrained:
        print(
            f"\nCompare with the same task before training:\n"
            f"  {_command_prefix()}biomarl-example watch {example.name} --untrained"
        )


def cmd_preview(args: argparse.Namespace) -> None:
    task_file, overrides, example = _resolve_task(args.target)
    _validated_experiment(task_file, overrides)
    script = FRAMEWORK_ROOT / "scripts" / "run_random_animate.py"
    if not script.is_file():
        raise ExampleError(f"The preview script is missing at {script}; it ships with the source checkout.")
    steps = int(args.steps) if args.steps is not None else (example.watch_steps if example else 128)
    well_mixed = _is_well_mixed(task_file)
    output = (
        Path(args.output)
        if args.output is not None
        else Path("runs") / "previews" / f"{task_file.stem}_untrained.{'png' if well_mixed else 'mp4'}"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    arguments = [str(task_file), "--steps", str(steps), "--seed", str(int(args.seed)), "--output", str(output)]
    arguments.extend(args.extra if well_mixed else _with_movie_size(args.extra))
    _run(
        [sys.executable, str(script), *arguments],
        shown=["python", _display(script), _display(task_file), *arguments[1:]],
    )


def _is_well_mixed(task_file: Path) -> bool:
    """A well-mixed (0-D) task is drawn as a plot of cell numbers, not a movie."""
    document = yaml.safe_load(Path(task_file).read_text(encoding="utf-8")) or {}
    return int((document.get("world") or {}).get("dim", 2)) == 0


def _with_movie_size(extra: Sequence[str]) -> List[str]:
    """Ask for a watchable movie width unless the caller chose one."""
    if any(item == "--pixels" or item.startswith("--pixels=") for item in extra):
        return list(extra)
    return ["--pixels", str(_MOVIE_PIXELS), *extra]


def _reported_artifact() -> Optional[Path]:
    """Use the trainer's path, including when W&B stores the policy in its run."""
    try:
        summary = json.loads(Path("runner_summary.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    path = summary.get("artifact_dir") if isinstance(summary, dict) else None
    return Path(path) if isinstance(path, str) and path else None


def cmd_train(args: argparse.Namespace) -> None:
    example = get_example(args.name)
    task_file = Path(args.task_file).expanduser().resolve() if args.task_file else example.task_file
    if not task_file.is_file():
        raise ExampleError(f"No task file at {task_file}.")
    _validated_experiment(task_file, example.train_overrides)
    if args.updates is not None:
        updates = int(args.updates)
    else:
        updates = example.quick_updates if args.quick else example.train_updates
    expected = example.quick_time if (args.quick and args.updates is None) else example.train_time
    seed = int(args.seed) if args.seed is not None else example.train_seed
    prefix = example.name if args.task_file is None else task_file.stem
    overrides = [
        f"experiment_file={task_file}",
        f"run.name={prefix}",
        f"run.artifact_prefix={prefix}",
        f"run.steps={updates}",
        f"run.seed={seed}",
        *example.train_overrides,
    ]
    if not any(arg.startswith("logging=") for arg in args.extra):
        overrides.append("logging=off")
    if args.gpu:
        overrides.append("compute.device=gpu")
    if not args.verbose:
        overrides.extend(_QUIET_LOGGING)
    overrides.extend(args.extra)
    print(f"Training '{prefix}' for {updates} updates (one update = a batch of simulated runs).")
    if expected and args.updates is None:
        print(f"Measured time: {expected}. Progress lines show the pace on this machine.")
    # A config preview or remote submission can leave an earlier summary in place.
    previous = _reported_artifact()
    _run(
        [*_console_command("biomarl-train", "from biomarl.submit import hydra_main as m; m()"), *overrides],
        shown=["biomarl-train", f"experiment_file={_display(task_file)}", *overrides[1:]],
    )
    artifact = _reported_artifact()
    start = _command_prefix()
    if artifact is not None and artifact != previous and (artifact / "metadata.json").is_file():
        size = "" if _is_well_mixed(task_file) else f" --pixels {_MOVIE_PIXELS}"
        print(
            f"\nThe trained policy is in {_display(artifact)}\n"
            f"See what the cells do, on the same random draw that `watch {example.name}` uses:\n"
            f"  {start}biomarl-animate {shlex.quote(_display(artifact))} --steps {example.watch_steps} "
            f"--seed {example.watch_seed}{size}"
        )
    if args.quick and args.updates is None:
        task_option = f" --task-file {_display(task_file)}" if args.task_file else ""
        print(
            f"\nThis was a short run. The full run is "
            f"`{start}biomarl-example train {example.name}{task_option}`"
            + (f" ({example.train_time})." if example.train_time else ".")
        )


def cmd_copy(args: argparse.Namespace) -> None:
    example = get_example(args.name)
    destination = Path(args.destination).expanduser()
    if destination.is_dir():
        destination = destination / f"my_{example.task_file.name}"
    if destination.suffix not in {".yaml", ".yml"}:
        destination = destination.with_suffix(".yaml")
    if destination.name == _RESERVED_TASK_FILE_NAME:
        raise ExampleError(
            "Pick another file name: BioMARL reads a file called task.yaml as the "
            "manifest of a task package."
        )
    if destination.exists():
        raise ExampleError(f"{destination} already exists; choose another name so nothing is overwritten.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(example.task_file, destination)
    shown = _display(destination)
    command = f"{_command_prefix()}biomarl-example"
    print(
        f"Copied {_display(example.task_file)} to {shown}\n\n"
        "Edit it in any text editor, then:\n"
        f"  {command} check {shown}\n"
        "      is it still a valid task, and does your change show?\n"
        f"  {command} preview {example.name}\n"
        "      untrained cells in the unchanged example, to compare against\n"
        f"  {command} preview {shown} --steps {example.watch_steps}\n"
        "      untrained cells in your version, over the same length of run\n"
        f"  {command} train {example.name} --task-file {shown} --quick\n"
        f"      train it with the '{example.name}' settings"
    )


def cmd_machine(_: argparse.Namespace) -> None:
    import jax

    devices = list(jax.devices())
    platforms = sorted({str(getattr(device, "platform", "unknown")).lower() for device in devices})
    has_gpu = any(name in {"gpu", "cuda"} for name in platforms)
    nvidia = shutil.which("nvidia-smi") is not None
    print(f"System:  {platform.system()} {platform.machine()}, {os.cpu_count()} CPU cores")
    print(f"Python:  {platform.python_version()}; JAX {jax.__version__}")
    print(f"JAX can compute on: {', '.join(platforms) or 'nothing'}")
    if has_gpu:
        print(
            "\nA GPU is ready. Add --gpu to `biomarl-example train` (or compute.device=gpu "
            "to `biomarl-train`) to require it."
        )
    elif nvidia:
        print(
            "\nAn NVIDIA GPU is present, but this environment's JAX is CPU-only. Install the "
            "GPU build with `uv sync --extra cuda12` (or cuda13, matching the driver), "
            "then run this command again."
        )
    elif platform.system() == "Darwin":
        print(
            "\nTraining will use the CPU. JAX has no supported GPU backend on a Mac; the "
            "starter examples are sized to train on a laptop CPU."
        )
    else:
        print("\nNo GPU was found, so training will use the CPU. The starter examples are sized for that.")


def cmd_rewards(_: argparse.Namespace) -> None:
    from biomarl.rewards.registry import builtin_reward_registry

    print("Built-in reward terms (the scores a task file can use)\n")
    for kind, definition in sorted(builtin_reward_registry.definitions.items()):
        scopes = sorted(str(scope) for scope in (definition.supported_scopes or ()))
        words = " or ".join(
            {"global": "whole group", "individual": "each cell"}.get(scope, scope) for scope in scopes
        )
        print(f"  {kind.split('.', 1)[-1]:<36} scored for {words or 'unspecified'}")
    print(
        "\nEach term is a function in biomarl/rewards/terms/. Read it before relying on a "
        "term, and check a task that uses it with `biomarl-example check <task file>`."
    )


# ---------------------------------------------------------------- entry point


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="biomarl-example",
        description="Look at, check, train and copy the BioMARL starter examples.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("list", help="List the starter examples.").set_defaults(run=cmd_list)

    show = commands.add_parser("show", help="Print an example's description.")
    show.add_argument("name")
    show.set_defaults(run=cmd_show)

    check = commands.add_parser(
        "check", help="Validate a task file and say what it contains."
    )
    check.add_argument("target", help="An example name, or the path to a task YAML.")
    check.set_defaults(run=cmd_check)

    watch = commands.add_parser(
        "watch", help="Draw what the cells do, using the trained policy included with an example."
    )
    watch.add_argument("name")
    watch.add_argument("--untrained", action="store_true", help="Use a freshly initialized policy instead.")
    watch.add_argument("--steps", type=int, default=None, help="Simulated steps to draw.")
    watch.add_argument("--seed", type=int, default=None, help="Random seed for the simulated run.")
    watch.add_argument("--output", default=None, help="Where to write the movie or plot.")
    watch.set_defaults(run=cmd_watch)

    preview = commands.add_parser(
        "preview", help="Draw what untrained cells do in a task file, before training it."
    )
    preview.add_argument("target", help="An example name, or the path to a task YAML.")
    preview.add_argument("--steps", type=int, default=None)
    preview.add_argument("--seed", type=int, default=0)
    preview.add_argument("--output", default=None)
    preview.set_defaults(run=cmd_preview)

    train = commands.add_parser(
        "train",
        help="Train an example with its tested settings.",
        epilog=(
            "Training prints progress and saves results on this machine by default. "
            "For Weights & Biases, add logging=wandb logging.wandb.mode=offline "
            "to record locally, or logging=wandb to share the run online after login."
        ),
    )
    train.add_argument("name")
    train.add_argument("--quick", action="store_true", help="A short run that shows learning has started.")
    train.add_argument("--updates", type=int, default=None, help="Number of training updates.")
    train.add_argument("--seed", type=int, default=None)
    train.add_argument("--gpu", action="store_true", help="Require a GPU (stops if JAX cannot see one).")
    train.add_argument(
        "--verbose", action="store_true", help="Show the start-up and checkpoint messages too."
    )
    train.add_argument(
        "--task-file",
        default=None,
        help="Train this task YAML (for example an edited copy) with the example's settings.",
    )
    train.set_defaults(run=cmd_train)

    copy = commands.add_parser("copy", help="Copy an example's task file to edit as your own.")
    copy.add_argument("name")
    copy.add_argument("destination", help="New file name, or a folder to put the copy in.")
    copy.set_defaults(run=cmd_copy)

    commands.add_parser(
        "machine", help="Report whether training here will use a CPU or a GPU."
    ).set_defaults(run=cmd_machine)
    commands.add_parser(
        "rewards", help="List the built-in reward terms a task file can use."
    ).set_defaults(run=cmd_rewards)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    # Anything the subcommand does not recognize is passed through to the
    # underlying BioMARL command (Hydra overrides, renderer options).
    args, extra = parser.parse_known_args(argv)
    args.extra = list(extra)
    if extra and args.command not in {"watch", "preview", "train"}:
        parser.error(f"unrecognized arguments: {' '.join(extra)}")
    try:
        args.run(args)
    except ExampleError as error:
        print(f"biomarl-example: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
