# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Run scripts and commands with the verified packages in a Teloscope checkout."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import yaml

from biomarl.workspace import capsule_source_digest, runtime_source_digest


def release_root() -> Path:
    return Path(__file__).resolve().parents[2]


def is_release_run(run: Path) -> bool:
    path = Path(run).resolve()
    root = release_root()
    return (path.parent.name == "runs" and path.parent.parent.parent == root / "tasks"
            and (path / "run.yaml").is_file() and (root / "runtimes/index.json").is_file())


def _check(found, expected, label):
    if not expected or found != expected:
        raise ValueError(f"{label} mismatch (expected {expected}, found {found})")


def _training_sources(folder: Path) -> Path:
    """Restore the pre-publication bytes in a separate, content-addressed copy.

    The full archived tree, executable sources and installed package are still
    checked against their original digests. Never edit the distributed files.
    """
    if not any(folder.rglob("*.py")):
        return folder
    base = Path(os.environ.get("BIOMARL_RUNTIME_CACHE", Path.home() / ".cache/biomarl/runtimes"))
    key = capsule_source_digest(folder).split(":")[1]
    target = base.expanduser().resolve() / "sources" / key / folder.parent.name / folder.name
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            copy = Path(tmp) / "source"
            shutil.copytree(folder, copy)
            for path in copy.rglob("*.py"):
                body = path.read_bytes()
                first, newline, rest = body.partition(b"\n")
                shebang = first + newline if first.startswith(b"#!") else b""
                notice, separator, original = (rest if shebang else body).partition(b"\n\n")
                if hashlib.sha256(notice + separator).hexdigest() != "41e89f6b3d4cfd04ac6d630939db8d6468256f5ec356feff61b799379bff21d8":
                    raise ValueError(f"Invalid release header in {folder / path.relative_to(copy)}")
                path.write_bytes(shebang + original)
            try:
                copy.rename(target)
            except OSError:
                if not target.is_dir():
                    raise
    return target


def runtime(run):
    """Resolve only registered local code. Artifact metadata can never supply executable paths."""
    run = Path(run).resolve()
    root = release_root()
    if not is_release_run(run):
        raise ValueError(f"Expected a published run in {root / 'tasks'}")
    record = yaml.safe_load((run / "run.yaml").read_text())
    _check(record["task"], run.parents[1].name, "Task")
    _check(record["run"], run.name, "Run")
    index = json.loads((root / "runtimes/index.json").read_text())
    key = run.relative_to(root).as_posix()
    named = record.get("runtime") or {}
    if named != index.get(key, {}):
        raise ValueError(f"Runtime registration differs for {key}")
    if not named:
        return root / "framework", run.parents[1], {}
    framework = (root / named["framework"]).resolve()
    task = (root / named["task_code"]).resolve()
    if (framework.parent != root / "runtimes/frameworks"
            or task.parent != root / "runtimes/tasks" / record["task"]):
        raise ValueError(f"Invalid runtime location for {key}")
    for folder in (framework, task):
        if any(p.is_symlink() for p in folder.rglob("*")):
            raise ValueError(f"Symlink in runtime source {folder}")
    framework, task = _training_sources(framework), _training_sources(task)
    recorded = json.loads((run / "metadata.json").read_text())["provenance"]
    _check(named["framework_source_digest"], recorded["framework"]["runtime_source_digest"],
           "Training framework source")
    _check(named["package_digest"], recorded["framework"]["package_digest"], "Training package")
    _check(runtime_source_digest(framework), named["framework_source_digest"], "Framework source")
    _check(capsule_source_digest(task), named["task_source_digest"], "Replay task source")
    _check(capsule_source_digest(framework), named["tree_digest"], "Framework files")
    return framework, task, named


def _installed(framework, named):
    """Build from a copy so setuptools never writes into an archived source tree."""
    base = Path(os.environ.get("BIOMARL_RUNTIME_CACHE", Path.home() / ".cache/biomarl/runtimes"))
    base = base.expanduser().resolve()
    base.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256((named["tree_digest"] + named["package_digest"]
                          + sys.implementation.cache_tag).encode()).hexdigest()
    target = base / key
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=base) as tmp:
            source = Path(tmp) / "source"
            shutil.copytree(framework, source)
            built = Path(tmp) / "package"
            subprocess.run(["uv", "pip", "install", "--no-config", "--no-sources", "--no-deps",
                            "--python", sys.executable, "--target", str(built), str(source)],
                           cwd=tmp, check=True)
            _check(capsule_source_digest(built / "biomarl", version=1),
                   named["package_digest"], "Built package")
            try:
                built.rename(target)
            except OSError:
                if not target.is_dir():  # Another process may have populated this cache entry.
                    raise
    _check(capsule_source_digest(target / "biomarl", version=1),
           named["package_digest"], "Cached package")
    return target


_BOOTSTRAP = """
import importlib, runpy, sys
from pathlib import Path
package, task, action, legacy, current = sys.argv[1:6]
sys.path[:] = [package, str(Path(task) / "src")] + [p for p in sys.path if p]
import biomarl
if Path(biomarl.__file__).resolve().parents[1] != Path(package):
    raise RuntimeError("Unexpected framework import: " + str(biomarl.__file__))
if legacy:
    module = importlib.import_module(current)
    if Path(module.__file__).resolve().parent != Path(task) / "src" / current:
        raise RuntimeError("Unexpected task import: " + str(module.__file__))
    sys.modules[legacy] = module
sys.argv = sys.argv[6:]
if action == "script":
    sys.path.append(str(Path(sys.argv[0]).parent))
    runpy.run_path(sys.argv[0], run_name="__main__")
else:
    runpy.run_module(action, run_name="__main__", alter_sys=True)
"""


def in_runtime(run, command, *, environment=None, cwd=None, capture=False, action="script"):
    """Run one script or application in a new interpreter using the workspace dependencies."""
    framework, task, named = runtime(run)
    package = _installed(framework, named) if named else framework
    env = dict(os.environ, **(environment or {}))
    env.update(PYTHONSAFEPATH="1", PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1",
               BIOMARL_RELEASE_STRICT="1" if named else "0")
    env.pop("PYTHONPATH", None)
    for key in ("BIOMARL_TASK_ROOT", "BIOMARL_FRAMEWORK_ROOT", "BIOMARL_WORKSPACE_ID",
                "BIOMARL_ENVIRONMENT_ID"):
        env.pop(key, None)
    if action == "script":
        command = [Path(command[0]).resolve(), *command[1:]]
    else:
        command = [action, *command]
    # A historical framework can import a task by its training-time Python name.
    # Bind that name only in the archived child and only to this verified task.
    legacy = current = ""
    aliases = release_root() / "runtimes/import_aliases.json"
    if named and aliases.is_file():
        current = "teloscope_" + task.parent.name
        legacy = json.loads(aliases.read_text()).get(current, "")
        if legacy and (not legacy.startswith("teloscope_") or not legacy.isidentifier()
                       or not current.isidentifier() or not (task / "src" / current / "__init__.py").is_file()):
            raise ValueError("Invalid historical task import alias")
    return subprocess.run([sys.executable, "-c", _BOOTSTRAP, str(package), str(task), action, legacy, current,
                           *map(str, command)], env=env, cwd=cwd, text=True, capture_output=capture)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("script", "train", "check"))
    parser.add_argument("run", type=Path)
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.action == "check":
        framework, task, named = runtime(args.run)
        if named:
            _installed(framework, named)
        print(framework, task, sep="\n")
        return 0
    if not args.args:
        parser.error("Provide a Python script or training arguments")
    action = "biomarl.submit" if args.action == "train" else "script"
    return in_runtime(args.run, args.args, action=action).returncode


if __name__ == "__main__":
    raise SystemExit(main())
