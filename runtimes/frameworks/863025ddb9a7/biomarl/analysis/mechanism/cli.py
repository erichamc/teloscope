# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""CLI for explicit staged work or automatic mechanism refinement."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .backends import AwaitingResponse, CodexBackend, CommandBackend, FileBackend
from .contracts import ROOT, SCHEMAS, read_json
from .controller import Budget, MechanismLoop, write_once
from .diagnostic_contracts import DiagnosticBudget, SCHEMAS as DIAGNOSTIC_SCHEMAS


def backend(config):
    values = dict(config)
    kind = values.pop("kind")
    if kind == "file":
        if values:
            raise ValueError("File backend has no settings")
        return FileBackend()
    if kind == "codex":
        return CodexBackend(**values)
    if kind == "command":
        return CommandBackend(**values)
    raise ValueError(f"Unknown backend kind: {kind}")


def install_skills(destination: Path):
    """Install discoverable links without overwriting an existing skill."""
    destination = destination.expanduser().absolute()
    for name in ("mechanism-explainer", "mechanism-grader"):
        target = ROOT / "skills" / name
        link = destination / name
        if (link.exists() or link.is_symlink()) and link.resolve() != target.resolve():
            raise FileExistsError(f"Refusing to replace existing skill: {link}")
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("mechanism-explainer", "mechanism-grader"):
        link = destination / name
        if not link.is_symlink():
            link.symlink_to((ROOT / "skills" / name).resolve(), target_is_directory=True)
    return [str(destination / name) for name in ("mechanism-explainer", "mechanism-grader")]


def summary(result, root):
    grade = result["final"]["score"]
    return {"status": result["status"], "selected": result["selection"]["candidate"]["id"],
            "final_score": grade["score"], "mechanism_status": grade["status"],
            "profile": {k: v["awarded"] for k, v in grade["profile"].items()},
            "usage": result["usage"], "diagnostic_usage": result.get("diagnostic_usage", {}),
            "result": str(Path(root).resolve() / "result.json")}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init", help="Freeze task/rubric/final suite and backend configuration")
    init.add_argument("--config", type=Path, required=True)
    init.add_argument("--run", type=Path, required=True)
    run = commands.add_parser("run", help="Run/resume; file backends stop at the next pending response")
    run.add_argument("--run", type=Path, required=True)
    show = commands.add_parser("report")
    show.add_argument("--run", type=Path, required=True)
    schema = commands.add_parser("schema")
    schema.add_argument("mode", choices={**SCHEMAS, **DIAGNOSTIC_SCHEMAS})
    commands.add_parser("rubric", help="Print the authoritative rubric paths")
    install = commands.add_parser("install-skills")
    install.add_argument("--destination", type=Path,
                         default=Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex"))) / "skills")
    demo = commands.add_parser("demo", help="Offline protocol exercise; scripted roles and numerical two-type system")
    demo.add_argument("--run", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "init":
        config = read_json(args.config)
        transports = {"agents": config.pop("agents"), "evaluator": config.pop("evaluator")}
        if transports["evaluator"]["kind"] == "codex":
            raise ValueError("Evaluator must be a trusted command or separately supplied measurement")
        context = config["context"]
        files = config.pop("context_files", {})
        if files:
            context["source_files"] = {name: (args.config.parent / path).resolve().read_text()
                                       for name, path in files.items()}
        limits = Budget(**config.pop("budget", {}))
        diagnostic_limits = DiagnosticBudget(**config.pop("diagnostic_budget", {}))
        MechanismLoop.create(args.run, **config, budget=limits, diagnostic_budget=diagnostic_limits,
                             agents=backend(transports["agents"]),
                             evaluator=backend(transports["evaluator"]))
        write_once(args.run / "transport.json", transports)
        result = {"status": "initialized", "run": str(args.run.resolve())}
    elif args.command == "run":
        transport = read_json(args.run / "transport.json")
        loop = MechanismLoop(args.run, backend(transport["agents"]), backend(transport["evaluator"]))
        try:
            result = summary(loop.run(), args.run)
        except AwaitingResponse as exc:
            result = {"status": "awaiting_response", "message": str(exc)}
    elif args.command == "report":
        result = summary(read_json(args.run / "result.json"), args.run)
    elif args.command == "schema":
        result = {**SCHEMAS, **DIAGNOSTIC_SCHEMAS}[args.mode]
    elif args.command == "rubric":
        result = {"scientific": str(ROOT / "rubric.md"), "numeric": str(ROOT / "rubric.json")}
    elif args.command == "install-skills":
        result = {"installed": install_skills(args.destination)}
    else:
        from .example import run_demo
        result = summary(run_demo(args.run), args.run)
    print(json.dumps(result, indent=2))
