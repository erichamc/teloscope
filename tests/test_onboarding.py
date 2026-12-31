# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Contracts shared by the Teloscope checkout, starter tour and compute handoff."""

from pathlib import Path
import json
import os
import re
import runpy
import subprocess
import sys

import pytest
import yaml

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]


def test_workspace_installs_framework_and_all_task_packages():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())
    members = project["tool"]["uv"]["workspace"]["members"]
    packages = sorted(path.parent.relative_to(ROOT).as_posix()
                      for path in (ROOT / "tasks").glob("*/pyproject.toml"))
    assert sorted(members) == ["framework", *packages]


SKILLS = {path.parent.name: path for folder in (".agents/skills", "skills")
          for path in (ROOT / "framework" / folder).glob("*/SKILL.md") if not path.parent.is_symlink()}


@pytest.mark.parametrize("name", sorted(SKILLS))
def test_every_agent_finds_the_same_skill(name):
    source = SKILLS[name]
    # Codex reads .agents/skills and Claude Code reads .claude/skills.
    for directory in (".agents", ".claude", "framework/.agents", "framework/.claude"):
        assert (ROOT / directory / "skills" / name / "SKILL.md").samefile(source)
    # Antigravity reads the folders of this manifest, relative to the root, one level deep.
    entries = json.loads((ROOT / ".agents/skills.json").read_text())["entries"]
    assert any((ROOT / entry["path"]).samefile(source.parents[1]) for entry in entries)
    metadata = yaml.safe_load(source.read_text().split("---", 2)[1])
    assert metadata["name"] == name
    assert 0 < len(metadata["description"]) <= 1024
    assert f"({source.relative_to(ROOT).as_posix()})" in (ROOT / "AGENTS.md").read_text()


def test_site_template_can_be_used_by_both_launcher_and_poller():
    from biomarl.utils.hpc import load_hpc_config
    from biomarl.hpc_launch_batch import load_remote_root_policy
    from scripts.check_run_registry_batch import _remote_user_from_host

    path = ROOT / "framework/configs/local_config.example.yaml"
    config = load_hpc_config(path)
    assert _remote_user_from_host(config.ssh_host)
    assert config.repo_dir.is_absolute()
    policy = load_remote_root_policy(config_path=path)
    assert policy.capsule_roots and policy.environment_roots and policy.output_roots


def test_slurm_example_needs_an_allocation_and_never_submits(tmp_path):
    script = ROOT / "scripts/first_gpu_job.sh"
    subprocess.run(["bash", "-n", script], check=True)
    env = dict(os.environ)
    env.pop("SLURM_JOB_ID", None)
    result = subprocess.run(["bash", script], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert result.returncode != 0
    assert "SLURM_JOB_ID" in result.stderr
    assert not (tmp_path / "runs").exists()


def test_first_job_uses_gpu_environment_and_isolates_its_outputs(tmp_path):
    # Check job plumbing with a stand-in. No scheduler or actual GPU is needed.
    (tmp_path / "framework/examples/population_size").mkdir(parents=True)
    command = tmp_path / ".venv-gpu/bin/biomarl-example"
    command.parent.mkdir(parents=True)
    command.write_text(
        '#!/usr/bin/env bash\n'
        'echo "$*" >> args\n'
        'if [[ "$1" == train ]]; then echo "{}" > runner_summary.json; fi\n'
    )
    command.chmod(0o755)
    env = dict(os.environ, SLURM_JOB_ID="123", SLURM_SUBMIT_DIR=str(tmp_path))
    subprocess.run(["bash", ROOT / "scripts/first_gpu_job.sh"], env=env, check=True)
    log, = (tmp_path / "runs/first-gpu").glob("123.*/args")
    assert log.read_text().splitlines() == ["machine", "train population_size --gpu --updates 1"]
    assert not (tmp_path / "runner_summary.json").exists()


GUIDE = ROOT / "framework/.agents/skills/paper-guide"


@pytest.mark.parametrize("path", ["AGENTS.md", *sorted(p.relative_to(ROOT).as_posix() for p in GUIDE.rglob("*.md"))])
def test_agent_guidance_names_files_that_exist(path):
    text = (ROOT / path).read_text()
    links = [link.split("#")[0] for link in re.findall(r"\]\(([^)#]+[^)]*)\)", text) if "://" not in link]
    assert all(((ROOT / path).parent / link).exists() for link in links), links
    named = [name for name in re.findall(r"`((?:framework|tasks|paper|scripts)/[^`<>*]*)`", text)]
    assert links or named
    assert all((ROOT / name).exists() for name in named), named


def test_guide_opens_every_reference_from_its_skill_file():
    # Agents load SKILL.md first and find a reference only through a link in it.
    text = (GUIDE / "SKILL.md").read_text()
    references = {path.name: path.read_text() for path in (GUIDE / "references").glob("*.md")}
    assert references and all(f"(references/{name}" in text for name in references)
    for name, heading in re.findall(r"\(references/([^)#]+)#([^)]+)\)", text):
        assert heading in {line.lstrip("# ").lower().replace(" ", "-") for line in references[name].splitlines() if line.startswith("#")}


def test_every_agent_reads_the_same_instructions():
    # Codex and Antigravity read AGENTS.md itself. Codex stops at 32 KiB and Antigravity at 24,000 bytes.
    assert (ROOT / "AGENTS.md").stat().st_size < 24_000
    assert (ROOT / "CLAUDE.md").read_text().strip() == "@AGENTS.md"


def test_guide_sections_can_be_read_from_the_paper():
    script = GUIDE / "scripts/read_paper.py"
    listed = subprocess.run([sys.executable, script], capture_output=True, text=True, check=True).stdout
    # Methods sections are named in italics in the table of stages.
    table = [line for line in (GUIDE / "SKILL.md").read_text().splitlines() if line.startswith("| ") and "Methods:" in line]
    names = [name for line in table for name in re.findall(r"(?<!\*)\*([^*]+)\*(?!\*)", line)]
    assert len(names) >= 6 and all(f"Methods: {name} (" in listed for name in names)
    assert "Methods: Response functions (" in listed
    # The abstract is quoted in the skill, word for word.
    quoted = " ".join(line[2:] for line in (GUIDE / "SKILL.md").read_text().splitlines() if line.startswith("> "))
    opening = subprocess.run([sys.executable, script, "Title and abstract"], capture_output=True, text=True, check=True)
    assert len(quoted.split()) > 100 and quoted in opening.stdout
    section = subprocess.run([sys.executable, script, "Symbolic fitting"], capture_output=True, text=True, check=True)
    assert "Hill" in section.stdout
    assert subprocess.run([sys.executable, script, "no such section"], capture_output=True).returncode != 0


def test_star_question_is_asked_at_most_twice():
    star = runpy.run_path(str(ROOT / "scripts/star_prompt.py"))
    USES_BEFORE_SECOND_ASK, decide = star["USES_BEFORE_SECOND_ASK"], star["decide"]

    def answers(events, state=None):
        given, state = [], state or {}
        for event in events:
            answer, state = decide(event, state)
            given.append(answer)
        return given

    uses = ["use"] * (3 * USES_BEFORE_SECOND_ASK)
    assert answers(["setup", "setup"]) == ["ASK", "SKIP"]
    asked = answers(["setup", *uses])
    assert [i for i, answer in enumerate(asked) if answer == "ASK"] == [0, USES_BEFORE_SECOND_ASK]
    assert answers(uses).count("ASK") == 1
    assert "ASK" not in answers(["stop", "setup", *uses])
    assert answers(["setup", "stop", *uses]).count("ASK") == 1


def test_citation_matches_the_paper():
    citation = yaml.safe_load((ROOT / "CITATION.cff").read_text())["preferred-citation"]
    paper = json.loads((ROOT / "paper/submission/text/manuscript.json").read_text())
    assert citation["title"] == paper["title"]
    readme = (ROOT / "README.md").read_text()
    assert f"{{{citation['title']}}}" in readme and f"{{{citation['doi']}}}" in readme
