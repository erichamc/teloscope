#!/usr/bin/env bash
# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

if [ "$#" -lt 1 ]; then
  echo "Usage: $0 [--output-root PATH] [--expected-count N] [--summary-only] [--format jsonl] <hydra_sweep_ts[:expected]> [<hydra_sweep_ts[:expected]> ...]" >&2
  echo "Example: $0 --expected-count 3 20260205_175528277" >&2
  exit 2
fi

LAUNCHER_FATAL_MARKERS='LexerNoViableAltException|Traceback|RuntimeError|FAILED|Exception|Error executing job|AssertionError|CUDA out of memory|Out of memory|Killed'
LAUNCHER_MARKERS='HYDRA_SWEEP_TS=|Submitted job_id|submitted batch job|slurm|Error executing job|Traceback|RuntimeError|FAILED|Exception|AssertionError|LexerNoViableAltException'
BM_MARKERS='Traceback|RuntimeError|FAILED|Exception|Error executing job|AssertionError|CUDA out of memory|Out of memory|Killed|nan|NaN'

EXPECTED_COUNT=""
SUMMARY_ONLY=0
OUTPUT_FORMAT="text"
OUTPUT_ROOT="${REPO_ROOT}"
TIMESTAMP_SPECS=()

while [ "$#" -gt 0 ]; do
  case "$1" in
    --output-root)
      if [ "$#" -lt 2 ]; then
        echo "ERROR: --output-root requires a path argument" >&2
        exit 2
      fi
      OUTPUT_ROOT="$2"
      shift 2
      ;;
    --output-root=*)
      OUTPUT_ROOT="${1#*=}"
      shift
      ;;
    --expected-count)
      if [ "$#" -lt 2 ]; then
        echo "ERROR: --expected-count requires an integer argument" >&2
        exit 2
      fi
      EXPECTED_COUNT="$2"
      shift 2
      ;;
    --expected-count=*)
      EXPECTED_COUNT="${1#*=}"
      shift
      ;;
    --summary-only)
      SUMMARY_ONLY=1
      shift
      ;;
    --format)
      if [ "$#" -lt 2 ]; then
        echo "ERROR: --format requires an argument" >&2
        exit 2
      fi
      OUTPUT_FORMAT="$2"
      shift 2
      ;;
    --format=*)
      OUTPUT_FORMAT="${1#*=}"
      shift
      ;;
    --help|-h)
      echo "Usage: $0 [--output-root PATH] [--expected-count N] [--summary-only] [--format jsonl] <hydra_sweep_ts[:expected]> [<hydra_sweep_ts[:expected]> ...]"
      exit 0
      ;;
    -*)
      echo "ERROR: unknown option: $1" >&2
      exit 2
      ;;
    *)
      TIMESTAMP_SPECS+=("$1")
      shift
      ;;
  esac
done

cd "${OUTPUT_ROOT}" || {
  echo "ERROR: failed to cd to output root: ${OUTPUT_ROOT}" >&2
  exit 1
}

if [ -z "${TIMESTAMP_SPECS[*]:-}" ]; then
  echo "ERROR: at least one hydra_sweep_ts is required" >&2
  exit 2
fi

if [ -n "${EXPECTED_COUNT}" ] && ! [[ "${EXPECTED_COUNT}" =~ ^[0-9]+$ ]]; then
  echo "ERROR: --expected-count must be a non-negative integer, got '${EXPECTED_COUNT}'" >&2
  exit 2
fi

if [ "${SUMMARY_ONLY}" -eq 1 ] && [ "${OUTPUT_FORMAT}" != "jsonl" ]; then
  echo "ERROR: --summary-only currently supports only --format jsonl" >&2
  exit 2
fi

COLLECTED_INDICES=()

emit_runner_summary() {
  local idx="$1"
  local summary_path="$2"
  if [ ! -f "${summary_path}" ]; then
    return
  fi

  echo "RUN_SUMMARY_OK idx=${idx} path=${summary_path}"
  python3 - "${idx}" "${summary_path}" <<'PY'
import json
import sys
from pathlib import Path

idx = sys.argv[1]
summary_path = Path(sys.argv[2])
payload = {"status": "completed"}
try:
    data = json.loads(summary_path.read_text(encoding="utf-8"))
except Exception as exc:  # pragma: no cover - shell script fallback
    print(f"RUN_SUMMARY_ERROR idx={idx} path={summary_path} error={exc}")
    raise SystemExit(0)

for key in ("seed", "run_id", "artifact_dir", "wandb_run_dir", "wandb_run_id"):
    value = data.get(key)
    if value is not None:
        payload[key] = value

print(f"RUN_SUMMARY idx={idx} {json.dumps(payload, sort_keys=True)}")
PY
}

collect_discovered_indices() {
  local sweep_dir="$1"
  local found=()
  local idx_path=""
  local idx_name=""
  local sorted_lines=""
  COLLECTED_INDICES=()

  if [ -d "${sweep_dir}" ]; then
    shopt -s nullglob
    for idx_path in "${sweep_dir}"/*; do
      idx_name="$(basename "${idx_path}")"
      if [[ "${idx_name}" =~ ^[0-9]+$ ]]; then
        found+=("${idx_name}")
      fi
    done
    shopt -u nullglob
  fi

  if [ "${#found[@]}" -eq 0 ]; then
    return
  fi

  sorted_lines="$(printf '%s\n' "${found[@]}" | sort -n | uniq)"
  while IFS= read -r idx_name; do
    if [ -n "${idx_name}" ]; then
      COLLECTED_INDICES+=("${idx_name}")
    fi
  done <<EOF
${sorted_lines}
EOF
}

emit_summary_json() {
  local ts="$1"
  local declared_count="$2"
  local log_path="$3"
  local sweep_dir="$4"
  shift 4

  python3 - "${ts}" "${declared_count}" "${log_path}" "${sweep_dir}" "$@" <<'PY'
import json
import re
import sys
from pathlib import Path

LAUNCHER_FATAL_RE = re.compile(
    r"LexerNoViableAltException|Traceback|RuntimeError|FAILED|Exception|"
    r"Error executing job|AssertionError|CUDA out of memory|Out of memory|Killed"
)
JOB_RE = re.compile(r"Submitted job_id=([^ ]+) idx=(\d+)")

ts = sys.argv[1]
expected_count = int(sys.argv[2])
log_path = Path(sys.argv[3])
sweep_dir = Path(sys.argv[4])
inspection_indices = [int(arg) for arg in sys.argv[5:]]

discovered_indices: list[int] = []
if sweep_dir.is_dir():
    for child in sweep_dir.iterdir():
        if child.is_dir() and child.name.isdigit():
            discovered_indices.append(int(child.name))
discovered_indices.sort()

log_exists = log_path.is_file()
log_text = log_path.read_text(encoding="utf-8", errors="replace") if log_exists else ""

launcher_fatal_lines = [
    line.strip()
    for line in log_text.splitlines()
    if LAUNCHER_FATAL_RE.search(line.strip())
]
if len(launcher_fatal_lines) > 12:
    launcher_fatal_lines = launcher_fatal_lines[-12:]

submitted_job_ids: list[dict[str, object]] = []
seen_jobs: set[tuple[int, str]] = set()
for line in log_text.splitlines():
    match = JOB_RE.search(line)
    if match is None:
        continue
    job_id = match.group(1)
    idx = int(match.group(2))
    key = (idx, job_id)
    if key in seen_jobs:
        continue
    seen_jobs.add(key)
    submitted_job_ids.append({"idx": idx, "job_id": job_id})

# Native Hydra/Submitit creates one numeric directory as soon as Slurm accepts
# each job, before the worker can create its run directory or runner_job.json.
# When the complete expected set is present, its stable order recovers the
# early idx -> job_id mapping needed to monitor queued jobs.
submitit_root = sweep_dir / ".submitit"
if submitit_root.is_dir():
    submitit_job_ids = sorted(
        (
            child.name
            for child in submitit_root.iterdir()
            if child.is_dir() and re.fullmatch(r"[0-9]+(?:_[0-9]+)?", child.name)
        ),
        key=lambda value: tuple(int(part) for part in value.split("_")),
    )
    # Arrays retain a base directory containing the submission script as well
    # as one directory per logical member. The base is not an extra job.
    array_bases = {job_id.split("_", 1)[0] for job_id in submitit_job_ids if "_" in job_id}
    submitit_job_ids = [job_id for job_id in submitit_job_ids if job_id not in array_bases]
    if expected_count > 0 and len(submitit_job_ids) == expected_count:
        for idx, job_id in enumerate(submitit_job_ids):
            key = (idx, job_id)
            if key in seen_jobs:
                continue
            seen_jobs.add(key)
            submitted_job_ids.append({"idx": idx, "job_id": job_id})
submitted_job_ids.sort(key=lambda item: (int(item["idx"]), str(item["job_id"])))

bm_ok_indices: list[int] = []
bm_missing_indices: list[int] = []
run_summaries: list[dict[str, object]] = []

for idx in inspection_indices:
    run_dir = sweep_dir / str(idx)
    bm_path = run_dir / "bm_runner.log"
    job_record_path = run_dir / "runner_job.json"
    summary_path = run_dir / "runner_summary.json"

    if job_record_path.is_file():
        try:
            job_record = json.loads(job_record_path.read_text(encoding="utf-8"))
        except Exception:
            job_record = {}
        array_job_id = str(job_record.get("slurm_array_job_id") or "").strip()
        array_task_id = str(job_record.get("slurm_array_task_id") or "").strip()
        job_id = str(job_record.get("slurm_job_id") or "").strip()
        if array_job_id and array_task_id:
            job_id = f"{array_job_id}_{array_task_id}"
        if job_id:
            key = (idx, job_id)
            if key not in seen_jobs:
                seen_jobs.add(key)
                submitted_job_ids.append({"idx": idx, "job_id": job_id})

    if bm_path.is_file():
        bm_ok_indices.append(idx)
    else:
        bm_missing_indices.append(idx)

    if summary_path.is_file():
        try:
            payload = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        payload = dict(payload)
        payload["idx"] = idx
        payload.setdefault("status", "completed")
        run_summaries.append(payload)

run_summaries.sort(key=lambda item: int(item["idx"]))
submitted_job_ids.sort(key=lambda item: (int(item["idx"]), str(item["job_id"])))

if launcher_fatal_lines:
    status_hint = "failed"
elif expected_count > 0 and len(run_summaries) == expected_count:
    status_hint = "completed"
elif log_exists or discovered_indices or bm_ok_indices or submitted_job_ids:
    status_hint = "running"
else:
    status_hint = "missing"

payload = {
    "ts": ts,
    "expected_count": expected_count,
    "log_path": log_path.as_posix(),
    "log_exists": log_exists,
    "discovered_indices": discovered_indices,
    "inspected_indices": inspection_indices,
    "bm_ok_indices": bm_ok_indices,
    "bm_missing_indices": bm_missing_indices,
    "present_index_count": len(discovered_indices),
    "submitted_job_ids": submitted_job_ids,
    "run_summaries": run_summaries,
    "launcher_fatal_lines": launcher_fatal_lines,
    "status_hint": status_hint,
}
print(json.dumps(payload, sort_keys=True))
PY
}

for spec in "${TIMESTAMP_SPECS[@]}"; do
  ts="${spec}"
  effective_expected="${EXPECTED_COUNT}"
  if [[ "${spec}" == *:* ]]; then
    ts="${spec%%:*}"
    effective_expected="${spec##*:}"
  fi
  if [ -n "${effective_expected}" ] && ! [[ "${effective_expected}" =~ ^[0-9]+$ ]]; then
    echo "ERROR: expected count for '${spec}' must be a non-negative integer, got '${effective_expected}'" >&2
    exit 2
  fi
  log_path="logs/runner.${ts}.log"
  sweep_dir="multirun/${ts}"
  bm_ok_count=0
  bm_missing_count=0
  index_count=0
  idx=0
  declared_count=""
  discovered_indices=()
  inspection_indices=()

  collect_discovered_indices "${sweep_dir}"
  # Bash 3.2 treats an initialized-but-empty array as unbound under `set -u`.
  set +u
  discovered_indices=("${COLLECTED_INDICES[@]}")
  set -u

  if [ -n "${effective_expected}" ]; then
    for ((idx = 0; idx < effective_expected; idx++)); do
      inspection_indices+=("${idx}")
    done
  elif [ "${#discovered_indices[@]}" -gt 0 ]; then
    inspection_indices=("${discovered_indices[@]}")
  else
    inspection_indices=("0")
  fi

  if [ -n "${effective_expected}" ]; then
    declared_count="${effective_expected}"
  else
    declared_count="${#inspection_indices[@]}"
  fi

  if [ "${SUMMARY_ONLY}" -eq 1 ]; then
    emit_summary_json "${ts}" "${declared_count}" "${log_path}" "${sweep_dir}" "${inspection_indices[@]}"
    continue
  fi

  echo "=== ${ts} ==="

  if [ "${#discovered_indices[@]}" -gt 0 ]; then
    printf 'INDEX_DIRS_PRESENT %s\n' "${discovered_indices[*]}"
  else
    echo "INDEX_DIRS_PRESENT none"
  fi

  if [ -f "${log_path}" ]; then
    echo "LOG_OK ${log_path}"
  else
    echo "LOG_MISSING ${log_path}"
  fi

  if [ -f "${log_path}" ]; then
    echo "-- launcher fatal markers (tail 12) --"
    grep -E "${LAUNCHER_FATAL_MARKERS}" "${log_path}" | tail -n 12 || true
    echo "-- launcher markers (tail 12) --"
    grep -E "${LAUNCHER_MARKERS}" "${log_path}" | tail -n 12 || true
    echo "-- launcher tail (40) --"
    tail -n 40 "${log_path}" || true
  fi

  for idx in "${inspection_indices[@]}"; do
    bm_path="${sweep_dir}/${idx}/bm_runner.log"
    summary_path="${sweep_dir}/${idx}/runner_summary.json"
    index_count=$((index_count + 1))

    if [ -f "${bm_path}" ]; then
      bm_ok_count=$((bm_ok_count + 1))
      echo "BM_OK idx=${idx} path=${bm_path}"
    else
      bm_missing_count=$((bm_missing_count + 1))
      echo "BM_MISSING idx=${idx} path=${bm_path}"
    fi
  done

  echo "BM_INDEX_SUMMARY declared=${declared_count} inspected=${index_count} ok=${bm_ok_count} missing=${bm_missing_count}"

  for idx in "${inspection_indices[@]}"; do
    bm_path="${sweep_dir}/${idx}/bm_runner.log"
    summary_path="${sweep_dir}/${idx}/runner_summary.json"
    emit_runner_summary "${idx}" "${summary_path}"
    if [ -f "${bm_path}" ]; then
      echo "-- bm markers idx=${idx} (tail 12) --"
      grep -E "${BM_MARKERS}" "${bm_path}" | tail -n 12 || true
      echo "-- bm tail idx=${idx} (40) --"
      tail -n 40 "${bm_path}" || true
    fi
  done

  echo

done
