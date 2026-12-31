# Teloscope
# Copyright 2025-2026 California Institute of Technology (Caltech)
# Author: Ethan Richman
# If you find this work useful, please cite Richman and Elowitz (2026), "De novo discovery of multicellular circuits", https://doi.org/10.64898/2026.12.30.777590
# Licensed under the Apache License, Version 2.0 (see LICENSE).
# SPDX-License-Identifier: Apache-2.0

"""Hydra launcher that dispatches multirun jobs to Vast.ai instances."""

from __future__ import annotations

import json
import logging
import os
import shlex
import signal
import shutil
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from hydra.core.utils import JobReturn, JobStatus
from hydra.plugins.launcher import Launcher
from hydra.types import HydraContext, TaskFunction
from omegaconf import DictConfig, OmegaConf


_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class _JobSpec:
    seq_idx: int
    job_idx: int
    overrides: List[str]


class VastLauncher(Launcher):
    def __init__(
        self,
        *,
        image: str,
        region: Optional[str] = None,
        disk_gb: int = 200,
        gpu_type: Optional[str] = None,
        min_gpu_mem_gb: Optional[int] = None,
        min_cpu_cores: Optional[int] = None,
        min_ram_gb: Optional[int] = None,
        max_price_per_hour: Optional[float] = None,
        max_total_cost: Optional[float] = None,
        max_instance_count: int = 1,
        jobs_per_instance: int = 1,
        startup_timeout_min: int = 10,
        job_timeout_min: int = 60,
        idle_terminate_min: int = 10,
        output_mode: str = "wandb+rsync",
        local_wandb_dir: str = "wandb",
        remote_wandb_dir: str = "/workspace/biomarl/wandb",
        output_encryption_enabled: bool = False,
        output_encryption_key_env: str = "BIOMARL_ENCRYPTION_KEY",
        output_encryption_delete_plaintext: bool = False,
        command: Optional[Sequence[str]] = None,
        env: Optional[Dict[str, Optional[str]]] = None,
        sensitive_env_keys: Optional[Sequence[str]] = None,
        ssh_known_hosts_file: Optional[str] = None,
        ssh_strict_host_key_checking: str = "accept-new",
        ssh_forward_agent: bool = False,
        lockdown: bool = True,
        lockdown_extra_inbound_ports: Optional[Sequence[int]] = None,
        cli_path: str = "vastai",
    ) -> None:
        self.image = image
        self.region = region
        self.disk_gb = int(disk_gb)
        self.gpu_type = gpu_type
        self.min_gpu_mem_gb = min_gpu_mem_gb
        self.min_cpu_cores = min_cpu_cores
        self.min_ram_gb = min_ram_gb
        self.max_price_per_hour = max_price_per_hour
        self.max_total_cost = max_total_cost
        self.max_instance_count = int(max_instance_count)
        self.jobs_per_instance = max(int(jobs_per_instance), 1)
        self.startup_timeout_min = int(startup_timeout_min)
        self.job_timeout_min = int(job_timeout_min)
        self.idle_terminate_min = int(idle_terminate_min)
        self.output_mode = output_mode
        self.local_wandb_dir = local_wandb_dir
        self.remote_wandb_dir = remote_wandb_dir
        self.output_encryption_enabled = bool(output_encryption_enabled)
        self.output_encryption_key_env = output_encryption_key_env
        self.output_encryption_delete_plaintext = bool(output_encryption_delete_plaintext)
        self.command = list(command) if command is not None else ["python", "scripts/runner.py"]
        self.env = {k: v for k, v in (env or {}).items() if v is not None}
        self.sensitive_env_keys = [str(k) for k in (sensitive_env_keys or [])]
        self.ssh_known_hosts_file = ssh_known_hosts_file or ".ssh/known_hosts_vast"
        self.ssh_strict_host_key_checking = ssh_strict_host_key_checking
        self.ssh_forward_agent = ssh_forward_agent
        self.lockdown = bool(lockdown)
        self.lockdown_extra_inbound_ports = [
            int(p) for p in (lockdown_extra_inbound_ports or []) if p is not None
        ]
        self.cli_path = cli_path

        self._hydra_context: Optional[HydraContext] = None
        self._task_function: Optional[TaskFunction] = None
        self._config: Optional[DictConfig] = None
        self._cancelled = False
        self._instance_lock = threading.Lock()
        self._active_instances: set[str] = set()
        self._budget_lock = threading.Lock()
        self._spent_cost = 0.0

    def setup(
        self,
        *,
        hydra_context: HydraContext,
        task_function: TaskFunction,
        config: DictConfig,
    ) -> None:
        self._hydra_context = hydra_context
        self._task_function = task_function
        self._config = config
        self._install_signal_handlers()

    def launch(
        self, job_overrides: Sequence[Sequence[str]], initial_job_idx: int
    ) -> Sequence[JobReturn]:
        if not job_overrides:
            return []

        job_specs = [
            _JobSpec(seq_idx=idx, job_idx=initial_job_idx + idx, overrides=list(overrides))
            for idx, overrides in enumerate(job_overrides)
        ]
        chunks = self._chunk_jobs(job_specs, self.jobs_per_instance)
        max_workers = min(self.max_instance_count, len(chunks)) if self.max_instance_count else len(chunks)

        results: List[Optional[JobReturn]] = [None] * len(job_specs)
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(self._run_chunk, chunk): chunk for chunk in chunks}
            for future in as_completed(futures):
                chunk_results = future.result()
                for seq_idx, job_return in chunk_results:
                    results[seq_idx] = job_return

        finalized = [ret for ret in results if ret is not None]
        return finalized

    def cancel(self) -> None:
        self._cancelled = True
        with self._instance_lock:
            instance_ids = list(self._active_instances)
        for instance_id in instance_ids:
            try:
                self._terminate_instance(instance_id)
            except Exception:
                _LOGGER.exception("Failed to terminate Vast instance %s", instance_id)

    def _chunk_jobs(self, jobs: List[_JobSpec], jobs_per_instance: int) -> List[List[_JobSpec]]:
        if jobs_per_instance <= 0:
            jobs_per_instance = 1
        return [jobs[i : i + jobs_per_instance] for i in range(0, len(jobs), jobs_per_instance)]

    def _run_chunk(self, chunk: List[_JobSpec]) -> List[Tuple[int, JobReturn]]:
        if self._cancelled:
            return [self._make_failed(job, RuntimeError("Launcher cancelled")) for job in chunk]

        offer = self._select_offer()
        price_per_hour = self._extract_price_per_hour(offer)
        if not self._budget_allows_launch(price_per_hour):
            return [
                self._make_failed(job, RuntimeError("Budget cap reached; job skipped"))
                for job in chunk
            ]

        instance_id = self._create_instance(offer)
        with self._instance_lock:
            self._active_instances.add(instance_id)
        try:
            self._wait_for_instance(instance_id)
            if self.lockdown:
                try:
                    self._lockdown_instance(instance_id)
                except Exception:
                    _LOGGER.warning("Failed to apply network lockdown on instance %s", instance_id)
            results: List[Tuple[int, JobReturn]] = []
            for job in chunk:
                if self._cancelled:
                    results.append(self._make_failed(job, RuntimeError("Launcher cancelled")))
                    continue
                start_time = time.perf_counter()
                try:
                    self._run_job(instance_id, job)
                except Exception as exc:
                    _LOGGER.exception("Job failed on instance %s", instance_id)
                    results.append(self._make_failed(job, exc))
                else:
                    results.append(self._make_completed(job))
                finally:
                    elapsed = time.perf_counter() - start_time
                    self._accumulate_cost(price_per_hour, elapsed)
                    try:
                        self._sync_wandb(instance_id)
                    except Exception:
                        _LOGGER.exception("Failed to sync W&B artifacts from %s", instance_id)
            return results
        finally:
            try:
                self._terminate_instance(instance_id)
            finally:
                with self._instance_lock:
                    self._active_instances.discard(instance_id)

    def _make_completed(self, job: _JobSpec) -> Tuple[int, JobReturn]:
        job_return = JobReturn(overrides=job.overrides)
        job_return.status = JobStatus.COMPLETED
        job_return.return_value = None
        return job.seq_idx, job_return

    def _make_failed(self, job: _JobSpec, error: Exception) -> Tuple[int, JobReturn]:
        job_return = JobReturn(overrides=job.overrides)
        job_return.status = JobStatus.FAILED
        job_return.return_value = error
        return job.seq_idx, job_return

    def _resolve_job_command(self, overrides: Sequence[str]) -> Tuple[List[str], Dict[str, str]]:
        command = list(self.command)
        env = dict(self.env)
        if self._hydra_context is not None and self._config is not None:
            job_cfg = self._hydra_context.config_loader.load_sweep_config(
                self._config, list(overrides)
            )
            if "hydra" in job_cfg and "launcher" in job_cfg.hydra:
                launcher_cfg = job_cfg.hydra.launcher
                command_node = getattr(launcher_cfg, "command", None)
                env_node = getattr(launcher_cfg, "env", None)
                command_cfg = None
                if command_node is not None and not self._command_has_override_placeholder(command):
                    command_cfg = OmegaConf.to_container(command_node, resolve=True)
                env_cfg = OmegaConf.to_container(env_node, resolve=True) if env_node is not None else None
                if isinstance(command_cfg, list):
                    command = [str(item) for item in command_cfg]
                elif isinstance(command_cfg, str):
                    command = [command_cfg]
                if isinstance(env_cfg, dict):
                    env = {str(k): str(v) for k, v in env_cfg.items() if v is not None}
        return self._inject_or_append_overrides(command, overrides), env

    def _command_has_override_placeholder(self, command: Sequence[str]) -> bool:
        placeholder = "${hydra.job.override_dirname}"
        return any(placeholder in str(item) for item in command)

    def _inject_or_append_overrides(self, command: List[str], overrides: Sequence[str]) -> List[str]:
        if not overrides:
            return list(command)
        placeholder = "${hydra.job.override_dirname}"
        if self._command_has_override_placeholder(command):
            override_str = " ".join(shlex.quote(str(o)) for o in overrides)
            return [str(item).replace(placeholder, override_str) for item in command]
        return self._append_overrides(command, overrides)

    def _append_overrides(self, command: List[str], overrides: Sequence[str]) -> List[str]:
        if not overrides:
            return list(command)
        override_args = [str(o) for o in overrides]
        if len(command) >= 3 and command[0] in {"bash", "sh"} and command[1] == "-lc":
            joined = " ".join(shlex.quote(arg) for arg in override_args)
            updated = list(command)
            updated[2] = f"{updated[2]} {joined}".strip()
            return updated
        return list(command) + override_args

    def _run_job(self, instance_id: str, job: _JobSpec) -> None:
        command, env = self._resolve_job_command(job.overrides)
        sensitive_env = self._load_sensitive_env()
        full_script = self._build_remote_script(command, env, sensitive_env)
        _LOGGER.info("Launching job %s on instance %s", job.job_idx, instance_id)
        self._run_ssh_script(instance_id, full_script)

    def _sync_wandb(self, instance_id: str) -> None:
        if "rsync" not in self.output_mode:
            return
        ssh_info = self._get_instance_ssh_info(instance_id)
        local_dir = Path(self.local_wandb_dir)
        local_dir.mkdir(parents=True, exist_ok=True)
        existing_dirs = {p.name for p in local_dir.iterdir() if p.is_dir()}
        remote_dir = self.remote_wandb_dir.rstrip("/") + "/"
        ssh_cmd = self._ssh_rsync_command(ssh_info)
        source = f"{ssh_info['user']}@{ssh_info['host']}:{remote_dir}"
        destination = str(local_dir) + "/"
        rsync_cmd = [
            "rsync",
            "-az",
            "--ignore-existing",
            "-e",
            ssh_cmd,
            source,
            destination,
        ]
        _LOGGER.info("Syncing W&B artifacts for instance %s", instance_id)
        subprocess.run(rsync_cmd, check=True)
        if self.output_encryption_enabled:
            new_dirs = [
                local_dir / name for name in sorted({p.name for p in local_dir.iterdir() if p.is_dir()} - existing_dirs)
            ]
            if new_dirs:
                self._encrypt_local_outputs(new_dirs)

    def _wait_for_instance(self, instance_id: str) -> None:
        deadline = time.time() + self.startup_timeout_min * 60
        last_error: Optional[Exception] = None
        while time.time() < deadline:
            try:
                self._run_ssh_command(instance_id, "true", capture_output=True)
                return
            except Exception as exc:
                last_error = exc
                time.sleep(10)
        raise RuntimeError(f"Instance {instance_id} failed to start") from last_error

    def _budget_allows_launch(self, price_per_hour: float) -> bool:
        if self.max_total_cost is None:
            return True
        estimate = price_per_hour * (self.job_timeout_min / 60.0)
        with self._budget_lock:
            return (self._spent_cost + estimate) <= self.max_total_cost

    def _accumulate_cost(self, price_per_hour: float, elapsed_seconds: float) -> None:
        if self.max_total_cost is None:
            return
        cost = price_per_hour * (elapsed_seconds / 3600.0)
        with self._budget_lock:
            self._spent_cost += cost

    def _select_offer(self) -> Dict[str, Any]:
        offers = self._search_offers()
        candidates = [offer for offer in offers if self._offer_meets_requirements(offer)]
        if not candidates:
            raise RuntimeError("No Vast offers matched the requested constraints")
        candidates.sort(key=self._extract_price_per_hour)
        return candidates[0]

    def _search_offers(self) -> List[Dict[str, Any]]:
        query = self._build_offer_query()
        result = self._run_cli(["search", "offers", query, "--raw"], check=True)
        return self._parse_json_output(result.stdout)

    def _build_offer_query(self) -> str:
        terms: List[str] = []
        if self.gpu_type:
            normalized_gpu = self.gpu_type.replace(" ", "_")
            terms.append(f"gpu_name={normalized_gpu}")
        if self.min_gpu_mem_gb is not None:
            terms.append(f"gpu_ram>={self.min_gpu_mem_gb}")
        if self.min_cpu_cores is not None:
            terms.append(f"cpu_cores>={self.min_cpu_cores}")
        if self.min_ram_gb is not None:
            terms.append(f"cpu_ram>={self.min_ram_gb}")
        if self.max_price_per_hour is not None:
            terms.append(f"dph<={self.max_price_per_hour}")
        if self.region:
            regions = [r.strip() for r in self.region.split(",") if r.strip()]
            if len(regions) > 1:
                region_list = ",".join(f"'{r}'" for r in regions)
                terms.append(f"geolocation in [{region_list}]")
            else:
                terms.append(f"geolocation={regions[0]}")
        return " ".join(terms) if terms else "verified=true"

    def _offer_meets_requirements(self, offer: Dict[str, Any]) -> bool:
        gpu_name = self._as_str(offer, ("gpu_name", "gpu", "gpu_name_display"))
        if self.gpu_type and gpu_name and self.gpu_type.lower() not in gpu_name.lower():
            return False
        gpu_ram = self._as_float(offer, ("gpu_ram", "gpu_ram_gb", "gpu_mem"))
        if self.min_gpu_mem_gb is not None and gpu_ram is not None and gpu_ram < self.min_gpu_mem_gb:
            return False
        cpu_cores = self._as_float(offer, ("cpu_cores", "cpu_cores_effective", "cpu"))
        if self.min_cpu_cores is not None and cpu_cores is not None and cpu_cores < self.min_cpu_cores:
            return False
        ram = self._as_float(offer, ("cpu_ram", "cpu_ram_gb", "ram"))
        if self.min_ram_gb is not None and ram is not None and ram < self.min_ram_gb:
            return False
        if self.max_price_per_hour is not None:
            price = self._extract_price_per_hour(offer)
            if price > self.max_price_per_hour:
                return False
        if self.region:
            location = self._as_str(offer, ("geolocation", "location", "country"))
            if location and self.region.lower() not in location.lower():
                return False
        return True

    def _extract_price_per_hour(self, offer: Dict[str, Any]) -> float:
        for key in ("dph", "dph_total", "price", "hourly_cost", "cost"):
            if key in offer and offer[key] is not None:
                return float(offer[key])
        raise RuntimeError("Offer missing price information")

    def _create_instance(self, offer: Dict[str, Any]) -> str:
        offer_id = offer.get("id") or offer.get("offer_id")
        if offer_id is None:
            raise RuntimeError("Offer missing id")
        args = [
            "create",
            "instance",
            str(offer_id),
            "--image",
            self.image,
            "--disk",
            str(self.disk_gb),
            "--ssh",
            "--direct",
            "--raw",
        ]
        result = self._run_cli(args, check=True)
        payload = self._parse_json_output(result.stdout)
        if isinstance(payload, list) and payload:
            payload = payload[0]
        if isinstance(payload, dict):
            for key in ("instance_id", "id", "new_contract", "contract_id"):
                if key in payload and payload[key] is not None:
                    return str(payload[key])
        if isinstance(payload, str):
            return payload
        raise RuntimeError("Unable to parse Vast instance id from create response")

    def _terminate_instance(self, instance_id: str) -> None:
        self._run_cli(["destroy", "instance", str(instance_id)], check=True)

    def _get_instance_ssh_info(self, instance_id: str) -> Dict[str, str]:
        result = self._run_cli(["show", "instances", "--raw"], check=True)
        payload = self._parse_json_output(result.stdout)
        instances = payload if isinstance(payload, list) else []
        match = None
        for item in instances:
            if str(item.get("id")) == str(instance_id):
                match = item
                break
        ssh_host = None
        ssh_port = None
        ssh_user = None
        ssh_cmd = None
        if match is not None:
            ssh_host = match.get("ssh_host") or match.get("host")
            ssh_port = match.get("ssh_port") or match.get("port")
            ssh_user = match.get("ssh_user") or match.get("user")
            ssh_cmd = match.get("ssh_command") or match.get("ssh_cmd")
        if ssh_cmd and (not ssh_host or not ssh_port or not ssh_user):
            parsed = self._parse_ssh_command(str(ssh_cmd))
            ssh_user = ssh_user or parsed["user"]
            ssh_host = ssh_host or parsed["host"]
            ssh_port = ssh_port or parsed["port"]
        if not ssh_host or not ssh_port or not ssh_user:
            ssh_cmd = self._get_ssh_url(instance_id)
            parsed = self._parse_ssh_command(ssh_cmd)
            ssh_user = ssh_user or parsed["user"]
            ssh_host = ssh_host or parsed["host"]
            ssh_port = ssh_port or parsed["port"]
        if not ssh_host or not ssh_port or not ssh_user:
            raise RuntimeError("Unable to resolve SSH connection details from Vast")
        return {"host": str(ssh_host), "port": str(ssh_port), "user": str(ssh_user)}

    def _parse_ssh_command(self, command: str) -> Dict[str, str]:
        parts = shlex.split(command)
        user_host = None
        port = None
        for idx, token in enumerate(parts):
            if token in {"-p", "--port"} and idx + 1 < len(parts):
                port = parts[idx + 1]
            if "@" in token and not token.startswith("ssh"):
                user_host = token
        if user_host is None:
            raise RuntimeError("SSH command missing user@host")
        user, host = user_host.split("@", 1)
        if port is None:
            port = "22"
        return {"user": user, "host": host, "port": port}

    def _install_signal_handlers(self) -> None:
        def _handler(signum, _frame):
            _LOGGER.warning("Received signal %s; cancelling Vast jobs", signum)
            self.cancel()

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, _handler)
            except Exception:
                _LOGGER.debug("Unable to register signal handler for %s", sig)

    def _get_ssh_url(self, instance_id: str) -> str:
        result = self._run_cli(["ssh-url", str(instance_id)], check=True, capture_output=True)
        output = result.stdout.strip()
        if not output:
            raise RuntimeError("Empty ssh-url response from Vast")
        return output

    def _ssh_base_args(self, ssh_info: Dict[str, str]) -> List[str]:
        known_hosts = Path(self.ssh_known_hosts_file)
        known_hosts.parent.mkdir(parents=True, exist_ok=True)
        args = [
            "ssh",
            "-p",
            ssh_info["port"],
            "-o",
            f"StrictHostKeyChecking={self.ssh_strict_host_key_checking}",
            "-o",
            f"UserKnownHostsFile={known_hosts}",
            "-o",
            "BatchMode=yes",
            "-o",
            "PasswordAuthentication=no",
            "-o",
            "KbdInteractiveAuthentication=no",
            "-o",
            f"ForwardAgent={'yes' if self.ssh_forward_agent else 'no'}",
        ]
        return args

    def _ssh_rsync_command(self, ssh_info: Dict[str, str]) -> str:
        args = self._ssh_base_args(ssh_info)
        return shlex.join(args)

    def _run_ssh_command(
        self,
        instance_id: str,
        command: str,
        *,
        capture_output: bool = False,
    ) -> subprocess.CompletedProcess:
        ssh_info = self._get_instance_ssh_info(instance_id)
        ssh_cmd = [
            *self._ssh_base_args(ssh_info),
            f"{ssh_info['user']}@{ssh_info['host']}",
            command,
        ]
        _LOGGER.debug("Running SSH command on instance %s", instance_id)
        return subprocess.run(ssh_cmd, check=True, capture_output=capture_output, text=True)

    def _run_ssh_script(self, instance_id: str, script: str) -> subprocess.CompletedProcess:
        ssh_info = self._get_instance_ssh_info(instance_id)
        ssh_cmd = [
            *self._ssh_base_args(ssh_info),
            f"{ssh_info['user']}@{ssh_info['host']}",
            "bash",
            "-s",
        ]
        _LOGGER.debug("Running SSH script on instance %s", instance_id)
        return subprocess.run(
            ssh_cmd,
            check=True,
            input=script,
            text=True,
            capture_output=False,
        )

    def _load_sensitive_env(self) -> Dict[str, str]:
        values: Dict[str, str] = {}
        for key in self.sensitive_env_keys:
            value = os.environ.get(key)
            if value is None:
                _LOGGER.warning("Sensitive env var %s is not set; skipping", key)
                continue
            values[key] = value
        return values

    def _build_remote_script(
        self,
        command: Sequence[str],
        env: Dict[str, str],
        sensitive_env: Dict[str, str],
    ) -> str:
        exports: List[str] = []
        for key, value in {**env, **sensitive_env}.items():
            exports.append(f"export {key}={shlex.quote(value)}")
        command_str = shlex.join(command)
        script_lines = [
            "set -euo pipefail",
            *exports,
            f"exec {command_str}",
        ]
        return "\n".join(script_lines) + "\n"

    def _encrypt_local_outputs(self, directories: Sequence[Path]) -> None:
        if not shutil.which("openssl"):
            raise RuntimeError("openssl is required for output encryption but was not found")
        key = os.environ.get(self.output_encryption_key_env)
        if not key:
            raise RuntimeError(
                f"Missing encryption key env var '{self.output_encryption_key_env}' for output encryption"
            )
        env = dict(os.environ)
        env[self.output_encryption_key_env] = key
        for directory in directories:
            if not directory.exists() or not directory.is_dir():
                continue
            archive_path = directory.with_suffix(directory.suffix + ".tar.gz")
            encrypted_path = archive_path.with_suffix(archive_path.suffix + ".enc")
            if encrypted_path.exists():
                continue
            _LOGGER.info("Encrypting synced W&B outputs in %s", directory.name)
            tar_proc = subprocess.Popen(
                [
                    "tar",
                    "-czf",
                    "-",
                    "-C",
                    str(directory.parent),
                    directory.name,
                ],
                stdout=subprocess.PIPE,
            )
            try:
                subprocess.run(
                    [
                        "openssl",
                        "enc",
                        "-aes-256-gcm",
                        "-pbkdf2",
                        "-salt",
                        "-out",
                        str(encrypted_path),
                        "-pass",
                        f"env:{self.output_encryption_key_env}",
                    ],
                    check=True,
                    env=env,
                    stdin=tar_proc.stdout,
                )
            finally:
                if tar_proc.stdout is not None:
                    tar_proc.stdout.close()
                tar_status = tar_proc.wait()
            if tar_status != 0:
                raise RuntimeError(f"tar failed while encrypting outputs for {directory}")
            if self.output_encryption_delete_plaintext:
                shutil.rmtree(directory)

    def _lockdown_instance(self, instance_id: str) -> None:
        ssh_info = self._get_instance_ssh_info(instance_id)
        allowed_ports = {int(ssh_info["port"])}
        allowed_ports.update(self.lockdown_extra_inbound_ports)
        ports = " ".join(str(port) for port in sorted(allowed_ports))
        script = f"""
set -euo pipefail
if command -v iptables >/dev/null 2>&1; then
  iptables -P INPUT DROP || true
  iptables -P FORWARD DROP || true
  iptables -P OUTPUT ACCEPT || true
  iptables -C INPUT -m conntrack --ctstate ESTABLISHED,RELATED -j ACCEPT 2>/dev/null || \
    iptables -A INPUT -m conntrack --ctstate ESTABLISHED,RELATED -j ACCEPT
  iptables -C INPUT -i lo -j ACCEPT 2>/dev/null || iptables -A INPUT -i lo -j ACCEPT
  for port in {ports}; do
    iptables -C INPUT -p tcp --dport $port -j ACCEPT 2>/dev/null || \
      iptables -A INPUT -p tcp --dport $port -j ACCEPT
  done
fi
"""
        _LOGGER.info("Applying network lockdown on instance %s", instance_id)
        self._run_ssh_script(instance_id, script)

    def _run_cli(
        self,
        args: Sequence[str],
        *,
        check: bool = True,
        capture_output: bool = True,
    ) -> subprocess.CompletedProcess:
        cmd = [self.cli_path] + list(args)
        _LOGGER.debug("Running command: %s", shlex.join(cmd))
        return subprocess.run(
            cmd,
            check=check,
            capture_output=capture_output,
            text=True,
        )

    def _parse_json_output(self, payload: str) -> Any:
        payload = payload.strip()
        if not payload:
            return []
        try:
            return json.loads(payload)
        except json.JSONDecodeError:
            lines = [line for line in payload.splitlines() if line.strip()]
            items = []
            for line in lines:
                try:
                    items.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
            if items:
                return items
        raise RuntimeError("Failed to parse Vast CLI JSON output")

    def _as_str(self, data: Dict[str, Any], keys: Iterable[str]) -> Optional[str]:
        for key in keys:
            value = data.get(key)
            if value is not None:
                return str(value)
        return None

    def _as_float(self, data: Dict[str, Any], keys: Iterable[str]) -> Optional[float]:
        for key in keys:
            value = data.get(key)
            if value is not None:
                try:
                    return float(value)
                except (TypeError, ValueError):
                    continue
        return None
