"""Isolated command execution sandbox (Docker when available, or secret-stripped workspace subprocess)."""

from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from jarvis.models.base import JarvisBaseModel

SandboxMode = Literal["auto", "docker", "restricted_subprocess"]

_SAFE_ENV_KEYS = frozenset(
    {
        "PATH",
        "PATHEXT",
        "SYSTEMROOT",
        "COMSPEC",
        "TEMP",
        "TMP",
        "HOME",
        "USERPROFILE",
        "LANG",
        "LC_ALL",
        "PYTHONIOENCODING",
    }
)


class SandboxPolicy(JarvisBaseModel):
    """Execution bounds for untrusted or agent-generated commands."""

    workspace_root: Path
    mode: SandboxMode = "auto"
    docker_image: str = "python:3.12-slim"
    network_enabled: bool = False
    timeout_seconds: float = 30.0
    max_output_chars: int = 16_000


class SandboxResult(JarvisBaseModel):
    backend: str
    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False


class SandboxRunner:
    """Runs commands inside a Docker container (no network, workspace-only mount) or secret-stripped subprocess."""

    def __init__(
        self,
        policy: SandboxPolicy,
        *,
        runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    ) -> None:
        self._policy = policy
        self._runner = runner

    @staticmethod
    def docker_available() -> bool:
        return shutil.which("docker") is not None

    def resolve_backend(self) -> Literal["docker", "restricted_subprocess"]:
        if self._policy.mode == "docker":
            return "docker"
        if self._policy.mode == "restricted_subprocess":
            return "restricted_subprocess"
        return "docker" if self.docker_available() else "restricted_subprocess"

    @staticmethod
    def sanitized_env(extra: dict[str, str] | None = None) -> dict[str, str]:
        """Strip host API keys and secrets, keeping only minimal OS/runtime variables."""
        env = {k: v for k, v in os.environ.items() if k.upper() in _SAFE_ENV_KEYS}
        env["PYTHONUTF8"] = "1"
        if extra:
            env.update(extra)
        return env

    def run(self, argv: list[str], *, extra_env: dict[str, str] | None = None) -> SandboxResult:
        if not argv:
            raise ValueError("Sandbox command argv must not be empty")
        backend = self.resolve_backend()
        workspace = self._policy.workspace_root.resolve(strict=False)

        if backend == "docker":
            cmd = [
                "docker",
                "run",
                "--rm",
                "-v",
                f"{workspace}:/workspace:rw",
                "-w",
                "/workspace",
            ]
            if not self._policy.network_enabled:
                cmd.extend(["--network", "none"])
            cmd.append(self._policy.docker_image)
            cmd.extend(argv)
            cwd: Path | None = None
            env = None
        else:
            cmd = list(argv)
            cwd = workspace
            env = self.sanitized_env(extra_env)

        try:
            proc = self._runner(
                cmd,
                cwd=cwd,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=self._policy.timeout_seconds,
                check=False,
            )
            limit = self._policy.max_output_chars
            return SandboxResult(
                backend=backend,
                exit_code=int(proc.returncode),
                stdout=(proc.stdout or "")[:limit],
                stderr=(proc.stderr or "")[:limit],
                timed_out=False,
            )
        except subprocess.TimeoutExpired as exc:
            return SandboxResult(
                backend=backend,
                exit_code=-1,
                stdout=str(exc.stdout or "")[: self._policy.max_output_chars],
                stderr=f"Command timed out after {self._policy.timeout_seconds}s",
                timed_out=True,
            )


__all__ = ["SandboxMode", "SandboxPolicy", "SandboxResult", "SandboxRunner"]
