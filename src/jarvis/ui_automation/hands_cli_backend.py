"""Subprocess JSON bridge for a native Rust Win32/UIA/OCR helper (jarvis-hands)."""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any


class HandsCliError(RuntimeError):
    """Raised when the native hands helper is missing or returns an error."""


class HandsCliBackend:
    """Invokes a native ``jarvis-hands`` binary using a 1-command -> 1-JSON stdout contract.

    Live progress events emitted on stderr with an ``@`` prefix are forwarded to
    ``on_progress`` when provided.
    """

    def __init__(
        self,
        binary_path: Path | str | None = None,
        *,
        timeout_seconds: float = 20.0,
        runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    ) -> None:
        self._binary_path = Path(binary_path) if binary_path is not None else None
        self._timeout_seconds = timeout_seconds
        self._runner = runner

    def resolve_binary(self) -> Path | None:
        if self._binary_path is not None:
            return self._binary_path if self._binary_path.is_file() else None
        found = shutil.which("jarvis-hands")
        return Path(found) if found else None

    @property
    def available(self) -> bool:
        return self.resolve_binary() is not None

    def invoke(
        self,
        command: str,
        *args: str,
        on_progress: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        binary = self.resolve_binary()
        if binary is None:
            raise HandsCliError(
                "Native jarvis-hands binary not found. Compile native/jarvis-hands with cargo "
                "or configure its path."
            )
        proc = self._runner(
            [str(binary), command, *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=self._timeout_seconds,
            check=False,
        )
        if on_progress and proc.stderr:
            for line in proc.stderr.splitlines():
                stripped = line.strip()
                if stripped.startswith("@"):
                    try:
                        event = json.loads(stripped[1:])
                    except json.JSONDecodeError:
                        continue
                    if isinstance(event, dict):
                        on_progress(event)
        raw_stdout = (proc.stdout or "").strip()
        if not raw_stdout:
            raise HandsCliError(
                f"jarvis-hands {command!r} produced empty stdout (exit={proc.returncode})"
            )
        try:
            payload = json.loads(raw_stdout)
        except json.JSONDecodeError as exc:
            raise HandsCliError(
                f"jarvis-hands {command!r} returned invalid JSON: {exc}"
            ) from exc
        if isinstance(payload, dict) and payload.get("ok") is False:
            raise HandsCliError(str(payload.get("error") or "jarvis-hands reported failure"))
        return payload if isinstance(payload, dict) else {"ok": True, "data": payload}

    def list_windows(self) -> dict[str, Any]:
        return self.invoke("windows")

    def front_window(self) -> dict[str, Any]:
        return self.invoke("front")

    def inspect_ui(self, target: str = "front") -> dict[str, Any]:
        return self.invoke("ui", target)

    def ocr_find(self, text: str, *, target: str = "front", find_all: bool = False) -> dict[str, Any]:
        args = [target, text]
        if find_all:
            args.append("all")
        return self.invoke("ocr-find", *args)

    def act(self, plan: dict[str, Any]) -> dict[str, Any]:
        return self.invoke("act", json.dumps(plan, ensure_ascii=False))
