"""Structured tool/turn observability trace recorder (JSONL + in-memory ring buffer)."""

from __future__ import annotations

import json
import threading
from collections import deque
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class TraceRecorder:
    """Records tool execution traces from PluginHookBus into a bounded ring buffer and optional JSONL."""

    def __init__(
        self,
        *,
        jsonl_path: Path | None = None,
        max_memory_entries: int = 200,
    ) -> None:
        self._jsonl_path = Path(jsonl_path) if jsonl_path is not None else None
        self._buffer: deque[dict[str, Any]] = deque(maxlen=max(10, max_memory_entries))
        self._lock = threading.Lock()
        self._total_recorded = 0
        self._failures = 0

    def record_post_tool_call(self, event: dict[str, Any]) -> None:
        """PluginHookBus ``post_tool_call`` listener."""
        status = str(event.get("status") or "unknown")
        entry = {
            "ts": datetime.now(UTC).isoformat(),
            "action": str(event.get("action") or ""),
            "run_id": str(event.get("run_id") or ""),
            "call_id": str(event.get("call_id") or ""),
            "status": status,
            "latency_ms": round(float(event.get("latency_ms") or 0.0), 2),
        }
        with self._lock:
            self._buffer.append(entry)
            self._total_recorded += 1
            if "fail" in status.casefold() or "block" in status.casefold():
                self._failures += 1
            if self._jsonl_path is not None:
                try:
                    self._jsonl_path.parent.mkdir(parents=True, exist_ok=True)
                    with self._jsonl_path.open("a", encoding="utf-8") as fh:
                        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
                except OSError:
                    pass

    def recent(self, limit: int = 30) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._buffer)
        return items[-max(1, limit) :]

    def summary(self) -> dict[str, Any]:
        with self._lock:
            total = self._total_recorded
            failures = self._failures
            recent = list(self._buffer)[-20:]
        success_rate = round(((total - failures) / total) * 100.0, 1) if total > 0 else 100.0
        return {
            "total_tool_calls": total,
            "failures_or_blocks": failures,
            "success_rate_pct": success_rate,
            "recent": recent,
        }


__all__ = ["TraceRecorder"]
