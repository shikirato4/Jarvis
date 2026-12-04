"""Fault-isolated hook bus for Jarvis plugins (pre_tool_call, post_tool_call, session lifecycle)."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from .models import SUPPORTED_HOOK_EVENTS

logger = logging.getLogger("jarvis.plugins_runtime")

HookHandler = Callable[[dict[str, Any]], dict[str, Any] | None]


@dataclass(frozen=True, slots=True)
class RegisteredHook:
    plugin_name: str
    event: str
    handler: HookHandler


class PluginHookBus:
    """Dispatches lifecycle hooks to plugins without letting plugin failures crash the kernel."""

    def __init__(self) -> None:
        self._hooks: dict[str, list[RegisteredHook]] = {
            event: [] for event in SUPPORTED_HOOK_EVENTS
        }

    def register(self, plugin_name: str, event: str, handler: HookHandler) -> None:
        if event not in SUPPORTED_HOOK_EVENTS:
            raise ValueError(
                f"Unsupported plugin hook '{event}'. Allowed: {sorted(SUPPORTED_HOOK_EVENTS)}"
            )
        self._hooks[event].append(
            RegisteredHook(plugin_name=plugin_name, event=event, handler=handler)
        )

    def emit(self, event: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Run all handlers for ``event`` in registration order.

        A ``pre_tool_call`` hook may return ``{"block": True, "reason": "..."}`` to
        veto execution, or return updated metadata keys.
        """
        state = dict(payload)
        for hook in self._hooks.get(event, ()):
            try:
                outcome = hook.handler(dict(state))
            except Exception as exc:
                logger.warning(
                    "plugin_hook_failed",
                    extra={
                        "plugin": hook.plugin_name,
                        "event": event,
                        "error": str(exc),
                    },
                )
                continue
            if isinstance(outcome, dict):
                state.update(outcome)
                if state.get("block") is True:
                    state.setdefault("blocked_by", hook.plugin_name)
                    break
        return state

    def count(self, event: str | None = None) -> int:
        if event is not None:
            return len(self._hooks.get(event, ()))
        return sum(len(items) for items in self._hooks.values())
