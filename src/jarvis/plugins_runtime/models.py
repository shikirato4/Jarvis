from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import Field

from jarvis.models.base import JarvisBaseModel

SUPPORTED_HOOK_EVENTS = frozenset(
    {
        "pre_tool_call",
        "post_tool_call",
        "on_session_start",
        "on_session_end",
    }
)


class PluginManifest(JarvisBaseModel):
    """Hermes-compatible plugin.yaml manifest for Jarvis standalone plugins."""

    name: str
    version: str = "0.1.0"
    description: str = ""
    author: str = ""
    enabled: bool = True
    platforms: tuple[str, ...] = ("windows", "linux", "macos")
    provides_tools: tuple[str, ...] = ()
    provides_hooks: tuple[str, ...] = ()
    provides_commands: tuple[str, ...] = ()
    metadata: dict[str, Any] = Field(default_factory=dict)


class LoadedPlugin(JarvisBaseModel):
    """Runtime record for one loaded plugin."""

    manifest: PluginManifest
    directory: Path
    registered_tools: tuple[str, ...] = ()
    registered_hooks: tuple[str, ...] = ()
    registered_commands: tuple[str, ...] = ()
