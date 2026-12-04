"""Plugin discovery, manifest parsing, and isolated registration for Jarvis."""

from __future__ import annotations

import importlib.util
import logging
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from jarvis.actions.registry import ActionDefinition, ActionRegistry

from .hooks import HookHandler, PluginHookBus
from .models import LoadedPlugin, PluginManifest

logger = logging.getLogger("jarvis.plugins_runtime")

CommandHandler = Callable[[str], str]


def _current_platform_name() -> str:
    if sys.platform.startswith("win"):
        return "windows"
    if sys.platform == "darwin":
        return "macos"
    return "linux"


def _parse_manifest_yaml(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    try:
        import yaml

        data = yaml.safe_load(text)
        return data if isinstance(data, dict) else {}
    except ImportError:
        # Minimal fallback parser when PyYAML is unavailable.
        parsed: dict[str, Any] = {}
        for line in text.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#") or ":" not in stripped:
                continue
            key, _, val = stripped.partition(":")
            parsed[key.strip()] = val.strip().strip("\"'")
        return parsed


class PluginContext:
    """Safe registration surface passed to a plugin's ``register(ctx)`` entrypoint."""

    def __init__(
        self,
        *,
        plugin_name: str,
        action_registry: ActionRegistry,
        hook_bus: PluginHookBus,
        command_registry: dict[str, tuple[str, CommandHandler, str]],
        settings: Any = None,
    ) -> None:
        self.plugin_name = plugin_name
        self.settings = settings
        self.logger = logging.getLogger(f"jarvis.plugin.{plugin_name}")
        self._action_registry = action_registry
        self._hook_bus = hook_bus
        self._command_registry = command_registry
        self.registered_tools: list[str] = []
        self.registered_hooks: list[str] = []
        self.registered_commands: list[str] = []

    def register_tool(self, definition: ActionDefinition) -> None:
        self._action_registry.register(definition)
        self.registered_tools.append(definition.name)

    def register_hook(self, event: str, handler: HookHandler) -> None:
        self._hook_bus.register(self.plugin_name, event, handler)
        self.registered_hooks.append(event)

    def register_command(
        self,
        name: str,
        *,
        handler: CommandHandler,
        description: str = "",
    ) -> None:
        key = name.strip().lstrip("/").casefold()
        if not key:
            raise ValueError("Plugin command name must not be empty")
        self._command_registry[key] = (self.plugin_name, handler, description)
        self.registered_commands.append(key)


class PluginManager:
    """Loads standalone plugins from a directory using ``plugin.yaml`` + ``__init__.py``."""

    def __init__(
        self,
        *,
        action_registry: ActionRegistry,
        hook_bus: PluginHookBus | None = None,
        settings: Any = None,
    ) -> None:
        self._action_registry = action_registry
        self.hook_bus = hook_bus or PluginHookBus()
        self._settings = settings
        self._commands: dict[str, tuple[str, CommandHandler, str]] = {}
        self._loaded: dict[str, LoadedPlugin] = {}
        self._warnings: list[str] = []

    def load_directory(self, directory: Path) -> list[LoadedPlugin]:
        directory = Path(directory)
        if not directory.exists() or not directory.is_dir():
            return []
        platform_name = _current_platform_name()
        loaded_now: list[LoadedPlugin] = []

        for child in sorted(directory.iterdir()):
            if not child.is_dir() or child.name.startswith("."):
                continue
            manifest_path = child / "plugin.yaml"
            entry_path = child / "__init__.py"
            if not manifest_path.is_file():
                continue
            try:
                raw = _parse_manifest_yaml(manifest_path)
                manifest = PluginManifest(
                    name=str(raw.get("name") or child.name),
                    version=str(raw.get("version") or "0.1.0"),
                    description=str(raw.get("description") or ""),
                    author=str(raw.get("author") or ""),
                    enabled=bool(raw.get("enabled", True)),
                    platforms=tuple(
                        str(p).casefold()
                        for p in (raw.get("platforms") or ("windows", "linux", "macos"))
                    ),
                    provides_tools=tuple(str(t) for t in (raw.get("provides_tools") or ())),
                    provides_hooks=tuple(str(h) for h in (raw.get("provides_hooks") or ())),
                    provides_commands=tuple(
                        str(c) for c in (raw.get("provides_commands") or ())
                    ),
                )
            except Exception as exc:
                self._warnings.append(f"plugin '{child.name}' invalid manifest: {exc}")
                continue

            if not manifest.enabled:
                continue
            if platform_name not in manifest.platforms:
                continue
            if not entry_path.is_file():
                self._warnings.append(
                    f"plugin '{manifest.name}' skipped: missing __init__.py"
                )
                continue

            plugin = self._load_one(manifest, child, entry_path)
            if plugin is not None:
                self._loaded[manifest.name] = plugin
                loaded_now.append(plugin)
        return loaded_now

    def _load_one(
        self,
        manifest: PluginManifest,
        directory: Path,
        entry_path: Path,
    ) -> LoadedPlugin | None:
        module_name = f"jarvis_ext_plugin_{manifest.name.replace('-', '_')}"
        spec = importlib.util.spec_from_file_location(
            module_name,
            entry_path,
            submodule_search_locations=[str(directory)],
        )
        if spec is None or spec.loader is None:
            self._warnings.append(f"plugin '{manifest.name}' failed to create import spec")
            return None
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        try:
            spec.loader.exec_module(module)
        except Exception as exc:
            sys.modules.pop(module_name, None)
            self._warnings.append(f"plugin '{manifest.name}' import failed: {exc}")
            logger.warning("plugin_import_failed", extra={"plugin": manifest.name, "error": str(exc)})
            return None

        register_fn = getattr(module, "register", None)
        if not callable(register_fn):
            self._warnings.append(f"plugin '{manifest.name}' missing register(ctx) callable")
            return None

        ctx = PluginContext(
            plugin_name=manifest.name,
            action_registry=self._action_registry,
            hook_bus=self.hook_bus,
            command_registry=self._commands,
            settings=self._settings,
        )
        try:
            register_fn(ctx)
        except Exception as exc:
            self._warnings.append(f"plugin '{manifest.name}' register(ctx) failed: {exc}")
            logger.warning("plugin_register_failed", extra={"plugin": manifest.name, "error": str(exc)})
            return None

        return LoadedPlugin(
            manifest=manifest,
            directory=directory,
            registered_tools=tuple(ctx.registered_tools),
            registered_hooks=tuple(ctx.registered_hooks),
            registered_commands=tuple(ctx.registered_commands),
        )

    def run_command(self, name: str, raw_args: str = "") -> str | None:
        entry = self._commands.get(name.strip().lstrip("/").casefold())
        if entry is None:
            return None
        _plugin, handler, _desc = entry
        return str(handler(raw_args))

    def status(self) -> dict[str, Any]:
        return {
            "loaded_count": len(self._loaded),
            "plugins": [
                {
                    "name": item.manifest.name,
                    "version": item.manifest.version,
                    "description": item.manifest.description,
                    "tools": list(item.registered_tools),
                    "hooks": list(item.registered_hooks),
                    "commands": list(item.registered_commands),
                }
                for item in sorted(self._loaded.values(), key=lambda p: p.manifest.name)
            ],
            "hooks_total": self.hook_bus.count(),
            "commands": sorted(self._commands.keys()),
            "warnings": list(self._warnings),
        }
