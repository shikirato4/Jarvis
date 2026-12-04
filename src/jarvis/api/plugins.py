"""FastAPI routes for inspecting Jarvis plugins and running plugin commands."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel


class PluginCommandRequest(BaseModel):
    args: str = ""


def install_plugin_routes(api: FastAPI, get_jarvis: Callable[[Request], Any]) -> None:
    @api.get("/plugins/status")
    def plugins_status(request: Request) -> dict[str, Any]:
        manager = getattr(get_jarvis(request), "plugin_manager", None)
        if manager is None:
            return {"loaded_count": 0, "plugins": [], "hooks_total": 0, "commands": [], "warnings": []}
        return manager.status()

    @api.post("/plugins/command/{name}")
    def plugins_command(
        name: str, body: PluginCommandRequest, request: Request
    ) -> dict[str, Any]:
        manager = getattr(get_jarvis(request), "plugin_manager", None)
        if manager is None:
            raise HTTPException(status_code=404, detail="Plugin manager unavailable")
        result = manager.run_command(name, body.args)
        if result is None:
            raise HTTPException(status_code=404, detail=f"Unknown plugin command '{name}'")
        return {"command": name, "output": result}
