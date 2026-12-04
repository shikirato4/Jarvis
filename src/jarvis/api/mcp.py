"""FastAPI routes exposing Jarvis as a Streamable HTTP MCP Server + client status."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from jarvis.actions.registry import ActionContext
from jarvis.mcp_runtime.server import JarvisMcpServer


def install_mcp_routes(api: FastAPI, get_jarvis: Callable[[Request], Any]) -> None:
    def _build_server(jarvis_app: Any) -> JarvisMcpServer:
        def _context_factory(correlation_id: str) -> ActionContext:
            return ActionContext(
                settings=jarvis_app.settings,
                memory=jarvis_app.memory_service,
                models=jarvis_app.model_service,
                event_bus=jarvis_app.event_bus,
                logger=jarvis_app.logger,
                correlation_id=correlation_id,
            )

        return JarvisMcpServer(
            jarvis_app.action_registry,
            _context_factory,
            allow_sensitive=False,
        )

    @api.get("/mcp/status")
    def mcp_status(request: Request) -> dict[str, Any]:
        jarvis_app = get_jarvis(request)
        mcp_server = _build_server(jarvis_app)
        manager = getattr(jarvis_app, "mcp_manager", None)
        return {
            "server": {
                "enabled": True,
                "exposed_tools": len(mcp_server.list_tools()),
            },
            "client": manager.status() if manager is not None else {"configured_servers": []},
        }

    @api.post("/mcp")
    async def mcp_rpc(request: Request) -> JSONResponse:
        jarvis_app = get_jarvis(request)
        mcp_server = _build_server(jarvis_app)
        body = await request.json()
        response = mcp_server.handle_message(body)
        if response is None:
            return JSONResponse(status_code=202, content={"accepted": True})
        return JSONResponse(content=response)
