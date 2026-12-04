"""Expose Jarvis ActionRegistry as a JSON-RPC 2.0 MCP Server (stdio or HTTP)."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable, Iterable
from typing import Any, TextIO

from jarvis.actions.models import ActionRisk
from jarvis.actions.registry import ActionContext, ActionDefinition, ActionRegistry

from .models import MCP_PROTOCOL_VERSION


class JarvisMcpServer:
    """Serves selected Jarvis ActionRegistry actions over the MCP JSON-RPC 2.0 protocol."""

    def __init__(
        self,
        registry: ActionRegistry,
        context_factory: Callable[[str], ActionContext],
        *,
        allowed_families: Iterable[str] | None = None,
        allow_sensitive: bool = False,
        server_name: str = "jarvis-cognitive-os",
        server_version: str = "0.1.0",
    ) -> None:
        self._registry = registry
        self._context_factory = context_factory
        self._allowed_families = (
            frozenset(item.casefold() for item in allowed_families)
            if allowed_families is not None
            else None
        )
        self._allow_sensitive = allow_sensitive
        self._server_name = server_name
        self._server_version = server_version

    def _is_exposed(self, definition: ActionDefinition) -> bool:
        if definition.name.startswith("mcp."):
            return False
        if not self._allow_sensitive and definition.risk in (
            ActionRisk.SENSITIVE,
            ActionRisk.DESTRUCTIVE,
        ):
            return False
        if self._allowed_families is not None:
            family = definition.name.split(".", 1)[0].casefold()
            if family not in self._allowed_families:
                return False
        return True

    def list_tools(self) -> list[dict[str, Any]]:
        tools: list[dict[str, Any]] = []
        for definition in sorted(self._registry.list_actions(), key=lambda d: d.name):
            if not self._is_exposed(definition):
                continue
            schema = definition.payload_model.model_json_schema()
            tools.append(
                {
                    "name": definition.name,
                    "description": definition.description,
                    "inputSchema": {
                        "type": "object",
                        "properties": schema.get("properties") or {},
                        "required": schema.get("required") or [],
                    },
                }
            )
        return tools

    def handle_message(self, message: dict[str, Any]) -> dict[str, Any] | None:
        """Process one JSON-RPC 2.0 message; return response dict or None for notifications."""
        method = message.get("method")
        req_id = message.get("id")
        params = message.get("params") or {}

        if method == "notifications/initialized":
            return None
        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}
        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {
                        "name": self._server_name,
                        "version": self._server_version,
                    },
                },
            }
        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": self.list_tools()},
            }
        if method == "tools/call":
            return self._handle_tool_call(req_id, params)
        if req_id is None:
            return None
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def _handle_tool_call(self, req_id: Any, params: dict[str, Any]) -> dict[str, Any]:
        tool_name = str(params.get("name") or "")
        arguments = params.get("arguments") or {}
        definition = self._registry.get(tool_name)
        if definition is None or not self._is_exposed(definition):
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "isError": True,
                    "content": [
                        {"type": "text", "text": f"Tool '{tool_name}' is not available."}
                    ],
                },
            }
        try:
            payload = definition.payload_model.model_validate(arguments)
            ctx = self._context_factory(f"mcp-{req_id}")
            result = definition.handler(ctx, payload)
            body = json.dumps(
                {"message": result.message, "data": result.data},
                ensure_ascii=False,
                default=str,
            )
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "isError": False,
                    "content": [{"type": "text", "text": body}],
                },
            }
        except Exception as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "isError": True,
                    "content": [{"type": "text", "text": f"Error executing {tool_name}: {exc}"}],
                },
            }

    def serve_stdio(
        self,
        *,
        stdin: TextIO | None = None,
        stdout: TextIO | None = None,
    ) -> None:
        """Run a blocking newline-delimited JSON-RPC loop over stdio."""
        in_stream = stdin or sys.stdin
        out_stream = stdout or sys.stdout
        for raw_line in in_stream:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                err = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
                out_stream.write(json.dumps(err, ensure_ascii=False) + "\n")
                out_stream.flush()
                continue
            response = self.handle_message(msg)
            if response is not None:
                out_stream.write(json.dumps(response, ensure_ascii=False) + "\n")
                out_stream.flush()
