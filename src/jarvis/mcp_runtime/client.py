"""Zero-dependency JSON-RPC 2.0 MCP client (stdio + Streamable HTTP) and ActionRegistry bridge."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import threading
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, ConfigDict

from jarvis.actions.models import ActionResult, ActionRisk
from jarvis.actions.registry import ActionContext, ActionDefinition, ActionRegistry

from .models import (
    MCP_PROTOCOL_VERSION,
    McpCallResult,
    McpServerConfig,
    McpToolDescriptor,
)

logger = logging.getLogger("jarvis.mcp_runtime")


class McpClientError(RuntimeError):
    """Raised when an MCP transport or protocol exchange fails."""


class McpDynamicPayload(BaseModel):
    """Permissive payload wrapper for dynamically discovered MCP tools."""

    model_config = ConfigDict(extra="allow")

    def to_arguments(self) -> dict[str, Any]:
        return self.model_dump(exclude_none=True)


def load_mcp_config_file(path: Path) -> list[McpServerConfig]:
    """Load Claude/Antigravity-compatible ``{ "mcpServers": { ... } }`` JSON."""
    path = Path(path)
    if not path.exists() or not path.is_file():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("mcp_config_invalid", extra={"path": str(path), "error": str(exc)})
        return []
    servers_obj = raw.get("mcpServers") if isinstance(raw, dict) else None
    if not isinstance(servers_obj, dict):
        return []

    configs: list[McpServerConfig] = []
    for name, entry in sorted(servers_obj.items()):
        if not isinstance(entry, dict) or not str(name).strip():
            continue
        configs.append(
            McpServerConfig(
                name=str(name).strip(),
                command=entry.get("command"),
                args=tuple(str(item) for item in (entry.get("args") or ())),
                env={str(k): str(v) for k, v in (entry.get("env") or {}).items()},
                url=entry.get("url"),
                headers={str(k): str(v) for k, v in (entry.get("headers") or {}).items()},
                enabled=bool(entry.get("enabled", True)),
                timeout_seconds=float(entry.get("timeout_seconds", 30.0)),
            )
        )
    return configs


class StdioMcpConnection:
    """Line-delimited JSON-RPC 2.0 MCP client over a subprocess's stdin/stdout."""

    def __init__(self, config: McpServerConfig) -> None:
        self._config = config
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._next_id = 1
        self._initialized = False

    def _ensure_started(self) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        if not self._config.command:
            raise McpClientError(f"MCP server '{self._config.name}' has no command configured")
        env = dict(os.environ)
        env.update(self._config.env)
        self._proc = subprocess.Popen(
            [self._config.command, *self._config.args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            env=env,
        )
        self._initialized = False
        return self._proc

    def _send_raw(self, payload: dict[str, Any]) -> None:
        proc = self._ensure_started()
        assert proc.stdin is not None
        proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        proc.stdin.flush()

    def _read_response(self, expected_id: int) -> dict[str, Any]:
        proc = self._ensure_started()
        assert proc.stdout is not None
        while True:
            line = proc.stdout.readline()
            if not line:
                raise McpClientError(
                    f"MCP server '{self._config.name}' closed stdout unexpectedly"
                )
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(msg, dict) and msg.get("id") == expected_id:
                if "error" in msg and msg["error"] is not None:
                    raise McpClientError(
                        f"MCP error from '{self._config.name}': {msg['error']}"
                    )
                return msg.get("result") or {}

    def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            self._ensure_started()
            if not self._initialized and method != "initialize":
                self._initialize_locked()
            req_id = self._next_id
            self._next_id += 1
            payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
            if params is not None:
                payload["params"] = params
            self._send_raw(payload)
            return self._read_response(req_id)

    def _initialize_locked(self) -> None:
        req_id = self._next_id
        self._next_id += 1
        self._send_raw(
            {
                "jsonrpc": "2.0",
                "id": req_id,
                "method": "initialize",
                "params": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {},
                    "clientInfo": {"name": "jarvis-cognitive-os", "version": "0.1.0"},
                },
            }
        )
        self._read_response(req_id)
        self._send_raw({"jsonrpc": "2.0", "method": "notifications/initialized"})
        self._initialized = True

    def close(self) -> None:
        with self._lock:
            if self._proc is not None:
                try:
                    self._proc.terminate()
                    self._proc.wait(timeout=3)
                except Exception:
                    try:
                        self._proc.kill()
                    except Exception:
                        pass
                self._proc = None
                self._initialized = False


class HttpMcpConnection:
    """JSON-RPC 2.0 MCP client over Streamable HTTP (POST)."""

    def __init__(
        self,
        config: McpServerConfig,
        *,
        client: httpx.Client | None = None,
    ) -> None:
        self._config = config
        self._client = client
        self._next_id = 1
        self._initialized = False
        self._lock = threading.Lock()

    def _http(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(timeout=self._config.timeout_seconds)
        return self._client

    def _post(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not self._config.url:
            raise McpClientError(f"MCP server '{self._config.name}' has no URL configured")
        headers = {"Content-Type": "application/json", **self._config.headers}
        try:
            response = self._http().post(
                self._config.url,
                json=payload,
                headers=headers,
                timeout=self._config.timeout_seconds,
            )
            response.raise_for_status()
            data = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise McpClientError(
                f"HTTP MCP error from '{self._config.name}': {exc}"
            ) from exc
        if isinstance(data, dict) and data.get("error"):
            raise McpClientError(f"MCP error from '{self._config.name}': {data['error']}")
        return data.get("result") or {} if isinstance(data, dict) else {}

    def request(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            if not self._initialized and method != "initialize":
                self._post(
                    {
                        "jsonrpc": "2.0",
                        "id": self._next_id,
                        "method": "initialize",
                        "params": {
                            "protocolVersion": MCP_PROTOCOL_VERSION,
                            "capabilities": {},
                            "clientInfo": {"name": "jarvis-cognitive-os", "version": "0.1.0"},
                        },
                    }
                )
                self._next_id += 1
                self._initialized = True
            req_id = self._next_id
            self._next_id += 1
            payload: dict[str, Any] = {"jsonrpc": "2.0", "id": req_id, "method": method}
            if params is not None:
                payload["params"] = params
            return self._post(payload)

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None


class McpClientManager:
    """Manages configured MCP servers, discovers tools, and bridges them into ActionRegistry."""

    def __init__(
        self,
        configs: list[McpServerConfig] | None = None,
        *,
        http_client: httpx.Client | None = None,
    ) -> None:
        self._configs: dict[str, McpServerConfig] = {
            cfg.name: cfg for cfg in (configs or []) if cfg.enabled
        }
        self._http_client = http_client
        self._connections: dict[str, StdioMcpConnection | HttpMcpConnection] = {}
        self._discovered: dict[str, list[McpToolDescriptor]] = {}

    def _connection_for(self, server_name: str) -> StdioMcpConnection | HttpMcpConnection:
        if server_name in self._connections:
            return self._connections[server_name]
        cfg = self._configs.get(server_name)
        if cfg is None:
            raise McpClientError(f"Unknown MCP server '{server_name}'")
        if cfg.transport == "http":
            conn: StdioMcpConnection | HttpMcpConnection = HttpMcpConnection(
                cfg, client=self._http_client
            )
        elif cfg.transport == "stdio":
            conn = StdioMcpConnection(cfg)
        else:
            raise McpClientError(f"MCP server '{server_name}' has invalid transport configuration")
        self._connections[server_name] = conn
        return conn

    def list_tools(self, server_name: str) -> list[McpToolDescriptor]:
        conn = self._connection_for(server_name)
        result = conn.request("tools/list")
        tools_raw = result.get("tools") or []
        descriptors: list[McpToolDescriptor] = []
        for item in tools_raw:
            if not isinstance(item, dict) or not item.get("name"):
                continue
            descriptors.append(
                McpToolDescriptor(
                    server_name=server_name,
                    name=str(item["name"]),
                    description=str(item.get("description") or ""),
                    input_schema=dict(item.get("inputSchema") or {}),
                )
            )
        self._discovered[server_name] = descriptors
        return descriptors

    def call_tool(
        self,
        server_name: str,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
    ) -> McpCallResult:
        conn = self._connection_for(server_name)
        result = conn.request(
            "tools/call",
            {"name": tool_name, "arguments": dict(arguments or {})},
        )
        content = list(result.get("content") or [])
        text_parts = [
            str(block.get("text"))
            for block in content
            if isinstance(block, dict) and block.get("type") == "text" and block.get("text")
        ]
        return McpCallResult(
            server_name=server_name,
            tool_name=tool_name,
            is_error=bool(result.get("isError", False)),
            text="\n".join(text_parts),
            content=content,
            raw=result,
        )

    def register_discovered_actions(
        self,
        registry: ActionRegistry,
        *,
        default_risk: ActionRisk = ActionRisk.SENSITIVE,
    ) -> list[str]:
        """Discover tools from all enabled servers and register them on ActionRegistry."""
        registered: list[str] = []
        for server_name in sorted(self._configs):
            try:
                tools = self.list_tools(server_name)
            except Exception as exc:
                logger.warning(
                    "mcp_discovery_failed",
                    extra={"server": server_name, "error": str(exc)},
                )
                continue
            for descriptor in tools:
                action_name = descriptor.qualified_action_name
                if registry.get(action_name) is not None:
                    continue

                def _make_handler(srv: str, tname: str):
                    def _handler(_ctx: ActionContext, payload: McpDynamicPayload) -> ActionResult:
                        call_res = self.call_tool(srv, tname, payload.to_arguments())
                        return ActionResult(
                            message=call_res.text or f"MCP {srv}/{tname} completed.",
                            data={
                                "server": srv,
                                "tool": tname,
                                "is_error": call_res.is_error,
                                "text": call_res.text,
                                "content": call_res.content,
                            },
                        )

                    return _handler

                registry.register(
                    ActionDefinition(
                        name=action_name,
                        description=(
                            f"[MCP:{server_name}] {descriptor.description or descriptor.name}"
                        ),
                        payload_model=McpDynamicPayload,
                        handler=_make_handler(server_name, descriptor.name),
                        risk=default_risk,
                        idempotent=False,
                        semantic_aliases=(descriptor.name, f"{server_name} {descriptor.name}"),
                    )
                )
                registered.append(action_name)
        return registered

    def status(self) -> dict[str, object]:
        return {
            "configured_servers": sorted(self._configs.keys()),
            "discovered_tools": {
                srv: [tool.name for tool in tools]
                for srv, tools in self._discovered.items()
            },
        }

    def close(self) -> None:
        for conn in self._connections.values():
            conn.close()
        self._connections.clear()
