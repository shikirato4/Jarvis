from __future__ import annotations

from typing import Any

from pydantic import Field

from jarvis.models.base import JarvisBaseModel

MCP_PROTOCOL_VERSION = "2024-11-05"


class McpServerConfig(JarvisBaseModel):
    """Single server entry compatible with Claude/Cursor/Antigravity mcp.json."""

    name: str
    command: str | None = None
    args: tuple[str, ...] = ()
    env: dict[str, str] = Field(default_factory=dict)
    url: str | None = None
    headers: dict[str, str] = Field(default_factory=dict)
    enabled: bool = True
    timeout_seconds: float = 30.0

    @property
    def transport(self) -> str:
        if self.url:
            return "http"
        if self.command:
            return "stdio"
        return "invalid"


class McpToolDescriptor(JarvisBaseModel):
    """Tool metadata discovered from an MCP server."""

    server_name: str
    name: str
    description: str = ""
    input_schema: dict[str, Any] = Field(default_factory=dict)

    @property
    def qualified_action_name(self) -> str:
        safe_server = self.server_name.replace(".", "_").replace(" ", "_")
        safe_tool = self.name.replace(".", "_").replace(" ", "_")
        return f"mcp.{safe_server}_{safe_tool}"


class McpCallResult(JarvisBaseModel):
    """Normalized result from an MCP tools/call invocation."""

    server_name: str
    tool_name: str
    is_error: bool = False
    text: str = ""
    content: list[dict[str, Any]] = Field(default_factory=list)
    raw: dict[str, Any] = Field(default_factory=dict)
