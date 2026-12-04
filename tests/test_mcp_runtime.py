from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import httpx
from pydantic import BaseModel

from jarvis.actions.models import ActionResult, ActionRisk
from jarvis.actions.registry import ActionContext, ActionDefinition, ActionRegistry
from jarvis.mcp_runtime import (
    JarvisMcpServer,
    McpClientManager,
    McpServerConfig,
    load_mcp_config_file,
)


class _EchoPayload(BaseModel):
    text: str


def _dummy_context(correlation_id: str = "test") -> ActionContext:
    return ActionContext(
        settings=None,  # type: ignore[arg-type]
        memory=None,  # type: ignore[arg-type]
        models=None,  # type: ignore[arg-type]
        event_bus=None,  # type: ignore[arg-type]
        logger=None,  # type: ignore[arg-type]
        correlation_id=correlation_id,
    )


def _sample_registry() -> ActionRegistry:
    registry = ActionRegistry()
    registry.register(
        ActionDefinition(
            name="demo.echo",
            description="Echo back the input text.",
            payload_model=_EchoPayload,
            handler=lambda _ctx, p: ActionResult(message=p.text, data={"echo": p.text}),
            risk=ActionRisk.SAFE,
            idempotent=True,
        )
    )
    registry.register(
        ActionDefinition(
            name="demo.danger",
            description="Sensitive action that must stay hidden by default.",
            payload_model=_EchoPayload,
            handler=lambda _ctx, p: ActionResult(message=p.text, data={}),
            risk=ActionRisk.SENSITIVE,
            idempotent=False,
        )
    )
    return registry


def test_load_mcp_config_file_parses_claude_format(tmp_path: Path) -> None:
    cfg_path = tmp_path / "mcp.json"
    cfg_path.write_text(
        json.dumps(
            {
                "mcpServers": {
                    "local-tools": {"command": "python", "args": ["-m", "demo"], "env": {"FOO": "1"}},
                    "remote-api": {"url": "http://127.0.0.1:9999/mcp", "headers": {"X-Key": "abc"}},
                    "disabled-srv": {"url": "http://127.0.0.1:8888/mcp", "enabled": False},
                }
            }
        ),
        encoding="utf-8",
    )

    configs = load_mcp_config_file(cfg_path)

    assert len(configs) == 3
    by_name = {c.name: c for c in configs}
    assert by_name["local-tools"].transport == "stdio"
    assert by_name["local-tools"].args == ("-m", "demo")
    assert by_name["remote-api"].transport == "http"
    assert by_name["disabled-srv"].enabled is False


def test_mcp_server_filters_sensitive_actions_and_executes_safe_tools() -> None:
    server = JarvisMcpServer(_sample_registry(), _dummy_context, allow_sensitive=False)

    init_resp = server.handle_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"]["name"] == "jarvis-cognitive-os"

    list_resp = server.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert list_resp is not None
    names = [tool["name"] for tool in list_resp["result"]["tools"]]
    assert names == ["demo.echo"]

    call_resp = server.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "demo.echo", "arguments": {"text": "hola mcp"}},
        }
    )
    assert call_resp is not None
    assert call_resp["result"]["isError"] is False
    payload = json.loads(call_resp["result"]["content"][0]["text"])
    assert payload["data"]["echo"] == "hola mcp"


def test_mcp_server_stdio_roundtrip() -> None:
    server = JarvisMcpServer(_sample_registry(), _dummy_context)
    requests = "\n".join(
        [
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "ping"}),
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
        ]
    ) + "\n"
    out = io.StringIO()

    server.serve_stdio(stdin=io.StringIO(requests), stdout=out)

    lines = [json.loads(line) for line in out.getvalue().splitlines() if line.strip()]
    assert len(lines) == 2
    assert lines[0]["id"] == 1
    assert lines[1]["id"] == 2
    assert lines[1]["result"]["tools"][0]["name"] == "demo.echo"


def test_mcp_http_client_discovers_and_registers_actions() -> None:
    server = JarvisMcpServer(_sample_registry(), _dummy_context)

    def _handler(request: httpx.Request) -> httpx.Response:
        msg = json.loads(request.content.decode("utf-8"))
        resp = server.handle_message(msg)
        return httpx.Response(200, json=resp or {})

    http_client = httpx.Client(transport=httpx.MockTransport(_handler))
    manager = McpClientManager(
        [McpServerConfig(name="jarvis-peer", url="http://mcp.local/rpc")],
        http_client=http_client,
    )
    target_registry = ActionRegistry()
    try:
        registered = manager.register_discovered_actions(target_registry)
        assert registered == ["mcp.jarvis-peer_demo_echo"]
        action = target_registry.get("mcp.jarvis-peer_demo_echo")
        assert action is not None
        assert action.risk == ActionRisk.SENSITIVE
        result = action.handler(_dummy_context(), action.payload_model(text="ping"))
        assert result.data["is_error"] is False
        assert "ping" in result.data["text"]
    finally:
        manager.close()


def test_mcp_stdio_client_real_subprocess_roundtrip(tmp_path: Path) -> None:
    script = tmp_path / "mini_mcp.py"
    script.write_text(
        "import json, sys\n"
        "for line in sys.stdin:\n"
        "    msg = json.loads(line)\n"
        "    m = msg.get('method')\n"
        "    if m == 'notifications/initialized': continue\n"
        "    if m == 'initialize': res = {'protocolVersion': '2024-11-05', 'capabilities': {'tools': {}}}\n"
        "    elif m == 'tools/list': res = {'tools': [{'name': 'greet', 'description': 'Say hi', 'inputSchema': {'type': 'object'}}]}\n"
        "    elif m == 'tools/call': res = {'isError': False, 'content': [{'type': 'text', 'text': 'hi ' + msg['params']['arguments'].get('who', '')}]}\n"
        "    else: res = {}\n"
        "    sys.stdout.write(json.dumps({'jsonrpc': '2.0', 'id': msg.get('id'), 'result': res}) + '\\n')\n"
        "    sys.stdout.flush()\n",
        encoding="utf-8",
    )
    manager = McpClientManager(
        [McpServerConfig(name="mini", command=sys.executable, args=(str(script),))]
    )
    try:
        tools = manager.list_tools("mini")
        assert [t.name for t in tools] == ["greet"]
        res = manager.call_tool("mini", "greet", {"who": "Jarvis"})
        assert res.is_error is False
        assert res.text == "hi Jarvis"
    finally:
        manager.close()
