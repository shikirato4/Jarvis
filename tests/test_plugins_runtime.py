from __future__ import annotations

from pathlib import Path

from jarvis.action_executor import ActionExecutor, ActionRequest, ActionStatus
from jarvis.actions.models import ActionResult, ActionRisk
from jarvis.actions.registry import ActionDefinition, ActionRegistry
from jarvis.actions.router import ActionRouter
from jarvis.config import Settings
from jarvis.core.events import EventBus
from jarvis.plugins_runtime import PluginHookBus, PluginManager
from pydantic import BaseModel


class _PingPayload(BaseModel):
    msg: str = "ok"


def test_plugin_manager_loads_plugin_yaml_tools_hooks_and_commands(tmp_path: Path) -> None:
    plugin_dir = tmp_path / "hello-plugin"
    plugin_dir.mkdir()
    (plugin_dir / "plugin.yaml").write_text(
        "name: hello-plugin\n"
        "version: 1.0.0\n"
        "description: Plugin de prueba\n"
        "provides_tools: [hello.greet]\n"
        "provides_hooks: [pre_tool_call]\n"
        "provides_commands: [hello]\n",
        encoding="utf-8",
    )
    (plugin_dir / "__init__.py").write_text(
        "from pydantic import BaseModel\n"
        "from jarvis.actions.models import ActionResult, ActionRisk\n"
        "from jarvis.actions.registry import ActionDefinition\n\n"
        "class _P(BaseModel):\n"
        "    who: str = 'world'\n\n"
        "def register(ctx):\n"
        "    ctx.register_tool(ActionDefinition(\n"
        "        name='hello.greet',\n"
        "        description='Greet someone',\n"
        "        payload_model=_P,\n"
        "        handler=lambda _c, p: ActionResult(message=f'hi {p.who}', data={'who': p.who}),\n"
        "        risk=ActionRisk.SAFE,\n"
        "        idempotent=True,\n"
        "    ))\n"
        "    ctx.register_hook('pre_tool_call', lambda ev: {'seen_by': 'hello-plugin'})\n"
        "    ctx.register_command('hello', handler=lambda args: f'pong:{args}', description='Say pong')\n",
        encoding="utf-8",
    )

    registry = ActionRegistry()
    manager = PluginManager(action_registry=registry)
    loaded = manager.load_directory(tmp_path)

    assert len(loaded) == 1
    assert loaded[0].manifest.name == "hello-plugin"
    assert registry.get("hello.greet") is not None
    assert manager.run_command("hello", "jarvis") == "pong:jarvis"
    status = manager.status()
    assert status["loaded_count"] == 1
    assert status["hooks_total"] == 1
    assert status["warnings"] == []


def test_plugin_manager_isolates_broken_plugins(tmp_path: Path) -> None:
    broken = tmp_path / "broken-plugin"
    broken.mkdir()
    (broken / "plugin.yaml").write_text("name: broken-plugin\nversion: 0.1.0\n", encoding="utf-8")
    (broken / "__init__.py").write_text("raise RuntimeError('boom')\n", encoding="utf-8")

    manager = PluginManager(action_registry=ActionRegistry())
    loaded = manager.load_directory(tmp_path)

    assert loaded == []
    assert len(manager.status()["warnings"]) == 1


def test_action_executor_runs_pre_and_post_tool_hooks_and_respects_block() -> None:
    registry = ActionRegistry()
    registry.register(
        ActionDefinition(
            name="demo.ping",
            description="Ping",
            payload_model=_PingPayload,
            handler=lambda _c, p: ActionResult(message=p.msg, data={"msg": p.msg}),
            risk=ActionRisk.SAFE,
            idempotent=True,
        )
    )
    hook_bus = PluginHookBus()
    seen_post: list[str] = []

    def _pre(ev: dict) -> dict | None:
        if ev["arguments"].get("msg") == "forbid":
            return {"block": True, "reason": "Blocked by policy plugin"}
        return None

    hook_bus.register("guard", "pre_tool_call", _pre)
    hook_bus.register("audit", "post_tool_call", lambda ev: seen_post.append(ev["action"]) or None)

    router = ActionRouter(
        registry,
        settings=None,  # type: ignore[arg-type]
        memory=None,  # type: ignore[arg-type]
        models=None,  # type: ignore[arg-type]
        event_bus=EventBus(),
    )
    executor = ActionExecutor(router, hook_bus=hook_bus)

    blocked = executor.execute(
        ActionRequest(run_id="r1", call_id="c1", action="demo.ping", arguments={"msg": "forbid"})
    )
    assert blocked.status == ActionStatus.BLOCKED
    assert "Blocked by policy plugin" in blocked.message
    assert seen_post == []

    allowed = executor.execute(
        ActionRequest(run_id="r1", call_id="c2", action="demo.ping", arguments={"msg": "ok"})
    )
    assert allowed.status == ActionStatus.SUCCESS
    assert seen_post == ["demo.ping"]


def test_bootstrap_wires_plugins_and_delegation(tmp_path: Path) -> None:
    from jarvis.agent_runtime.delegation import DELEGATE_ACTION, DELEGATE_BATCH_ACTION
    from jarvis.bootstrap import build_application

    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "runtime",
        workspace_root=tmp_path,
        plugins_dir=tmp_path / "plugins",
        embeddings_enabled=False,
        ui_backend_kind="in_memory",
        system_backend_kind="in_memory",
    )
    app = build_application(settings)
    try:
        names = {a.name for a in app.action_registry.list_actions()}
        assert DELEGATE_ACTION in names
        assert DELEGATE_BATCH_ACTION in names
        assert app.plugin_manager.status()["loaded_count"] == 0
    finally:
        app.stop()
