from __future__ import annotations

from pathlib import Path

import pytest

from jarvis.action_executor import ActionObservation, ActionStatus
from jarvis.agent_runtime.models import (
    AgentOutcomeCode,
    AgentRunRequest,
    AgentRunResult,
    AgentRunStatus,
)
from jarvis.config import Settings
from jarvis.gateway_runtime import (
    GatewayPlatform,
    GatewayService,
    InboundMessage,
    TelegramGatewayAdapter,
)
from jarvis.memory.second_brain import SecondBrainService


def _fake_agent(request: AgentRunRequest) -> AgentRunResult:
    if "sensible" in request.user_message:
        return AgentRunResult(
            run_id="r-confirm",
            status=AgentRunStatus.WAITING_CONFIRMATION,
            pending_confirmation=ActionObservation(
                run_id="r-confirm",
                call_id="c1",
                action="terminal.run",
                status=ActionStatus.CONFIRMATION_REQUIRED,
                message="Confirm",
                confirmation_id="CONF-42",
            ),
        )
    return AgentRunResult(
        run_id="r-ok",
        status=AgentRunStatus.COMPLETED,
        outcome_code=AgentOutcomeCode.NORMAL_STOP,
        final_answer=f"ECO: {request.user_message}",
        step_count=1,
    )


def test_gateway_pairing_routing_and_remote_approval() -> None:
    approved_ids: list[str] = []
    gw = GatewayService(
        _fake_agent,
        approve_callback=lambda cid: approved_ids.append(cid) or (cid == "CONF-42"),
    )

    # Unpaired chat is rejected.
    denied = gw.handle_inbound(
        InboundMessage(
            platform=GatewayPlatform.TELEGRAM,
            chat_id="1001",
            user_id="u1",
            text="hola",
        )
    )
    assert "no autorizado" in denied.text.lower()

    # Pair with one-time code.
    code = gw.create_pairing_code()
    paired = gw.handle_inbound(
        InboundMessage(
            platform=GatewayPlatform.TELEGRAM,
            chat_id="1001",
            user_id="u1",
            text=f"/pair {code}",
        )
    )
    assert "emparejado" in paired.text.lower()
    assert gw.is_paired(GatewayPlatform.TELEGRAM, "1001") is True

    # Normal message routes to agent.
    reply = gw.handle_inbound(
        InboundMessage(
            platform=GatewayPlatform.TELEGRAM,
            chat_id="1001",
            user_id="u1",
            text="resume mi dia",
        )
    )
    assert reply.text == "ECO: resume mi dia"

    # Sensitive action prompts remote /approve.
    pending = gw.handle_inbound(
        InboundMessage(
            platform=GatewayPlatform.TELEGRAM,
            chat_id="1001",
            user_id="u1",
            text="ejecuta comando sensible",
        )
    )
    assert pending.confirmation_id == "CONF-42"
    assert "/approve CONF-42" in pending.text

    approve_reply = gw.handle_inbound(
        InboundMessage(
            platform=GatewayPlatform.TELEGRAM,
            chat_id="1001",
            user_id="u1",
            text="/approve CONF-42",
        )
    )
    assert "aprobada" in approve_reply.text.lower()
    assert approved_ids == ["CONF-42"]


def test_telegram_webhook_update_parsing() -> None:
    inbound = TelegramGatewayAdapter.parse_webhook_update(
        {
            "message": {
                "text": "hola jarvis",
                "chat": {"id": 555},
                "from": {"id": 777, "username": "shiki"},
            }
        }
    )
    assert inbound is not None
    assert inbound.platform == GatewayPlatform.TELEGRAM
    assert inbound.chat_id == "555"
    assert inbound.username == "shiki"


def test_second_brain_layout_caching_and_raw_readonly_guard(tmp_path: Path) -> None:
    sb = SecondBrainService(tmp_path)
    sb.ensure_layout()

    assert sb.agents_md.is_file()
    assert sb.context_index_md.is_file()
    assert sb.raw_dir.is_dir()
    assert sb.research_dir.is_dir()

    ctx1 = sb.session_context()
    ctx2 = sb.session_context()
    assert "AGENTS.md" in ctx1
    assert "_context/index.md" in ctx1
    assert ctx1 == ctx2

    raw_file = sb.raw_dir / "source.md"
    assert sb.is_raw_protected_path(raw_file) is True
    assert sb.is_raw_protected_path(sb.research_dir / "out.md") is False
    with pytest.raises(PermissionError):
        sb.assert_writable(raw_file)

    blocked = sb.pre_tool_call_guard(
        {"action": "files.write", "arguments": {"path": str(raw_file)}}
    )
    assert blocked is not None and blocked["block"] is True

    allowed_read = sb.pre_tool_call_guard(
        {"action": "files.read", "arguments": {"path": str(raw_file)}}
    )
    assert allowed_read is None


def test_bootstrap_wires_gateway_second_brain_and_raw_guard(tmp_path: Path) -> None:
    from jarvis.bootstrap import build_application

    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "runtime",
        workspace_root=tmp_path,
        embeddings_enabled=False,
        ui_backend_kind="in_memory",
        system_backend_kind="in_memory",
    )
    app = build_application(settings)
    try:
        assert app.gateway_service.status()["messages_handled"] == 0
        assert app.second_brain_service.status()["raw_read_only"] is True
        # Second Brain raw guard is active on plugin_hook_bus.
        assert app.plugin_manager.hook_bus.count("pre_tool_call") >= 1
    finally:
        app.stop()
