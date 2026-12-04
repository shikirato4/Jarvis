from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from pydantic import SecretStr

from jarvis.action_executor import ActionExecutor
from jarvis.actions.registry import ActionRegistry
from jarvis.actions.router import ActionRouter
from jarvis.agent_runtime.prompt_policy import (
    SCHEMA_MARKER,
    SECOND_BRAIN_MARKER,
    AgenticPromptPolicy,
)
from jarvis.config import Settings
from jarvis.core.events import EventBus
from jarvis.hud_runtime.overlay import OverlayHub, register_overlay_actions
from jarvis.memory.second_brain import SecondBrainService
from jarvis.models_runtime.base import ModelMessage
from jarvis.ops.traces import TraceRecorder
from jarvis.security_runtime.sandbox import SandboxPolicy, SandboxRunner
from jarvis.voice_runtime.gemini_live import (
    GeminiLiveSession,
    build_live_agent_delegation_bridge,
    build_live_tool_bridge,
)


class _FakeLiveTransport:
    def __init__(self, incoming: list[dict]) -> None:
        self._incoming = [json.dumps(frame) for frame in incoming]
        self.sent: list[dict] = []
        self.closed = False

    def connect(self, url: str, headers: dict | None = None) -> None:
        return None

    def send(self, text: str) -> None:
        self.sent.append(json.loads(text))

    def recv(self, timeout: float | None = None) -> str | None:
        if self._incoming:
            return self._incoming.pop(0)
        return ""

    def close(self) -> None:
        self.closed = True


def test_gemini_live_session_dispatches_tool_call_to_action_executor(tmp_path: Path) -> None:
    hub = OverlayHub()
    registry = ActionRegistry()
    register_overlay_actions(registry, hub)
    router = ActionRouter(
        registry,
        settings=None,  # type: ignore[arg-type]
        memory=None,  # type: ignore[arg-type]
        models=None,  # type: ignore[arg-type]
        event_bus=EventBus(),
    )
    executor = ActionExecutor(router)
    decls, dispatch = build_live_tool_bridge(executor, allowed_families=("overlay",))
    assert any(d["name"] == "overlay__draw" for d in decls)

    transport = _FakeLiveTransport(
        incoming=[
            {"setupComplete": {}},
            {
                "toolCall": {
                    "functionCalls": [
                        {
                            "id": "call-1",
                            "name": "overlay__draw",
                            "args": {
                                "marks": [
                                    {"kind": "ring", "x": 100, "y": 200, "tone": "cyan"}
                                ]
                            },
                        }
                    ]
                }
            },
        ]
    )
    settings = Settings(
        _env_file=None,
        data_dir=tmp_path / "runtime",
        workspace_root=tmp_path,
        gemini_api_key=SecretStr("test-key"),
        gemini_live_enabled=True,
    )
    session = GeminiLiveSession(
        settings,
        transport_factory=lambda: transport,
        tool_declarations=decls,
        on_tool_call=dispatch,
        extra_system_context="<available_skills>\n  general:\n    - demo: test\n</available_skills>",
    )
    try:
        started = session.start()
        assert started["ready"] is True
        # Wait briefly for receiver thread to process the toolCall frame.
        import time

        deadline = time.monotonic() + 2.0
        while len(transport.sent) < 2 and time.monotonic() < deadline:
            time.sleep(0.02)
        assert len(transport.sent) >= 2
        setup_frame = transport.sent[0]["setup"]
        assert "tools" in setup_frame
        assert "<available_skills>" in setup_frame["systemInstruction"]["parts"][0]["text"]
        tool_resp = transport.sent[1]["toolResponse"]["functionResponses"][0]
        assert tool_resp["id"] == "call-1"
        assert tool_resp["name"] == "overlay__draw"
        assert tool_resp["response"]["status"] == "success"
        assert len(hub.active_marks()) == 1
    finally:
        session.stop()


def test_sandbox_runner_strips_secrets_and_runs_restricted_subprocess(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("SUPER_SECRET_API_KEY", "top-secret-123")
    sandbox = SandboxRunner(
        SandboxPolicy(
            workspace_root=tmp_path,
            mode="restricted_subprocess",
            timeout_seconds=10.0,
        )
    )
    result = sandbox.run(
        [
            sys.executable,
            "-c",
            "import os; print(os.environ.get('SUPER_SECRET_API_KEY', 'MISSING'))",
        ]
    )
    assert result.backend == "restricted_subprocess"
    assert result.exit_code == 0
    assert result.stdout.strip() == "MISSING"


def test_sandbox_runner_docker_mode_builds_isolated_command(tmp_path: Path) -> None:
    captured: dict[str, object] = {}

    def _fake_run(cmd, **_kwargs):
        captured["cmd"] = cmd
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="ok", stderr="")

    sandbox = SandboxRunner(
        SandboxPolicy(
            workspace_root=tmp_path,
            mode="docker",
            network_enabled=False,
        ),
        runner=_fake_run,
    )
    res = sandbox.run(["python", "--version"])
    assert res.backend == "docker"
    assert res.stdout == "ok"
    cmd = captured["cmd"]
    assert isinstance(cmd, list)
    assert "--network" in cmd and "none" in cmd


def test_trace_recorder_writes_jsonl_and_computes_summary(tmp_path: Path) -> None:
    log_file = tmp_path / "traces.jsonl"
    recorder = TraceRecorder(jsonl_path=log_file)
    recorder.record_post_tool_call({"action": "skills.view", "status": "success", "latency_ms": 12.5})
    recorder.record_post_tool_call({"action": "files.write", "status": "blocked", "latency_ms": 1.2})

    summary = recorder.summary()
    assert summary["total_tool_calls"] == 2
    assert summary["failures_or_blocks"] == 1
    assert summary["success_rate_pct"] == 50.0
    lines = log_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2


def test_prompt_policy_injects_second_brain_in_stable_prefix(tmp_path: Path) -> None:
    sb = SecondBrainService(tmp_path)
    sb.ensure_layout()
    policy = AgenticPromptPolicy(second_brain_provider=sb.session_context)
    composed = policy.compose([ModelMessage(role="user", content="hola")], [])
    sys_text = composed[0].content

    assert SECOND_BRAIN_MARKER in sys_text
    assert "AGENTS.md" in sys_text
    assert sys_text.index(SECOND_BRAIN_MARKER) < sys_text.index(SCHEMA_MARKER)


def test_live_agent_delegation_bridge_routes_actions_to_active_jarvis_model() -> None:
    from jarvis.agent_runtime.models import (
        AgentOutcomeCode,
        AgentRunRequest,
        AgentRunResult,
        AgentRunStatus,
    )

    seen: list[AgentRunRequest] = []

    def _runner(req: AgentRunRequest) -> AgentRunResult:
        seen.append(req)
        return AgentRunResult(
            run_id="live-del",
            status=AgentRunStatus.COMPLETED,
            outcome_code=AgentOutcomeCode.NORMAL_STOP,
            final_answer="Listo, abri YouTube con Qwen local.",
            model_name="Qwen3.5-9B-IQ4_XS",
        )

    decls, dispatch = build_live_agent_delegation_bridge(_runner)
    assert len(decls) == 1
    assert decls[0]["name"] == "delegate_to_jarvis"
    assert decls[0]["parameters"]["type"] == "OBJECT"

    out = dispatch("delegate_to_jarvis", {"request": "abre youtube"})
    assert out["ok"] is True
    assert out["model_used"] == "Qwen3.5-9B-IQ4_XS"
    assert "YouTube" in out["answer"]
    assert seen[0].source_surface == "gemini_live"
