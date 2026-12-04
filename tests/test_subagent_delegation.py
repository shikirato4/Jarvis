from __future__ import annotations

from jarvis.actions.registry import ActionContext, ActionRegistry
from jarvis.agent_runtime.delegation import (
    DELEGATE_ACTION,
    DELEGATE_BATCH_ACTION,
    SubagentDelegator,
    SubagentTask,
    register_delegation_actions,
)
from jarvis.agent_runtime.models import AgentOutcomeCode, AgentRunRequest, AgentRunResult, AgentRunStatus


def _fake_runner(request: AgentRunRequest) -> AgentRunResult:
    role = (request.source_surface or "subagent:specialist").split(":", 1)[-1]
    return AgentRunResult(
        run_id=request.run_id or "sub-run",
        status=AgentRunStatus.COMPLETED,
        outcome_code=AgentOutcomeCode.NORMAL_STOP,
        final_answer=f"[{role}] {request.user_message}",
        step_count=1,
    )


def _dummy_ctx() -> ActionContext:
    return ActionContext(
        settings=None,  # type: ignore[arg-type]
        memory=None,  # type: ignore[arg-type]
        models=None,  # type: ignore[arg-type]
        event_bus=None,  # type: ignore[arg-type]
        logger=None,  # type: ignore[arg-type]
        correlation_id="test-sub",
    )


def test_subagent_delegator_runs_single_and_parallel_batch() -> None:
    delegator = SubagentDelegator(_fake_runner, max_workers=3)

    one = delegator.run_one(SubagentTask(role="researcher", prompt="busca papers"))
    assert one.status == "completed"
    assert one.answer == "[researcher] busca papers"

    batch = delegator.run_batch(
        [
            SubagentTask(role="a", prompt="tarea 1"),
            SubagentTask(role="b", prompt="tarea 2"),
            SubagentTask(role="c", prompt="tarea 3"),
        ]
    )
    assert [item.answer for item in batch] == [
        "[a] tarea 1",
        "[b] tarea 2",
        "[c] tarea 3",
    ]


def test_register_delegation_actions_executes_via_registry() -> None:
    registry = ActionRegistry()
    delegator = SubagentDelegator(_fake_runner)
    register_delegation_actions(registry, delegator)

    single_def = registry.get(DELEGATE_ACTION)
    assert single_def is not None
    res = single_def.handler(
        _dummy_ctx(),
        single_def.payload_model(role="verifier", prompt="revisa tests"),
    )
    assert res.data["answer"] == "[verifier] revisa tests"

    batch_def = registry.get(DELEGATE_BATCH_ACTION)
    assert batch_def is not None
    bres = batch_def.handler(
        _dummy_ctx(),
        batch_def.payload_model(
            tasks=[
                {"role": "r1", "prompt": "p1"},
                {"role": "r2", "prompt": "p2"},
            ]
        ),
    )
    assert bres.data["count"] == 2
    assert [r["answer"] for r in bres.data["results"]] == ["[r1] p1", "[r2] p2"]
