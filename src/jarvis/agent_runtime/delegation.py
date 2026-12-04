"""Bounded parallel subagent delegation for Jarvis AgentController."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from time import perf_counter
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field

from jarvis.actions.models import ActionResult, ActionRisk
from jarvis.actions.registry import ActionContext, ActionDefinition, ActionRegistry
from jarvis.models.base import JarvisBaseModel

from .models import AgentRunRequest, AgentRunResult

DELEGATE_ACTION = "agents.delegate"
DELEGATE_BATCH_ACTION = "agents.delegate_batch"


class SubagentTask(JarvisBaseModel):
    """Single delegated subtask specification."""

    role: str = Field(default="specialist", min_length=1, max_length=64)
    prompt: str = Field(min_length=1, max_length=4_000)
    max_steps: int = Field(default=6, ge=1, le=20)
    allowed_families: tuple[str, ...] = ()
    task_type: str = "assistant"


class SubagentOutcome(JarvisBaseModel):
    """Structured result returned by one completed subagent run."""

    subagent_id: str
    role: str
    status: str
    answer: str
    step_count: int = 0
    latency_ms: float = 0.0
    error: str | None = None


class DelegatePayload(BaseModel):
    role: str = Field(default="specialist", min_length=1, max_length=64)
    prompt: str = Field(min_length=1, max_length=4_000)
    max_steps: int = Field(default=6, ge=1, le=20)
    allowed_families: list[str] = Field(default_factory=list)


class DelegateBatchPayload(BaseModel):
    tasks: list[DelegatePayload] = Field(min_length=1, max_length=6)


class SubagentDelegator:
    """Runs isolated, bounded child agent sessions serially or in parallel."""

    def __init__(
        self,
        runner: Callable[[AgentRunRequest], AgentRunResult],
        *,
        max_workers: int = 4,
    ) -> None:
        self._runner = runner
        self._max_workers = max(1, min(max_workers, 8))

    def run_one(self, task: SubagentTask) -> SubagentOutcome:
        subagent_id = f"sub-{uuid4().hex[:10]}"
        started_at = perf_counter()
        system_hint = (
            f"You are a focused JARVIS subagent (role={task.role}). "
            "Complete the delegated task concisely and return only verified findings."
        )
        if task.allowed_families:
            system_hint += (
                f" Restrict tool usage to families: {', '.join(task.allowed_families)}."
            )
        request = AgentRunRequest(
            user_message=task.prompt,
            system_message=system_hint,
            max_steps=task.max_steps,
            run_id=subagent_id,
            source_surface=f"subagent:{task.role}",
        )
        try:
            result = self._runner(request)
            latency_ms = round((perf_counter() - started_at) * 1000.0, 2)
            return SubagentOutcome(
                subagent_id=subagent_id,
                role=task.role,
                status=str(result.status),
                answer=result.final_answer or "",
                step_count=result.step_count,
                latency_ms=latency_ms,
                error=result.error_type,
            )
        except Exception as exc:
            latency_ms = round((perf_counter() - started_at) * 1000.0, 2)
            return SubagentOutcome(
                subagent_id=subagent_id,
                role=task.role,
                status="failed",
                answer="",
                step_count=0,
                latency_ms=latency_ms,
                error=str(exc),
            )

    def run_batch(self, tasks: list[SubagentTask]) -> list[SubagentOutcome]:
        if len(tasks) <= 1:
            return [self.run_one(task) for task in tasks]
        workers = min(self._max_workers, len(tasks))
        outcomes: list[SubagentOutcome | None] = [None] * len(tasks)
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="jarvis-subagent") as pool:
            futures = {
                pool.submit(self.run_one, task): index
                for index, task in enumerate(tasks)
            }
            for future in as_completed(futures):
                idx = futures[future]
                outcomes[idx] = future.result()
        return [item for item in outcomes if item is not None]


def register_delegation_actions(
    registry: ActionRegistry,
    delegator: SubagentDelegator,
) -> None:
    """Register agents.delegate and agents.delegate_batch on ActionRegistry."""

    def handle_delegate(_ctx: ActionContext, payload: DelegatePayload) -> ActionResult:
        task = SubagentTask(
            role=payload.role,
            prompt=payload.prompt,
            max_steps=payload.max_steps,
            allowed_families=tuple(payload.allowed_families),
        )
        outcome = delegator.run_one(task)
        return ActionResult(
            message=outcome.answer or f"Subagent '{outcome.role}' finished ({outcome.status}).",
            data=outcome.model_dump(mode="json"),
        )

    def handle_batch(_ctx: ActionContext, payload: DelegateBatchPayload) -> ActionResult:
        tasks = [
            SubagentTask(
                role=item.role,
                prompt=item.prompt,
                max_steps=item.max_steps,
                allowed_families=tuple(item.allowed_families),
            )
            for item in payload.tasks
        ]
        outcomes = delegator.run_batch(tasks)
        serialized: list[dict[str, Any]] = [o.model_dump(mode="json") for o in outcomes]
        return ActionResult(
            message=f"Completed {len(outcomes)} delegated subagent tasks.",
            data={"count": len(outcomes), "results": serialized},
        )

    registry.register(
        ActionDefinition(
            name=DELEGATE_ACTION,
            description=(
                "Delegate a focused subtask to an isolated JARVIS subagent with its own step budget. "
                "Use for parallelizable research, verification, or modular work."
            ),
            payload_model=DelegatePayload,
            handler=handle_delegate,
            risk=ActionRisk.SAFE,
            idempotent=False,
            companion_names=(DELEGATE_BATCH_ACTION,),
            semantic_aliases=(
                "delegate subagent",
                "spawn subagent",
                "delegar subagente",
                "lanzar subagente",
            ),
        )
    )
    registry.register(
        ActionDefinition(
            name=DELEGATE_BATCH_ACTION,
            description=(
                "Run up to 6 isolated JARVIS subagent tasks in parallel and collect their results."
            ),
            payload_model=DelegateBatchPayload,
            handler=handle_batch,
            risk=ActionRisk.SAFE,
            idempotent=False,
            companion_names=(DELEGATE_ACTION,),
            semantic_aliases=(
                "parallel subagents",
                "subagentes paralelos",
                "delegar lote",
            ),
        )
    )


__all__ = [
    "DELEGATE_ACTION",
    "DELEGATE_BATCH_ACTION",
    "DelegateBatchPayload",
    "DelegatePayload",
    "SubagentDelegator",
    "SubagentOutcome",
    "SubagentTask",
    "register_delegation_actions",
]
