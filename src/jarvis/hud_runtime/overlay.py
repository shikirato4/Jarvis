"""Declarative screen overlay hub and actions (overlay.draw / overlay.clear)."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from jarvis.actions.models import ActionResult, ActionRisk
from jarvis.actions.registry import ActionContext, ActionDefinition, ActionRegistry
from jarvis.models.base import JarvisBaseModel

OVERLAY_DRAW_ACTION = "overlay.draw"
OVERLAY_CLEAR_ACTION = "overlay.clear"

OverlayMarkKind = Literal[
    "ring",
    "arrow",
    "spotlight",
    "rect",
    "label",
    "card",
    "toast",
]
OverlayTone = Literal["cyan", "amber", "coral", "lime", "white"]


class OverlayMark(JarvisBaseModel):
    """Strictly validated declarative annotation drawn by the transparent overlay."""

    id: str = Field(default_factory=lambda: f"m-{uuid4().hex[:8]}")
    kind: OverlayMarkKind
    x: float = 0.0
    y: float = 0.0
    w: float = 0.0
    h: float = 0.0
    to_x: float | None = None
    to_y: float | None = None
    radius: float = 28.0
    tone: OverlayTone = "cyan"
    title: str = Field(default="", max_length=100)
    text: str = Field(default="", max_length=600)
    ttl_seconds: float = Field(default=6.0, ge=0.5, le=60.0)


class OverlayDrawPayload(BaseModel):
    marks: list[OverlayMark] = Field(min_length=1, max_length=24)
    replace: bool = False


class OverlayClearPayload(BaseModel):
    mark_ids: list[str] = Field(default_factory=list)


class OverlayHub:
    """Thread-safe registry of active screen marks with subscriber broadcast."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._marks: dict[str, tuple[OverlayMark, float]] = {}
        self._subscribers: list[Callable[[dict[str, Any]], None]] = []

    def subscribe(self, callback: Callable[[dict[str, Any]], None]) -> Callable[[], None]:
        with self._lock:
            self._subscribers.append(callback)

        def _unsubscribe() -> None:
            with self._lock:
                if callback in self._subscribers:
                    self._subscribers.remove(callback)

        return _unsubscribe

    def _prune_locked(self, now: float) -> None:
        expired = [mid for mid, (_, exp) in self._marks.items() if exp <= now]
        for mid in expired:
            self._marks.pop(mid, None)

    def _broadcast(self, event: dict[str, Any]) -> None:
        with self._lock:
            subs = list(self._subscribers)
        for cb in subs:
            try:
                cb(event)
            except Exception:
                continue

    def draw(self, marks: list[OverlayMark], *, replace: bool = False) -> list[OverlayMark]:
        now = time.monotonic()
        with self._lock:
            if replace:
                self._marks.clear()
            else:
                self._prune_locked(now)
            for mark in marks:
                self._marks[mark.id] = (mark, now + mark.ttl_seconds)
            active = [item for item, _ in self._marks.values()]
        self._broadcast(
            {
                "type": "overlay.draw",
                "replace": replace,
                "marks": [m.model_dump(mode="json") for m in marks],
                "active_count": len(active),
            }
        )
        return active

    def clear(self, mark_ids: list[str] | None = None) -> int:
        with self._lock:
            if not mark_ids:
                removed = len(self._marks)
                self._marks.clear()
            else:
                removed = 0
                for mid in mark_ids:
                    if self._marks.pop(mid, None) is not None:
                        removed += 1
        self._broadcast(
            {
                "type": "overlay.clear",
                "mark_ids": list(mark_ids or ()),
                "removed": removed,
            }
        )
        return removed

    def active_marks(self) -> list[OverlayMark]:
        now = time.monotonic()
        with self._lock:
            self._prune_locked(now)
            return [item for item, _ in self._marks.values()]

    def status(self) -> dict[str, Any]:
        active = self.active_marks()
        with self._lock:
            sub_count = len(self._subscribers)
        return {
            "active_marks": len(active),
            "subscribers": sub_count,
            "marks": [m.model_dump(mode="json") for m in active],
        }


def register_overlay_actions(registry: ActionRegistry, hub: OverlayHub) -> None:
    """Register overlay.draw and overlay.clear on ActionRegistry."""

    def handle_draw(_ctx: ActionContext, payload: OverlayDrawPayload) -> ActionResult:
        active = hub.draw(payload.marks, replace=payload.replace)
        return ActionResult(
            message=f"Drew {len(payload.marks)} overlay mark(s) ({len(active)} active).",
            data={
                "drawn": [m.model_dump(mode="json") for m in payload.marks],
                "active_count": len(active),
            },
        )

    def handle_clear(_ctx: ActionContext, payload: OverlayClearPayload) -> ActionResult:
        removed = hub.clear(payload.mark_ids or None)
        return ActionResult(
            message=f"Cleared {removed} overlay mark(s).",
            data={"removed": removed},
        )

    registry.register(
        ActionDefinition(
            name=OVERLAY_DRAW_ACTION,
            description=(
                "Draw non-intrusive visual annotations on the transparent screen overlay "
                "(ring, arrow, spotlight, rect, label, card, toast) without stealing focus."
            ),
            payload_model=OverlayDrawPayload,
            handler=handle_draw,
            risk=ActionRisk.SAFE,
            idempotent=False,
            companion_names=(OVERLAY_CLEAR_ACTION,),
            semantic_aliases=(
                "draw overlay",
                "point on screen",
                "highlight button",
                "senalar en pantalla",
                "dibujar en pantalla",
            ),
        )
    )
    registry.register(
        ActionDefinition(
            name=OVERLAY_CLEAR_ACTION,
            description="Clear active visual annotations from the transparent screen overlay.",
            payload_model=OverlayClearPayload,
            handler=handle_clear,
            risk=ActionRisk.SAFE,
            idempotent=True,
            companion_names=(OVERLAY_DRAW_ACTION,),
            semantic_aliases=("clear overlay", "limpiar pantalla", "borrar anotaciones"),
        )
    )


__all__ = [
    "OVERLAY_CLEAR_ACTION",
    "OVERLAY_DRAW_ACTION",
    "OverlayClearPayload",
    "OverlayDrawPayload",
    "OverlayHub",
    "OverlayMark",
    "register_overlay_actions",
]
