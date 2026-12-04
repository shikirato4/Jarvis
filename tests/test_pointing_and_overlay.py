from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from jarvis.actions.registry import ActionContext, ActionRegistry
from jarvis.config import Settings
from jarvis.hud_runtime.overlay import (
    OVERLAY_CLEAR_ACTION,
    OVERLAY_DRAW_ACTION,
    OverlayHub,
    OverlayMark,
    register_overlay_actions,
)
from jarvis.ui_automation.hands_cli_backend import HandsCliBackend, HandsCliError
from jarvis.vision_runtime.pointing import (
    rematch_control,
    shot_map,
    shot_units_hint,
    snap_rect,
)


def _dummy_ctx() -> ActionContext:
    return ActionContext(
        settings=None,  # type: ignore[arg-type]
        memory=None,  # type: ignore[arg-type]
        models=None,  # type: ignore[arg-type]
        event_bus=None,  # type: ignore[arg-type]
        logger=None,  # type: ignore[arg-type]
        correlation_id="test-overlay",
    )


def test_shot_map_converts_pixels_and_norm1000_to_screen_points() -> None:
    px_map = shot_map((100, 50, 1920, 1080), 960, 540, scale="pixels")
    assert px_map.to_screen(480, 270) == (1060, 590)

    norm_map = shot_map((0, 0, 1920, 1080), 960, 540, scale="norm1000")
    assert norm_map.to_screen(500, 500) == (960, 540)
    assert "0-1000" in shot_units_hint(960, 540, scale="norm1000")


def test_snap_rect_and_rematch_control() -> None:
    snapped = snap_rect(
        (102, 201, 80, 32),
        [(100, 200, 82, 30), (500, 500, 90, 30)],
    )
    assert snapped == (100, 200, 82, 30)

    expected = {"role": "button", "label": "Guardar", "bounds": [100, 200, 80, 30]}
    fresh = [
        {"role": "button", "label": "Cancelar", "bounds": [20, 200, 80, 30]},
        {"role": "button", "label": "Guardar", "bounds": [104, 202, 80, 30]},
    ]
    matched = rematch_control(expected, fresh, control_id=1)
    assert matched is not None
    assert matched["label"] == "Guardar"


def test_hands_cli_backend_parses_json_stdout_and_progress_stderr(tmp_path: Path) -> None:
    fake_bin = tmp_path / "jarvis-hands.exe"
    fake_bin.write_text("", encoding="utf-8")
    progress_events: list[dict] = []

    def _fake_runner(cmd, **_kwargs):
        assert cmd[1] == "ocr-find"
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=0,
            stdout=json.dumps({"ok": True, "matches": [{"text": "Guardar", "x": 120, "y": 40}]}),
            stderr='@{"stage":"ocr","pct":50}\nrandom debug line\n',
        )

    backend = HandsCliBackend(fake_bin, runner=_fake_runner)
    assert backend.available is True
    result = backend.invoke("ocr-find", "front", "Guardar", on_progress=progress_events.append)
    assert result["matches"][0]["text"] == "Guardar"
    assert progress_events == [{"stage": "ocr", "pct": 50}]

    missing = HandsCliBackend(tmp_path / "missing.exe")
    assert missing.available is False
    with pytest.raises(HandsCliError):
        missing.front_window()


def test_overlay_hub_broadcasts_and_actions_register() -> None:
    hub = OverlayHub()
    events: list[dict] = []
    unsub = hub.subscribe(events.append)
    registry = ActionRegistry()
    register_overlay_actions(registry, hub)

    draw_def = registry.get(OVERLAY_DRAW_ACTION)
    clear_def = registry.get(OVERLAY_CLEAR_ACTION)
    assert draw_def is not None and clear_def is not None

    mark = OverlayMark(kind="ring", x=320, y=180, radius=24, tone="cyan", title="Click here")
    res = draw_def.handler(_dummy_ctx(), draw_def.payload_model(marks=[mark]))
    assert res.data["active_count"] == 1
    assert events[-1]["type"] == "overlay.draw"

    cres = clear_def.handler(_dummy_ctx(), clear_def.payload_model())
    assert cres.data["removed"] == 1
    assert events[-1]["type"] == "overlay.clear"
    unsub()


def test_bootstrap_registers_overlay_actions(tmp_path: Path) -> None:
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
        names = {a.name for a in app.action_registry.list_actions()}
        assert OVERLAY_DRAW_ACTION in names
        assert OVERLAY_CLEAR_ACTION in names
        assert app.overlay_hub.status()["active_marks"] == 0
    finally:
        app.stop()
