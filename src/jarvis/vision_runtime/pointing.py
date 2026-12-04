"""DPI-aware screenshot coordinate mapping, norm1000 scaling, and UIA control snapping."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

CoordScale = Literal["pixels", "norm1000"]


@dataclass(frozen=True, slots=True)
class Rect:
    """Axis-aligned screen rectangle in logical screen points."""

    x: float
    y: float
    w: float
    h: float

    @property
    def area(self) -> float:
        return max(self.w, 0.0) * max(self.h, 0.0)

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.x, self.y, self.w, self.h)


@dataclass(frozen=True, slots=True)
class ShotMap:
    """Maps coordinates from a resized screenshot or 0..1000 VLM grid back to screen points."""

    origin_x: float
    origin_y: float
    sx: float
    sy: float
    grid_w: float
    grid_h: float
    scale: CoordScale = "pixels"

    def to_screen(self, x: float, y: float) -> tuple[int, int]:
        return (
            round(self.origin_x + x * self.sx),
            round(self.origin_y + y * self.sy),
        )

    def rect_to_screen(self, x: float, y: float, w: float, h: float) -> Rect:
        return Rect(
            x=round(self.origin_x + x * self.sx),
            y=round(self.origin_y + y * self.sy),
            w=round(w * self.sx),
            h=round(h * self.sy),
        )


def shot_map(
    screen_bounds: tuple[float, float, float, float],
    img_w: int,
    img_h: int,
    *,
    scale: CoordScale = "pixels",
) -> ShotMap:
    """Build a ShotMap from capture screen bounds (x, y, w, h) and image dimensions."""
    x, y, w, h = screen_bounds
    gw, gh = (1000.0, 1000.0) if scale == "norm1000" else (float(img_w), float(img_h))
    if gw <= 0 or gh <= 0:
        raise ValueError("Image dimensions must be positive")
    return ShotMap(
        origin_x=float(x),
        origin_y=float(y),
        sx=float(w) / gw,
        sy=float(h) / gh,
        grid_w=gw,
        grid_h=gh,
        scale=scale,
    )


def shot_units_hint(
    img_w: int,
    img_h: int,
    *,
    scale: CoordScale = "pixels",
    purpose: str = "overlay.draw or click",
) -> str:
    """Return a concise prompt hint explaining the coordinate space of a screenshot."""
    if scale == "norm1000":
        return (
            f"({img_w}x{img_h} px; for {purpose} use a 0-1000 normalized grid: "
            "0,0 is top-left and 1000,1000 is bottom-right)"
        )
    return f"({img_w}x{img_h} px; for {purpose} give x, y in this image's pixels)"


def snap_rect(
    target: tuple[float, float, float, float],
    controls: list[tuple[float, float, float, float]],
    *,
    min_iou: float = 0.35,
) -> tuple[float, float, float, float] | None:
    """Snap a model-predicted rectangle to the real UIA control with highest IoU."""
    tx, ty, tw, th = target
    target_area = tw * th
    if target_area <= 0:
        return None
    best: tuple[float, float, float, float] | None = None
    best_iou = min_iou
    for bounds in controls:
        if len(bounds) != 4:
            continue
        bx, by, bw, bh = bounds
        if bw <= 0 or bh <= 0:
            continue
        b_area = bw * bh
        ratio = b_area / target_area
        if ratio < 0.4 or ratio > 2.5:
            continue
        ix = max(0.0, min(tx + tw, bx + bw) - max(tx, bx))
        iy = max(0.0, min(ty + th, by + bh) - max(ty, by))
        inter = ix * iy
        union = target_area + b_area - inter
        if union <= 0:
            continue
        iou = inter / union
        if iou > best_iou:
            best_iou = iou
            best = (bx, by, bw, bh)
    return best


def rematch_control(
    expected: dict[str, Any] | None,
    fresh_controls: list[dict[str, Any]],
    control_id: int,
) -> dict[str, Any] | None:
    """Re-identify a UIA control by role+label+proximity after a window redraw."""
    if not expected:
        return None

    def _same(a: dict[str, Any], b: dict[str, Any]) -> bool:
        return (
            a.get("role") == b.get("role")
            and str(a.get("label") or "").strip() == str(b.get("label") or "").strip()
        )

    if 1 <= control_id <= len(fresh_controls):
        candidate = fresh_controls[control_id - 1]
        if _same(expected, candidate):
            return candidate

    label = str(expected.get("label") or "").strip()
    if not label:
        return None

    hits = [ctrl for ctrl in fresh_controls if _same(expected, ctrl)]
    if not hits:
        return None
    if len(hits) == 1:
        return hits[0]

    ex, ey = (expected.get("bounds") or [0, 0])[:2]
    return min(
        hits,
        key=lambda ctrl: (
            ((ctrl.get("bounds") or [0, 0])[0] - ex) ** 2
            + ((ctrl.get("bounds") or [0, 0])[1] - ey) ** 2
        ),
    )


__all__ = [
    "CoordScale",
    "Rect",
    "ShotMap",
    "rematch_control",
    "shot_map",
    "shot_units_hint",
    "snap_rect",
]
