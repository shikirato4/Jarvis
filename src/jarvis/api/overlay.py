"""FastAPI HTTP + WebSocket routes for the transparent click-through screen overlay."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse

from jarvis.hud_runtime.overlay import OverlayClearPayload, OverlayDrawPayload

_OVERLAY_CLIENT_HTML = """<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8" />
<title>JARVIS Overlay</title>
<style>
  html, body {
    margin: 0; padding: 0; width: 100vw; height: 100vh;
    overflow: hidden; background: transparent; pointer-events: none;
    font-family: system-ui, -apple-system, Segoe UI, sans-serif;
  }
  svg#stage { position: fixed; inset: 0; width: 100vw; height: 100vh; pointer-events: none; }
  .card {
    position: fixed; max-width: 340px; padding: 12px 14px; border-radius: 12px;
    background: rgba(7, 16, 21, 0.88); color: #e7ffff;
    border: 1px solid #25d9c8; box-shadow: 0 8px 28px rgba(0, 0, 0, 0.45);
    backdrop-filter: blur(8px);
  }
  .card h4 { margin: 0 0 6px; font-size: 13px; color: #25d9c8; }
  .card p { margin: 0; font-size: 12px; line-height: 1.45; white-space: pre-wrap; }
  @keyframes pulse { 0% { opacity: 0.95; } 50% { opacity: 0.45; } 100% { opacity: 0.95; } }
  .pulse { animation: pulse 1.4s infinite ease-in-out; }
</style>
</head>
<body>
<svg id="stage"></svg>
<div id="cards"></div>
<script>
const TONES = { cyan: '#25d9c8', amber: '#f5b942', coral: '#ff6b6b', lime: '#6ee77a', white: '#f0f8ff' };
const stage = document.getElementById('stage');
const cards = document.getElementById('cards');
const marks = new Map();

function render() {
  stage.innerHTML = '';
  cards.innerHTML = '';
  for (const m of marks.values()) {
    const color = TONES[m.tone] || TONES.cyan;
    if (m.kind === 'ring') {
      const c = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
      c.setAttribute('cx', m.x); c.setAttribute('cy', m.y); c.setAttribute('r', m.radius || 28);
      c.setAttribute('fill', 'none'); c.setAttribute('stroke', color); c.setAttribute('stroke-width', '3');
      c.setAttribute('class', 'pulse');
      stage.appendChild(c);
    } else if (m.kind === 'rect' || m.kind === 'spotlight') {
      const r = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
      r.setAttribute('x', m.x); r.setAttribute('y', m.y); r.setAttribute('width', m.w); r.setAttribute('height', m.h);
      r.setAttribute('rx', '8'); r.setAttribute('fill', m.kind === 'spotlight' ? 'rgba(37,217,200,0.12)' : 'none');
      r.setAttribute('stroke', color); r.setAttribute('stroke-width', '2.5');
      stage.appendChild(r);
    } else if (m.kind === 'arrow' && m.to_x != null && m.to_y != null) {
      const l = document.createElementNS('http://www.w3.org/2000/svg', 'line');
      l.setAttribute('x1', m.x); l.setAttribute('y1', m.y); l.setAttribute('x2', m.to_x); l.setAttribute('y2', m.to_y);
      l.setAttribute('stroke', color); l.setAttribute('stroke-width', '3');
      stage.appendChild(l);
    } else if (m.kind === 'card' || m.kind === 'toast' || m.kind === 'label') {
      const div = document.createElement('div');
      div.className = 'card';
      div.style.left = `${m.x}px`; div.style.top = `${m.y}px`; div.style.borderColor = color;
      if (m.title) { const h = document.createElement('h4'); h.textContent = m.title; h.style.color = color; div.appendChild(h); }
      if (m.text) { const p = document.createElement('p'); p.textContent = m.text; div.appendChild(p); }
      cards.appendChild(div);
    }
  }
}

function connect() {
  const proto = location.protocol === 'https:' ? 'wss' : 'ws';
  const ws = new WebSocket(`${proto}://${location.host}/ws/overlay`);
  ws.onmessage = (ev) => {
    const msg = JSON.parse(ev.data);
    if (msg.type === 'overlay.clear') {
      if (!msg.mark_ids || !msg.mark_ids.length) marks.clear();
      else msg.mark_ids.forEach((id) => marks.delete(id));
      render();
    } else if (msg.type === 'overlay.draw' || msg.type === 'overlay.snapshot') {
      if (msg.replace || msg.type === 'overlay.snapshot') marks.clear();
      (msg.marks || []).forEach((m) => {
        marks.set(m.id, m);
        setTimeout(() => { marks.delete(m.id); render(); }, (m.ttl_seconds || 6) * 1000);
      });
      render();
    }
  };
  ws.onclose = () => setTimeout(connect, 1500);
}
connect();
</script>
</body>
</html>
"""


def install_overlay_routes(api: FastAPI, get_jarvis: Callable[[Request], Any]) -> None:
    @api.get("/overlay/status")
    def overlay_status(request: Request) -> dict[str, Any]:
        hub = getattr(get_jarvis(request), "overlay_hub", None)
        if hub is None:
            return {"active_marks": 0, "subscribers": 0, "marks": []}
        return hub.status()

    @api.post("/overlay/draw")
    def overlay_draw(body: OverlayDrawPayload, request: Request) -> dict[str, Any]:
        hub = get_jarvis(request).overlay_hub
        active = hub.draw(body.marks, replace=body.replace)
        return {"active_marks": len(active)}

    @api.post("/overlay/clear")
    def overlay_clear(body: OverlayClearPayload, request: Request) -> dict[str, Any]:
        hub = get_jarvis(request).overlay_hub
        removed = hub.clear(body.mark_ids or None)
        return {"removed": removed}

    @api.get("/overlay/client", response_class=HTMLResponse)
    def overlay_client() -> HTMLResponse:
        return HTMLResponse(_OVERLAY_CLIENT_HTML)

    @api.websocket("/ws/overlay")
    async def overlay_ws(websocket: WebSocket) -> None:
        await websocket.accept()
        jarvis_app = websocket.app.state.jarvis
        hub = jarvis_app.overlay_hub
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()

        def _on_event(event: dict[str, Any]) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, event)

        unsubscribe = hub.subscribe(_on_event)
        try:
            await websocket.send_json(
                {
                    "type": "overlay.snapshot",
                    "marks": [m.model_dump(mode="json") for m in hub.active_marks()],
                }
            )
            while True:
                event = await queue.get()
                await websocket.send_json(event)
        except WebSocketDisconnect:
            pass
        finally:
            unsubscribe()
