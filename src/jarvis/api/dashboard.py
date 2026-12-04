"""FastAPI Web Dashboard (/dashboard), Gemini Live controls, Second Brain, and Observability routes."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse

from jarvis.core.errors import JarvisError

_DASHBOARD_HTML = """<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>JARVIS Cognitive OS — Dashboard</title>
<style>
  :root {
    --bg: #131313; --header: #0e0e0e; --card: rgba(28, 27, 27, 0.96);
    --border: rgba(132, 147, 150, 0.28); --border-bright: rgba(0, 218, 243, 0.62);
    --cyan: #00daf3; --cyan-soft: rgba(0, 218, 243, 0.14);
    --text: #e5e2e1; --muted: rgba(186, 201, 204, 0.82);
    --success: #5cf2c1; --warn: #ffd166; --alert: #ff7b9c;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; background: var(--bg); color: var(--text);
    font-family: "Inter", "Segoe UI", system-ui, sans-serif;
  }
  header {
    display: flex; align-items: center; justify-content: space-between;
    padding: 16px 24px; background: var(--header);
    border-bottom: 1px solid rgba(132, 147, 150, 0.18);
  }
  h1 { margin: 0; font-size: 19px; letter-spacing: 5px; color: var(--cyan); font-weight: 700; }
  .subtitle { font-size: 11px; color: var(--muted); letter-spacing: 1.4px; margin-top: 2px; }
  #banner {
    display: none; margin: 14px 24px 0; padding: 10px 14px; border-radius: 4px;
    border: 1px solid var(--border-bright); background: var(--cyan-soft);
    color: var(--text); font-family: "Consolas", monospace; font-size: 12px;
  }
  #banner.error { border-color: var(--alert); background: rgba(255, 123, 156, 0.14); color: var(--alert); }
  #banner.ok { border-color: var(--success); background: rgba(92, 242, 193, 0.12); color: var(--success); }
  main { padding: 20px 24px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 14px; }
  .card {
    background: var(--card); border: 1px solid var(--border); border-radius: 4px; padding: 14px;
  }
  .card h2 {
    margin: 0 0 10px; font-size: 12px; color: var(--cyan);
    font-family: "Consolas", monospace; text-transform: uppercase; letter-spacing: 1.5px;
  }
  pre {
    margin: 0; padding: 10px; background: #0e0e0e; border: 1px solid rgba(132, 147, 150, 0.16);
    border-radius: 4px; font-family: "Consolas", monospace; font-size: 11.5px;
    color: var(--muted); overflow-x: auto; max-height: 180px;
  }
  .actions { margin-top: 10px; display: flex; flex-wrap: wrap; gap: 8px; }
  button, a.btn {
    padding: 7px 12px; border-radius: 4px; border: 1px solid var(--border-bright);
    background: transparent; color: var(--cyan); cursor: pointer;
    font-family: "Consolas", monospace; font-size: 11.5px; text-decoration: none;
  }
  button:hover, a.btn:hover { background: var(--cyan-soft); }
</style>
</head>
<body>
<header>
  <div>
    <h1>JARVIS</h1>
    <div class="subtitle">COGNITIVE OS · CONTROL HUB</div>
  </div>
  <button id="btn-refresh" type="button">ACTUALIZAR ESTADO</button>
</header>
<div id="banner"></div>
<main>
  <div class="grid">
    <div class="card">
      <h2>Gemini Live (Voz → Nucleo)</h2>
      <pre id="live">Cargando...</pre>
      <div class="actions">
        <button id="btn-live-start" type="button">Iniciar Modo Live</button>
        <button id="btn-live-stop" type="button">Detener</button>
      </div>
    </div>
    <div class="card">
      <h2>Overlay Visual</h2>
      <pre id="overlay">Cargando...</pre>
      <div class="actions">
        <button id="btn-overlay-test" type="button">Probar Anillo</button>
        <button id="btn-overlay-clear" type="button">Limpiar</button>
        <a class="btn" href="/overlay/client" target="_blank">Abrir Overlay Client</a>
      </div>
    </div>
    <div class="card">
      <h2>Gateway Omnicanal</h2>
      <pre id="gateway">Cargando...</pre>
      <div class="actions">
        <button id="btn-pair" type="button">Generar codigo /pair</button>
      </div>
    </div>
    <div class="card">
      <h2>MCP Bidireccional</h2>
      <pre id="mcp">Cargando...</pre>
    </div>
    <div class="card">
      <h2>Plugins y Hooks</h2>
      <pre id="plugins">Cargando...</pre>
    </div>
    <div class="card">
      <h2>Second Brain</h2>
      <pre id="brain">Cargando...</pre>
    </div>
    <div class="card">
      <h2>Observabilidad / Trazas</h2>
      <pre id="traces">Cargando...</pre>
    </div>
  </div>
</main>
<script>
const banner = document.getElementById('banner');
function notify(text, kind = 'ok') {
  banner.textContent = text;
  banner.className = kind;
  banner.style.display = 'block';
}
async function fetchJson(url, id) {
  try {
    const r = await fetch(url);
    const data = await r.json();
    document.getElementById(id).textContent = JSON.stringify(data, null, 2);
  } catch (e) {
    document.getElementById(id).textContent = String(e);
  }
}
function refreshAll() {
  fetchJson('/voice/live/status', 'live');
  fetchJson('/mcp/status', 'mcp');
  fetchJson('/plugins/status', 'plugins');
  fetchJson('/overlay/status', 'overlay');
  fetchJson('/gateway/status', 'gateway');
  fetchJson('/second-brain/status', 'brain');
  fetchJson('/ops/traces', 'traces');
}
document.getElementById('btn-refresh').addEventListener('click', () => {
  refreshAll();
  notify('Estado actualizado.', 'ok');
});
document.getElementById('btn-pair').addEventListener('click', async () => {
  try {
    const r = await fetch('/gateway/pair/code', { method: 'POST' });
    const data = await r.json();
    notify(data.instruction || JSON.stringify(data), r.ok ? 'ok' : 'error');
    refreshAll();
  } catch (e) { notify('Error generando codigo: ' + e, 'error'); }
});
document.getElementById('btn-live-start').addEventListener('click', async () => {
  notify('Conectando con Gemini Live...', 'ok');
  try {
    const r = await fetch('/voice/live/start', { method: 'POST' });
    const data = await r.json();
    if (!r.ok) notify('Gemini Live error: ' + (data.detail || JSON.stringify(data)), 'error');
    else notify('Modo Live activo (' + (data.model || 'gemini') + '). Habla por tu microfono.', 'ok');
    refreshAll();
  } catch (e) { notify('Error iniciando Live: ' + e, 'error'); }
});
document.getElementById('btn-live-stop').addEventListener('click', async () => {
  try {
    await fetch('/voice/live/stop', { method: 'POST' });
    notify('Modo Live detenido.', 'ok');
    refreshAll();
  } catch (e) { notify('Error deteniendo Live: ' + e, 'error'); }
});
document.getElementById('btn-overlay-test').addEventListener('click', async () => {
  try {
    const r = await fetch('/overlay/draw', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        marks: [
          { kind: 'ring', x: 320, y: 220, radius: 36, tone: 'cyan' },
          { kind: 'card', x: 380, y: 190, tone: 'cyan', title: 'JARVIS', text: 'Overlay activo en tiempo real.' }
        ]
      })
    });
    notify(r.ok ? 'Anillo de prueba enviado al Overlay.' : 'Error enviando al Overlay.', r.ok ? 'ok' : 'error');
    refreshAll();
  } catch (e) { notify('Error en overlay: ' + e, 'error'); }
});
document.getElementById('btn-overlay-clear').addEventListener('click', async () => {
  try {
    await fetch('/overlay/clear', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({})
    });
    notify('Overlay limpiado.', 'ok');
    refreshAll();
  } catch (e) { notify('Error limpiando overlay: ' + e, 'error'); }
});
refreshAll();
</script>
</body>
</html>
"""


def install_dashboard_routes(api: FastAPI, get_jarvis: Callable[[Request], Any]) -> None:
    @api.get("/dashboard", response_class=HTMLResponse)
    def dashboard_home() -> HTMLResponse:
        return HTMLResponse(_DASHBOARD_HTML)

    @api.get("/second-brain/status")
    def second_brain_status(request: Request) -> dict[str, Any]:
        service = getattr(get_jarvis(request), "second_brain_service", None)
        if service is None:
            return {"raw_read_only": True, "agents_md_present": False}
        return service.status()

    @api.get("/ops/traces")
    def ops_traces(request: Request) -> dict[str, Any]:
        recorder = getattr(get_jarvis(request), "trace_recorder", None)
        if recorder is None:
            return {"total_tool_calls": 0, "failures_or_blocks": 0, "success_rate_pct": 100.0, "recent": []}
        return recorder.summary()

    @api.get("/voice/live/status")
    def voice_live_status(request: Request) -> dict[str, Any]:
        live = getattr(get_jarvis(request), "gemini_live_service", None)
        if live is None:
            return {"configured": False, "active": False}
        return {"configured": True, **live.status()}

    @api.post("/voice/live/start")
    def voice_live_start(request: Request) -> dict[str, Any]:
        live = getattr(get_jarvis(request), "gemini_live_service", None)
        if live is None:
            raise HTTPException(
                status_code=400,
                detail="Gemini Live no configurado: define GEMINI_API_KEY y JARVIS_GEMINI_LIVE_ENABLED=true",
            )
        try:
            return live.start_conversation()
        except JarvisError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @api.post("/voice/live/stop")
    def voice_live_stop(request: Request) -> dict[str, Any]:
        live = getattr(get_jarvis(request), "gemini_live_service", None)
        if live is None:
            return {"active": False}
        return live.stop_conversation()
