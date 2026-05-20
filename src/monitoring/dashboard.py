"""
Real-time web dashboard for the SwarmAgent orchestrator.

Built on *aiohttp*, the dashboard exposes:
* An HTML single-page application with auto-refreshing status panels.
* A JSON REST API for polling agent status, task progress, and metrics.
* WebSocket endpoints that push live updates to connected browsers.

Usage::

    from monitoring.dashboard import Dashboard
    from monitoring.metrics import REGISTRY

    dashboard = Dashboard(registry=REGISTRY, host="0.0.0.0", port=8080)
    await dashboard.start()        # non-blocking
    ...
    await dashboard.stop()
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

from aiohttp import WSMsgType, web

from .metrics import CollectorRegistry, REGISTRY

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Data model helpers
# ---------------------------------------------------------------------------

@dataclass
class AgentStatus:
    """Snapshot of a single agent's state."""
    agent_id: str
    role: str = "worker"
    status: str = "idle"             # idle | busy | error | offline
    current_task: Optional[str] = None
    tasks_completed: int = 0
    uptime_seconds: float = 0.0
    last_heartbeat: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "role": self.role,
            "status": self.status,
            "current_task": self.current_task,
            "tasks_completed": self.tasks_completed,
            "uptime_seconds": self.uptime_seconds,
            "last_heartbeat": self.last_heartbeat,
        }


@dataclass
class TaskProgress:
    """Tracks lifecycle of a single task."""
    task_id: str
    agent_id: str = ""
    description: str = ""
    status: str = "pending"          # pending | running | completed | failed
    progress: float = 0.0            # 0.0 – 1.0
    created_at: float = field(default_factory=time.time)
    completed_at: Optional[float] = None
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_id": self.task_id,
            "agent_id": self.agent_id,
            "description": self.description,
            "status": self.status,
            "progress": self.progress,
            "created_at": self.created_at,
            "completed_at": self.completed_at,
            "error": self.error,
        }


# ---------------------------------------------------------------------------
# Dashboard application
# ---------------------------------------------------------------------------

class Dashboard:
    """Full-featured monitoring dashboard served via *aiohttp*.

    Args:
        registry: :class:`CollectorRegistry` to query for Prometheus metrics.
        host: Bind address.
        port: Bind port.
    """

    def __init__(
        self,
        registry: Optional[CollectorRegistry] = None,
        host: str = "0.0.0.0",
        port: int = 8080,
    ) -> None:
        self._registry = registry or REGISTRY
        self._host = host
        self._port = port
        self._app = web.Application()
        self._runner: Optional[web.AppRunner] = None
        self._site: Optional[web.TCPSite] = None

        # In-memory state (thread-safe via asyncio lock)
        self._agents: Dict[str, AgentStatus] = {}
        self._tasks: Dict[str, TaskProgress] = {}
        self._ws_clients: Set[web.WebSocketResponse] = set()
        self._lock = asyncio.Lock()

        self._start_time = time.time()
        self._setup_routes()

    # ------------------------------------------------------------------
    # Route configuration
    # ------------------------------------------------------------------

    def _setup_routes(self) -> None:
        self._app.router.add_get("/", self._handle_index)
        self._app.router.add_get("/api/status", self._handle_status)
        self._app.router.add_get("/api/agents", self._handle_agents)
        self._app.router.add_get("/api/tasks", self._handle_tasks)
        self._app.router.add_get("/metrics", self._handle_metrics)
        self._app.router.add_get("/ws", self._handle_ws)
        self._app.router.add_post("/api/agents", self._handle_register_agent)
        self._app.router.add_post("/api/tasks", self._handle_submit_task)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def start(self) -> None:
        """Start the HTTP server (non-blocking)."""
        self._runner = web.AppRunner(self._app)
        await self._runner.setup()
        self._site = web.TCPSite(self._runner, self._host, self._port)
        await self._site.start()
        logger.info("Dashboard running at http://%s:%s", self._host, self._port)

    async def stop(self) -> None:
        """Gracefully shut down the server and close WebSockets."""
        for ws in list(self._ws_clients):
            await ws.close()
        self._ws_clients.clear()
        if self._site:
            await self._site.stop()
        if self._runner:
            await self._runner.cleanup()
        logger.info("Dashboard stopped")

    # ------------------------------------------------------------------
    # Public state-mutation API (called by the orchestrator)
    # ------------------------------------------------------------------

    async def update_agent(self, status: AgentStatus) -> None:
        """Register or update an agent's status and broadcast the change."""
        async with self._lock:
            self._agents[status.agent_id] = status
        await self._broadcast({"type": "agent_update", "data": status.to_dict()})

    async def update_task(self, progress: TaskProgress) -> None:
        """Update task progress and broadcast."""
        async with self._lock:
            self._tasks[progress.task_id] = progress
        await self._broadcast({"type": "task_update", "data": progress.to_dict()})

    async def remove_agent(self, agent_id: str) -> None:
        """Remove an agent and broadcast."""
        async with self._lock:
            self._agents.pop(agent_id, None)
        await self._broadcast({"type": "agent_removed", "data": {"agent_id": agent_id}})

    # ------------------------------------------------------------------
    # HTTP handlers
    # ------------------------------------------------------------------

    async def _handle_index(self, request: web.Request) -> web.Response:
        """Serve the single-page dashboard."""
        return web.Response(text=_DASHBOARD_HTML, content_type="text/html")

    async def _handle_status(self, request: web.Request) -> web.Response:
        """Aggregate system status."""
        async with self._lock:
            agents = [a.to_dict() for a in self._agents.values()]
            tasks = [t.to_dict() for t in self._tasks.values()]
        payload = {
            "uptime": time.time() - self._start_time,
            "agents": agents,
            "tasks": tasks,
            "ws_clients": len(self._ws_clients),
        }
        return web.json_response(payload)

    async def _handle_agents(self, request: web.Request) -> web.Response:
        async with self._lock:
            data = [a.to_dict() for a in self._agents.values()]
        return web.json_response(data)

    async def _handle_tasks(self, request: web.Request) -> web.Response:
        async with self._lock:
            data = [t.to_dict() for t in self._tasks.values()]
        return web.json_response(data)

    async def _handle_metrics(self, request: web.Request) -> web.Response:
        """Prometheus-compatible metrics endpoint."""
        body = self._registry.export_prometheus()
        return web.Response(
            text=body,
            content_type="text/plain; version=0.0.4; charset=utf-8",
        )

    async def _handle_register_agent(self, request: web.Request) -> web.Response:
        body = await request.json()
        status = AgentStatus(
            agent_id=body["agent_id"],
            role=body.get("role", "worker"),
            status=body.get("status", "idle"),
        )
        await self.update_agent(status)
        return web.json_response(status.to_dict(), status=201)

    async def _handle_submit_task(self, request: web.Request) -> web.Response:
        body = await request.json()
        progress = TaskProgress(
            task_id=body["task_id"],
            agent_id=body.get("agent_id", ""),
            description=body.get("description", ""),
            status=body.get("status", "pending"),
        )
        await self.update_task(progress)
        return web.json_response(progress.to_dict(), status=201)

    # ------------------------------------------------------------------
    # WebSocket
    # ------------------------------------------------------------------

    async def _handle_ws(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse(heartbeat=30.0)
        await ws.prepare(request)
        self._ws_clients.add(ws)
        logger.info("WS client connected (%d total)", len(self._ws_clients))

        # Send initial state snapshot
        async with self._lock:
            snapshot = {
                "type": "snapshot",
                "data": {
                    "agents": [a.to_dict() for a in self._agents.values()],
                    "tasks": [t.to_dict() for t in self._tasks.values()],
                },
            }
        await ws.send_json(snapshot)

        try:
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    # Echo back or handle ping/pong commands
                    try:
                        cmd = json.loads(msg.data)
                        if cmd.get("type") == "ping":
                            await ws.send_json({"type": "pong", "ts": time.time()})
                    except json.JSONDecodeError:
                        pass
                elif msg.type in (WSMsgType.ERROR, WSMsgType.CLOSE):
                    break
        finally:
            self._ws_clients.discard(ws)
            logger.info("WS client disconnected (%d remaining)", len(self._ws_clients))
        return ws

    async def _broadcast(self, message: Dict[str, Any]) -> None:
        """Send *message* to every connected WebSocket client."""
        if not self._ws_clients:
            return
        payload = json.dumps(message)
        stale: List[web.WebSocketResponse] = []
        for ws in self._ws_clients:
            try:
                await ws.send_str(payload)
            except (ConnectionResetError, RuntimeError):
                stale.append(ws)
        for ws in stale:
            self._ws_clients.discard(ws)


# ---------------------------------------------------------------------------
# Embedded HTML dashboard (single-page)
# ---------------------------------------------------------------------------

_DASHBOARD_HTML: str = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>SwarmAgent Dashboard</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: 'Segoe UI', system-ui, sans-serif; background: #0f1117; color: #e0e0e0; }
  header { background: #1a1d27; padding: 12px 24px; display: flex; align-items: center; gap: 12px; border-bottom: 1px solid #2a2d37; }
  header h1 { font-size: 1.2rem; color: #6ee7b7; }
  header .status { margin-left: auto; font-size: 0.85rem; color: #888; }
  header .status .dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: #6ee7b7; margin-right: 4px; vertical-align: middle; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; padding: 20px; max-width: 1400px; margin: 0 auto; }
  .card { background: #1a1d27; border-radius: 8px; padding: 16px; border: 1px solid #2a2d37; }
  .card h2 { font-size: 1rem; color: #93c5fd; margin-bottom: 12px; }
  table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
  th { text-align: left; color: #888; padding: 6px 8px; border-bottom: 1px solid #2a2d37; }
  td { padding: 6px 8px; border-bottom: 1px solid #1f222d; }
  .badge { display: inline-block; padding: 2px 8px; border-radius: 4px; font-size: 0.75rem; font-weight: 600; }
  .badge-idle { background: #334155; color: #94a3b8; }
  .badge-busy { background: #164e63; color: #22d3ee; }
  .badge-error { background: #450a0a; color: #fca5a5; }
  .badge-completed { background: #064e3b; color: #6ee7b7; }
  .badge-pending { background: #422006; color: #fcd34d; }
  .badge-running { background: #1e3a5f; color: #60a5fa; }
  .badge-failed { background: #450a0a; color: #fca5a5; }
  .badge-offline { background: #1f2937; color: #6b7280; }
  .progress-bar { width: 100%; height: 6px; background: #2a2d37; border-radius: 3px; overflow: hidden; }
  .progress-bar .fill { height: 100%; background: #6ee7b7; transition: width 0.3s; }
  .metrics { white-space: pre-wrap; font-family: 'Fira Code', monospace; font-size: 0.8rem; max-height: 300px; overflow-y: auto; color: #a5b4fc; }
  @media (max-width: 768px) { .grid { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<header>
  <h1>&#x1F41B; SwarmAgent Dashboard</h1>
  <div class="status"><span class="dot" id="wsDot"></span><span id="wsLabel">Connecting…</span></div>
</header>
<div class="grid">
  <div class="card">
    <h2>&#x1F916; Agents</h2>
    <table><thead><tr><th>ID</th><th>Role</th><th>Status</th><th>Task</th><th>Done</th></tr></thead><tbody id="agentsBody"></tbody></table>
  </div>
  <div class="card">
    <h2>&#x2699;&#xFE0F; Tasks</h2>
    <table><thead><tr><th>ID</th><th>Agent</th><th>Status</th><th>Progress</th></tr></thead><tbody id="tasksBody"></tbody></table>
  </div>
  <div class="card" style="grid-column: span 2;">
    <h2>&#x1F4CA; Prometheus Metrics</h2>
    <div class="metrics" id="metricsBox">Loading…</div>
  </div>
</div>
<script>
(function() {
  const agentsBody = document.getElementById('agentsBody');
  const tasksBody = document.getElementById('tasksBody');
  const metricsBox = document.getElementById('metricsBox');
  const wsDot = document.getElementById('wsDot');
  const wsLabel = document.getElementById('wsLabel');

  let agents = {}, tasks = {};

  function render() {
    agentsBody.innerHTML = Object.values(agents).map(a =>
      `<tr><td>${a.agent_id}</td><td>${a.role}</td><td><span class="badge badge-${a.status}">${a.status}</span></td><td>${a.current_task || '—'}</td><td>${a.tasks_completed}</td></tr>`
    ).join('');
    tasksBody.innerHTML = Object.values(tasks).map(t =>
      `<tr><td>${t.task_id}</td><td>${t.agent_id || '—'}</td><td><span class="badge badge-${t.status}">${t.status}</span></td><td><div class="progress-bar"><div class="fill" style="width:${(t.progress*100).toFixed(1)}%"></div></div></td></tr>`
    ).join('');
  }

  function refreshMetrics() {
    fetch('/metrics').then(r => r.text()).then(t => { metricsBox.textContent = t; }).catch(() => {});
  }

  function connect() {
    const proto = location.protocol === 'https:' ? 'wss' : 'ws';
    const ws = new WebSocket(`${proto}://${location.host}/ws`);
    ws.onopen = () => { wsDot.style.background = '#6ee7b7'; wsLabel.textContent = 'Connected'; };
    ws.onclose = () => { wsDot.style.background = '#f87171'; wsLabel.textContent = 'Disconnected – reconnecting…'; setTimeout(connect, 2000); };
    ws.onmessage = (e) => {
      const msg = JSON.parse(e.data);
      if (msg.type === 'snapshot') {
        agents = {}; msg.data.agents.forEach(a => agents[a.agent_id] = a);
        tasks = {}; msg.data.tasks.forEach(t => tasks[t.task_id] = t);
      } else if (msg.type === 'agent_update') {
        agents[msg.data.agent_id] = msg.data;
      } else if (msg.type === 'agent_removed') {
        delete agents[msg.data.agent_id];
      } else if (msg.type === 'task_update') {
        tasks[msg.data.task_id] = msg.data;
      }
      render();
    };
  }

  connect();
  refreshMetrics();
  setInterval(refreshMetrics, 5000);
  render();
})();
</script>
</body>
</html>"""
