"""Fleet manager process: MQTT client + control loop thread + FastAPI (REST, WebSocket, dashboard)."""

from __future__ import annotations

import asyncio
import io
import json
import logging
import threading
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from openfleet.fleet.manager import FleetManager
from openfleet.fleet.service import FleetService

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[3]


class OrderIn(BaseModel):
    source: str
    destination: str
    priority: str = "normal"


class GotoIn(BaseModel):
    station: str


class ModeIn(BaseModel):
    mode: str


class SpeedIn(BaseModel):
    factor: float


class FaultIn(BaseModel):
    component: str = "drive_motor"
    timeToFailure: float = 240.0


class ChatIn(BaseModel):
    message: str
    history: list[dict[str, Any]] | None = None


class FleetLoop(threading.Thread):
    """Ticks the fleet manager on the simulation clock received from the twin."""

    def __init__(self, manager: FleetManager, lock: threading.RLock) -> None:
        super().__init__(daemon=True, name="fleet-loop")
        self.m, self.lock = manager, lock
        self.running = True

    def run(self) -> None:
        t_wall0 = time.monotonic()
        while self.running:
            with self.lock:
                t = float(self.m.twin.get("t", self.m.t)) if self.m.twin else time.monotonic() - t_wall0
                try:
                    self.m.tick(max(t, self.m.t))
                except Exception:
                    log.exception("fleet tick failed")
            time.sleep(max(0.02, 0.1 / max(self.m.sim_speed, 1.0)))


def create_app(
    manager: FleetManager, assistant: Any | None = None, static_dir: Path | None = None
) -> FastAPI:
    lock = threading.RLock()
    service = FleetService(manager, lock)
    loop = FleetLoop(manager, lock)
    app = FastAPI(title="OpenFleetAGV fleet manager", version="0.1.0")
    app.state.service, app.state.manager, app.state.loop = service, manager, loop
    app.state.assistant = assistant

    @app.on_event("startup")
    def _start() -> None:  # noqa: D401
        loop.start()

    @app.on_event("shutdown")
    def _stop() -> None:
        loop.running = False

    def _ok(res: dict) -> dict:
        if not res.get("ok", False):
            raise HTTPException(400, res.get("error", "error"))
        return res

    @app.get("/api/health")
    def health() -> dict:
        return {"ok": True, "t": manager.t, "robots": len(manager.robots)}

    @app.get("/api/layout")
    def layout() -> Response:
        return Response(manager.layout.to_json(), media_type="application/json")

    @app.get("/api/robots")
    def robots() -> list[dict]:
        with lock:
            return [manager.robot_view(r) for r in sorted(manager.robots.values(), key=lambda r: r.serial)]

    @app.get("/api/robots/{rid}")
    def robot(rid: str) -> dict:
        res = service.get_robot(rid)
        if not res["ok"]:
            raise HTTPException(404, res["error"])
        return res["robot"]

    @app.post("/api/robots/{rid}/pause")
    def pause(rid: str) -> dict:
        return _ok(service.pause_robot(rid))

    @app.post("/api/robots/{rid}/resume")
    def resume(rid: str) -> dict:
        return _ok(service.resume_robot(rid))

    @app.post("/api/robots/{rid}/charge")
    def charge(rid: str) -> dict:
        return _ok(service.send_to_charge(rid))

    @app.post("/api/robots/{rid}/goto")
    def goto(rid: str, body: GotoIn) -> dict:
        res = _ok(service.send_robot_to(rid, body.station))
        return {**res, "order": None}

    @app.post("/api/robots/{rid}/fault")
    def fault(rid: str, body: FaultIn) -> dict:
        return _ok(service.inject_fault(rid, body.component, body.timeToFailure))

    @app.get("/api/robots/{rid}/camera.jpg")
    def camera(rid: str) -> Response:
        with lock:
            r = manager.robots.get(rid)
            img = r.camera if r else None
        if img is None:
            return Response(_placeholder_jpeg(), media_type="image/jpeg")
        return Response(img, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/orders")
    def orders() -> list[dict]:
        return service.list_orders()["orders"]

    @app.post("/api/orders")
    def create_order(body: OrderIn) -> dict:
        return _ok(service.create_transport_order(body.source, body.destination, body.priority))

    @app.delete("/api/orders/{oid}")
    def cancel(oid: str) -> dict:
        return _ok(service.cancel_order(oid))

    @app.get("/api/kpis")
    def kpis() -> dict:
        return service.get_fleet_kpis()["kpis"]

    @app.get("/api/dispatcher")
    def dispatcher() -> dict:
        return {"mode": manager.dispatcher_mode, "available": ["baseline", "ai"]}

    @app.put("/api/dispatcher")
    def set_dispatcher(body: ModeIn) -> dict:
        return _ok(service.set_dispatcher(body.mode))

    @app.post("/api/sim/speed")
    def speed(body: SpeedIn) -> dict:
        return service.set_sim_speed(body.factor)

    @app.get("/api/vda5050/log")
    def vda_log() -> list[dict]:
        with lock:
            return list(manager.vda_log)[::-1]

    @app.get("/api/map.png")
    def map_png() -> Response:
        p = ROOT / "maps" / "hall_1.pgm"
        if not p.exists():
            raise HTTPException(404, "map not built yet")
        from PIL import Image

        buf = io.BytesIO()
        Image.open(p).save(buf, format="PNG")
        return Response(buf.getvalue(), media_type="image/png")

    @app.post("/api/chat")
    def chat(body: ChatIn) -> dict:
        a = app.state.assistant
        if a is None:
            from openfleet.llm.agent import FleetAssistant

            a = app.state.assistant = FleetAssistant(_ChatFleet(service))
        return a.chat(body.message, body.history or [])

    @app.websocket("/ws")
    async def ws(socket: WebSocket) -> None:
        await socket.accept()
        try:
            while True:
                with lock:
                    snap = manager.snapshot()
                await socket.send_text(json.dumps(snap, default=float))
                await asyncio.sleep(0.2)
        except (WebSocketDisconnect, RuntimeError):
            return

    static = static_dir or ROOT / "web" / "dist"
    if (static / "index.html").exists():
        app.mount("/assets", StaticFiles(directory=static / "assets"), name="assets")

        @app.get("/{path:path}")
        def spa(path: str) -> Response:
            f = static / path
            if path and f.is_file():
                return FileResponse(f)
            return FileResponse(static / "index.html")
    else:

        @app.get("/")
        def root() -> JSONResponse:
            return JSONResponse({"msg": "dashboard not built: run `npm ci && npm run build` in web/"})

    return app


class _ChatFleet:
    """Adapter marking orders created from chat with origin='chat'."""

    def __init__(self, service: FleetService) -> None:
        self._s = service

    def __getattr__(self, name: str):
        return getattr(self._s, name)

    def create_transport_order(
        self, source: str, destination: str, priority: str = "normal", robot_id: str | None = None
    ) -> dict:
        return self._s.create_transport_order(source, destination, priority, robot_id, origin="chat")


_PLACEHOLDER: bytes | None = None


def _placeholder_jpeg() -> bytes:
    global _PLACEHOLDER
    if _PLACEHOLDER is None:
        import numpy as np
        from PIL import Image, ImageDraw

        img = Image.fromarray(np.full((240, 320, 3), 30, np.uint8))
        ImageDraw.Draw(img).text((92, 112), "camera idle", fill=(160, 160, 160))
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        _PLACEHOLDER = buf.getvalue()
    return _PLACEHOLDER
