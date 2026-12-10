"""Fleet manager process: MQTT client + control loop thread + FastAPI (REST, WebSocket, dashboard)."""

from __future__ import annotations

import asyncio
import io
import ipaddress
import json
import logging
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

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
    factor: float = Field(gt=0)


class FaultIn(BaseModel):
    component: str = "battery"
    timeToFailure: float = Field(default=240.0, gt=0, le=3600.0)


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


def create_app(manager: FleetManager, static_dir: Path | None = None) -> FastAPI:
    lock = threading.RLock()
    service = FleetService(manager, lock)
    loop = FleetLoop(manager, lock)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        loop.start()
        try:
            yield
        finally:
            loop.running = False
            loop.join(timeout=2.0)

    app = FastAPI(title="OpenFleetAGV fleet manager", version="1.0.0", lifespan=lifespan)
    app.state.service, app.state.manager, app.state.loop = service, manager, loop

    def _ok(res: dict) -> dict:
        if not res.get("ok", False):
            raise HTTPException(400, res.get("error", "error"))
        return res

    @app.get("/api/health")
    def health() -> dict:
        with lock:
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
    def orders(status: str | None = None) -> list[dict]:
        return service.list_orders(status=status)["orders"]

    @app.post("/api/orders")
    def create_order(body: OrderIn) -> dict:
        return _ok(service.create_transport_order(body.source, body.destination, body.priority))

    @app.delete("/api/orders/{oid}")
    def cancel(oid: str) -> dict:
        return _ok(service.cancel_order(oid))

    @app.get("/api/events")
    def events() -> list[dict]:
        with lock:
            return list(manager.events)[::-1]

    @app.get("/api/kpis")
    def kpis() -> dict:
        return service.get_fleet_kpis()["kpis"]

    @app.get("/api/dispatcher")
    def dispatcher() -> dict:
        with lock:
            return {"mode": manager.dispatcher_mode, "available": ["baseline", "ai"]}

    @app.put("/api/dispatcher")
    def set_dispatcher(body: ModeIn) -> dict:
        return _ok(service.set_dispatcher(body.mode))

    @app.post("/api/sim/speed")
    def speed(body: SpeedIn) -> dict:
        return _ok(service.set_sim_speed(body.factor))

    @app.get("/api/vda5050/log")
    def vda_log() -> list[dict]:
        with lock:
            return list(manager.vda_log)[::-1]

    map_cache: dict[str, tuple[int, bytes]] = {}

    @app.get("/api/map.png")
    def map_png() -> Response:
        p = ROOT / "maps" / f"{manager.layout.map_id}.pgm"
        if not p.exists():
            raise HTTPException(404, "map not built yet")
        mtime = p.stat().st_mtime_ns
        cached = map_cache.get(str(p))
        if cached is not None and cached[0] == mtime:
            return Response(cached[1], media_type="image/png")
        from PIL import Image

        buf = io.BytesIO()
        Image.open(p).save(buf, format="PNG")
        data = buf.getvalue()
        map_cache[str(p)] = (mtime, data)
        return Response(data, media_type="image/png")

    @app.websocket("/ws")
    async def ws(socket: WebSocket) -> None:
        # The socket only pushes state, but a page on another site can open it.
        # The HTTP API is not covered by this check; it has no authentication either.
        if not _origin_allowed(socket.headers.get("origin")):
            await socket.close(code=1008)
            return
        await socket.accept()
        try:
            while True:
                with lock:
                    snap = manager.snapshot()
                await socket.send_text(json.dumps(snap, default=float))
                await asyncio.sleep(0.2)
        except (WebSocketDisconnect, RuntimeError):
            return

    static = (static_dir or ROOT / "web" / "dist").resolve()
    if (static / "index.html").exists():
        app.mount("/assets", StaticFiles(directory=static / "assets"), name="assets")

        @app.get("/{path:path}")
        def spa(path: str) -> Response:
            f = (static / path).resolve()
            # only files inside the dashboard build: `..` in the path must not reach the rest of the disk
            if path and f.is_relative_to(static) and f.is_file():
                return FileResponse(f)
            return FileResponse(static / "index.html")
    else:

        @app.get("/")
        def root() -> JSONResponse:
            return JSONResponse({"msg": "dashboard not built: run `npm ci && npm run build` in web/"})

    return app


_PLACEHOLDER: bytes | None = None


# `testserver` is the host Starlette's TestClient uses. A browser cannot choose its Origin.
_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1", "testserver"})


def _origin_allowed(origin: str | None) -> bool:
    """True for non-browser clients, loopback, and IP origins (a LAN dashboard).

    A website at any other name is rejected, so visiting it while the demo is
    running does not hand it the live snapshot. DNS names are rejected on purpose:
    a name that rebinds to 127.0.0.1 would otherwise match the Host header.
    """
    if not origin:
        return True
    host = urlparse(origin).hostname
    if host is None:
        return False
    if host in _LOOPBACK_HOSTS:
        return True
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return False
    return True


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
