"""The fleet manager's HTTP API: endpoints the dashboard uses, error handling, static files."""

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from openfleet.fleet.manager import FleetManager
from openfleet.fleet.server import create_app
from openfleet.vda5050.bus import InProcessBus
from openfleet.world.layout import default_layout


@pytest.fixture
def client(tmp_path):
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<html>dashboard</html>")
    (dist / "favicon.svg").write_text("<svg/>")
    (tmp_path / "secret.txt").write_text("not for the web")
    manager = FleetManager(InProcessBus().client("fleet"), default_layout(), "baseline")
    with TestClient(create_app(manager, static_dir=dist)) as c:
        yield c


def test_health_layout_and_kpis(client):
    assert client.get("/api/health").json()["ok"] is True
    layout = client.get("/api/layout").json()
    assert {"nodes", "edges", "stations"} <= set(layout)
    kpis = client.get("/api/kpis").json()
    assert {"throughputPerHour", "completed", "stuckSeconds", "dispatcher"} <= set(kpis)


def test_bad_requests_are_rejected_with_a_reason(client):
    r = client.post("/api/orders", json={"source": "NOWHERE", "destination": "LINE_1"})
    assert r.status_code == 400 and r.json()["detail"]
    assert client.get("/api/robots/NOPE").status_code == 404
    assert client.put("/api/dispatcher", json={"mode": "random"}).status_code == 400


def test_dispatcher_can_be_switched(client):
    assert client.put("/api/dispatcher", json={"mode": "ai"}).json()["ok"]
    assert client.get("/api/dispatcher").json()["mode"] == "ai"


def test_websocket_snapshot_is_local_only(client):
    with client.websocket_connect("/ws", headers={"origin": "http://127.0.0.1:8000"}) as ws:
        assert "snapshot" in ws.receive_text()
    with client.websocket_connect("/ws", headers={"origin": "http://192.168.1.20:8000"}) as ws:
        assert "snapshot" in ws.receive_text()
    # a page on another site can open ws://127.0.0.1 without CORS; do not send it the snapshot
    with (
        pytest.raises(WebSocketDisconnect) as denied,
        client.websocket_connect("/ws", headers={"origin": "https://evil.example"}),
    ):
        pass
    assert denied.value.code == 1008


def test_dashboard_files_are_served_but_nothing_outside_the_build(client):
    assert client.get("/favicon.svg").text == "<svg/>"
    assert "dashboard" in client.get("/orders").text  # client-side route -> index.html
    # a path that climbs out of the build directory falls back to the dashboard
    r = client.get("/..%2Fsecret.txt")
    assert "not for the web" not in r.text
    r = client.get("/a/../../secret.txt")
    assert "not for the web" not in r.text


def test_speed_and_fault_validation(client):
    assert client.post("/api/sim/speed", json={"factor": 0}).status_code == 422
    assert client.post("/api/sim/speed", json={"factor": -2}).status_code == 422
    res = client.post("/api/sim/speed", json={"factor": 50.0})
    assert res.status_code == 200 and res.json()["factor"] == 20.0
    assert client.post("/api/robots/AMR-01/fault", json={"timeToFailure": -5}).status_code == 422


def test_orders_filter_by_status(client):
    o1 = client.post("/api/orders", json={"source": "DOCK_1", "destination": "LINE_1"}).json()["order"]
    o2 = client.post("/api/orders", json={"source": "DOCK_2", "destination": "LINE_2"}).json()["order"]
    assert client.delete(f"/api/orders/{o1['id']}").json()["ok"]
    pending = client.get("/api/orders", params={"status": "pending"}).json()
    cancelled = client.get("/api/orders", params={"status": "cancelled"}).json()
    assert [o["id"] for o in pending] == [o2["id"]]
    assert [o["id"] for o in cancelled] == [o1["id"]]


def test_robot_view_reports_speed_limit_and_nearest_human(client):
    fm = client.app.state.manager
    rec = fm._robot("AMR-01")
    # inside dock_area speed-limit zone (0.6 m/s)
    rec.pose = (10.0, 2.0, 0.0)
    rec.telemetry = {"safety": {"field": "clear", "protectiveLength": 0.45, "warningLength": 1.85}}
    fm.twin = {"humans": [{"id": "H1", "x": 13.0, "y": 6.0, "theta": 0.0, "kind": "worker"}]}
    view = client.get("/api/robots/AMR-01").json()
    assert view["safety"]["speedLimit"] == 0.6
    assert view["safety"]["nearestHuman"] == 5.0
    assert view["safety"]["protectiveLength"] == 0.45
    assert view["safety"]["warningLength"] == 1.85

    rec.telemetry["safety"]["field"] = "warning"
    assert client.get("/api/robots/AMR-01").json()["safety"]["speedLimit"] == 0.3
    rec.telemetry["safety"]["field"] = "protective"
    assert client.get("/api/robots/AMR-01").json()["safety"]["speedLimit"] == 0.0


def test_robot_view_exposes_lidar_scan_and_unmapped_indices(client):
    fm = client.app.state.manager
    rec = fm._robot("AMR-01")
    rec.perception = {
        "scan": [[1.0, 2.0], [3.5, 4.5]],
        "scanUnmapped": [1],
        "scanPose": {"x": 1.0, "y": 1.0, "theta": 0.5},
        "detections": [],
        "path": [],
    }
    robots = client.get("/api/robots").json()
    amr = next(r for r in robots if r["id"] == "AMR-01")
    assert amr["scan"] == [[1.0, 2.0], [3.5, 4.5]]
    assert amr["scanUnmapped"] == [1]
    assert amr["scanPose"] == {"x": 1.0, "y": 1.0, "theta": 0.5}
    single = client.get("/api/robots/AMR-01").json()
    assert "scan" not in single and "scanUnmapped" not in single and "scanPose" not in single
