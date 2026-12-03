"""The fleet manager's HTTP API: endpoints the dashboard uses, error handling, static files."""

import pytest
from fastapi.testclient import TestClient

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


def test_dashboard_files_are_served_but_nothing_outside_the_build(client):
    assert client.get("/favicon.svg").text == "<svg/>"
    assert "dashboard" in client.get("/orders").text  # client-side route -> index.html
    # a path that climbs out of the build directory falls back to the dashboard
    r = client.get("/..%2Fsecret.txt")
    assert "not for the web" not in r.text
    r = client.get("/a/../../secret.txt")
    assert "not for the web" not in r.text
