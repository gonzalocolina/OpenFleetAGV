"""End-to-end smoke test of a running demo (stdlib only, used by CI against the Docker image).

Checks that the fleet manager is up, all robots connected over MQTT/VDA 5050,
transport orders get assigned and robots actually move, and that the chat
assistant answers.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request


def get(url: str):
    with urllib.request.urlopen(url, timeout=5) as r:
        return json.loads(r.read())


def post(url: str, body: dict):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"content-type": "application/json"})
    with urllib.request.urlopen(req, timeout=150) as r:
        return json.loads(r.read())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--timeout", type=float, default=180)
    ap.add_argument("--robots", type=int, default=6)
    a = ap.parse_args()
    t0 = time.time()
    checks: dict[str, bool] = {"health": False, "robots": False, "assigned": False, "moved": False}
    first_poses: dict[str, tuple[float, float]] = {}
    while time.time() - t0 < a.timeout and not all(checks.values()):
        try:
            h = get(f"{a.url}/api/health")
            checks["health"] = True
            robots = get(f"{a.url}/api/robots")
            checks["robots"] = h["robots"] >= a.robots and len(robots) >= a.robots
            for r in robots:
                p = (r["pose"]["x"], r["pose"]["y"])
                first_poses.setdefault(r["id"], p)
                if abs(p[0] - first_poses[r["id"]][0]) + abs(p[1] - first_poses[r["id"]][1]) > 1.0:
                    checks["moved"] = True
            orders = get(f"{a.url}/api/orders")
            checks["assigned"] = any(o["status"] in ("assigned", "active", "done") for o in orders)
        except Exception as exc:  # server still starting
            print("waiting:", exc)
        print(f"{time.time() - t0:5.0f}s {checks}", flush=True)
        time.sleep(3)
    layout = get(f"{a.url}/api/layout")
    assert len(layout["stations"]) >= 20, "layout incomplete"
    reply = post(f"{a.url}/api/chat", {"message": "¿Qué robot tiene menos batería?"})
    print("chat:", reply.get("provider"), reply.get("reply", "")[:120])
    checks["chat"] = bool(reply.get("reply"))
    log = get(f"{a.url}/api/vda5050/log")
    checks["vda5050"] = any("/order" in m["topic"] for m in log) or any("/state" in m["topic"] for m in log)
    print(json.dumps(checks))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
