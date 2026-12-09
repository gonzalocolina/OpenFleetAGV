"""Hardware bus between the simulator and the onboard software.

Topics under `openfleet/hw/v1/<serial>/`:

* `sample`  sim → robot, retained. One physics step: odometry, velocity, lidar,
  telemetry, failure flag, carried load. The robot ticks once per sample, on the
  simulator clock carried in the message.
* `cmd`     robot → sim. The velocity command applied on the next physics step, stamped
  with the time of the sample it was computed from. The simulated drive stops a
  command that has gone stale (`World.set_cmd`), so an onboard process that falls
  behind brakes its robot instead of driving on old data.
* `rpc`     robot → sim, answered on `rpc/reply/<id>` (MQTT) or by the return
  value of the handler (in-process). Lift, lower, charger contacts, docking
  target, load identification, camera JPEG.

Ground truth never crosses this bus. The camera RPC returns pixels; the renderer
and its labels stay in the simulator.
"""

from __future__ import annotations

import base64
import math
import threading
import time
import uuid
from typing import Any

import numpy as np

from openfleet.common.geometry import Pose2D
from openfleet.common.specs import SPECS
from openfleet.robot.hardware import SimHardware

PREFIX = "openfleet/hw/v1"


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, bool | np.bool_):
        return bool(value)
    if isinstance(value, np.integer | int):
        return int(value)
    if isinstance(value, np.floating | float):
        x = float(value)
        return None if not math.isfinite(x) else x
    if isinstance(value, str) or value is None:
        return value
    return str(value)


class HardwareService:
    """Sim-side end of the hardware bus. One instance serves every robot."""

    def __init__(self, world, bus) -> None:
        self.world = world
        self.bus = bus
        self.lock = threading.Lock()
        self.hw = {rid: SimHardware(world, rid) for rid in world.robots}
        self._scan: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._scan_at: dict[str, float] = {}
        self._cameras: dict[str, Any] = {}
        self.cmd_age_max = 0.0  # oldest command applied since the last twin snapshot (sim s)
        self.bus.subscribe(f"{PREFIX}/+/cmd", self._on_cmd)
        host = getattr(bus, "bus", None)
        if host is not None and hasattr(host, "add_immediate"):
            host.add_immediate(f"{PREFIX}/+/rpc", self._on_rpc)
        else:
            bus.add_immediate(f"{PREFIX}/+/rpc", self._on_rpc)
        self.publish_sensors()

    def apply_commands(self) -> None:
        self.bus.flush()

    def publish_sensors(self) -> None:
        t = float(self.world.t)
        for rid, hw in self.hw.items():
            if rid not in self._scan or t - self._scan_at.get(rid, -1.0) >= 0.1 - 1e-9:
                self._scan[rid] = hw.scan()
                self._scan_at[rid] = t
            angles, ranges = self._scan[rid]
            odom = hw.odom()
            v, w = hw.velocity()
            self.bus.publish(
                f"{PREFIX}/{rid}/sample",
                {
                    "t": t,
                    "x": odom.x,
                    "y": odom.y,
                    "theta": odom.theta,
                    "v": v,
                    "w": w,
                    "angles": angles.tolist(),
                    "ranges": [None if not math.isfinite(float(r)) else float(r) for r in ranges],
                    "telemetry": _plain(hw.telemetry()),
                    "failed": hw.failed(),
                    "load": hw.has_load(),
                },
                retain=True,
            )

    def _on_cmd(self, topic: str, msg: dict) -> None:
        serial = topic.split("/")[3]
        stamp = msg.get("t")
        if stamp is not None:
            self.cmd_age_max = max(self.cmd_age_max, float(self.world.t) - float(stamp))
        self.hw[serial].set_cmd(float(msg["v"]), float(msg["w"]), None if stamp is None else float(stamp))

    def _on_rpc(self, topic: str, msg: dict) -> Any:
        with self.lock:
            result = self._dispatch(topic, msg)
        reply = msg.get("reply")
        if reply:
            self.bus.publish(reply, result)
        return result

    def _dispatch(self, topic: str, msg: dict) -> Any:
        serial = topic.split("/")[3]
        hw = self.hw[serial]
        method = msg.get("method")
        args = msg.get("args") or {}
        if method == "lift":
            ok, detail = hw.lift()
            return [bool(ok), detail]
        if method == "lower":
            ok, detail = hw.lower()
            return [bool(ok), detail]
        if method == "charge":
            return bool(hw.set_charging(bool(args.get("on"))))
        if method == "dock_hint":
            hw.set_docking_target_hint(args.get("loadId"))
            return True
        if method == "load_near":
            return hw.load_near(float(args["x"]), float(args["y"]))
        if method == "capture":
            return self._capture(serial)
        raise ValueError(f"unknown hardware method {method!r}")

    def _capture(self, serial: str) -> dict:
        import cv2

        from openfleet.vision.camera import RobotCamera

        cam = self._cameras.get(serial)
        if cam is None:
            cam = self._cameras[serial] = RobotCamera(self.world, serial)
        image, _gt = cam.capture(ground_truth=False)
        if cam.last_full is not None:  # the whole sensor frame; the robot downsamples it
            image = cam.last_full
        ok, buf = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok:
            return {"error": "encode failed"}
        return {"jpeg": base64.b64encode(buf.tobytes()).decode("ascii")}


class RemoteCamera:
    """Pixels from the simulator. Intrinsics and mount are the robot's own calibration.

    The sensor frame may be larger than `intrinsics` (an integer multiple): `capture`
    downsamples it for perception and keeps the original in `last_full` for display."""

    def __init__(self, hw: RemoteHardware) -> None:
        from openfleet.vision.camera_model import DEFAULT_INTRINSICS, CameraMount

        spec = hw.spec
        self.hw = hw
        self.intrinsics = DEFAULT_INTRINSICS
        self.mount = CameraMount(x=spec.camera_x, height=spec.camera_height)
        self.last_full: np.ndarray | None = None

    def capture(self, ground_truth: bool = False) -> tuple[np.ndarray, None]:
        import cv2

        msg = self.hw._rpc("capture", {})
        if not isinstance(msg, dict) or "jpeg" not in msg:
            raise RuntimeError(f"camera capture failed: {msg}")
        raw = np.frombuffer(base64.b64decode(msg["jpeg"]), np.uint8)
        image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
        if image is None:
            raise RuntimeError("camera JPEG did not decode")
        self.last_full = image
        size = (self.intrinsics.width, self.intrinsics.height)
        if (image.shape[1], image.shape[0]) != size:
            image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
        return image, None


class RemoteHardware:
    """Onboard end of the hardware bus. Same methods as `SimHardware`."""

    def __init__(self, bus, serial: str, kind: str, use_vision: bool = True) -> None:
        self.bus = bus
        self.serial = serial
        self.spec = SPECS[kind]
        self.use_vision = use_vision
        self._queue: list[dict] = []
        self._pose = Pose2D()
        self._vw = (0.0, 0.0)
        self._scan = (np.zeros(0), np.zeros(0))
        self._telemetry: dict = {}
        self._failed = False
        self._load: str | None = None
        self._t = 0.0
        self.applied_t = 0.0
        self.skipped = 0  # samples dropped because a newer one was already waiting
        self._ready = False
        self._camera: RemoteCamera | None = None
        self._pending: dict[str, tuple[threading.Event, dict]] = {}
        self._pending_lock = threading.Lock()
        self.bus.subscribe(f"{PREFIX}/{serial}/sample", self._on_sample)
        if not hasattr(bus, "bus"):  # MQTT client; in-process RPC returns directly
            self.bus.add_immediate(f"{PREFIX}/{serial}/rpc/reply/#", self._on_reply)

    def wait_for_sample(self, timeout: float = 30.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.bus.flush()
            if self._queue:
                self._apply(self._queue.pop(0))
                self.applied_t = self._t
                self._ready = True
                return
            time.sleep(0.01)
        raise TimeoutError(f"{self.serial} received no hardware sample")

    def poll(self) -> float | None:
        """Apply the newest sample, if one has arrived, and drop older ones. Returns its time.

        A sample carries the whole hardware state, so when the onboard software falls behind it
        skips to the present instead of working through a backlog of stale samples.
        """
        self.bus.flush()
        if not self._queue:
            return None
        self.skipped += len(self._queue) - 1
        self._apply(self._queue[-1])
        self._queue.clear()
        return self._t

    def _on_sample(self, topic: str, msg: dict) -> None:
        self._queue.append(msg)

    def _on_reply(self, topic: str, msg: Any) -> None:
        with self._pending_lock:
            pending = self._pending.get(topic)
        if pending is not None:
            pending[1]["msg"] = msg
            pending[0].set()

    def _apply(self, msg: dict) -> None:
        self._t = float(msg["t"])
        self._pose = Pose2D(float(msg["x"]), float(msg["y"]), float(msg["theta"]))
        self._vw = (float(msg["v"]), float(msg["w"]))
        ranges = [np.inf if r is None else float(r) for r in msg["ranges"]]
        self._scan = (np.asarray(msg["angles"], dtype=float), np.asarray(ranges, dtype=float))
        self._telemetry = dict(msg.get("telemetry") or {})
        self._failed = bool(msg.get("failed"))
        self._load = msg.get("load")

    def _require(self) -> None:
        if not self._ready:
            raise RuntimeError(f"{self.serial} has no hardware sample yet")

    def scan(self) -> tuple[np.ndarray, np.ndarray]:
        self._require()
        return self._scan

    def odom(self) -> Pose2D:
        self._require()
        return self._pose

    def velocity(self) -> tuple[float, float]:
        self._require()
        return self._vw

    def telemetry(self) -> dict:
        return dict(self._telemetry)

    def failed(self) -> bool:
        return self._failed

    def camera(self):
        if not self.use_vision:
            return None
        if self._camera is None:
            self._camera = RemoteCamera(self)
        return self._camera

    def set_cmd(self, v: float, w: float) -> None:
        self.bus.publish(f"{PREFIX}/{self.serial}/cmd", {"v": float(v), "w": float(w), "t": self._t})

    def lift(self) -> tuple[bool, str]:
        ok, detail = self._rpc("lift", {})
        return bool(ok), str(detail)

    def lower(self) -> tuple[bool, str]:
        ok, detail = self._rpc("lower", {})
        return bool(ok), str(detail)

    def set_docking_target_hint(self, load_id: str | None) -> None:
        self._rpc("dock_hint", {"loadId": load_id})

    def set_charging(self, on: bool) -> bool:
        return bool(self._rpc("charge", {"on": bool(on)}))

    def has_load(self) -> str | None:
        return self._load

    def load_near(self, x: float, y: float) -> str | None:
        found = self._rpc("load_near", {"x": float(x), "y": float(y)})
        return None if found is None else str(found)

    def _rpc(self, method: str, args: dict, timeout: float = 5.0) -> Any:
        topic = f"{PREFIX}/{self.serial}/rpc"
        body = {"method": method, "args": args}
        direct = getattr(self.bus, "bus", None)
        if direct is not None:
            return self.bus.call(topic, body, timeout)
        reply = f"{PREFIX}/{self.serial}/rpc/reply/{uuid.uuid4().hex}"
        done = threading.Event()
        box: dict[str, Any] = {}
        with self._pending_lock:
            self._pending[reply] = (done, box)
        try:
            self.bus.publish(topic, {**body, "reply": reply})
            if not done.wait(timeout):
                raise TimeoutError(f"{self.serial} hardware {method}")
            return box["msg"]
        finally:
            with self._pending_lock:
                self._pending.pop(reply, None)
