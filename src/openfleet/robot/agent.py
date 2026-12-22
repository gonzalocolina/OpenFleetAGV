"""Onboard software of one AMR: VDA 5050 v3 client + localisation + navigation +
safety + vision-guided docking.

Everything the robot knows comes from its hardware interface (lidar, odometry,
camera, lift and charger contacts) and from VDA 5050 messages. It publishes
`state`, `visualization`, `connection`, `factsheet` (standard) and three
documented extension topics under `openfleet/v1/<serial>/...` (telemetry,
perception, camera) that VDA 5050 does not cover.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from openfleet.common.geometry import Pose2D, wrap_angle
from openfleet.robot.docking import DockingController, DockingTask
from openfleet.robot.localization import make_localizer
from openfleet.robot.navigation import PathFollower
from openfleet.robot.safety import SafetyScanner
from openfleet.vda5050 import messages as vda

log = logging.getLogger(__name__)

EXT = "openfleet/v1"


def _display_frame(cam, img: np.ndarray) -> np.ndarray:
    """The full sensor frame for the dashboard when the camera has one, else `img`."""
    full = getattr(cam, "last_full", None)
    return img if full is None else full


@dataclass
class ActionState:
    action: dict
    node_seq: int | None  # None for instant actions
    status: str = "WAITING"
    result: str = ""

    def to_vda(self) -> dict:
        d = {
            "actionId": self.action["actionId"],
            "actionType": self.action["actionType"],
            "actionStatus": self.status,
        }
        if self.result:
            d["actionResult"] = self.result
        return d


@dataclass
class OrderExec:
    order_id: str
    update_id: int
    nodes: list[dict]
    edges: list[dict]
    next_idx: int = 0  # index in nodes of the next node to traverse
    actions: list[ActionState] = field(default_factory=list)

    def released_until(self) -> int:
        idx = -1
        for i, n in enumerate(self.nodes):
            if n["released"]:
                idx = i
        return idx


class RobotAgent:
    STATE_PERIOD = 1.0
    VIS_PERIOD = 0.2
    SCAN_PERIOD = 0.1
    PERCEPTION_PERIOD = 0.5
    CAMERA_PATROL_PERIOD = 1.0

    def __init__(
        self,
        serial: str,
        hw,
        bus,
        layout,
        initial_node: str,
        perception=None,
        seed: int = 0,
        use_vision: bool = True,
        publish_camera: bool = True,
        use_lidar_docking: bool = True,
    ) -> None:
        self.serial, self.hw, self.bus, self.layout = serial, hw, bus, layout
        self.spec = hw.spec
        self.header = vda.HeaderFactory(serial)
        self.perception = perception
        self.use_vision = use_vision
        self.use_lidar_docking = use_lidar_docking
        self.publish_camera = publish_camera
        x, y = layout.graph.nodes[initial_node]
        self.pose = Pose2D(x, y, hw.odom().theta)
        self.localizer = make_localizer(self.pose, seed=seed, map_name=layout.map_id)
        self._loc_pose = self.pose
        self._loc_odom = hw.odom()
        self.loc_conf = 1.0
        self.last_node_id = initial_node
        self.last_node_seq = 0
        self.order: OrderExec | None = None
        self.instant_states: list[ActionState] = []
        self.errors: list[dict] = []
        self.info: list[dict] = []
        self.paused = False
        self.follower = PathFollower(self.spec.length, self.spec.width)
        self.safety = SafetyScanner(self.spec.length, self.spec.width)
        self.docker = DockingController(self.spec)
        self.docking: DockingTask | None = None
        self.docking_action: ActionState | None = None
        self.docked_from: Pose2D | None = None  # odom pose of the node we docked from (to back out)
        self.charging = False
        self._pending_node_actions: int | None = None
        self._blocked_since: float | None = None
        self.mode = "IDLE"
        self._path_key: tuple | None = None
        self._t_state = self._t_vis = self._t_scan = self._t_perc = self._t_cam = self._t_tel = -1e9
        self._scan_pts = np.zeros((0, 2))
        self._unmapped: np.ndarray | None = None
        self._scan_map = np.zeros((0, 2))
        self._scan_map_unmapped: list[int] = []
        self._scan_pose: Pose2D | None = None
        self.detections: list[dict] = []
        self.person_ahead_until = -1.0
        self.last_image = None
        self._dirty = True
        self.t = 0.0
        self.dock_log: list[dict] = []
        self._distance_since_node = 0.0
        self._last_xy = (x, y)
        p = f"{vda.INTERFACE}/{vda.MAJOR}/{vda.MANUFACTURER}/{serial}"
        bus.subscribe(f"{p}/order", self._on_order)
        bus.subscribe(f"{p}/instantActions", self._on_instant)
        self._announce()
        if hasattr(bus, "on_connect"):
            # after a reconnection the broker has published our last will (CONNECTION_BROKEN)
            bus.on_connect(self._announce)

    def _announce(self) -> None:
        """Connection ONLINE, factsheet, and a fresh state at the next tick."""
        self.bus.publish(
            vda.topic(self.serial, "connection"),
            vda.connection(self.header("connection"), "ONLINE"),
            retain=True,
        )
        self.bus.publish(vda.topic(self.serial, "factsheet"), self.factsheet(), retain=True)
        self._t_state = -1e9

    # ================================================================ messaging
    def _on_order(self, topic: str, msg: dict) -> None:
        errs = vda.validate("order", msg)
        if errs:
            self._error("validationError", f"order rejected: {errs[0]}", "WARNING")
            return
        oid, uid = msg["orderId"], msg["orderUpdateId"]
        if self.order and oid == self.order.order_id:
            if uid <= self.order.update_id:
                return  # duplicate / outdated update: ignore (spec: discard)
            # an update continues the base: it must start on a released node we have not passed yet
            # (normally the last base node). If an earlier update was lost, it starts further on and
            # would leave unreleased nodes in the middle of the route: reject it, so the state keeps
            # the old orderUpdateId and the fleet manager re-sends from where we are.
            stitch = min(n["sequenceId"] for n in msg["nodes"])
            base_end = max((n["sequenceId"] for n in self.order.nodes if n["released"]), default=0)
            if not self.last_node_seq <= stitch <= base_end:
                self._error(
                    "orderUpdateError",
                    f"order update {uid} starts at sequence {stitch}, base ends at {base_end}",
                    "WARNING",
                )
                return
            self.errors = [e for e in self.errors if e["errorType"] != "orderUpdateError"]
            self._apply_update(msg)
            return
        if self.order and self._order_active():
            self._error(
                "orderError", f"order {oid} rejected: order {self.order.order_id} still active", "WARNING"
            )
            return
        first = msg["nodes"][0]
        fx, fy = first["nodePosition"]["x"], first["nodePosition"]["y"]
        if first["nodeId"] != self.last_node_id and math.hypot(fx - self.pose.x, fy - self.pose.y) > 1.0:
            self._error(
                "noRouteError",
                f"order {oid}: first node {first['nodeId']} is not the current position",
                "WARNING",
            )
            return
        self.errors = [e for e in self.errors if e["errorLevel"] == "FATAL"]
        nodes = sorted(msg["nodes"], key=lambda n: n["sequenceId"])
        edges = sorted(msg["edges"], key=lambda e: e["sequenceId"])
        self.order = OrderExec(oid, uid, nodes, edges)
        for n in nodes:
            for a in n["actions"]:
                self.order.actions.append(ActionState(a, n["sequenceId"]))
        # the first node is reached by definition (it is where we are); its actions start next tick
        self._traverse_node(0)
        self._pending_node_actions = 0 if nodes[0]["actions"] else None
        self._path_key = None
        self._dirty = True

    def _apply_update(self, msg: dict) -> None:
        o = self.order
        assert o is not None
        new_nodes = sorted(msg["nodes"], key=lambda n: n["sequenceId"])
        stitch_seq = new_nodes[0]["sequenceId"]
        # keep traversed/base nodes up to the stitching node, replace the rest
        keep = [n for n in o.nodes if n["sequenceId"] < stitch_seq]
        o.nodes = keep + new_nodes
        keep_e = [e for e in o.edges if e["sequenceId"] < stitch_seq]
        o.edges = keep_e + sorted(msg["edges"], key=lambda e: e["sequenceId"])
        known = {a.action["actionId"]: a for a in o.actions}
        for n in new_nodes:
            for a in n["actions"]:
                if a["actionId"] not in known:
                    o.actions.append(ActionState(a, n["sequenceId"]))
                elif known[a["actionId"]].status == "WAITING":
                    known[a["actionId"]].node_seq = n["sequenceId"]  # node moved by a re-route
        o.update_id = msg["orderUpdateId"]
        self._path_key = None
        self._dirty = True

    def _on_instant(self, topic: str, msg: dict) -> None:
        if vda.validate("instantActions", msg):
            return
        for a in msg["actions"]:
            st = ActionState(a, None, "RUNNING")
            self.instant_states.append(st)
            self.instant_states = self.instant_states[-20:]
            typ, params = a["actionType"], vda.action_params(a)
            if typ == "startPause":
                self.paused = True
                st.status = "FINISHED"
            elif typ == "stopPause":
                self.paused = False
                st.status = "FINISHED"
            elif typ == "cancelOrder":
                self._cancel_order()
                st.status = "FINISHED"
            elif typ == "stopCharging":
                self.hw.set_charging(False)
                self.charging = False
                st.status = "FINISHED"
            elif typ == "initPosition":
                p = Pose2D(float(params["x"]), float(params["y"]), float(params.get("theta", 0.0)))
                self._reset_localization(p)
                self.last_node_id = params.get("lastNodeId", self.last_node_id)
                st.status = "FINISHED"
            elif typ == "stateRequest":
                self._t_state = -1e9
                st.status = "FINISHED"
            elif typ == "factsheetRequest":
                self.bus.publish(vda.topic(self.serial, "factsheet"), self.factsheet(), retain=True)
                st.status = "FINISHED"
            elif typ == "clearErrors":
                self.errors = [e for e in self.errors if e["errorLevel"] == "FATAL"]
                st.status = "FINISHED"
            else:
                st.status = "FAILED"
                st.result = "unsupported instant action"
            self._dirty = True

    def _cancel_order(self) -> None:
        if self.order:
            for a in self.order.actions:
                if a.status not in ("FINISHED", "FAILED"):
                    a.status = "FAILED"
                    a.result = "cancelled"
            # keep orderId but drop remaining nodes (spec: state shows no node/edge states)
            self.order.nodes = self.order.nodes[: self.order.next_idx]
            self.order.edges = [e for e in self.order.edges if e["sequenceId"] < self.last_node_seq]
        if self.docking and self.docking.phase not in ("RETREAT", "DONE"):
            self.hw.set_docking_target_hint(None)
            self.docking = None
        self.follower.set_path([], None)
        self.hw.set_cmd(0.0, 0.0)

    def _error(self, etype: str, desc: str, level: str = "WARNING") -> None:
        self.errors.append({"errorType": etype, "errorLevel": level, "errorDescription": desc})
        self.errors = self.errors[-5:]
        self._dirty = True
        log.info("%s %s: %s", self.serial, etype, desc)

    # ================================================================ helpers
    def _order_active(self) -> bool:
        o = self.order
        if o is None:
            return False
        if o.next_idx < len(o.nodes):
            return True
        return any(a.status in ("WAITING", "INITIALIZING", "RUNNING", "PAUSED") for a in o.actions)

    def _traverse_node(self, idx: int) -> None:
        o = self.order
        assert o is not None
        n = o.nodes[idx]
        self.last_node_id, self.last_node_seq = n["nodeId"], n["sequenceId"]
        o.next_idx = idx + 1
        self._distance_since_node = 0.0
        self._dirty = True

    def _reset_localization(self, pose: Pose2D) -> None:
        self.localizer = make_localizer(pose, map_name=self.layout.map_id)
        self.pose = self._loc_pose = pose
        self._loc_odom = self.hw.odom()

    # ================================================================ main loop
    def tick(self, t: float, dt: float) -> None:
        self.t = t
        self.bus.flush()
        odom = self.hw.odom()
        self._localize(t, odom)
        v_now, w_now = self.hw.velocity()
        tx, ty = self._last_xy
        self._distance_since_node += math.hypot(self.pose.x - tx, self.pose.y - ty)
        self._last_xy = (self.pose.x, self.pose.y)

        v = w = 0.0
        if self.mode == "ERROR" and not self.hw.failed():
            # hardware repaired: clear the failure and come back on line
            self.errors = [e for e in self.errors if e["errorType"] != "hardwareFailure"]
            self.mode = "IDLE"
            self._dirty = True
        if self.hw.failed():
            if self.mode != "ERROR":
                comp = self.hw.telemetry().get("failed_component", "unknown")
                self._error("hardwareFailure", f"{comp} failure", "FATAL")
                self._cancel_order()
            self.mode = "ERROR"
        elif self.paused:
            self.mode = "PAUSED"
        elif self.docking is not None:
            v, w = self._run_docking(t, odom)
        elif self._pending_node_actions is not None and self.docked_from is None:
            idx, self._pending_node_actions = self._pending_node_actions, None
            self._start_node_actions(idx, odom)
        elif self.docked_from is not None and self._needs_motion():
            v, w = self._back_out(odom)
        elif self.order and self.order.next_idx < len(self.order.nodes):
            v, w = self._run_order(t, odom, v_now)
        else:
            self.mode = "CHARGING" if self.charging else "IDLE"
        # safety scanner has the last word
        if self.docking is not None and self.docking.target_odom is not None:
            self.safety.mute = self._mute_fn(odom)
        else:
            self.safety.mute = None
        # a carried pallet sticks out 0.3 m ahead of the forks: fields and obstacle checks grow with it
        extra = (
            (self.spec.load_offset + 0.6 - self.spec.length / 2)
            if (self.hw.has_load() and self.spec.kind == "pallet")
            else 0.0
        )
        self.safety.front_extra = max(extra, 0.0)
        self.follower.length = self.spec.length + 2 * self.safety.front_extra
        person = t < self.person_ahead_until
        v, w = self.safety.apply(t, self._scan_pts, v, w, v_now, person, self._unmapped)
        self.hw.set_cmd(v, w)
        self._perceive(t, odom)
        self._publish(t)

    def _needs_motion(self) -> bool:
        o = self.order
        return bool(o and o.next_idx < len(o.nodes) and o.nodes[o.next_idx]["released"])

    # ---------------------------------------------------------------- localisation
    def _localize(self, t: float, odom: Pose2D) -> None:
        if t - self._t_scan >= self.SCAN_PERIOD:
            self._t_scan = t
            angles, ranges = self.hw.scan()
            ok = np.isfinite(ranges)
            pts = np.stack([ranges[ok] * np.cos(angles[ok]), ranges[ok] * np.sin(angles[ok])], axis=1)
            self._scan_pts = pts
            self._unmapped = self._unmapped_mask(pts)
            if self.docking is None:
                # docking runs on odometry: a load right in front of the lidar occludes most of the map
                pose, _cov, conf = self.localizer.update(odom, angles, ranges, t)
                self._loc_pose, self._loc_odom, self.loc_conf = pose, odom, float(conf)
            pose = self._loc_pose.compose(odom.relative_to(self._loc_odom))
            self._scan_pose = pose
            if len(pts):
                step = max(1, len(pts) // 90)
                self._scan_map = pose.transform_points(pts[::step])
                if self._unmapped is not None and len(self._unmapped) == len(pts):
                    self._scan_map_unmapped = [int(i) for i in np.flatnonzero(self._unmapped[::step])]
                else:
                    self._scan_map_unmapped = []
            else:
                self._scan_map = pts
                self._scan_map_unmapped = []
        # dead-reckon between lidar updates
        self.pose = self._loc_pose.compose(odom.relative_to(self._loc_odom))

    def _unmapped_mask(self, pts: np.ndarray) -> np.ndarray | None:
        """True for lidar points farther than 15 cm from any obstacle of the commissioning map."""
        try:
            from openfleet.robot.localization import load_shared_map

            grid = load_shared_map(self.layout.map_id)
        except Exception:
            return None
        dist = grid.cache.get("static_dist_m")
        if dist is None:
            import cv2

            free = (~grid.occupied).astype(np.uint8)
            dist = cv2.distanceTransform(free, cv2.DIST_L2, 3) * grid.resolution
            grid.cache["static_dist_m"] = dist
        if len(pts) == 0:
            return np.zeros(0, bool)
        rows, cols = grid.world_to_cell(self.pose.transform_points(pts))
        inside = (rows >= 0) & (rows < dist.shape[0]) & (cols >= 0) & (cols < dist.shape[1])
        out = np.ones(len(pts), bool)
        out[inside] = dist[rows[inside], cols[inside]] > 0.15
        return out

    # ---------------------------------------------------------------- order execution
    def _stop_index(self) -> int:
        """Index of the next node where the robot must stop (actions, or end of base)."""
        o = self.order
        assert o is not None
        last_rel = o.released_until()
        for i in range(o.next_idx, last_rel + 1):
            if o.nodes[i]["actions"] or i == last_rel:
                return i
        return last_rel

    def _edge_speed(self, node_seq: int) -> float:
        o = self.order
        vmax = self.spec.max_speed_loaded if self.hw.has_load() else self.spec.max_speed
        if o:
            for e in o.edges:
                if e["sequenceId"] == node_seq - 1 and "maximumSpeed" in e:
                    vmax = min(vmax, e["maximumSpeed"])
        return vmax

    def _run_order(self, t: float, odom: Pose2D, v_now: float) -> tuple[float, float]:
        o = self.order
        assert o is not None
        if not o.nodes[o.next_idx]["released"]:
            self.mode = "WAITING"  # end of base reached, waiting for the fleet to release more
            return 0.0, 0.0
        if self.charging:
            self.hw.set_charging(False)
            self.charging = False
        stop = self._stop_index()
        key = (o.order_id, o.update_id, o.next_idx, stop)
        if key != self._path_key:
            pts = [(self.pose.x, self.pose.y)] + [
                (n["nodePosition"]["x"], n["nodePosition"]["y"]) for n in o.nodes[o.next_idx : stop + 1]
            ]
            theta = o.nodes[stop]["nodePosition"].get("theta")
            self.follower.set_path(pts, theta, stop_at_end=True)
            self._path_key = key
        nxt = o.nodes[o.next_idx]
        vmax = self._edge_speed(nxt["sequenceId"])
        v, w, done = self.follower.compute(self.pose, v_now, vmax, self._scan_pts)
        self.mode = "MOVING"
        self._watch_blockage(t, v, nxt["nodeId"])
        # intermediate node traversal
        if o.next_idx < stop:
            nx, ny = nxt["nodePosition"]["x"], nxt["nodePosition"]["y"]
            # passed = close to the node, or the follower already moved beyond it (corners are cut)
            if math.hypot(nx - self.pose.x, ny - self.pose.y) < 0.4 or self.follower.progress_idx >= 1:
                self._traverse_node(o.next_idx)
        elif done:
            self._traverse_node(stop)
            self._path_key = None
            self._start_node_actions(stop, odom)
            return 0.0, 0.0
        return v, w

    BLOCKED_REPORT_S = 20.0
    DOCK_PROTECTIVE_ABORT_S = 30.0
    DOCK_TIMEOUT_S = 150.0

    def _watch_blockage(self, t: float, v_cmd: float, next_node: str) -> None:
        """Report `pathBlocked` (VDA 5050 error) when an obstacle has stopped us for too long."""
        blocked = v_cmd < 0.02 and self.follower.obstacle_dist < 1.2
        if not blocked:
            self._blocked_since = None
            if any(e["errorType"] == "pathBlocked" for e in self.errors):
                self.errors = [e for e in self.errors if e["errorType"] != "pathBlocked"]
                self._dirty = True
            return
        if self._blocked_since is None:
            self._blocked_since = t
        elif t - self._blocked_since > self.BLOCKED_REPORT_S and not any(
            e["errorType"] == "pathBlocked" for e in self.errors
        ):
            self.errors.append(
                {
                    "errorType": "pathBlocked",
                    "errorLevel": "WARNING",
                    "errorDescription": f"obstacle on the way to {next_node} for {t - self._blocked_since:.0f} s",
                    "errorReferences": [{"referenceKey": "nodeId", "referenceValue": next_node}],
                }
            )
            self._dirty = True

    def _start_node_actions(self, idx: int, odom: Pose2D) -> None:
        o = self.order
        assert o is not None
        seq = o.nodes[idx]["sequenceId"]
        for st in o.actions:
            if st.node_seq != seq or st.status != "WAITING":
                continue
            typ, params = st.action["actionType"], vda.action_params(st.action)
            if typ in ("pick", "drop", "startCharging"):
                st.status = "RUNNING"
                self._begin_docking(st, typ, params, odom)
                return  # HARD blocking: one at a time
            st.status = "FINISHED"
        self._dirty = True

    # ---------------------------------------------------------------- docking
    def _begin_docking(self, st: ActionState, typ: str, params: dict, odom: Pose2D) -> None:
        kind = {"pick": "pick", "drop": "drop", "startCharging": "charge"}[typ]
        lp = params.get("loadPose") or params.get("contactPose")
        if lp is None:
            st.status, st.result = "FAILED", "missing loadPose"
            return
        lx, ly, lth = float(lp["x"]), float(lp["y"]), float(lp.get("theta", 0.0))
        if kind == "charge":
            th = lth
            d = self.spec.length / 2 + 0.05
            target = Pose2D(lx - d * math.cos(th), ly - d * math.sin(th), th)
        else:
            th = lth if abs(wrap_angle(lth - self.pose.theta)) <= math.pi / 2 else wrap_angle(lth + math.pi)
            target = Pose2D(
                lx - self.spec.load_offset * math.cos(th), ly - self.spec.load_offset * math.sin(th), th
            )
        task = DockingTask(
            kind,
            params.get("loadType", "none") if kind != "charge" else "none",
            target,
            self.pose,
            use_vision=self.use_vision and self.perception is not None,
            use_lidar=self.use_lidar_docking,
        )
        self.docker.start(task, odom, self.t)
        self.docking, self.docking_action = task, st
        self.docked_from = odom
        if kind == "pick":
            self.hw.set_docking_target_hint(self.hw.load_near(lx, ly))
        self._dirty = True

    def _mute_fn(self, odom: Pose2D):
        """Mask of lidar points (robot frame) belonging to the docking target only."""
        task = self.docking
        assert task is not None and task.target_odom is not None
        if task.kind == "charge":
            box = (self.spec.length / 2 - 0.05, self.spec.length / 2 + 0.5, -0.35, 0.35)  # charger plate
            return lambda p: (p[:, 0] > box[0]) & (p[:, 0] < box[1]) & (p[:, 1] > box[2]) & (p[:, 1] < box[3])
        load = task.target_odom.compose(Pose2D(self.spec.load_offset, 0, 0)).relative_to(odom)
        c, s = math.cos(load.theta), math.sin(load.theta)
        if task.load_kind == "cart":
            # a low lidar only sees the four legs of a cart: mute small discs around them
            legs = np.array([[sx * 0.45, sy * 0.35] for sx in (-1, 1) for sy in (-1, 1)])
            legs = legs @ np.array([[c, s], [-s, c]]) + np.array([load.x, load.y])
            return lambda p: (np.linalg.norm(p[:, None, :] - legs[None], axis=2) < 0.15).any(axis=1)
        return pallet_target_mute(load, task.kind, lambda: self._unmapped)

    def _run_docking(self, t: float, odom: Pose2D) -> tuple[float, float]:
        task = self.docking
        assert task is not None
        self.mode = "CHARGING" if (task.kind == "charge" and task.phase == "DONE") else "DOCKING"
        if self.docker.wants_camera(task, odom) and t - self._t_cam >= 0.25:
            self._t_cam = t
            self._measure_load(task, odom)
        task.scan = self._scan_pts
        v, w, event = self.docker.step(task, odom, t)
        st = self.docking_action
        # obstruction watchdog (fork tip / bumper contact): commanded motion but no progress
        v_now, _ = self.hw.velocity()
        # (a protective stop for a person crossing is not a contact: wait for the field to clear; the
        # warning field only limits the speed, so a robot that does not move in it is obstructed)
        moving_phase = task.phase in ("TO_PRE", "INSERT")
        if moving_phase and v > 0.02 and abs(v_now) < 0.01 and self.safety.state != "protective":
            self._dock_stall = getattr(self, "_dock_stall", 0.0) + 0.05
        else:
            self._dock_stall = 0.0
        if moving_phase and self.safety.state == "protective":
            self._dock_protective = getattr(self, "_dock_protective", 0.0) + 0.05
        else:
            self._dock_protective = 0.0
        msg = "docking obstructed (fork contact)"
        if self._dock_protective > self.DOCK_PROTECTIVE_ABORT_S:
            # something stays inside the protective field (a person, or a load that is not where the
            # muting expects it): give up, back out and let the fleet manager retry
            self._dock_stall, msg = (
                99.0,
                f"docking aborted: protective field occupied for {self.DOCK_PROTECTIVE_ABORT_S:.0f} s",
            )
        if t - task.t_start > self.DOCK_TIMEOUT_S and task.phase not in ("ACT", "RETREAT", "DONE"):
            self._dock_stall, msg = 99.0, "docking timed out"
        if self._dock_stall > 4.0:
            self._dock_stall = self._dock_protective = 0.0
            self.dock_log.append(
                {
                    "t": t,
                    "robot": self.serial,
                    "ok": False,
                    "msg": msg,
                    "vision": task.vision_used,
                    "n": len(task.measurements),
                    "lidar": task.lidar_refined,
                }
            )
            if st:
                st.status, st.result = "FAILED", msg
            self._error("pickFailed" if task.kind == "pick" else "dockingFailed", msg, "WARNING")
            task.phase, task.t_phase, task.lift_done = "RETREAT", t, True
            self._fail_rest_of_order()
            return 0.0, 0.0
        if event == "lift":
            ok, msg = self.hw.lift()
            if ok:
                self.hw.set_docking_target_hint(None)
            self.dock_log.append(
                {
                    "t": t,
                    "robot": self.serial,
                    "ok": ok,
                    "msg": msg,
                    "vision": task.vision_used,
                    "n": len(task.measurements),
                    "lidar": task.lidar_refined,
                }
            )
            if not ok:
                st.status, st.result = "FAILED", msg
                self._error("pickFailed", msg, "WARNING")
                task.phase, task.t_phase = "RETREAT", t
                self._fail_rest_of_order()
        elif event == "lower":
            ok, msg = self.hw.lower()
            if not ok:
                st.status, st.result = "FAILED", msg
        elif event == "charge":
            self.charging = self.hw.set_charging(True)
            if not self.charging:
                st.status, st.result = "FAILED", "charger contacts not closed"
        elif event == "done":
            self.hw.set_docking_target_hint(None)
            if st and st.status == "RUNNING":
                st.status = "FINISHED"
            if task.kind == "charge":
                # stay docked on the charger; back out when the next order arrives
                self.docking = None
                self._dirty = True
                return 0.0, 0.0
            self.docking = None
            self.docked_from = None
            self._dirty = True
            if self.order:
                o = self.order
                idx = o.next_idx - 1
                if idx >= 0:
                    self._start_node_actions(idx, odom)
        return v, w

    def _fail_rest_of_order(self) -> None:
        if self.order:
            for a in self.order.actions:
                if a.status == "WAITING":
                    a.status, a.result = "FAILED", "previous action failed"
            self.order.nodes = self.order.nodes[: self.order.next_idx]

    def _back_out(self, odom: Pose2D) -> tuple[float, float]:
        assert self.docked_from is not None
        if odom.distance_to(self.docked_from) < 0.05 or self._backed_past(odom):
            self.docked_from = None
            self._path_key = None
            return 0.0, 0.0
        self.mode = "MOVING"
        if self.charging:
            self.hw.set_charging(False)
            self.charging = False
        return -0.25, 0.0

    def _backed_past(self, odom: Pose2D) -> bool:
        rel = odom.relative_to(self.docked_from)
        return rel.x < -0.02

    def _measure_load(self, task: DockingTask, odom: Pose2D) -> None:
        cam = self.hw.camera()
        if cam is None or self.perception is None:
            return
        try:
            img, _gt = cam.capture(ground_truth=False)
            dets = self.perception.detect(img)
            self.last_image = (_display_frame(cam, img), dets)
            cands = [d for d in dets if d.cls == task.load_kind]
            best = None
            for d in sorted(cands, key=lambda d: -d.conf):
                pose, quality = self.perception.estimate_load_pose(d, cam.intrinsics, cam.mount)
                if pose is not None and quality > 0.2:
                    best = pose
                    break
            if best is not None:
                self.docker.add_measurement(task, best, odom)
        except Exception as exc:  # perception must never take the robot down
            log.warning("%s perception error: %s", self.serial, exc)

    # ---------------------------------------------------------------- perception for safety
    def _perceive(self, t: float, odom: Pose2D) -> None:
        if self.perception is None or self.docking is not None:
            return
        if self.mode != "MOVING" or t - self._t_cam < self.CAMERA_PATROL_PERIOD:
            return
        cam = self.hw.camera()
        if cam is None:
            return
        self._t_cam = t
        try:
            img, _gt = cam.capture(ground_truth=False)
            dets = self.perception.detect(img)
            self.last_image = (_display_frame(cam, img), dets)
            out = []
            for d in dets:
                if d.cls in ("person", "forklift"):
                    gx, gy = self.perception.ground_position(d, cam.intrinsics, cam.mount)
                    if gx is None:
                        continue
                    mp = self.pose.compose(Pose2D(gx, gy, 0))
                    out.append(
                        {
                            "cls": d.cls,
                            "conf": round(float(d.conf), 2),
                            "x": round(mp.x, 2),
                            "y": round(mp.y, 2),
                        }
                    )
                    if d.cls == "person" and 0 < gx < 5.0 and abs(gy) < 1.5:
                        self.person_ahead_until = t + 2.0
            self.detections = out
        except Exception as exc:
            log.warning("%s perception error: %s", self.serial, exc)

    # ================================================================ publishing
    def _publish(self, t: float) -> None:
        if self._dirty or t - self._t_state >= self.STATE_PERIOD:
            self.bus.publish(vda.topic(self.serial, "state"), self.state_msg(t))
            self._t_state, self._dirty = t, False
        if t - self._t_vis >= self.VIS_PERIOD:
            self._t_vis = t
            self.bus.publish(vda.topic(self.serial, "visualization"), self.visualization_msg(t))
        if t - self._t_tel >= 1.0:
            self._t_tel = t
            self.bus.publish(f"{EXT}/{self.serial}/telemetry", self.telemetry_msg(t))
        if t - self._t_perc >= self.PERCEPTION_PERIOD:
            self._t_perc = t
            self.bus.publish(f"{EXT}/{self.serial}/perception", self.perception_msg(t))
            if self.publish_camera and self.last_image is not None:
                self._publish_camera()

    def _publish_camera(self) -> None:
        try:
            from openfleet.vision.camera import encode_jpeg_with_detections

            img, dets = self.last_image
            self.bus.publish(f"{EXT}/{self.serial}/camera", encode_jpeg_with_detections(img, dets))
        except Exception:
            pass
        self.last_image = None

    def _position(self) -> dict:
        return {
            "x": round(self.pose.x, 4),
            "y": round(self.pose.y, 4),
            "theta": max(-3.14159, min(3.14159, round(float(wrap_angle(self.pose.theta)), 5))),
            "mapId": self.layout.map_id,
            "localized": self.loc_conf > 0.3,
            "localizationScore": round(min(max(self.loc_conf, 0.0), 1.0), 3),
        }

    def state_msg(self, t: float) -> dict[str, Any]:
        o = self.order
        tel = self.hw.telemetry()
        v, w = self.hw.velocity()
        soc = float(tel.get("soc", 1.0))
        node_states, edge_states, actions = [], [], []
        if o:
            for n in o.nodes[o.next_idx :]:
                node_states.append(
                    {
                        "nodeId": n["nodeId"],
                        "sequenceId": n["sequenceId"],
                        "released": n["released"],
                        "nodePosition": n.get("nodePosition"),
                    }
                )
            for e in o.edges:
                if e["sequenceId"] > self.last_node_seq:
                    edge_states.append(
                        {"edgeId": e["edgeId"], "sequenceId": e["sequenceId"], "released": e["released"]}
                    )
            actions = [a.to_vda() for a in o.actions]
        for ns in node_states:
            if ns["nodePosition"] is None:
                del ns["nodePosition"]
        load = self.hw.has_load()
        msg = {
            **self.header("state", t),
            "maps": [{"mapId": self.layout.map_id, "mapVersion": "1", "mapStatus": "ENABLED"}],
            "orderId": o.order_id if o else "",
            "orderUpdateId": o.update_id if o else 0,
            "lastNodeId": self.last_node_id,
            "lastNodeSequenceId": self.last_node_seq,
            "nodeStates": node_states,
            "edgeStates": edge_states,
            "mobileRobotPosition": self._position(),
            "velocity": {"vx": round(v, 3), "vy": 0.0, "omega": round(w, 3)},
            "loads": [{"loadId": load, "loadType": self.spec.kind}] if load else [],
            "driving": abs(v) > 0.01 or abs(w) > 0.01,
            "paused": self.paused,
            "newBaseRequest": self.mode == "WAITING",
            "distanceSinceLastNode": round(self._distance_since_node, 3),
            "actionStates": actions,
            "instantActionStates": [a.to_vda() for a in self.instant_states[-10:]],
            "powerSupply": {
                "stateOfCharge": round(100 * soc, 2),
                "batteryVoltage": round(float(tel.get("voltage", self.spec.battery_voltage)), 2),
                "batteryCurrent": round(float(tel.get("current", 0.0)), 2),
                "charging": self.charging,
            },
            "operatingMode": "AUTOMATIC",
            "errors": list(self.errors),
            "information": [{"infoType": "mode", "infoDescriptor": self.mode, "infoLevel": "INFO"}],
            "safetyState": {
                "activeEmergencyStop": "NONE",
                "fieldViolation": self.safety.state == "protective",
            },
        }
        return msg

    def visualization_msg(self, t: float) -> dict:
        v, w = self.hw.velocity()
        hdr = self.header("visualization", t)
        return {
            **hdr,
            "referenceStateHeaderId": 0,
            "mobileRobotPosition": self._position(),
            "velocity": {"vx": round(v, 3), "vy": 0.0, "omega": round(w, 3)},
        }

    def telemetry_msg(self, t: float) -> dict:
        tel = {
            k: (round(v, 5) if isinstance(v, float) else v)
            for k, v in self.hw.telemetry().items()
            if isinstance(v, int | float | bool | str)
        }
        return {
            "t": t,
            "serial": self.serial,
            "mode": self.mode,
            "telemetry": tel,
            "safety": {
                "field": self.safety.state,
                "protectiveStops": self.safety.protective_stops,
                "protectiveLength": round(self.safety.protective_len, 2),
                "warningLength": round(self.safety.warning_len, 2),
            },
            "localization": {
                "confidence": round(self.loc_conf, 3),
                "method": getattr(self.localizer, "name", "?"),
            },
            "docking": self.dock_log[-5:],
        }

    def perception_msg(self, t: float) -> dict:
        path = []
        if self.follower.path is not None and len(self.follower.path):
            path = [
                [round(x, 2), round(y, 2)]
                for x, y in self.follower.path[self.follower.progress_idx :].tolist()
            ]
        return {
            "t": t,
            "scan": [[round(x, 2), round(y, 2)] for x, y in np.asarray(self._scan_map).tolist()],
            "scanUnmapped": self._scan_map_unmapped,
            "scanPose": (
                {
                    "x": round(self._scan_pose.x, 3),
                    "y": round(self._scan_pose.y, 3),
                    "theta": round(float(wrap_angle(self._scan_pose.theta)), 4),
                }
                if self._scan_pose is not None
                else None
            ),
            "detections": self.detections,
            "path": path,
            "mode": self.mode,
        }

    def factsheet(self) -> dict:
        s = self.spec
        node_actions = (
            ["pick", "drop", "startCharging"] if s.kind == "pallet" else ["pick", "drop", "startCharging"]
        )
        instant = [
            "startPause",
            "stopPause",
            "cancelOrder",
            "stopCharging",
            "initPosition",
            "stateRequest",
            "factsheetRequest",
            "clearErrors",
        ]
        actions = [
            {"actionType": a, "actionScopes": ["NODE"], "pauseAllowed": False, "cancelAllowed": a != "pick"}
            for a in node_actions
        ] + [
            {"actionType": a, "actionScopes": ["INSTANT"], "pauseAllowed": True, "cancelAllowed": False}
            for a in instant
        ]
        return {
            **self.header("factsheet"),
            "typeSpecification": {
                "seriesName": s.series_name,
                "seriesDescription": "Pallet AMR with forks" if s.kind == "pallet" else "Under-ride cart AMR",
                "mobileRobotKinematics": "DIFFERENTIAL",
                "mobileRobotClass": "FORKLIFT" if s.kind == "pallet" else "CARRIER",
                "maximumLoadMass": s.max_payload,
                "localizationTypes": ["NATURAL"],
                "navigationTypes": ["VIRTUAL_LINE_GUIDED", "FREELY_NAVIGATING"],
            },
            "physicalParameters": {
                "minimumSpeed": 0.0,
                "maximumSpeed": s.max_speed,
                "maximumAcceleration": s.max_accel,
                "maximumDeceleration": 2 * s.max_accel,
                "minimumHeight": 0.1,
                "maximumHeight": s.height,
                "width": s.width,
                "length": s.length,
            },
            "protocolLimits": {
                "maximumStringLengths": {"idLength": 64},
                "maximumArrayLengths": {"order.nodes": 200, "order.edges": 200},
                "timing": {
                    "minimumOrderInterval": 0.1,
                    "minimumStateInterval": 0.2,
                    "defaultStateInterval": 1.0,
                },
            },
            "protocolFeatures": {
                "optionalParameters": [
                    {"parameter": "order.edges.corridor", "support": "SUPPORTED"},
                    {"parameter": "order.edges.maximumSpeed", "support": "SUPPORTED"},
                    {"parameter": "order.nodes.nodePosition.theta", "support": "SUPPORTED"},
                ],
                "mobileRobotActions": actions,
            },
            "mobileRobotGeometry": {},
            "loadSpecification": {"loadPositions": ["front"] if s.kind == "pallet" else ["top"]},
        }


def pallet_target_mute(load: Pose2D, kind: str, unmapped=lambda: None):
    """Muting mask for pallet docking: lidar points on the pallet outline (robot frame) + margin.

    For a pick the outline holds the pallet to be picked, which the forks must reach. For a drop
    it is the *empty* place where the carried pallet goes (the carried pallet itself is not seen),
    so only the mapped structure there (a line's conveyor end) is muted: anything not on the map —
    a person standing on the drop spot — keeps the protective field. A first version muted the
    whole outline for drops too, and a robot put a pallet down into a person (16-seed run, seed 10).
    """
    c, s = math.cos(load.theta), math.sin(load.theta)
    hl, hw = 1.2 / 2 + 0.08, 0.8 / 2 + 0.08  # pallet outline + estimation margin

    def mask(p):
        dx, dy = p[:, 0] - load.x, p[:, 1] - load.y
        m = (np.abs(dx * c + dy * s) < hl) & (np.abs(-dx * s + dy * c) < hw)
        if kind == "drop":
            u = unmapped()
            m = m & ~u if u is not None and len(u) == len(p) else np.zeros(len(p), bool)
        return m

    return mask
