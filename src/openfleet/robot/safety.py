"""Emulation of a safety laser scanner with speed-dependent field sets.

Industrial AMRs rely on certified safety scanners (ISO 13849 PL d, ISO 3691-4)
that switch between pre-configured *protective* and *warning* fields depending
on speed and direction. An object inside the protective field triggers a
protective stop; the warning field only slows the robot down. This module
reproduces that behaviour on the simulated lidar and is independent from the
navigation stack (it always gets the last word on the velocity command).

Field sizing follows the usual minimum-distance reasoning:
    S = v * (t_response + t_brake_latency) + v^2 / (2 * a_brake) + C
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from openfleet.common.geometry import clamp
from openfleet.common.jit import kernel


@dataclass
class SafetyConfig:
    t_response: float = 0.15  # scanner + safety PLC response time (s)
    a_brake: float = 1.0  # guaranteed braking deceleration (m/s^2)
    margin: float = 0.15  # supplement C for measurement error (m)
    side_margin: float = 0.12  # lateral margin around the footprint (m)
    warning_extra: float = 1.2  # extra length of the warning field (m)
    person_extra: float = 1.0  # extra warning length when a person is detected ahead (m)
    warning_speed: float = 0.3  # speed limit inside the warning field (m/s)
    warning_side: float = 0.6  # lateral extension of the warning field beyond the protective width (m)
    clear_time: float = 0.5  # time the field must stay clear before restarting (s)
    turn_rate: float = 0.1  # yaw rate above which a moving robot also watches its swept circle (rad/s)
    bend_time_margin: float = (
        0.3  # sweep the footprint along the arc this much longer than the stopping time (s)
    )
    bend_margin: float = 0.08  # clearance around the footprint swept along the arc (m)
    side_clearance: float = 0.5  # anything not on the map this close beside the body caps the speed (m)


class SafetyScanner:
    def __init__(self, length: float, width: float, cfg: SafetyConfig | None = None) -> None:
        self.length, self.width = length, width
        self.cfg = cfg or SafetyConfig()
        self.state = "clear"  # clear | warning | protective
        self.protective_stops = 0
        self._clear_since = 0.0
        # muting during docking: a function returning the mask of lidar points that belong to the
        # docking target (pallet outline or cart legs). Everything else keeps protecting.
        self.mute = None
        self.front_extra = 0.0  # carried pallet sticking out ahead of the forks (m)
        self.protective_len = 0.0
        self.warning_len = 0.0

    def fields_for(self, v: float, person_ahead: bool = False) -> tuple[float, float]:
        c = self.cfg
        v = abs(v)
        prot = v * c.t_response + v * v / (2 * c.a_brake) + c.margin
        warn = prot + c.warning_extra + (c.person_extra if person_ahead else 0.0) + 0.6 * v
        return prot, warn

    def apply(
        self,
        t: float,
        points: np.ndarray,
        v_cmd: float,
        w_cmd: float,
        v_now: float,
        person_ahead: bool = False,
        unmapped: np.ndarray | None = None,
    ) -> tuple[float, float]:
        """points: (N,2) lidar endpoints in the robot frame. Returns the filtered command.

        `unmapped` (optional, bool per point) marks points that are not part of the static map: only
        those trigger the widened side part of the warning field (racks beside an aisle do not)."""
        c = self.cfg
        if self.mute is not None and len(points):
            keep = ~self.mute(points)  # only the docking target itself is muted
            points = points[keep]
            unmapped = unmapped[keep] if unmapped is not None else None
        # Field selection uses the current speed (the field switches with the encoder speed).
        speed = max(abs(v_now), abs(v_cmd) * 0.5)
        prot, warn = self.fields_for(speed, person_ahead)
        self.protective_len, self.warning_len = prot, warn
        hw = self.width / 2 + c.side_margin
        direction = 1.0 if (v_cmd >= 0 and v_now >= -0.01) else -1.0
        hl = self.length / 2 + (self.front_extra if direction > 0 else 0.0)
        in_prot = in_warn = False
        if len(points):
            if _fields is not None and points.dtype == np.float64:
                in_prot, in_warn = _fields(
                    points, direction, hl, hw, prot, warn, c.warning_side,
                    _NO_MASK if unmapped is None else unmapped, unmapped is not None,
                )  # fmt: skip
            else:
                in_prot, in_warn = _fields_numpy(
                    points, direction, hl, hw, prot, warn, c.warning_side, unmapped
                )
            # swept circle of the real footprint (carried pallet included) + measurement margin
            r = math.hypot(self.length / 2 + self.front_extra, self.width / 2) + 0.08
            if abs(w_cmd) > 0.05 and abs(v_cmd) < 0.1:
                # turning on the spot: a circular field around the footprint
                in_prot = in_prot or bool(np.any(np.hypot(points[:, 0], points[:, 1]) < r))
            elif abs(w_cmd) > c.turn_rate:
                # turning while driving: the body sweeps sideways, where the straight field does
                # not look (the rear swings out on the outside of the bend, the front corner cuts the
                # inside). Anything not on the map inside the footprint moved along the arc for the
                # stopping time stops the robot; racks and walls along a bend do not.
                in_prot = in_prot or self._swept_by_turn(points, v_cmd, w_cmd, speed, direction, unmapped)
            if not in_warn and unmapped is not None and c.side_clearance > 0:
                in_warn = self._beside(points, direction, hl, unmapped)
        if in_prot:
            if self.state != "protective":
                self.protective_stops += 1
            self.state = "protective"
            self._clear_since = t
            return 0.0, 0.0
        if self.state == "protective" and t - self._clear_since < c.clear_time:
            return 0.0, 0.0
        if in_warn:
            self.state = "warning"
            return float(clamp(v_cmd, -c.warning_speed, c.warning_speed)), w_cmd
        self.state = "clear"
        return v_cmd, w_cmd

    def _beside(self, points: np.ndarray, direction: float, hl: float, unmapped: np.ndarray) -> bool:
        """Something not on the map within `side_clearance` of the sides of the body.

        The warning field looks ahead. Once a person standing beside the lane is level with the
        robot, nothing slowed it down, and robots passed people who had stepped aside for them at
        full speed, 15-20 cm away. Sites where people walk keep 0.5 m clear beside a vehicle's
        path or limit its speed there (the reasoning of ISO 3691-4); here the speed is capped to
        the warning speed while anything unmapped is that close beside the body.
        """
        x = points[:, 0] * direction
        y = np.abs(points[:, 1])
        half = self.width / 2
        side = (
            unmapped & (x > -self.length / 2) & (x < hl) & (y >= half) & (y < half + self.cfg.side_clearance)
        )
        return bool(np.any(side))

    def _swept_by_turn(
        self,
        points: np.ndarray,
        v_cmd: float,
        w_cmd: float,
        speed: float,
        direction: float,
        unmapped: np.ndarray | None,
    ) -> bool:
        """Something not on the map that the footprint will sweep along the arc before it could stop.

        On a bend the rear corner on the outside and the front corner on the inside move sideways,
        into space the straight protective field never looks at. Real scanners switch to field sets
        shaped for the steering angle. Here the footprint (carried pallet included) is moved along
        the commanded arc for the stopping time (response + braking) plus a margin.

        Two earlier versions froze the fleet: a fixed circle round the rear stopped robots on gentle
        bends for objects 1.4 m to the side, and a band along the whole bend stopped them for parked
        carts they would have cleared. Neither object ever moves, so the stop never ended. This test
        only fires for what the body would actually touch within the stopping time.
        """
        c = self.cfg
        pts = points if unmapped is None else points[unmapped]
        if not len(pts):
            return False
        # the same speed the field set is selected with: a robot standing still is not about to
        # travel at the commanded speed, and straight ahead belongs to the speed-sized straight field
        v = direction * speed
        w = w_cmd * (speed / abs(v_cmd)) if abs(v_cmd) > 1e-6 else w_cmd
        horizon = c.t_response + abs(v) / c.a_brake + c.bend_time_margin
        hf = self.length / 2 + self.front_extra + c.bend_margin
        hr = self.length / 2 + c.bend_margin
        hw = self.width / 2 + c.bend_margin
        reach = math.hypot(max(hf, hr), hw) + abs(v) * horizon
        pts = pts[np.hypot(pts[:, 0], pts[:, 1]) < reach]
        ahead = pts[:, 0] * direction > 0.0
        pts = pts[~(ahead & (np.abs(pts[:, 1]) < self.width / 2 + self.cfg.side_margin))]
        if not len(pts):
            return False
        for k in range(1, 7):
            t = horizon * k / 6
            th = w * t
            if abs(w) > 1e-6:
                ox, oy = v / w * math.sin(th), v / w * (1.0 - math.cos(th))
            else:
                ox, oy = v * t, 0.0
            dx, dy = pts[:, 0] - ox, pts[:, 1] - oy
            ct, st = math.cos(th), math.sin(th)
            xf, yf = dx * ct + dy * st, -dx * st + dy * ct
            if np.any((xf > -hr) & (xf < hf) & (np.abs(yf) < hw)):
                return True
        return False


def _fields_numpy(
    points: np.ndarray,
    direction: float,
    hl: float,
    hw: float,
    prot: float,
    warn: float,
    warning_side: float,
    unmapped: np.ndarray | None,
) -> tuple[bool, bool]:
    """(something in the protective field, something in the warning field)."""
    ahead = points[:, 0] * direction - hl
    y = np.abs(points[:, 1])
    in_prot = bool(np.any((ahead > -0.05) & (ahead < prot) & (y < hw)))
    # the warning field is wider than the robot: people beside the path slow it down early
    side = (ahead > -0.3) & (ahead < warn) & (y >= hw + 0.2) & (y < hw + warning_side)
    if unmapped is not None:
        side &= unmapped
    in_warn = bool(np.any((ahead > -0.05) & (ahead < warn) & (y < hw + 0.2)) or np.any(side))
    return in_prot, in_warn


_NO_MASK = np.zeros(0, bool)


@kernel
def _fields(points, direction, hl, hw, prot, warn, warning_side, unmapped, has_mask):  # pragma: no cover
    """Compiled `_fields_numpy` (only comparisons: the same answer)."""
    in_prot = in_warn = False
    narrow, wide = hw + 0.2, hw + warning_side
    for i in range(points.shape[0]):
        ahead = points[i, 0] * direction - hl
        y = abs(points[i, 1])
        if ahead > -0.05 and ahead < prot and y < hw:
            in_prot = True
        if ahead < warn and (
            (ahead > -0.05 and y < narrow)
            or (ahead > -0.3 and narrow <= y < wide and (not has_mask or unmapped[i]))
        ):
            in_warn = True
    return in_prot, in_warn
