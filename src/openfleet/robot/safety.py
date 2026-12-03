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
    turn_margin: float = 0.15  # extra radius of that circle: corner speed x response time + margin (m)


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
        x = points[:, 0] * direction if len(points) else points[:, 0]
        y = np.abs(points[:, 1]) if len(points) else points[:, 1]
        in_prot = in_warn = False
        if len(points):
            ahead = x - hl
            in_prot = bool(np.any((ahead > -0.05) & (ahead < prot) & (y < hw)))
            # the warning field is wider than the robot: people beside the path slow it down early
            side = (ahead > -0.3) & (ahead < warn) & (y >= hw + 0.2) & (y < hw + c.warning_side)
            if unmapped is not None:
                side &= unmapped
            in_warn = bool(np.any((ahead > -0.05) & (ahead < warn) & (y < hw + 0.2)) or np.any(side))
            # swept circle of the real footprint (carried pallet included) + measurement margin
            r = math.hypot(self.length / 2 + self.front_extra, self.width / 2) + 0.08
            if abs(w_cmd) > 0.05 and abs(v_cmd) < 0.1:
                # turning on the spot: a circular field around the footprint
                in_prot = in_prot or bool(np.any(np.hypot(points[:, 0], points[:, 1]) < r))
            elif abs(w_cmd) > c.turn_rate:
                # turning while driving: the rear swings out towards the outside of the bend, where the
                # straight field does not look. A person (or anything not on the map) beside the rear
                # half on that side, inside the swept circle, stops the robot; racks and walls do not.
                outer = -1.0 if w_cmd * direction > 0 else 1.0  # left turn: the rear swings right
                near = (
                    (x < 0.0)
                    & (points[:, 1] * outer > 0.0)
                    & (np.hypot(points[:, 0], points[:, 1]) < r + c.turn_margin)
                )
                if unmapped is not None:
                    near &= unmapped
                in_prot = in_prot or bool(np.any(near))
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
            return float(np.clip(v_cmd, -c.warning_speed, c.warning_speed)), w_cmd
        self.state = "clear"
        return v_cmd, w_cmd
