"""Fleet KPIs, including the ones that make a stall visible.

Lead time over completed orders alone hides the worst failure of a fleet: when it
stalls, orders stop completing *and* (in a closed-loop plant) stop being created, so
the mean lead time of what did complete still looks healthy. The measures here are
computed from what a real fleet manager can observe (orders, VDA 5050 state and
positions), not from simulator ground truth:

* lead time *including open orders*: an order still open at time t is a right-censored
  observation (its lead time is at least its age so far). Mean and p95 are Kaplan–Meier
  estimates, so an order stuck for 40 minutes weighs in the tail while an order created a
  minute before the end does not drag the mean down (plain averaging of ages would);
* the age of the oldest open order and the longest stretch without any delivery while
  orders were waiting;
* per robot, how long it sat still while it had a job and wanted to drive
  (`StallMonitor`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

OPEN = ("pending", "assigned", "active")


@dataclass
class _RobotStall:
    anchor: tuple[float, float] | None = None
    anchor_t: float = 0.0
    stuck: bool = False
    stuck_since: float = 0.0


@dataclass
class StallMonitor:
    """Detects robots that have a job and want to drive (`MOVING`/`WAITING`/`DOCKING`) but have not moved
    more than `move_eps` metres for `threshold` seconds, and gaps between deliveries."""

    threshold: float = 60.0
    move_eps: float = 0.3
    robots: dict[str, _RobotStall] = field(default_factory=dict)
    episodes: int = 0
    stuck_seconds: float = 0.0  # summed over robots, counted from the start of each episode
    longest: float = 0.0
    log: list[tuple[float, str, float]] = field(default_factory=list)  # (start, robot, duration)
    last_delivery: float = 0.0
    longest_gap: float = 0.0
    _t: float | None = None

    def update(self, t: float, robots: dict, open_orders: int) -> list[str]:
        """Advance to time t. `robots`: serial -> (x, y, has_job, mode). Returns robots that just
        crossed the stall threshold (for the event log)."""
        dt = 0.0 if self._t is None else max(t - self._t, 0.0)
        self._t = t
        if open_orders == 0:
            self.last_delivery = t  # nothing to deliver is not a gap
        self.longest_gap = max(self.longest_gap, t - self.last_delivery)
        newly = []
        for serial, (x, y, has_job, mode) in robots.items():
            s = self.robots.setdefault(serial, _RobotStall((x, y), t))
            trying = has_job and mode in ("MOVING", "WAITING", "DOCKING")
            if s.anchor is None or not trying or math.hypot(x - s.anchor[0], y - s.anchor[1]) > self.move_eps:
                if s.stuck:
                    self._close(serial, s, t)
                s.anchor, s.anchor_t = (x, y), t
                continue
            if not s.stuck and t - s.anchor_t >= self.threshold:
                s.stuck, s.stuck_since = True, s.anchor_t
                self.episodes += 1
                self.stuck_seconds += t - s.anchor_t
                newly.append(serial)
            elif s.stuck:
                self.stuck_seconds += dt
        return newly

    def _close(self, serial: str, s: _RobotStall, t: float) -> None:
        d = t - s.stuck_since
        self.longest = max(self.longest, d)
        self.log.append((round(s.stuck_since, 1), serial, round(d, 1)))
        s.stuck = False

    def delivered(self, t: float) -> None:
        self.longest_gap = max(self.longest_gap, t - self.last_delivery)
        self.last_delivery = t

    def summary(self, t: float) -> dict:
        ongoing = [t - s.stuck_since for s in self.robots.values() if s.stuck]
        return {
            "stuckEpisodes": self.episodes,
            "stuckSeconds": round(self.stuck_seconds, 1),
            "longestStuck": round(max([self.longest, *ongoing]), 1),
            "stuckNow": len(ongoing),
            "longestNoDelivery": round(max(self.longest_gap, t - self.last_delivery), 1),
        }


def kaplan_meier(durations: list[float], observed: list[bool]) -> tuple[np.ndarray, np.ndarray]:
    """Survival curve S(t) of right-censored durations: (event times, S just after each)."""
    d = np.asarray(durations, float)
    e = np.asarray(observed, bool)
    times = np.unique(d[e])
    surv = []
    s = 1.0
    for t in times:
        at_risk = np.sum(d >= t)
        events = np.sum((d == t) & e)
        s *= 1.0 - events / at_risk
        surv.append(s)
    return times, np.asarray(surv)


def km_summary(durations: list[float], observed: list[bool], q: float = 0.95) -> tuple[float, float, bool]:
    """Restricted mean (up to the longest follow-up) and q-quantile of censored durations.

    The third value is True when the quantile is not reached because too many orders are still
    open: the value returned is then the longest follow-up, a lower bound."""
    if not durations:
        return 0.0, 0.0, False
    times, surv = kaplan_meier(durations, observed)
    tau = float(max(durations))
    grid = np.concatenate([[0.0], times, [tau]])
    levels = np.concatenate([[1.0], surv])
    mean = float(np.sum(levels * np.diff(grid)))
    below = np.nonzero(surv <= 1.0 - q + 1e-12)[0]
    if len(below):
        return mean, float(times[below[0]]), False
    return mean, tau, True


def order_kpis(orders, t: float) -> dict:
    """Lead-time KPIs of a list of TransportOrder objects at time t."""
    done = [o for o in orders if o.status == "done" and o.finished_at is not None]
    lead = [o.finished_at - o.created_at for o in done]
    open_ages = [t - o.created_at for o in orders if o.status in OPEN]
    km_mean, km_p95, p95_bound = km_summary(lead + open_ages, [True] * len(lead) + [False] * len(open_ages))
    return {
        "completed": len(done),
        "failed": sum(o.status == "failed" for o in orders),
        "pending": sum(o.status == "pending" for o in orders),
        "open": len(open_ages),
        "meanLeadTime": round(float(np.mean(lead)), 1) if lead else 0.0,
        "p95LeadTime": round(float(np.percentile(lead, 95)), 1) if lead else 0.0,
        "meanLeadTimeInclOpen": round(km_mean, 1),
        "p95LeadTimeInclOpen": round(km_p95, 1),
        "p95LeadTimeInclOpenIsLowerBound": p95_bound,
        "oldestOpen": round(max(open_ages), 1) if open_ages else 0.0,
    }
