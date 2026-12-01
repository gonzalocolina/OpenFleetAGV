"""Observation / action encoding of the learned dispatcher (numpy only).

The same code builds the policy input during training (`env.py`) and at runtime
(`ai.py`), and it only reads what a `DispatchState` provides.

One decision = one idle robot. Actions: `0..K-1` take candidate task i, `K` go to the
nearest free charger, `K+1` wait. Observation: `K` rows of `F` candidate features
followed by `G` global features, flattened.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from openfleet.common.specs import DROP_TIME, PICK_TIME, SPECS
from openfleet.dispatch.interface import Decision, DispatchState, RobotInfo, TaskInfo

FEATURE_VERSION = 1
K = 8  # candidate tasks per decision
F = 17  # features per candidate
G = 17  # global features
N_ACTIONS = K + 2
OBS_DIM = K * F + G
ACTION_CHARGE = K
ACTION_WAIT = K + 1

FORCE_CHARGE_SOC = 0.20  # below this a robot must charge if a charger is free
CRITICAL_SOC = 0.12  # never accept a task that would end below this
CHARGE_ALLOWED_SOC = 0.80
CHARGING_RELEASE_SOC = 0.40  # a charging robot may leave the charger above this
MAX_WAIT_AGE = 240.0  # a task older than this can no longer be postponed
HIGH_FAILURE_RISK = 0.6
REST_NODE_PREFIXES = ("PARK_", "CHG_")  # layout nodes where an idle robot blocks nobody
LOAD_ENERGY_FACTOR = {"pallet": 1.67, "cart": 1.64}


@dataclass(slots=True)
class _Bot:
    info: RobotInfo
    node: str
    idle: bool
    charging: bool
    busy: bool  # working (will free up and trigger a new decision epoch)
    decided: bool = False


class DispatchContext:
    """Mutable view of one `DispatchState`, updated as decisions are taken."""

    def __init__(self, state: DispatchState):
        self.state = state
        self.time = state.time
        self.distance = state.distance
        self.bots: dict[str, _Bot] = {
            r.id: _Bot(
                r, r.node, r.idle and r.available, r.charging, r.available and not r.idle and not r.charging
            )
            for r in state.robots
        }
        self.tasks: dict[str, TaskInfo] = {t.id: t for t in state.tasks}
        self.chargers: list[str] = list(state.chargers)
        node = state.station_node
        self.source = {t.id: node(t.source) for t in state.tasks}
        self.destination = {t.id: node(t.destination) for t in state.tasks}
        self.charger_node = {c: node(c) for c in state.chargers}
        self.parking: list[str] = list(state.extra.get("parking", ()))
        self.decisions: list[Decision] = []

    # ---------------------------------------------------------------- queries
    def compatible_tasks(self, kind: str) -> list[TaskInfo]:
        return [t for t in self.tasks.values() if t.kind == kind]

    def order(self) -> list[str]:
        """Idle, undecided robots in the order in which they get to choose."""

        def key(bot: _Bot) -> tuple:
            pickup = min(
                (self.distance(bot.node, self.source[t.id]) for t in self.compatible_tasks(bot.info.kind)),
                default=math.inf,
            )
            return (bot.info.failure_risk > HIGH_FAILURE_RISK, bot.charging, pickup, bot.info.id)

        return [
            b.info.id for b in sorted((b for b in self.bots.values() if b.idle and not b.decided), key=key)
        ]

    def nearest_charger(self, node: str) -> tuple[str | None, float]:
        if not self.chargers:
            return None, math.inf
        best = min(self.chargers, key=lambda c: (self.distance(node, self.charger_node[c]), c))
        return best, self.distance(node, self.charger_node[best])

    def energy_after(self, bot: _Bot, task: TaskInfo) -> float:
        """Estimated SOC after executing `task`."""
        spec = SPECS[bot.info.kind]
        empty = self.distance(bot.node, self.source[task.id])
        loaded = self.distance(self.source[task.id], self.destination[task.id])
        speed = 0.85 * spec.max_speed_loaded
        seconds = (empty + loaded) / speed + PICK_TIME + DROP_TIME
        wh = (
            spec.drive_power_coef * (empty + LOAD_ENERGY_FACTOR[bot.info.kind] * loaded) / 3600.0
            + spec.idle_power * seconds / 3600.0
        )
        return bot.info.soc - wh / spec.battery_wh

    def feasible(self, bot: _Bot, task: TaskInfo) -> bool:
        if task.kind != bot.info.kind:
            return False
        soc = bot.info.soc
        if bot.charging and soc < CHARGING_RELEASE_SOC:
            return False
        if soc < FORCE_CHARGE_SOC and self.chargers:
            return False
        return self.energy_after(bot, task) >= CRITICAL_SOC

    def park_or_wait(self, robot_id: str) -> Decision:
        """What an idle robot that got no task should do: clear the lane, or just wait.

        With compatible orders still open it waits where it is (it may be needed in
        seconds); otherwise it is sent to the nearest free parking spot.
        """
        bot = self.bots[robot_id]
        resting = bot.node.startswith(REST_NODE_PREFIXES)  # already off the lanes
        if bot.charging or resting or self.compatible_tasks(bot.info.kind) or not self.parking:
            return Decision(robot_id, "wait")
        station_node = self.state.station_node
        spot = min(self.parking, key=lambda p: (self.distance(bot.node, station_node(p)), p))
        self.parking.remove(spot)
        return Decision(robot_id, "park", station=spot)

    # ---------------------------------------------------------------- updates
    def take_task(self, robot_id: str, task_id: str) -> None:
        bot = self.bots[robot_id]
        bot.decided, bot.idle, bot.busy, bot.charging = True, False, True, False
        bot.node = self.destination[task_id]
        del self.tasks[task_id]
        self.decisions.append(Decision(robot_id, "task", task_id=task_id))

    def take_charger(self, robot_id: str, charger: str) -> None:
        bot = self.bots[robot_id]
        bot.decided, bot.idle, bot.charging = True, False, True
        bot.node = self.charger_node[charger]
        self.chargers.remove(charger)
        self.decisions.append(Decision(robot_id, "charge", station=charger))

    def take_wait(self, robot_id: str) -> None:
        self.bots[robot_id].decided = True
        self.decisions.append(Decision(robot_id, "wait"))


def candidate_tasks(ctx: DispatchContext, bot: _Bot) -> list[TaskInfo]:
    """The K most relevant compatible tasks (always includes the oldest and the nearest)."""
    tasks = [t for t in ctx.compatible_tasks(bot.info.kind) if ctx.feasible(bot, t)]
    if len(tasks) <= 1:
        return tasks
    distance = {t.id: ctx.distance(bot.node, ctx.source[t.id]) for t in tasks}

    def cost(t: TaskInfo) -> tuple:
        haul = ctx.distance(ctx.source[t.id], ctx.destination[t.id])
        return (
            distance[t.id] + 0.5 * haul - 0.15 * (ctx.time - t.created_at) - 15.0 * (t.priority - 1),
            t.created_at,
            t.id,
        )

    ranked = sorted(tasks, key=cost)
    if len(ranked) <= K:
        return ranked
    keep = {
        min(tasks, key=lambda t: (t.created_at, t.id)).id,
        min(tasks, key=lambda t: (distance[t.id], t.id)).id,
    }
    for t in ranked:
        if len(keep) >= K:
            break
        keep.add(t.id)
    return [t for t in ranked if t.id in keep]


def encode(ctx: DispatchContext, robot_id: str) -> tuple[np.ndarray, np.ndarray, list[TaskInfo]]:
    """Return (observation, action mask, candidate tasks) for one idle robot."""
    bot = ctx.bots[robot_id]
    kind = bot.info.kind
    spec = SPECS[kind]
    soc = bot.info.soc
    now = ctx.time
    distance = ctx.distance
    candidates = candidate_tasks(ctx, bot)
    obs = [0.0] * OBS_DIM
    mask = np.zeros(N_ACTIONS, dtype=bool)

    others = [b for b in ctx.bots.values() if b.info.id != robot_id and b.info.kind == kind]
    idle_others = [b for b in others if b.idle]
    busy = [b for b in others if b.busy]
    pending = ctx.compatible_tasks(kind)
    ages = [now - t.created_at for t in pending]

    if candidates:
        pickups = [distance(bot.node, ctx.source[t.id]) for t in candidates]
        nearest = min(pickups)
        oldest = max(now - t.created_at for t in candidates)
        eta_speed = 0.85 * spec.max_speed_loaded
        for i, task in enumerate(candidates):
            source, destination = ctx.source[task.id], ctx.destination[task.id]
            pickup = pickups[i]
            haul = distance(source, destination)
            age = now - task.created_at
            slack = 0.0
            late = 0.0
            if task.due_at is not None:
                slack = task.due_at - now - ((pickup + haul) / eta_speed + PICK_TIME + DROP_TIME)
                late = 1.0 if slack < 0 else 0.0
            closer_idle = 0
            best_other = math.inf
            for b in idle_others:
                d = distance(b.node, source)
                closer_idle += d < pickup
                best_other = min(best_other, d)
            closer_busy = sum(distance(b.node, source) < pickup for b in busy)
            chain = min(
                (distance(destination, ctx.source[t.id]) for t in pending if t.id != task.id),
                default=60.0,
            )
            row = (
                1.0,
                pickup / 40.0,
                haul / 40.0,
                min(age / 300.0, 4.0),
                1.0 if task.priority == 2 else 0.0,
                1.0 if task.priority >= 3 else 0.0,
                1.0 if task.due_at is not None else 0.0,
                max(-2.0, min(slack / 600.0, 3.0)),
                late,
                min(closer_idle, 3) / 3.0,
                1.0 if best_other is math.inf else max(-1.0, min((best_other - pickup) / 40.0, 1.0)),
                min(closer_busy, 3) / 3.0,
                min(chain, 60.0) / 40.0,
                ctx.energy_after(bot, task),
                1.0 if age >= oldest else 0.0,
                1.0 if pickup <= nearest else 0.0,
                (pickup - nearest) / 40.0,
            )
            obs[i * F : (i + 1) * F] = row
            mask[i] = True

    _, charger_distance = ctx.nearest_charger(bot.node)
    phase = 2.0 * math.pi * (now % 28800.0) / 28800.0
    obs[K * F :] = (
        soc,
        1.0 if soc < 0.3 else 0.0,
        max(0.0, 0.6 - soc),
        1.0 if kind == "pallet" else 0.0,
        1.0 if bot.charging else 0.0,
        min(len(pending) / 10.0, 3.0),
        min(max(ages, default=0.0) / 300.0, 4.0),
        min(sum(ages) / max(len(ages), 1) / 300.0, 4.0),
        len(idle_others) / 4.0,
        len(busy) / 6.0,
        (len(others) + 1) / 8.0,
        sum(b.charging for b in others) / 3.0,
        len(ctx.chargers) / 3.0,
        min(charger_distance, 80.0) / 40.0,
        math.sin(phase),
        math.cos(phase),
        len(pending) / max(1, len(idle_others) + 1) / 5.0,
    )

    can_charge = bool(ctx.chargers) and not bot.charging and soc < CHARGE_ALLOWED_SOC
    if can_charge and soc < FORCE_CHARGE_SOC:
        mask[:] = False
        mask[ACTION_CHARGE] = True
        return np.asarray(obs, dtype=np.float32), mask, candidates
    mask[ACTION_CHARGE] = can_charge

    # Waiting is only allowed when something else guarantees that the queue keeps moving:
    # either no task can be taken, or the robot keeps charging, or another robot will free up
    # (or has yet to decide) and no candidate has been waiting for too long.
    has_task = bool(candidates)
    someone_else = bool(busy) or any(not b.decided for b in idle_others)
    starving = has_task and max(now - t.created_at for t in candidates) > MAX_WAIT_AGE
    mask[ACTION_WAIT] = not has_task or bot.charging or (someone_else and not starving)
    return np.asarray(obs, dtype=np.float32), mask, candidates


def apply_action(ctx: DispatchContext, robot_id: str, action: int, candidates: list[TaskInfo]) -> Decision:
    """Turn a policy action into a decision and update the context."""
    bot = ctx.bots[robot_id]
    if action < K and action < len(candidates):
        ctx.take_task(robot_id, candidates[action].id)
    elif action == ACTION_CHARGE:
        charger, _ = ctx.nearest_charger(bot.node)
        if charger is None:
            ctx.take_wait(robot_id)
        else:
            ctx.take_charger(robot_id, charger)
    else:
        ctx.take_wait(robot_id)
    return ctx.decisions[-1]
