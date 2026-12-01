"""Rule-based and optimisation-based dispatchers used as references.

All of them share the same battery rule, the usual industrial one: a robot below
`low_soc` (25 %) goes to the nearest free charger and stays out of service until it
reaches `resume_soc`; otherwise idle robots without work park (stay where they are).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from openfleet.dispatch.features import CRITICAL_SOC, DispatchContext
from openfleet.dispatch.interface import Decision, DispatchState, TaskInfo


class _RuleDispatcher:
    name = "rule"

    def __init__(self, low_soc: float = 0.25, resume_soc: float = 0.6):
        self.low_soc = low_soc
        self.resume_soc = resume_soc

    def _charging_rule(self, ctx: DispatchContext) -> list[str]:
        """Send low robots to charge; return the robots that may take tasks."""
        available = []
        for bot in sorted(ctx.bots.values(), key=lambda b: (b.info.soc, b.info.id)):
            if not bot.idle:
                continue
            soc = bot.info.soc
            if bot.charging:
                if soc >= self.resume_soc:
                    available.append(bot.info.id)
                continue
            if soc < self.low_soc:
                charger, _ = ctx.nearest_charger(bot.node)
                if charger is not None:
                    ctx.take_charger(bot.info.id, charger)
                    continue
                if soc < CRITICAL_SOC:
                    continue  # too low to work: wait for a charger
            available.append(bot.info.id)
        return sorted(available)

    def _assign(self, ctx: DispatchContext, available: list[str]) -> None:
        raise NotImplementedError

    def decide(self, state: DispatchState) -> list[Decision]:
        ctx = DispatchContext(state)
        self._assign(ctx, self._charging_rule(ctx))
        for bot in ctx.bots.values():
            if bot.idle and not bot.decided:
                ctx.decisions.append(ctx.park_or_wait(bot.info.id))
        return ctx.decisions


def _pickup(ctx: DispatchContext, robot_id: str, task: TaskInfo) -> float:
    return ctx.distance(ctx.bots[robot_id].node, ctx.source[task.id])


class FifoNearestDispatcher(_RuleDispatcher):
    """Oldest pending order first, to the nearest idle compatible robot (the usual default)."""

    name = "fifo_nearest"

    def _assign(self, ctx: DispatchContext, available: list[str]) -> None:
        free = list(available)
        for task in sorted(ctx.tasks.values(), key=lambda t: (t.created_at, t.id)):
            options = [r for r in free if ctx.feasible(ctx.bots[r], task)]
            if not options:
                continue
            robot = min(options, key=lambda r: (_pickup(ctx, r, task), r))
            ctx.take_task(robot, task.id)
            free.remove(robot)


class NearestTaskDispatcher(_RuleDispatcher):
    """Greedy shortest-empty-travel: repeatedly assign the closest (robot, task) pair."""

    name = "nearest_task"

    def _assign(self, ctx: DispatchContext, available: list[str]) -> None:
        free = list(available)
        while free and ctx.tasks:
            pairs = [
                (_pickup(ctx, r, t), t.created_at, t.id, r)
                for r in free
                for t in ctx.tasks.values()
                if ctx.feasible(ctx.bots[r], t)
            ]
            if not pairs:
                break
            _, _, task_id, robot = min(pairs)
            ctx.take_task(robot, task_id)
            free.remove(robot)


class HungarianDispatcher(_RuleDispatcher):
    """Batch assignment: minimise Σ (empty distance − urgency credit) over robots × orders.

    The cost is `pickup + w_haul·haul − w_age·age − w_priority·(priority−1) − w_due·urgency`
    (metres), solved exactly with the Hungarian method. A strong operations-research
    reference: it uses the same information as the learned policy.
    """

    name = "hungarian"

    def __init__(
        self,
        low_soc: float = 0.25,
        resume_soc: float = 0.6,
        w_age: float = 0.15,
        w_priority: float = 15.0,
        w_haul: float = 0.5,
        w_due: float = 15.0,
    ):
        super().__init__(low_soc, resume_soc)
        self.w_age, self.w_priority, self.w_haul, self.w_due = w_age, w_priority, w_haul, w_due

    def cost(self, ctx: DispatchContext, robot_id: str, task: TaskInfo) -> float:
        pickup = _pickup(ctx, robot_id, task)
        haul = ctx.distance(ctx.source[task.id], ctx.destination[task.id])
        urgent = 0.0
        if task.due_at is not None:
            slack = task.due_at - ctx.time - (pickup + haul) - 45.0
            urgent = 1.0 if 0.0 <= slack < 180.0 else 0.0
        return (
            pickup
            + self.w_haul * haul
            - self.w_age * (ctx.time - task.created_at)
            - self.w_priority * (task.priority - 1)
            - self.w_due * urgent
        )

    def _assign(self, ctx: DispatchContext, available: list[str]) -> None:
        tasks = list(ctx.tasks.values())
        if not available or not tasks:
            return
        big = 1e7
        cost = np.full((len(available), len(tasks)), big)
        for i, robot in enumerate(available):
            for j, task in enumerate(tasks):
                if ctx.feasible(ctx.bots[robot], task):
                    cost[i, j] = self.cost(ctx, robot, task)
        for i, j in zip(*linear_sum_assignment(cost), strict=True):
            if cost[i, j] < big:
                ctx.take_task(available[i], tasks[j].id)


class OpportunityChargingMixin(_RuleDispatcher):
    """Adds the common improvement rule: top up when there is nothing to do."""

    opportunity_soc = 0.6

    def decide(self, state: DispatchState) -> list[Decision]:
        decisions = super().decide(state)
        free = list(state.chargers)
        used = {d.station for d in decisions if d.action == "charge"}
        free = [c for c in free if c not in used]
        robots = {r.id: r for r in state.robots}
        assigned = {d.task_id for d in decisions if d.action == "task"}
        open_kinds = {t.kind for t in state.tasks if t.id not in assigned}
        for i, d in enumerate(decisions):
            robot = robots[d.robot_id]
            if (
                d.action in ("park", "wait")
                and not robot.charging
                and robot.soc < self.opportunity_soc
                and robot.kind not in open_kinds
                and free
            ):
                node = robot.node
                charger = min(free, key=lambda c: (state.distance(node, state.station_node(c)), c))
                free.remove(charger)
                decisions[i] = Decision(d.robot_id, "charge", station=charger)
        return decisions


class HungarianOpportunityDispatcher(OpportunityChargingMixin, HungarianDispatcher):
    """Hungarian assignment plus opportunity charging (the strongest hand-written reference)."""

    name = "hungarian_oppcharge"

    def __init__(self, **kw):
        super().__init__(**{"resume_soc": 0.4, **kw})
