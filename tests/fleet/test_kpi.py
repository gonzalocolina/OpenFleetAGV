"""Stall-aware KPIs: censored lead times and the stall monitor."""

from types import SimpleNamespace

import numpy as np
import pytest

from openfleet.fleet.kpi import StallMonitor, km_summary, order_kpis


def test_km_without_censoring_is_the_plain_mean_and_quantile():
    x = list(np.arange(1.0, 101.0))
    mean, p95, bound = km_summary(x, [True] * 100)
    assert mean == pytest.approx(np.mean(x))
    assert p95 == pytest.approx(95.0)
    assert not bound


def test_a_young_open_order_does_not_lower_the_mean_but_an_old_one_raises_it():
    done = [100.0] * 10
    plain, _, _ = km_summary(done, [True] * 10)
    young, _, _ = km_summary(done + [5.0], [True] * 10 + [False])
    old, p95, bound = km_summary(done + [2000.0], [True] * 10 + [False])
    assert young == pytest.approx(plain)
    assert old > plain
    assert p95 == pytest.approx(2000.0) and bound  # p95 not reached: lower bound


def order(status, created, finished=None):
    return SimpleNamespace(status=status, created_at=created, finished_at=finished)


def test_order_kpis_reports_the_oldest_open_order():
    k = order_kpis([order("done", 0, 100), order("pending", 50), order("active", 900)], t=1000.0)
    assert k["completed"] == 1 and k["open"] == 2
    assert k["oldestOpen"] == 950.0
    assert k["meanLeadTime"] == 100.0
    assert k["meanLeadTimeInclOpen"] > 100.0


def test_stall_monitor_counts_a_robot_that_does_not_move_with_a_job():
    m = StallMonitor(threshold=60.0)
    for t in range(0, 200):
        moving = t >= 150  # stuck from t=0 to t=150
        x = 0.0 if not moving else (t - 150) * 0.5
        m.update(float(t), {"R1": (x, 0.0, True, "WAITING"), "R2": (0.0, 0.0, False, "IDLE")}, open_orders=1)
    s = m.summary(200.0)
    assert s["stuckEpisodes"] == 1
    assert s["longestStuck"] == pytest.approx(151.0, abs=1.0)
    assert s["stuckSeconds"] == pytest.approx(151.0, abs=2.0)
    assert s["longestNoDelivery"] == pytest.approx(199.0, abs=1.0)


def test_idle_or_charging_robots_are_never_stuck():
    m = StallMonitor(threshold=10.0)
    for t in range(100):
        m.update(float(t), {"R": (0.0, 0.0, True, "CHARGING"), "S": (0.0, 0.0, False, "WAITING")}, 0)
    assert m.summary(100.0)["stuckEpisodes"] == 0
