"""Alarm-oriented metrics shared by training (threshold choice) and evaluation."""

from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

from openfleet.predict.dataset import (
    DECISION_EVERY_S,
    HORIZON_S,
    MIN_HISTORY_S,
    SMOOTH_ALPHA,
    Table,
)

EPISODE_GAP_S = 600  # alarms closer than this belong to the same episode
MIN_USEFUL_LEAD_S = 60


def smooth_scores(table: Table, score: np.ndarray) -> np.ndarray:
    """Causal smoothing per segment, as the runtime monitor does it."""
    out = np.empty(len(score))
    starts = np.flatnonzero(np.r_[True, table.segment[1:] != table.segment[:-1]])
    a = SMOOTH_ALPHA
    for lo, hi in zip(starts, np.r_[starts[1:], len(score)], strict=True):
        x = np.asarray(score[lo:hi], dtype=float)
        out[lo:hi] = lfilter([a], [1.0, a - 1.0], x, zi=[(1.0 - a) * x[0]])[0]
    out[table.history < MIN_HISTORY_S] = 0.0
    return out


def alarm_report(table: Table, smoothed: np.ndarray, threshold: float) -> dict:
    """Sample-level and event-level behaviour of `smoothed >= threshold`.

    An alarm *episode* is `actionable` if a failure is within the horizon at some
    point of it, `premature` if a degradation is under way but the failure is further
    off, and `false` if nothing is degrading at all.
    """
    alarm = smoothed >= threshold
    label = table.label.astype(bool)
    robot_days = len(alarm) * DECISION_EVERY_S / 86400.0

    idx = np.flatnonzero(alarm)
    counts = {"actionable": 0, "premature": 0, "false": 0}
    if len(idx):
        new = np.r_[
            True,
            (table.segment[idx][1:] != table.segment[idx][:-1]) | (np.diff(table.t[idx]) > EPISODE_GAP_S),
        ]
        episode = np.cumsum(new) - 1
        n = episode[-1] + 1
        actionable = np.bincount(episode, weights=label[idx], minlength=n) > 0
        degrading = np.bincount(episode, weights=table.degrading[idx], minlength=n) > 0
        counts["actionable"] = int(actionable.sum())
        counts["premature"] = int((~actionable & degrading).sum())
        counts["false"] = int((~actionable & ~degrading).sum())

    # Failures: segments whose last decision row is within one period of the failure.
    ends = np.flatnonzero(np.r_[table.segment[1:] != table.segment[:-1], True])
    failed = table.segment[ends[table.ttf[ends] < DECISION_EVERY_S + 1]]
    in_horizon = label & np.isin(table.segment, failed)
    lead = {int(s): 0.0 for s in failed}
    for i in np.flatnonzero(alarm & in_horizon):
        s = int(table.segment[i])
        lead[s] = max(lead[s], float(table.ttf[i]))
    leads = np.array(list(lead.values()))
    warned = leads[leads >= MIN_USEFUL_LEAD_S]

    tp = int((alarm & label).sum())
    return {
        "threshold": float(threshold),
        "precision": tp / max(int(alarm.sum()), 1),
        "recall": tp / max(int(label.sum()), 1),
        "failures": int(len(leads)),
        "failures_warned": int(len(warned)),
        "event_recall": float(len(warned) / max(len(leads), 1)),
        "mean_lead_min": float(warned.mean() / 60.0) if len(warned) else 0.0,
        "median_lead_min": float(np.median(warned) / 60.0) if len(warned) else 0.0,
        "robot_days": robot_days,
        "false_alarms_per_robot_day": counts["false"] / robot_days,
        "premature_alarms_per_robot_day": counts["premature"] / robot_days,
        "episodes": counts,
    }


def non_actionable_rate(report: dict) -> float:
    return report["false_alarms_per_robot_day"] + report["premature_alarms_per_robot_day"]


def choose_threshold(table: Table, smoothed: np.ndarray, budget_per_robot_day: float) -> float:
    """Lowest threshold such that it, and every higher one, stays within the alarm budget."""
    ordered = np.sort(smoothed)
    qs = 1.0 - np.logspace(np.log10(0.6), -4, 120)
    candidates = np.unique(ordered[(qs * (len(ordered) - 1)).astype(int)])[::-1]
    best = float(candidates[0])
    for thr in candidates:
        if thr <= 0 or non_actionable_rate(alarm_report(table, smoothed, thr)) > budget_per_robot_day:
            break
        best = float(thr)
    return best


def curve_metrics(table: Table, smoothed: np.ndarray) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score

    m = table.history >= MIN_HISTORY_S
    y = table.label[m]
    return {
        "roc_auc": float(roc_auc_score(y, smoothed[m])),
        "pr_auc": float(average_precision_score(y, smoothed[m])),
        "positive_rate": float(y.mean()),
        "horizon_min": HORIZON_S / 60,
    }
