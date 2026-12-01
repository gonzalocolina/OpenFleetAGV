#!/usr/bin/env python
"""Evaluate the predictive models on held-out robots and on injected demo faults.

    uv run python scripts/eval_predictive.py

Writes results/predict_eval.json, docs/img/predict_battery.png and
docs/img/predict_failure.png. Needs data/telemetry and models/predict.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve

from openfleet.common.specs import SPECS
from openfleet.predict import dataset as D
from openfleet.predict import evaluation as E
from openfleet.predict import features as F
from openfleet.predict import models as M
from openfleet.predict.duty import DutyCycle
from openfleet.predict.health_sim import COMPONENTS, RobotHealthModel
from openfleet.predict.monitor import ALARM_RISK, COMPONENT_RISK, HealthMonitor

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
KINDS = ("pallet", "cart")
DT = 0.05
FLEET_PULL_RISK = 0.6  # a more conservative cut-off than ALARM_RISK, also reported

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


# ------------------------------------------------------------------ held-out robots


def _load_test(path: str):
    trace, kind, rid = D.load_robot(Path(path))
    spec = SPECS[kind]
    return D.build_table(trace, spec, rid), D.mission_legs(trace, spec)


def failure_report(table: D.Table, bundle: M.ModelBundle) -> tuple[dict, dict]:
    meta = bundle.meta
    p = bundle.failure_probability(table.X)
    model_s = E.smooth_scores(table, p)
    rule_raw = np.empty(len(p))
    anomaly = np.empty(len(p))
    for cart, kind in enumerate(KINDS):
        m = table.cart == cart
        rule_raw[m] = M.rule_scores(table.rules[m], meta["baseline"]["rules"][kind]).max(axis=1)
        anomaly[m] = M.anomaly_score(table.X[m], meta["anomaly"][kind])
    rule_s = E.smooth_scores(table, rule_raw)

    out = {}
    for name, scores, thr in (
        ("model", model_s, meta["failure"]["threshold"]),
        ("threshold_rules", rule_s, meta["baseline"]["threshold"]),
        ("threshold_rules_at_limits", rule_s, 1.0),
    ):
        out[name] = {**E.curve_metrics(table, scores), **E.alarm_report(table, scores, thr)}

    # Component identification on rows inside the horizon.
    inside = (table.label == 1) & (table.history >= D.MIN_HISTORY_S)
    pred = bundle.component_probability(table.X[inside]).argmax(axis=1)
    truth = table.component[inside]
    alarmed = model_s[inside] >= meta["failure"]["threshold"]
    out["component"] = {
        "accuracy_rows_in_horizon": float((pred == truth).mean()),
        "accuracy_rows_alarmed": float((pred[alarmed] == truth[alarmed]).mean()),
        "recall_per_component_alarmed": {
            c: float((pred[alarmed & (truth == i)] == i).mean()) for i, c in enumerate(COMPONENTS)
        },
    }
    # Event recall split by which component failed.
    ends = np.flatnonzero(np.r_[table.segment[1:] != table.segment[:-1], True])
    failed = ends[table.ttf[ends] < D.DECISION_EVERY_S + 1]
    per = {}
    for i, c in enumerate(COMPONENTS):
        sub = table.select(np.isin(table.segment, table.segment[failed][table.component[failed] == i]))
        mask = np.isin(table.segment, sub.segment)
        per[c] = {}
        for name, scores in (("model", model_s), ("threshold_rules", rule_s)):
            r = E.alarm_report(sub, scores[mask], out[name]["threshold"])
            per[c][name] = {k: r[k] for k in ("failures", "event_recall", "mean_lead_min")}
    out["per_component"] = per

    m = table.history >= D.MIN_HISTORY_S
    out["anomaly"] = {
        "roc_auc_degrading_vs_healthy": float(roc_auc_score(table.degrading[m], anomaly[m])),
        "roc_auc_failure_within_horizon": float(roc_auc_score(table.label[m], anomaly[m])),
        "healthy_share_above_0.5": float((anomaly[m & ~table.degrading] > 0.5).mean()),
    }
    curves = {"y": table.label[m], "model": model_s[m], "rules": rule_s[m]}
    return out, curves


def battery_report(table: D.Table, bundle: M.ModelBundle) -> tuple[dict, dict]:
    soc = table.X[:, F.FEATURE_INDEX["soc"]]
    keep = np.isfinite(table.minutes_to_empty) & (soc > 0.05) & (table.history % 60 == 0)
    sub = table.select(keep)
    soc = sub.X[:, F.FEATURE_INDEX["soc"]]
    capacity = np.where(sub.cart, SPECS["cart"].battery_capacity_ah, SPECS["pallet"].battery_capacity_ah)
    usage = sub.X[:, F.FEATURE_INDEX["usage_ema"]]
    truth = sub.minutes_to_empty
    preds = {
        "model": bundle.minutes_to_empty(sub.X),
        "naive_coulomb_5min": M.naive_minutes_to_empty(soc, np.nan_to_num(sub.current_5min), capacity),
        "naive_coulomb_running_avg": np.clip(soc / np.maximum(np.nan_to_num(usage), 1e-5), 0, M.MAX_MINUTES),
    }

    def stats(mask: np.ndarray) -> dict:
        out = {"rows": int(mask.sum()), "true_mean_min": float(truth[mask].mean())}
        for name, p in preds.items():
            err = np.abs(p[mask] - truth[mask])
            out[name] = {
                "mae_min": float(err.mean()),
                "median_abs_err_min": float(np.median(err)),
                "median_abs_pct_err": float(np.median(err / np.maximum(truth[mask], 1.0)) * 100),
            }
        return out

    report = {
        "all": stats(np.ones(len(truth), bool)),
        "soc_below_0.35": stats(soc < 0.35),
        "pallet": stats(~sub.cart),
        "cart": stats(sub.cart),
    }
    return report, {"truth": truth, "soc": soc, **preds}


def energy_report(legs: np.ndarray) -> dict:
    out = {}
    for cart, kind in enumerate(KINDS):
        for loaded, key in enumerate(("unloaded", "loaded")):
            m = (legs[:, 0] == cart) & (legs[:, 1] == loaded)
            d, wh = legs[m, 2], legs[m, 3]
            model = np.array([M.energy_for_mission(x, bool(loaded), kind) for x in d])
            physics = np.array([M.physics_mission_energy(x, bool(loaded), kind) for x in d])
            out[f"{kind}_{key}"] = {
                "legs": int(m.sum()),
                "mean_wh": float(wh.mean()),
                "model_mae_wh": float(np.abs(model - wh).mean()),
                "datasheet_formula_mae_wh": float(np.abs(physics - wh).mean()),
            }
    return out


# ------------------------------------------------------------------ demo scenarios


def run_scenario(job: tuple) -> dict:
    """20 Hz closed loop through the public API, as the full simulator would use it."""
    kind, component, ttf, seed, period = job
    every = max(round(period / DT), 1)  # steps between samples given to the monitor
    spec = SPECS[kind]
    rng = np.random.default_rng(seed)
    model = RobotHealthModel(spec, seed=seed, initial_soc=float(rng.uniform(0.5, 0.95)), faults=None)
    duty = DutyCycle(spec, seed=seed, busy=bool(seed % 2))
    monitor = HealthMonitor(kind)
    inject_at = float(rng.uniform(90.0, 600.0)) if component else math.inf
    end = inject_at + ttf if component else ttf
    t, steps, spent, updates = 0.0, 0, 0.0, 0
    timeline = []
    injected = False
    while t < end:
        if not injected and t >= inject_at:
            model.inject_fault(component, ttf)
            injected = True
        v, w, accel, payload, charging = duty.step(DT, model.soc)
        telemetry = model.step(DT, v, w, accel, payload, charging)
        t = model.t
        steps += 1
        if telemetry["failed"]:
            break
        if steps % every == 0:
            start = time.perf_counter()
            monitor.update(t, telemetry)
            spent += time.perf_counter() - start
            updates += 1
        if steps % 100 == 0:  # every 5 s
            s = monitor.snapshot()
            timeline.append((t, s["failureRisk"], s["component"], s["anomaly"]))
    return {
        "kind": kind,
        "component": component,
        "ttf": ttf,
        "seed": seed,
        "inject_at": inject_at,
        "fail_at": end if component else None,
        "duration_s": t,
        "timeline": timeline,
        "us_per_update": spent / max(updates, 1) * 1e6,
    }


def scenario_report(runs: list[dict], healthy: list[dict]) -> dict:
    def summarise(subset: list[dict]) -> dict:
        warned, leads, correct, pre, visible, strict = [], [], [], [], [], []
        for r in subset:
            strict.append(
                any(
                    x[1] >= FLEET_PULL_RISK
                    for x in r["timeline"]
                    if r["inject_at"] <= x[0] <= r["fail_at"] - 30.0
                )
            )
            visible.append(
                any(
                    x[1] >= COMPONENT_RISK
                    for x in r["timeline"]
                    if r["inject_at"] <= x[0] <= r["fail_at"] - 30.0
                )
            )
            after = [x for x in r["timeline"] if x[0] >= r["inject_at"] and x[1] >= ALARM_RISK]
            first = after[0] if after else None
            lead = r["fail_at"] - first[0] if first else 0.0
            warned.append(lead >= 30.0)
            if lead >= 30.0:
                leads.append(lead)
                correct.append(after[-1][2] == r["component"])
            pre.append(any(x[1] >= ALARM_RISK for x in r["timeline"] if x[0] < r["inject_at"]))
        return {
            "runs": len(subset),
            "warned_at_least_30s_before": float(np.mean(warned)),
            "risk_above_0.25_at_least_30s_before": float(np.mean(visible)),
            "risk_above_0.6_at_least_30s_before": float(np.mean(strict)),
            "mean_lead_s": float(np.mean(leads)) if leads else 0.0,
            "median_lead_s": float(np.median(leads)) if leads else 0.0,
            "component_correct_of_warned": float(np.mean(correct)) if correct else 0.0,
            "alarmed_before_injection": float(np.mean(pre)),
        }

    out = {"all": summarise(runs)}
    for ttf in sorted({r["ttf"] for r in runs}):
        out[f"ttf_{ttf}s"] = summarise([r for r in runs if r["ttf"] == ttf])
    for c in COMPONENTS:
        out[c] = summarise([r for r in runs if r["component"] == c])
    episodes, hours = 0, 0.0
    for r in healthy:
        above = [x[1] >= ALARM_RISK for x in r["timeline"]]
        episodes += sum(1 for i, a in enumerate(above) if a and (i == 0 or not above[i - 1]))
        hours += r["duration_s"] / 3600.0
    out["healthy_control"] = {
        "runs": len(healthy),
        "robot_hours": hours,
        "alarm_episodes": episodes,
        "alarms_per_robot_day": episodes / hours * 24.0,
    }
    out["mean_monitor_update_us"] = float(np.mean([r["us_per_update"] for r in runs + healthy]))
    return out


# ------------------------------------------------------------------ plots


def _style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.grid(color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


_BATTERY_SERIES = (
    ("model", "LightGBM model", BLUE),
    ("naive_coulomb_5min", "Coulomb count, last 5 min", ORANGE),
    ("naive_coulomb_running_avg", "Coulomb count, running average", AQUA),
)


def plot_battery(data: dict, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), constrained_layout=True)
    truth = data["truth"]
    top = float(np.percentile(truth, 99.5))
    for ax, (key, label, color) in zip(axes[:2], _BATTERY_SERIES[:2], strict=True):
        pick = np.random.default_rng(0).choice(len(truth), size=min(4000, len(truth)), replace=False)
        ax.scatter(truth[pick], data[key][pick], s=5, alpha=0.25, color=color, linewidths=0)
        ax.plot([0, top], [0, top], color=MUTED, linewidth=1, linestyle="--")
        ax.set_xlim(0, top)
        ax.set_ylim(0, top * 1.3)
        mae = np.abs(data[key] - truth).mean()
        _style(
            ax,
            f"{label}: MAE {mae:.0f} min",
            "true minutes to empty",
            "predicted (points above the frame not shown)",
        )
    ax = axes[2]
    edges = np.linspace(0.05, 1.0, 11)
    centres = 0.5 * (edges[1:] + edges[:-1])
    for key, label, color in _BATTERY_SERIES:
        err = np.abs(data[key] - truth)
        values = [
            err[(data["soc"] >= a) & (data["soc"] < b)].mean()
            if ((data["soc"] >= a) & (data["soc"] < b)).any()
            else np.nan
            for a, b in zip(edges[:-1], edges[1:], strict=True)
        ]
        ax.plot(centres, values, color=color, linewidth=2, marker="o", markersize=4, label=label)
    ax.set_yscale("log")
    _style(ax, "Mean absolute error by charge level", "state of charge", "minutes (log scale)")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.suptitle("Minutes-to-empty on held-out robots (synthetic data)", color=INK, fontsize=12)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_failure(curves: dict, report: dict, runs: list[dict], path: Path) -> None:
    fig = plt.figure(figsize=(13, 8), constrained_layout=True)
    grid = fig.add_gridspec(2, 4)

    # Top row: one injected 10 minute fault per component (first seed, pallet robot).
    for k, component in enumerate(COMPONENTS):
        ax = fig.add_subplot(grid[0, k])
        r = next(x for x in runs if x["component"] == component and x["ttf"] == 600 and x["kind"] == "pallet")
        t = (np.array([x[0] for x in r["timeline"]]) - r["inject_at"]) / 60.0
        ax.plot(t, [x[1] for x in r["timeline"]], color=BLUE, linewidth=2, label="failure risk")
        ax.plot(t, [x[3] for x in r["timeline"]], color=AQUA, linewidth=1.2, label="anomaly score")
        ax.axhline(ALARM_RISK, color=MUTED, linewidth=1, linestyle="--")
        ax.axvline(0, color=MUTED, linewidth=1, linestyle=":")
        ax.axvline(r["ttf"] / 60.0, color=INK, linewidth=1.2)
        ax.set_ylim(-0.02, 1.04)
        ax.set_xlim(max(t[0], -6), r["ttf"] / 60.0 + 0.4)
        _style(
            ax,
            component.replace("_", " "),
            "minutes since injection (solid line: failure)",
            "score" if k == 0 else "",
        )
        if k == 0:
            ax.legend(frameon=False, fontsize=8, loc="upper left", labelcolor=INK)

    y = curves["y"]
    names = (
        ("model", "model", "LightGBM model", BLUE),
        ("rules", "threshold_rules", "Threshold rules", ORANGE),
    )
    roc_ax = fig.add_subplot(grid[1, 0:2])
    pr_ax = fig.add_subplot(grid[1, 2:4])
    for key, rkey, label, color in names:
        fpr, tpr, _ = roc_curve(y, curves[key])
        roc_ax.plot(fpr, tpr, color=color, linewidth=2, label=f"{label} (AUC {report[rkey]['roc_auc']:.3f})")
        precision, recall, _ = precision_recall_curve(y, curves[key])
        pr_ax.plot(
            recall, precision, color=color, linewidth=2, label=f"{label} (AP {report[rkey]['pr_auc']:.3f})"
        )
        pr_ax.plot(
            report[rkey]["recall"],
            report[rkey]["precision"],
            marker="o",
            markersize=8,
            color=color,
            markeredgecolor="white",
            markeredgewidth=2,
        )
    roc_ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, linestyle="--")
    pr_ax.axhline(y.mean(), color=MUTED, linewidth=1, linestyle="--")
    _style(roc_ax, "ROC: failure within 30 min", "false positive rate", "true positive rate")
    _style(pr_ax, "Precision-recall (dot: operating point)", "recall", "precision")
    roc_ax.legend(frameon=False, fontsize=8, loc="lower right", labelcolor=INK)
    pr_ax.legend(frameon=False, fontsize=8, loc="upper right", labelcolor=INK)
    fig.suptitle(
        "Injected 10 min faults through the runtime monitor (top) and held-out robots (bottom), synthetic data",
        color=INK,
        fontsize=12,
    )
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "telemetry")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seeds", type=int, default=6, help="repetitions of every demo scenario")
    args = ap.parse_args()
    start = time.time()

    bundle = M.load_bundle(M.DEFAULT_MODEL_DIR)
    if bundle.failure is None or bundle.battery is None:
        raise SystemExit("models missing: run scripts/train_predictive.py first")
    test_ids = set(bundle.meta["split"]["test"])
    files = [str(f) for f in D.robot_files(args.data) if int(f.stem.split("_")[1]) in test_ids]

    # The monitor is fed either every physics step or one point sample per second.
    jobs = [
        (kind, comp, ttf, 10_000 + 97 * s + 13 * i + k, DT)
        for k, kind in enumerate(KINDS)
        for i, comp in enumerate(COMPONENTS)
        for ttf in (180, 300, 600)
        for s in range(args.seeds)
    ]
    controls = [(kind, None, 3600, 50_000 + 2 * s + k, DT) for k, kind in enumerate(KINDS) for s in range(24)]
    with ProcessPoolExecutor(args.workers) as pool:
        loaded = list(pool.map(_load_test, files))
        runs = list(pool.map(run_scenario, jobs))
        healthy = list(pool.map(run_scenario, controls))
        runs_1hz = list(pool.map(run_scenario, [(*j[:4], 1.0) for j in jobs]))
        healthy_1hz = list(pool.map(run_scenario, [(*j[:4], 1.0) for j in controls]))
    table = D.Table.concat([x[0] for x in loaded])
    legs = np.concatenate([x[1] for x in loaded])
    del loaded
    print(
        f"test table {table.X.shape} and {2 * (len(runs) + len(healthy))} scenarios in {time.time() - start:.0f} s"
    )

    failure, curves = failure_report(table, bundle)
    battery, battery_data = battery_report(table, bundle)
    results = {
        "note": "All data is synthetic, produced by openfleet.predict.health_sim.",
        "dataset": bundle.meta["data"] | {"channels": None},
        "split_robots": {k: len(v) for k, v in bundle.meta["split"].items()},
        "horizon_min": D.HORIZON_S / 60,
        "alarm_budget_per_robot_day": bundle.meta["alarm_budget_per_robot_day"],
        "failure": failure,
        "demo_injected_faults": scenario_report(runs, healthy),
        "demo_injected_faults_1hz_samples": scenario_report(runs_1hz, healthy_1hz),
        "battery_minutes_to_empty": battery,
        "mission_energy": energy_report(legs),
        "model_files_mb": sum(f.stat().st_size for f in M.DEFAULT_MODEL_DIR.iterdir()) / 1e6,
    }
    del results["dataset"]["channels"]

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "docs" / "img").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "predict_eval.json").write_text(json.dumps(results, indent=2) + "\n")
    plot_battery(battery_data, ROOT / "docs" / "img" / "predict_battery.png")
    plot_failure(curves, failure, runs, ROOT / "docs" / "img" / "predict_failure.png")
    print(json.dumps(results, indent=1))
    print(f"done in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
