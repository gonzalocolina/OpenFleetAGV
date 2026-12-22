#!/usr/bin/env python
"""Train the predictive models from data/telemetry into models/predict/.

    uv run python scripts/gen_telemetry.py
    uv run --group train python scripts/train_predictive.py

Robots are split by id into train / validation / test. Models see only the train
robots; alarm thresholds are chosen on the validation robots; test robots are left
for scripts/eval_predictive.py.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np

from openfleet.common.specs import SPECS
from openfleet.predict import dataset as D
from openfleet.predict import evaluation as E
from openfleet.predict import features as F
from openfleet.predict import models as M

ROOT = Path(__file__).resolve().parents[1]
NEGATIVE_FRACTION = 0.15
BATTERY_FRACTION = 0.12
ALARM_BUDGET = 0.5  # non-actionable alarm episodes per robot-day, on validation robots


def _train_robot(path: str):
    trace, kind, rid = D.load_robot(Path(path))
    spec = SPECS[kind]
    table = D.build_table(trace, spec, rid)
    rng = np.random.default_rng(rid)
    keep = (table.label == 1) | (rng.random(len(table.label)) < NEGATIVE_FRACTION)
    keep_batt = np.isfinite(table.drain_target) & (rng.random(len(table.label)) < BATTERY_FRACTION)
    batt = (table.X[keep_batt][:, M.BATTERY_COLUMNS], table.drain_target[keep_batt])
    return table.select(keep), batt, D.mission_legs(trace, spec)


def _full_robot(path: str):
    trace, kind, rid = D.load_robot(Path(path))
    return D.build_table(trace, SPECS[kind], rid)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "telemetry")
    ap.add_argument("--out", type=Path, default=M.DEFAULT_MODEL_DIR)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    start = time.time()

    files = D.robot_files(args.data)
    ids = [int(f.stem.split("_")[1]) for f in files]
    split = {
        s: [str(f) for f, i in zip(files, ids, strict=True) if D.split_of(i) == s]
        for s in ("train", "val", "test")
    }
    print({s: len(v) for s, v in split.items()}, "robots")

    with ProcessPoolExecutor(args.workers) as pool:
        parts = list(pool.map(_train_robot, split["train"]))
        val = D.Table.concat(list(pool.map(_full_robot, split["val"])))
    train = D.Table.concat([p[0] for p in parts])
    Xb = np.concatenate([p[1][0] for p in parts])
    yb = np.log(np.concatenate([p[1][1] for p in parts]))
    legs = np.concatenate([p[2] for p in parts])
    del parts
    print(f"features built in {time.time() - start:.0f} s: train {train.X.shape}, val {val.X.shape}")

    common = {
        "num_threads": args.threads,
        "verbosity": -1,
        "seed": 1,
        "deterministic": True,
        "force_col_wise": True,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "learning_rate": 0.05,
    }

    # --- failure within the horizon
    failure = lgb.train(
        {**common, "objective": "binary", "num_leaves": 31, "min_data_in_leaf": 500, "lambda_l2": 5.0},
        lgb.Dataset(train.X, train.label, feature_name=F.FEATURE_NAMES),
        num_boost_round=300,
    )
    # --- which component (trained on rows inside the horizon only)
    pos = train.label == 1
    component = lgb.train(
        {**common, "objective": "multiclass", "num_class": 4, "num_leaves": 15, "min_data_in_leaf": 300},
        lgb.Dataset(train.X[pos], train.component[pos], feature_name=F.FEATURE_NAMES),
        num_boost_round=100,
    )
    # --- battery: log of the future mean drain rate
    battery = lgb.train(
        {**common, "objective": "huber", "alpha": 0.1, "num_leaves": 31, "min_data_in_leaf": 500},
        lgb.Dataset(Xb, yb, feature_name=M.BATTERY_FEATURES),
        num_boost_round=300,
    )
    print(f"boosters trained at {time.time() - start:.0f} s")

    healthy = ~train.degrading
    rules = {}
    for cart, kind in enumerate(("pallet", "cart")):
        rules[kind] = M.fit_rules(train.rules[train.cart == cart], healthy[train.cart == cart])
    anomaly = {}
    for cart, kind in enumerate(("pallet", "cart")):
        anomaly[kind] = M.fit_anomaly(train.X[train.cart == cart], healthy[train.cart == cart])

    args.out.mkdir(parents=True, exist_ok=True)
    failure.save_model(str(args.out / "failure.txt"))
    component.save_model(str(args.out / "component.txt"))
    battery.save_model(str(args.out / "battery.txt"))

    # --- operating points, chosen on validation robots with the same budget for both
    p_val = M.calibrate(failure.predict(val.X), NEGATIVE_FRACTION)
    s_val = E.smooth_scores(val, p_val)
    threshold = E.choose_threshold(val, s_val, ALARM_BUDGET)
    rule_val = np.empty(len(val.label))
    for cart, kind in enumerate(("pallet", "cart")):
        m = val.cart == cart
        rule_val[m] = M.rule_scores(val.rules[m], rules[kind]).max(axis=1)
    rule_val = E.smooth_scores(val, rule_val)
    rule_threshold = E.choose_threshold(val, rule_val, ALARM_BUDGET)

    meta = {
        "feature_names": F.FEATURE_NAMES,
        "horizon_s": D.HORIZON_S,
        "decision_every_s": D.DECISION_EVERY_S,
        "alarm_budget_per_robot_day": ALARM_BUDGET,
        "failure": {"negative_fraction": NEGATIVE_FRACTION, "threshold": threshold},
        "baseline": {"rules": rules, "threshold": rule_threshold},
        "anomaly": anomaly,
        "mission_energy": M.fit_mission_energy(legs),
        "predict_threads": 1,
        "split": {s: [int(Path(f).stem.split("_")[1]) for f in v] for s, v in split.items()},
        "data": json.loads((args.data / "meta.json").read_text()),
    }
    (args.out / "meta.json").write_text(json.dumps(meta))

    for name, table, s, thr in (("model", val, s_val, threshold), ("rules", val, rule_val, rule_threshold)):
        r = E.alarm_report(table, s, thr)
        c = E.curve_metrics(table, s)
        print(
            f"val {name}: thr {thr:.3f} roc {c['roc_auc']:.3f} pr {c['pr_auc']:.3f} "
            f"P {r['precision']:.2f} R {r['recall']:.2f} events {r['event_recall']:.2f} "
            f"lead {r['mean_lead_min']:.1f} min, false/rd {r['false_alarms_per_robot_day']:.2f} "
            f"premature/rd {r['premature_alarms_per_robot_day']:.2f}"
        )
    size = sum(f.stat().st_size for f in args.out.iterdir()) / 1e6
    print(f"saved to {args.out} ({size:.2f} MB) in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()
