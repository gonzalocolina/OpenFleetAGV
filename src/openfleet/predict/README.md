# Predictive layer: battery and predictive maintenance

Battery autonomy, mission energy and failure warning for the two robot types in
`openfleet.common.specs`.

**All data is synthetic.** The models are trained and evaluated on telemetry produced
by `health_sim.py`. The numbers below show that the pipeline recovers the fault
signatures that simulator generates. They say nothing about accuracy on a physical robot.

## Usage

```python
from openfleet.common.specs import SPECS
from openfleet.predict import HealthMonitor, RobotHealthModel

model = RobotHealthModel(SPECS["pallet"], seed=1, initial_soc=0.8, faults=None)
monitor = HealthMonitor("pallet")  # one per robot; models are loaded once

telemetry = model.step(0.05, v=0.8, w=0.0, accel=0.0, payload_kg=500.0, charging=False)
monitor.update(model.t, telemetry)  # every physics step, or one sample per second
monitor.snapshot()
# {"failureRisk", "component", "anomaly", "minutesToEmpty", "chargeRecommended", "soc", "voltage"}

model.inject_fault("drive_motor", 420.0)  # demo: fails 7 minutes from now
```

Integration notes:

- `faults="random"` (the default) schedules rare spontaneous degradation (mean onset
  50 h per component). `faults=None` (or `False`, or `[]`) means healthy until
  `inject_fault`.
- The monitor needs every key of `step`'s dict (`TELEMETRY_CHANNELS`, with the slip
  ratio under `odom_slip_ratio`). Samples with missing keys are ignored.
- Components: `drive_motor`, `battery`, `lidar`, `wheel`.
- `telemetry["failed"]` / `["failed_component"]` flag a failure. Stopping the robot
  is the caller's job, and so is stopping it at `soc == 0`.
- `failureRisk` is a score, **not a probability**. It is monotonic in the model's
  probability of a failure within 30 min, rescaled so that the alarm threshold reads
  **0.5** (`ALARM_RISK`).
- `component` is `None` below a risk of 0.25.
- The monitor resets itself when `failed` goes back to false. After *preventive*
  maintenance (repair before failure), call `model.repair()` and `monitor.reset()`.
- Before the first `update`, `soc`, `voltage` and `minutesToEmpty` are `None`. No risk
  is raised during the first 30 s of history.
- `chargeRecommended` is true if the next mission (default 120 m loaded plus a 60 m
  empty approach) plus a 20 % reserve exceeds the available energy, or if fewer than
  30 min remain. With these pack sizes one mission is well under 1 % of capacity, so
  the reserve dominates. Use `charge_recommended(..., reserve_soc=...)` for
  opportunity-charging policies.
- Without model files (or with files that do not match the current features) the
  monitor falls back to threshold rules and coulomb counting.

## Reproduce

```bash
uv run python scripts/gen_telemetry.py                    # data/telemetry, about 3 GB
uv run python scripts/train_predictive.py                 # models/predict, about 2.8 MB
uv run --group train python scripts/eval_predictive.py    # results/, docs/img/ (needs matplotlib)
```

Generation, training and evaluation each take a few minutes on a 12-thread CPU.
Every random source is seeded. Training and runtime need `numpy` and `lightgbm`;
training and evaluation also use `scipy`, and evaluation uses `scikit-learn`.

## Simulator (`health_sim.py`, `duty.py`)

- **Electrical:** idle power, plus rolling power proportional to total mass and speed,
  acceleration (with a little regeneration) and turning terms. LFP open-circuit
  voltage curve minus I·R, where R grows with age, cold and cell faults. CC-CV charging.
- **Thermal:** first-order battery and motor temperatures.
- **Degradation:** severity `((t - onset) / duration) ** p` with `p` in [1.5, 3], so it
  accelerates; random intensity and, for the motor, side. Failure at severity 1.

  | Component | Signature |
  | --- | --- |
  | drive motor bearing | vibration, current on one side, motor temperature |
  | battery cell | resistance and voltage sag, capacity fade, temperature |
  | lidar window | ratio of invalid returns |
  | wheel / caster | slip, vibration |

- **Confounders:** per-unit sensor gains and offsets, unknown ambient temperature, and
  temporary rough floor, slippery patches, open areas and ramps that mimic faults.
- **Duty:** missions (empty and loaded legs, docking, handling), turns, idle periods,
  charging when low, and workload regimes that change every 0.5 to 3 h.

## Data

240 robot traces (half pallet, half cart), 48 h of operation each at 1 Hz:
41.5 million rows, 2143 failures. Failures are heavily accelerated (mean onset 20 h
per component; development time log-uniform from 3 min to 4 h). A failed component is
repaired at once and a new segment starts.

Split **by robot**: 144 train, 36 validation (alarm thresholds only), 60 test.

## Models

**Features** (`features.py`, shared by training and runtime): 15 s, 1 min, 5 min and
15 min means, standard deviations and trends of *residuals* against a healthy nominal
robot at the same speed, turn rate and load (vibration, motor currents and asymmetry,
slip, voltage sag), plus lidar invalid ratio, temperatures, resistance excess and the
ratio of observed to coulomb-counted SOC drop.

| Model | Type | Output |
| --- | --- | --- |
| `failure.txt` | LightGBM binary | a failure within 30 min |
| `component.txt` | LightGBM 4-class, trained on rows inside the horizon | which component |
| `battery.txt` | LightGBM (Huber) on log drain rate | minutes to empty = SOC / rate |
| `meta.json` | robust z-scores | anomaly score (0.5 = healthy 99th percentile) |
| `meta.json` | least squares per type and load | mission energy `a·metres + b` |

**Why 30 minutes:** it leaves time to finish the current transport (a few minutes),
drive to a maintenance spot and plan a replacement. A much longer horizon asks the
model to see symptoms that barely exist yet.

**Alarm threshold:** the lowest value that stays within 0.5 non-actionable alarm
episodes per robot-day on the validation robots. The rule baseline gets the same budget.

**Rule baseline:** 1 min averages of raw signals (vibration, motor current, motor
temperature, slip, lidar invalid ratio, battery temperature, minimum voltage) against
limits at the healthy 99.5th percentile, one set per robot type.

## Results

From `results/predict_eval.json`, 60 held-out robots (538 failures, 120 robot-days).

### Failure within 30 min

| | LightGBM | Threshold rules (same budget) | Rules at their limits |
| --- | --- | --- | --- |
| ROC-AUC | **0.807** | 0.728 | 0.728 |
| PR-AUC (positive rate 0.090) | **0.630** | 0.438 | 0.438 |
| Precision / recall (per sample) | 0.89 / 0.43 | 0.83 / 0.19 | 0.48 / 0.43 |
| Failures warned ≥ 1 min ahead | **84 %** | 61 % | 92 % |
| Mean / median warning lead (min) | 16.5 / 16.0 | 13.5 / 11.3 | 19.2 / 21.7 |
| False alarms per robot-day (nothing degrading) | **0.09** | 0.28 | 19.2 |
| Premature alarms per robot-day (degrading, > 30 min away) | 0.22 | 0.17 | 1.43 |

Per component, share of failures warned (model / rules): battery 97 / 77 %, lidar
87 / 64 %, drive motor 80 / 45 %, wheel 69 / 54 %. The component named is right on
96 % of alarmed rows (68 % over all rows inside the horizon, including those where
symptoms are still invisible). The anomaly score separates degrading from healthy
samples with ROC-AUC 0.82.

Sample recall is low by construction: for a slow fault, the first part of the last
30 minutes often shows almost no symptom.

### Injected demo faults (closed loop, through `HealthMonitor`)

144 runs: 2 robot types × 4 components × 3 durations × 6 seeds, with the monitor fed
at 20 Hz. Share of runs reaching a risk level at least 30 s before the failure:

| Injection to failure | Risk ≥ 0.25 | Alarm, ≥ 0.5 | Risk ≥ 0.6 | Mean lead at 0.5 | Alarm with 1 Hz samples |
| --- | --- | --- | --- | --- | --- |
| 3 min | 88 % | 58 % | 52 % | 62 s | 54 % |
| 5 min | 94 % | 85 % | 79 % | 111 s | 85 % |
| 10 min | 100 % | 100 % | 100 % | 269 s | 100 % |

No run alarmed before the injection, the named component was correct in every warned
run, and 48 healthy robot-hours produced no alarm at either sample rate. **For a
convincing demo, inject faults of 5 to 10 minutes.** Motor and wheel symptoms only show while the robot moves,
so a parked robot gives no warning for them.

![failure](../../../docs/img/predict_failure.png)

The 15 s feature window was added after a first run showed late warnings on 3 min
faults (31 % alarmed with a 1 min shortest window), so the demo table is not a
completely untouched test. Thresholds were never tuned on test robots or demo runs.

### Battery: minutes to empty

Truth is the non-charging time until the present charge was actually used up later in
the trace. Rows where the trace ends first are left out.

| MAE / median error (min) | LightGBM | Coulomb count, last 5 min | Coulomb count, running average |
| --- | --- | --- | --- |
| All (mean truth 503 min) | **50 / 42** | 337 / 121 | 133 / 83 |
| SOC < 35 % (mean truth 222 min) | **30 / 23** | 185 / 55 | 59 / 39 |
| Median absolute percentage error, all | **9 %** | 25 % | 17 % |

The 5 min baseline's mean error is inflated by idle spells, which extrapolate to very
long autonomy; the running average is the fairer comparison.

![battery](../../../docs/img/predict_battery.png)

### Mission energy (mean absolute error per transport leg, Wh)

| | Pallet empty | Pallet loaded | Cart empty | Cart loaded |
| --- | --- | --- | --- | --- |
| Mean leg energy | 6.45 | 12.53 | 2.59 | 4.85 |
| Fitted `a·d + b` | 0.24 | 2.18 | 0.11 | 0.79 |
| Datasheet formula | 0.54 | 2.47 | 0.22 | 0.93 |

The loaded error comes mostly from the payload mass, which `loaded: bool` does not carry.

## Limitations

- **Synthetic data, large sim-to-real gap.** Fault signatures, noise and confounders
  are assumptions written by hand. Real degradation is messier, rarer and partly
  unobservable. Real use needs field data, retraining and recalibrated thresholds.
- Degradation depends on operating time only, not on load or distance, and each
  component follows one smooth family of curves. There are no sudden failures.
- Failure frequency is accelerated by orders of magnitude, so precision would be far
  lower at realistic rates for the same false-alarm rate.
- The residual features use the same nominal physics as the simulator, which flatters
  both the model and its transfer to the full simulator.
- Duty cycles unlike the training ones can raise the score. In a stress test, 15 min
  of continuous full-speed driving at maximum payload kept a healthy robot above the
  alarm threshold for about 3 % of the time.
- `minutesToEmpty` assumes the workload continues like the recent past.
- Runtime cost on a loaded 12-thread desktop CPU: about 30 µs per `update` on average
  at 20 Hz; the expensive part (features and boosters) runs once every 5 s.
- Probabilities are only corrected for negative subsampling, not otherwise calibrated.
