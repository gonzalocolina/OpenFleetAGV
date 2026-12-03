# Fleet task dispatching

> **Update (final layout).** The hall later moved to a one-way circulation scheme
> (`docs/decisions.md` §3b) and the dispatcher was retrained on it (`scripts/train_dispatch.py
> --max-minutes 35`, 305 generations). Current held-out results (8 scenarios × 30 shifts,
> `results/dispatch_benchmark.json`): AI mean lead ×0.51, p95 ×0.47, 152 SLA misses/shift vs
> 283 for FIFO + nearest; prior rule alone ×0.54 / ×0.62. Tables further down are from the first
> training on the two-way graph and are kept for the record.


Which idle robot takes which transport order, when does it go to charge, when should it
wait. One `Dispatcher` object (`interface.py`) runs unchanged in the plant simulator
used here and in the fleet manager; runtime inference uses onnxruntime only.

The plant has a fidelity dial (`fastsim.FastSim(..., fidelity=...)`):

| Fidelity | What a shift contains | Used for |
| --- | --- | --- |
| `abstract` | Lane-graph travel, congestion penalty, battery, Poisson demand | The published benchmark and the checked-in policy |
| `floor` | The same plant, plus junction waits, a queue behind a long stall, a replan delay and docking retries drawn once per seed | The next training run (`scripts/train_dispatch.py` defaults to this) and `scripts/bench_dispatch.py --fidelity floor` |

`floor` is a schedule on the hall's turn nodes, shared by every dispatcher on that seed. It is how the cheap plant can get stuck the way the full simulation does. It is not the pedestrian physics; `results/fullsim_benchmark.json` is still the measurement of the shipped policy in the hall.

Held-out comparison at `floor`, 8 seeds × 8 scenarios (the abstract table above is 30 seeds; treat this one as indicative). Ratios versus FIFO + nearest, lower is better. [`scripts/bench_dispatch.py --fidelity floor`](../../../scripts/bench_dispatch.py) → [`results/dispatch_floor.json`](../../../results/dispatch_floor.json).

| Dispatcher | Mean lead time | p95 lead time | SLA misses / shift |
| --- | ---: | ---: | ---: |
| FIFO + nearest | 1.00 | 1.00 | 316 |
| Nearest task | 0.63 | 0.94 | **169** |
| Prior rule only | 0.58 | 0.72 | 181 |
| **AI (prior + learned correction)** | **0.55** | **0.55** | 218 |

The learned correction over the prior is small on the mean and large on the tail (p95 ×0.55 vs ×0.72). Nearest-task still misses fewer due times. Summed across every trip in a shift, the floor schedule adds on the order of 6 hours of standing and queueing; that delay is similar for every dispatcher, so the gap is what they do with the rest of the shift.

**Retraining on `floor` did not help.** A run of `scripts/train_dispatch.py --fidelity floor --max-minutes 35`
(225 generations; the machine was also running the full-system benchmark, so fewer than the 305 of the
shipped model) was evaluated on the same held-out seeds before replacing anything:

| Model | `floor`: mean lead / p95 / SLA misses | `abstract`: mean lead / p95 / SLA misses |
| --- | ---: | ---: |
| Shipped (trained on `abstract`) | ×0.55 / ×0.55 / 218 | ×0.51 / ×0.47 / 152 |
| Candidate (trained on `floor`) | ×0.57 / ×0.57 / 214 | ×0.53 / ×0.51 / 152 |

The candidate is not better even on the plant it was trained for (the differences are within about one
confidence interval), so the shipped model stays. The likely reason is the one above: the floor waits are
mostly the same whatever the dispatcher does, so they add noise to the fitness more than signal.
Candidate results: [`results/dispatch_floor_retrain_candidate.json`](../../../results/dispatch_floor_retrain_candidate.json).

```python
from openfleet.dispatch import make_dispatcher

dispatcher = make_dispatcher("ai")  # baseline | ai | nearest | hungarian | hungarian_oppcharge
decisions = dispatcher.decide(state)  # DispatchState -> list[Decision]
```

| File | Content |
| --- | --- |
| `interface.py` | `DispatchState` / `Decision` / `Dispatcher` contract |
| `fastsim.py` | event-driven abstract plant, workload generator, KPIs |
| `baselines.py` | FIFO + nearest robot, nearest task, Hungarian, Hungarian + opportunity charging |
| `features.py` | observation, action mask and safety rules shared by training and runtime |
| `policy.py` | the learned residual scorer (numpy) |
| `ai.py` | `AIDispatcher` (ONNX) |

## Contract details

* Only `idle and available` robots receive decisions; `wait` means "carry on".
* A charging robot reported as idle is left on the charger below a threshold: 40 % SOC
  (AI and Hungarian + opportunity charging), 60 % (the other references).
* References share the usual battery rule: charge below 25 % SOC. "Opportunity charging"
  also tops up idle robots below 60 %. Reference weights and thresholds were not tuned.
* `park` carries a free spot from `state.extra["parking"]` (`PARK_*`), or no station.
  It is only sent to a robot that is not already at `PARK_*` / `CHG_*` and has no open
  compatible order; otherwise the robot gets `wait`.
* `charge` carries a station from `state.chargers`.

## Abstract plant (`fastsim`)

* Travel: shortest path on the route graph at the loaded / unloaded speed of the robot
  type, capped by speed-limit zones, plus turn and acceleration overhead and 4 s per other
  moving robot sharing a lane. ±20 % random noise on travel, pick and drop times.
* Battery: drive energy per metre (loaded / unloaded) plus idle power; 3 chargers,
  constant power up to 80 % SOC, half power above; 0 % = stranded.
* Demand: Poisson orders with an hourly profile (±15 % jitter): dock→store, dock→line,
  store→line (pallet robots), kitting ⇄ line-side supermarkets (cart robots). 3 priorities,
  due times of 6 / 10 min for urgent / high and 15 min for half of the line-side orders.
* All randomness is drawn from the seed before the shift starts, so every dispatcher sees
  the same workload. An 8 h shift takes well under a second.

## Problem formulation

A decision point is one idle robot; with several idle robots, the one closest to an open
order chooses first (high predicted failure risk chooses last).

* **Actions:** one of the K = 8 candidate orders, go to the nearest free charger, or wait.
* **Observation:** per candidate (17): approach and haul distance, age, priority, due
  slack, other idle / busy robots closer to the pickup, distance from its destination to
  the next open pickup, battery after the job, oldest / nearest flags. Global (17): SOC,
  robot type, charging, queue length and ages, idle / busy / charging peers, free chargers,
  charger distance, time of day. Fixed scaling, no running statistics.
* **Action mask (rules, not learned):** compatibility; no order that would end below 12 %
  SOC; forced charging below 20 % when a charger is free; waiting only if something else
  keeps the queue moving and no candidate is older than 4 min.

**Policy.** A residual scorer: a transparent prior rule (short approach, then age and
priority) plus a small shared network per candidate and a second head for charge / wait
(1208 parameters).

**Objective** (per training shift, ratios to Hungarian + opportunity charging on the same
workload): 0.35 × plant cost (priority-weighted open-order time, SLA misses, empty
driving) + 0.2 × mean lead time + 0.25 × p95 lead time + 0.2 × SLA misses, plus penalties
for stranded robots and for ending with flatter batteries than the reference.

**Learning method.** Evolution strategy (antithetic sampling, rank shaping, Adam) with
common random numbers, instead of step-wise policy gradients: decisions are irregularly
spaced, demand noise dominates the return, charging pays off hours later and the KPIs are
properties of a whole shift. A short MaskablePPO trial (about 120 k steps, behaviour-cloned
start) made the warm start worse and was not tuned further, so this is a practical choice,
not evidence that policy gradients cannot work here.

## Reproduce

```bash
uv run --group train python scripts/train_dispatch.py  # -> models/dispatch/ (about 30 min on 6 cores)
uv run --group train python scripts/bench_dispatch.py  # -> results/ + docs/img/
uv run --group train python scripts/fleet_sizing.py    # -> results/ + docs/img/
uv run pytest tests/dispatch -q
```

Seeds: training ≥ 1 000 000, model selection 500 000+, benchmark 900 000+, sizing 950 000+.
Training stops on a wall-clock budget, so a rerun is seeded but not bit-identical.

## Training summary

Run of 2026-12-01, seed 0, 6 worker processes on a laptop CPU (AMD Ryzen 5 6600H, no GPU),
shared with other jobs: 160 generations, 51,200 simulated shifts of 3 h,
30.1 min. Model selection on 7 scenarios x 4 fixed 8 h shifts
(ratios to Hungarian + opportunity charging):

| | fitness | plant cost | mean lead | p95 lead | SLA misses / shift |
| --- | --- | --- | --- | --- | --- |
| prior rule (generation 0) | 0.974 | 0.950 | 0.954 | 0.973 | 9.0 |
| best (generation 156) | 0.893 | 0.932 | 0.938 | 0.877 | 3.8 |

## Benchmark

30 held-out 8 h shifts per scenario (seeds 900000+), same workload for every dispatcher.
Lead time = order creation → delivery; orders unfinished at the end count with their age.
Values are means; ± is the 95 % confidence half-width.

### Overall (average of the 8 scenarios)

| Dispatcher | mean lead (x baseline) | p95 lead (x baseline) | SLA misses / shift | orders/h | stranded |
| --- | --- | --- | --- | --- | --- |
| FIFO + nearest robot (baseline) | 1.000 ± 0.000 | 1.000 ± 0.000 | 117.2 ± 8.9 | 116.6 | 0 |
| Hungarian | 0.843 ± 0.008 | 0.826 ± 0.016 | 80.6 ± 7.1 | 118.4 | 0 |
| Nearest task | 0.753 ± 0.011 | 0.836 ± 0.031 | 43.7 ± 4.0 | 119.6 | 0 |
| Hungarian + opportunity charging | 0.727 ± 0.015 | 0.628 ± 0.020 | 62.9 ± 5.5 | 119.1 | 0 |
| Prior rule only (ablation) | 0.673 ± 0.015 | 0.597 ± 0.019 | 48.4 ± 5.0 | 120.1 | 0 |
| AI (learned) | 0.663 ± 0.015 | 0.549 ± 0.018 | 32.4 ± 4.1 | 120.2 | 0 |

Paired difference AI − reference, same shifts (negative = AI better, except orders/h):

| Reference | mean lead (points of baseline) | p95 lead (points) | SLA misses / shift | orders/h |
| --- | --- | --- | --- | --- |
| FIFO + nearest robot (baseline) | -33.7 ± 1.5 | -45.1 ± 1.8 | -84.8 ± 6.0 | +3.6 ± 0.4 |
| Hungarian | -18.0 ± 1.3 | -27.7 ± 1.8 | -48.3 ± 4.0 | +1.8 ± 0.2 |
| Nearest task | -9.1 ± 1.0 | -28.7 ± 3.2 | -11.3 ± 2.0 | +0.6 ± 0.1 |
| Hungarian + opportunity charging | -6.4 ± 0.4 | -7.9 ± 1.0 | -30.5 ± 2.4 | +1.2 ± 0.1 |
| Prior rule only (ablation) | -1.0 ± 0.2 | -4.8 ± 0.8 | -16.0 ± 1.5 | +0.1 ± 0.1 |

### Per scenario

`n+m` = n pallet + m cart robots. FIFO = baseline, H+OC = Hungarian + opportunity charging.

| Scenario (orders/shift) | Dispatcher | orders/h | mean lead s | p95 lead s | wait s | empty travel | utilisation | SLA misses | stranded |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| light_4+2 (533) | FIFO | 66.3 ± 1.4 | 170 ± 4 | 295 ± 32 | 27 ± 4 | 0.57 | 0.44 | 1.1 ± 0.6 | 0 |
|  | H+OC | 66.3 ± 1.4 | 163 ± 2 | 246 ± 8 | 18 ± 2 | 0.60 | 0.45 | 0.0 ± 0.0 | 0 |
|  | **AI** | 66.3 ± 1.4 | 162 ± 2 | 238 ± 5 | 17 ± 1 | 0.60 | 0.45 | 0.0 ± 0.0 | 0 |
| normal_4+2 (766) | FIFO | 95.1 ± 1.9 | 244 ± 22 | 615 ± 121 | 99 ± 22 | 0.54 | 0.64 | 14.1 ± 5.4 | 0 |
|  | H+OC | 95.2 ± 1.9 | 198 ± 7 | 375 ± 34 | 53 ± 7 | 0.57 | 0.64 | 0.4 ± 0.6 | 0 |
|  | **AI** | 95.2 ± 1.9 | 189 ± 5 | 317 ± 18 | 46 ± 5 | 0.56 | 0.63 | 0.1 ± 0.2 | 0 |
| peak_4+2 (1071) | FIFO | 127.8 ± 1.9 | 720 ± 86 | 1998 ± 244 | 581 ± 87 | 0.47 | 0.86 | 175.6 ± 28.0 | 0 |
|  | H+OC | 131.7 ± 2.4 | 415 ± 36 | 1008 ± 110 | 277 ± 36 | 0.48 | 0.86 | 52.3 ± 16.0 | 0 |
|  | **AI** | 132.4 ± 2.5 | 349 ± 26 | 824 ± 107 | 213 ± 27 | 0.46 | 0.85 | 12.6 ± 6.2 | 0 |
| overload_4+2 (1380) | FIFO | 140.4 ± 1.0 | 2593 ± 202 | 5152 ± 301 | 2474 ± 203 | 0.45 | 0.94 | 485.3 ± 18.4 | 0 |
|  | H+OC | 151.0 ± 0.9 | 1758 ± 165 | 3634 ± 250 | 1639 ± 167 | 0.39 | 0.95 | 424.8 ± 30.2 | 0 |
|  | **AI** | 159.1 ± 1.5 | 1217 ± 109 | 3612 ± 235 | 1097 ± 111 | 0.35 | 0.96 | 240.5 ± 28.6 | 0 |
| normal_3+1 (503) | FIFO | 61.9 ± 1.4 | 337 ± 38 | 1168 ± 235 | 200 ± 39 | 0.54 | 0.60 | 20.6 ± 4.6 | 0 |
|  | H+OC | 62.5 ± 1.5 | 232 ± 12 | 582 ± 73 | 96 ± 13 | 0.56 | 0.60 | 3.4 ± 1.8 | 0 |
|  | **AI** | 62.5 ± 1.5 | 223 ± 12 | 430 ± 33 | 87 ± 12 | 0.55 | 0.59 | 0.4 ± 0.2 | 0 |
| normal_6+2 (1004) | FIFO | 124.7 ± 2.5 | 247 ± 17 | 626 ± 104 | 96 ± 17 | 0.53 | 0.66 | 20.0 ± 5.6 | 0 |
|  | H+OC | 124.7 ± 2.5 | 199 ± 4 | 365 ± 21 | 46 ± 4 | 0.56 | 0.67 | 0.4 ± 0.4 | 0 |
|  | **AI** | 124.8 ± 2.5 | 192 ± 3 | 312 ± 12 | 41 ± 3 | 0.56 | 0.66 | 0.0 ± 0.1 | 0 |
| peak_8+3 (1672) | FIFO | 204.5 ± 3.0 | 417 ± 39 | 1325 ± 185 | 268 ± 40 | 0.49 | 0.79 | 117.2 ± 20.5 | 0 |
|  | H+OC | 207.3 ± 3.2 | 258 ± 18 | 619 ± 96 | 109 ± 19 | 0.52 | 0.78 | 13.4 ± 8.7 | 0 |
|  | **AI** | 207.7 ± 3.3 | 226 ± 11 | 443 ± 48 | 79 ± 11 | 0.50 | 0.78 | 3.2 ± 3.4 | 0 |
| lowbatt_4+2 (917) | FIFO | 112.5 ± 2.4 | 516 ± 64 | 1381 ± 180 | 374 ± 64 | 0.50 | 0.75 | 103.6 ± 21.7 | 0 |
|  | H+OC | 113.9 ± 2.5 | 272 ± 20 | 609 ± 79 | 130 ± 20 | 0.54 | 0.75 | 8.4 ± 5.6 | 0 |
|  | **AI** | 113.9 ± 2.5 | 248 ± 16 | 516 ± 59 | 109 ± 16 | 0.52 | 0.74 | 2.2 ± 1.7 | 0 |

All dispatchers and scenarios: `results/dispatch_benchmark.json`. One `decide()` of the AI dispatcher
took 0.14 ms on average (onnxruntime, one thread).

### How to read it

* Against the FIFO baseline the AI is better on mean lead, p95 lead and SLA misses in every scenario;
  the largest gains are at peak load and with low batteries. At light load there is little to gain.
* Much of the mean-lead gain comes from the hand-designed prior rule and action mask (see the
  ablation row). Learning adds a smaller step on top (-1.0 points mean lead, -4.8 points p95, -16.0 SLA misses per shift), mainly on
  the tail and on due times, but not in every scenario.
* Where it is **not** best: in `overload_4+2` it misses more due times than plain nearest-task
  (240 vs 192) and its p95 is worse than the prior rule alone
  (3612 s vs 3217 s). In `normal_3+1` its mean lead is not better than the prior rule's
  (223 s vs 220 s). It also drives more empty than FIFO at light and normal load,
  because it tops up the battery whenever it can.
* Charging often is free in this model (no battery wear, no connection losses beyond a docking
  delay). Mean charge level at the end of the overload shift is 33% (AI) vs 41% (FIFO), so part
  of that scenario's throughput gain is energy that has to be recharged afterwards.

![Benchmark](../../../docs/img/dispatch_benchmark.png)

## Fleet sizing

Pallet robots only, 3 chargers, 30 shifts per point (seeds 950000+). Recommended = smallest fleet
with p95 lead ≤ 10 min and ≥ 98% of orders delivered (means over shifts).

| Demand | AI | FIFO baseline | H+OC |
| --- | --- | --- | --- |
| 60 pallet orders/h | **4 robots** (p95 5.4 ± 0.3 min) | **4 robots** (p95 7.5 ± 0.9 min) | **4 robots** (p95 6.4 ± 0.6 min) |
| 100 pallet orders/h | **6 robots** (p95 7.1 ± 0.7 min) | **7 robots** (p95 6.1 ± 0.7 min) | **6 robots** (p95 8.5 ± 0.9 min) |

The answer depends on the target and on the model's simplifications; treat it as a first estimate
(see Limitations). Under strong undersizing the AI does not always have the lowest p95
(see `results/dispatch_fleet_sizing.json`, 4 robots at 100 orders/h).

![Fleet sizing](../../../docs/img/dispatch_fleet_sizing.png)

## Limitations

* **Abstract plant ≠ full simulation.** No localisation error, docking retries, protective
  stops for people, traffic deadlocks, station queues or load availability. Congestion is
  a fixed delay per shared lane. Absolute throughput and fleet sizes are optimistic; use
  them to compare options, then confirm in the full simulation.
* The policy was trained and evaluated on this layout, demand mix and battery model.
  Results on another plant require retraining (the features are layout-independent, the
  learned weights are not guaranteed to be).
* Failures are not modelled in training; `failure_risk` and `available` are handled by
  rules in `features.py`.
* Dispatching only: parking spot, charger choice and route planning are simple rules.
* The comparison references are hand-written rules and a one-step assignment, not a
  look-ahead optimiser (e.g. rolling-horizon MILP).
* Seven of the eight benchmark scenario types were also used for model selection (with
  different seeds); only `overload_4+2` was not. The training objective is built from the
  same KPIs the benchmark reports.
* The observation includes the time within an 8 h shift, so the policy can learn the
  demand profile used here; a plant with another profile needs retraining.
