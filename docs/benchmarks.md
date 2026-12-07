# Benchmarks

All scripts are seeded. Datasets go to `data/` (git-ignored); trained models are committed in `models/`
and `maps/`, results in `results/`. `make bench` runs every evaluation below with the committed models;
`uv run --group train python scripts/reproduce_all.py --retrain` also regenerates data and retrains.
Timings are for the development machine (Ryzen 5 6600H, 6 cores, no GPU).

| Topic | Script(s) | Output | Notes |
| --- | --- | --- | --- |
| Full system | `bench_fullsim.py --seeds 0-15 --configs baseline:timed ai:timed baseline:legacy --rate-scales 0.7` | `results/fullsim_benchmark.json` | Complete stack (lidar MCL, vision docking, safety, VDA 5050 traffic control) for one simulated hour per seed and dispatcher, 16 paired seeds, open-loop truck arrivals. Mean with 95 % t-interval per dispatcher, paired differences with 95 % bootstrap intervals, Kaplan–Meier lead time counting open orders, robot time stuck, and the ground-truth context of every stuck episode. Collisions and localisation error come from the simulator's ground truth. |
| Full system, higher load | `bench_fullsim.py --seeds 0-7 --modes baseline ai --rate-scales 1.0 --out results/fullsim_load.json` | `results/fullsim_load.json` | Same, at load 1.0 (30 inbound pallets / h, line and kitting cycles scaled alike) instead of the nominal 0.7. |
| Traffic control A/B | (part of the full-system run: `baseline:legacy` vs `baseline:timed`) | `results/fullsim_benchmark.json` | The traffic control before (shortest path, no atomic sections) and after, same seeds and dispatcher. |
| Lossy network | `bench_fullsim.py --seeds 0-7 --modes baseline --rate-scales 0.7 --latency 0.15 --jitter 0.25 --loss 0.05 --out results/fullsim_network.json` | `results/fullsim_network.json` | VDA 5050 messages delayed and 5 % lost (QoS 0), on the simulation clock. |
| Fleet orchestration | `train_dispatch.py`, `bench_dispatch.py` | `results/dispatch_benchmark.json`, `docs/img/dispatch_benchmark.png` | 8 scenarios × 30 held-out 8-hour shifts in `dispatch/fastsim.py` at fidelity `abstract`; test seeds disjoint from training seeds. 95 % CIs and paired differences in the JSON. |
| Fleet orchestration, floor fidelity | `bench_dispatch.py --fidelity floor --seeds 8` | `results/dispatch_floor.json`, `docs/img/dispatch_floor.png` | Same scenarios and policies, with junction waits, stall queues and docking retries. 8 seeds. The checked-in policy was not retrained for this plant. |
| Fleet sizing | `fleet_sizing.py` | `results/dispatch_fleet_sizing.json`, `docs/img/dispatch_fleet_sizing.png` | Smallest fleet meeting p95 lead time ≤ 10 min with ≥ 98 % of orders delivered. |
| Docking | `bench_docking.py --trials 20` | `results/docking_benchmark.json` | Each trial: a load placed with σ = 6 cm / 3° error, robot at the pre-dock node with σ = 3 cm / 1.5° error, a VDA 5050 order with a `pick` action. Success is decided by the physics (fork/under-ride tolerance, no impact). |
| Vision | `gen_vision_dataset.py`, `train_detector.py`, `eval_vision.py` | `results/vision_eval.json`, `docs/img/vision_*.{png,jpg}` | Held-out "realistic" (approach views from the real layout) and "clutter" (domain-randomised) test sets. |
| SLAM & localisation | `run_mapping.py`, `eval_slam.py` | `maps/hall_1.{pgm,yaml}`, `results/slam_eval.json`, `docs/img/slam_*.png` | Map F1 against the ground-truth occupancy; localisation with 6 robots, people and forklifts; global localisation and kidnapped-robot trials. |
| Predictive maintenance & battery | `gen_telemetry.py`, `train_predictive.py`, `eval_predictive.py` | `results/predict_eval.json`, `docs/img/predict_*.png` | Train/test split by robot (no leakage); thresholds chosen on validation robots only. |
| ROS 2 | `cd ros2 && pixi run slam`, `pixi run eval-map` | `ros2/results.json`, `docs/img/ros2_slam_toolbox_map.png` | ROS 2 Lyrical from RoboStack; see `docs/ros2.md`. |
| VDA 5050 conformance | `pytest tests/test_vda5050.py` | – | Every message exchanged during a simulated shift is validated against the official v3.0.0 JSON schemas. |

## Optional GPU training (AMD ROCm or NVIDIA CUDA)

Everything above runs on the CPU. Only the vision detector training benefits from a GPU
(`scripts/train_detector.py --device auto` picks it up when PyTorch sees one). On the development
machine the integrated **AMD Radeon 680M** works with a ROCm 7.14 build of PyTorch, which does not
officially support this GPU (gfx1035) but runs with the usual override:

```bash
HSA_OVERRIDE_GFX_VERSION=10.3.0 HSA_ENABLE_SDMA=0 \
  .venv-rocm/bin/python scripts/train_detector.py --resume --minutes 45 --workers 4
```

Measured on that machine: 44 images/s on the iGPU vs 15 images/s on 4 CPU threads (≈3×). `.venv-rocm`
is a separate, git-ignored environment (Python 3.13 + ROCm wheels + `pip install -e .`); the project
environment managed by `uv` stays CPU-only so that the demo and CI never depend on a GPU.

## The tables

These are the full-system runs. `scripts/render_readme.py` fills the marked blocks from the JSON in `results/`. Type a number in here and the next run will overwrite it.

At the usual load, the learned dispatcher does not pull away from "nearest free robot". The spread is in the first table. Higher load and a lossy network are underneath. Reading the intervals matters more than the means. What this simulation is not is in [limitations.md](limitations.md).

<!-- fullsim:start -->
| Dispatcher | Load | Deliveries / h | Lead time, completed | p95 lead time incl. open orders | Pallets waiting at the gate (end) | Robot time stuck / h | Runs with a stall > 5 min | Contacts with people / other collisions | Closest pass to a person | Pick-ups succeeded |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FIFO + nearest (baseline) | 0.7 | 44.7 (41.9–47.5) | 223 (217–229) s | 428 (239–618) s | 1.9 (0.0–3.7) | 21 min | 1/16 | 0 / 0 | 8 cm | 97% |
| AI dispatcher | 0.7 | 45.2 (43.8–46.7) | 223 (218–229) s | 349 (328–371) s | 1.9 (0.8–3.0) | 12 min | 0/16 | 1 / 0 | 4 cm | 97% |

Mean (95 % t-interval) over 16 seeds × 1 h per dispatcher, 6 robots, 8 people, 2 manual forklifts, camera + lidar docking, trucks arriving on their own clock (open-loop demand; load 1.0 = 30 inbound pallets / h, line and kitting cycles scaled alike). "Incl. open orders" counts orders still open at the end as censored observations (Kaplan–Meier). [`scripts/bench_fullsim.py`](../scripts/bench_fullsim.py) → [`results/fullsim_benchmark.json`](../results/fullsim_benchmark.json)

Paired difference AI − baseline on the same seeds (mean [95 % bootstrap interval]; * = excludes 0):

| Load | Deliveries / h | Lead time, completed | p95 lead time incl. open | Pallets waiting (end) | Robot time stuck |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.7 | +0.6 [-2.2, +4.1] | +1 [-6, +6] s | -79 [-266, +24] s | +0.0 [-2.1, +1.6] | -517 [-1709, +190] s |
<!-- fullsim:end -->
<!-- traffic:start -->
| Traffic control | Load | Deliveries / h | Lead time, completed | p95 lead time incl. open orders | Pallets waiting at the gate (end) | Robot time stuck / h | Runs with a stall > 5 min | Contacts with people / other collisions | Closest pass to a person | Pick-ups succeeded |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| shortest path, no atomic sections | 0.7 | 42.8 (39.0–46.7) | 215 (204–225) s | 469 (210–728) s | 3.4 (1.4–5.4) | 19 min | 2/16 | 0 / 0 | 14 cm | 96% |
| time-aware routing + atomic sections | 0.7 | 44.7 (41.9–47.5) | 223 (217–229) s | 428 (239–618) s | 1.9 (0.0–3.7) | 21 min | 1/16 | 0 / 0 | 8 cm | 97% |

Baseline dispatcher, the same 16 seeds × 1 h as above; only the traffic control differs (both include every fix in [decisions §14-19](decisions.md)).

Paired difference timed − legacy: deliveries/h +1.9 [-2.8, +6.4], lead time +8 [-2, +19] s, p95 incl. open -41 [-357, +243] s, robot time stuck +103 [-1568, +1756] s, longest stall -44 [-391, +253] s.
<!-- traffic:end -->
<!-- stress:start -->
| Condition | Load | Deliveries / h | Lead time, completed | p95 lead time incl. open orders | Pallets waiting at the gate (end) | Robot time stuck / h | Runs with a stall > 5 min | Contacts with people / other collisions | Closest pass to a person | Pick-ups succeeded |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Higher load: FIFO + nearest (baseline) | 1 | 46.9 (44.8–48.9) | 215 (210–220) s | 337 (319–355) s | 5.2 (2.0–8.5) | 12 min | 0/8 | 0 / 0 | 12 cm | 98% |
| Higher load: AI dispatcher | 1 | 48.6 (45.8–51.5) | 221 (214–229) s | 356 (333–378) s | 7.0 (4.0–10.0) | 13 min | 0/8 | 0 / 0 | 12 cm | 97% |
| Lossy network (150 ms + up to 250 ms, 5% lost): FIFO + nearest (baseline) | 0.7 | 42.8 (41.4–44.1) | 232 (223–242) s | 357 (334–381) s | 1.0 (-0.1–2.1) | 13 min | 0/8 | 0 / 0 | 13 cm | 96% |

Over the lossy network 48449 VDA 5050 messages were dropped in 8 runs and the fleet manager re-sent 512 orders / order updates that robots had not acknowledged. [`results/fullsim_load.json`](../results/fullsim_load.json), [`results/fullsim_network.json`](../results/fullsim_network.json)
<!-- stress:end -->
