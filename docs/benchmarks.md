# Benchmarks — how every number is produced

All scripts are seeded. Datasets go to `data/` (git-ignored); trained models are committed in `models/`
and `maps/`, results in `results/`. `make bench` runs every evaluation below with the committed models;
`uv run --group train python scripts/reproduce_all.py --retrain` also regenerates data and retrains.
Timings are for the development machine (Ryzen 5 6600H, 6 cores, no GPU).

| README section | Script(s) | Output | Notes |
| --- | --- | --- | --- |
| Full system | `bench_fullsim.py --duration 3600 --seeds 0 1 2` | `results/fullsim_benchmark.json` | Complete stack (lidar MCL, vision docking, safety, VDA 5050 traffic control, plant demand) for one simulated hour per seed and dispatcher; identical seeds for both dispatchers. Collisions and localisation error come from the simulator's ground truth. |
| Fleet orchestration | `train_dispatch.py`, `bench_dispatch.py` | `results/dispatch_benchmark.json`, `docs/img/dispatch_benchmark.png` | 8 scenarios × 30 held-out 8-hour shifts in `dispatch/fastsim.py`; test seeds disjoint from training seeds. 95 % CIs and paired differences in the JSON. |
| Fleet sizing | `fleet_sizing.py` | `results/dispatch_fleet_sizing.json`, `docs/img/dispatch_fleet_sizing.png` | Smallest fleet meeting p95 lead time ≤ 10 min with ≥ 98 % of orders delivered. |
| Docking | `bench_docking.py --trials 20` | `results/docking_benchmark.json` | Each trial: a load placed with σ = 6 cm / 3° error, robot at the pre-dock node with σ = 3 cm / 1.5° error, a VDA 5050 order with a `pick` action. Success is decided by the physics (fork/under-ride tolerance, no impact). |
| Vision | `gen_vision_dataset.py`, `train_detector.py`, `eval_vision.py` | `results/vision_eval.json`, `docs/img/vision_*.{png,jpg}` | Held-out "realistic" (approach views from the real layout) and "clutter" (domain-randomised) test sets. |
| SLAM & localisation | `run_mapping.py`, `eval_slam.py` | `maps/hall_1.{pgm,yaml}`, `results/slam_eval.json`, `docs/img/slam_*.png` | Map F1 against the ground-truth occupancy; localisation with 6 robots, people and forklifts; global localisation and kidnapped-robot trials. |
| Predictive maintenance & battery | `gen_telemetry.py`, `train_predictive.py`, `eval_predictive.py` | `results/predict_eval.json`, `docs/img/predict_*.png` | Train/test split by robot (no leakage); thresholds chosen on validation robots only. |
| ROS 2 | `cd ros2 && pixi run slam`, `pixi run eval-map` | `ros2/results.json`, `docs/img/ros2_slam_toolbox_map.png` | ROS 2 Lyrical from RoboStack; see `docs/ros2.md`. |
| VDA 5050 conformance | `pytest tests/test_vda5050.py` | – | Every message exchanged during a simulated shift is validated against the official v3.0.0 JSON schemas. |
