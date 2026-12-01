# Natural navigation: SLAM and localisation

The robots map the hall and localise in it with a 2D lidar and wheel odometry only:
no reflectors, magnetic tape or floor codes. Pure Python on numpy, SciPy and OpenCV.

```bash
uv run python scripts/run_mapping.py    # commissioning run -> maps/hall_1.{pgm,yaml}
uv run python scripts/eval_slam.py      # -> results/slam_eval.json and docs/img/slam_*.png
uv run pytest tests/slam -q
```

```python
from openfleet.robot.slam import Localizer, load_map

localizer = Localizer(load_map("maps/hall_1.yaml"), initial_pose=None)  # None = find yourself
pose, covariance, confidence = localizer.update(odom, angles, ranges, t)  # about 10 Hz
```

## Modules

| File | Content |
| --- | --- |
| `grid.py` | Log-odds occupancy grid with vectorised ray tracing; likelihood (distance) field |
| `scan_matcher.py` | Multi-resolution correlative search, then robust Levenberg-Marquardt |
| `pose_graph.py` | Sparse SE(2) pose-graph optimisation with Cauchy or Huber kernel |
| `slam.py` | Online graph SLAM: keyframes, local submaps, loop closure, map rendering |
| `localization.py` | Global search, Monte Carlo localisation, scan-matching refinement |
| `map_io.py` | ROS `map_server` PGM + YAML maps, PNG rendering |
| `scripted.py`, `mapping_run.py` | Simulator-only drivers that stand in for the operator (use ground truth to steer) |

## Algorithms and parameters

**Mapping** (`SlamConfig`)

1. A keyframe every 0.4 m or 15 deg. The prior is the previous keyframe composed with the odometry increment.
   Returns beyond 19.5 m are not used.
2. The scan is matched against a submap of the last 15 keyframes (4 cm voxel filter): correlative search
   over +-0.2 m / +-4 deg, then point-to-line refinement. Only line-like neighbourhoods contribute to the
   gradient; point-to-point terms on sparse returns biased the estimate along aisles.
3. Each pair of consecutive keyframes gets an odometry edge and a scan-matching edge. Matching information
   comes from the Hessian (de-weighted, capped at 5 mm / 0.1 deg), so a corridor constrains little along its axis.
4. Loop closure every 3 keyframes: the nearest keyframe at least 12 m of path ago and within 3 m
   (growing 1 cm per metre travelled) is matched with a +-1.2 m / +-12 deg window. Accepted if at least 60 % of
   points are inliers, the mean likelihood is at least 0.55 and the geometry is not degenerate.
   Accepted edges use a Cauchy kernel.
5. The map is re-rendered at 5 cm from the optimised keyframe poses. One vote per cell and scan
   (hit +0.9, miss -0.4 log-odds) removes people and forklifts that moved on; blobs under 3 cells are dropped.

The map frame equals the plant frame because the run starts on a known node with a known heading
(a configuration value, as when an operator declares the start pose).

**Localisation** (`LocalizerConfig`)

- *Global search* (unknown pose, or lost): every free position on a 25 cm lattice and every 4 deg of heading
  is scored with 40 beams, 6 headings per call. The 40 best distinct poses are refined (3 per call) and seed
  particle clusters, so no single update carries the whole cost.
- *Particle filter*: odometry motion model, likelihood-field sensor model on 60 beams (sigma 12 cm,
  uniform floor 0.08, tempered by 0.2 because beams are correlated), low-variance resampling when the
  effective sample size halves. 250 particles when converged, up to 2000 while hypotheses compete.
- *Refinement*: once one cluster holds the weight, a Gauss-Newton match of up to 180 returns against the
  map gives the output pose; the filter keeps watching it.
- `confidence` combines the share of explained beams with how dominant the particle cluster is; drops are
  low-pass filtered so that one bad scan does not zero it.

**Robustness to unmapped objects** (pallets, people, forklifts close to the robot)

| Rule | Parameter |
| --- | --- |
| The filter looks at a new scan only after motion; a standing robot keeps its pose exactly | `update_distance` 0.1 m, `update_angle` 0.1 rad |
| Very short returns are ignored, as are returns at the sensor limit (censored, biased short) | `min_range` 0.5 m, `max_range` 19.5 m |
| Tracking leaves out returns the map cannot explain (beam skipping, matcher gate) | `skip_dist` 0.5 m, `match_gate` 0.3 m |
| A single correction is bounded | 0.15 m (+5 % of distance since the last match), 5 deg; up to 0.5 m right after a pose is given, if the scan clearly agrees better |
| The pose counts as lost only after a sustained disagreement *while moving* | under 65 % of beams explained for 15 updates, 1.5 m of motion and 3 s |
| A search replaces the tracked pose only with a *different* place that explains the scan clearly better | likelihood >= 0.55 and >= tracked + 0.15 |
| A clearly better pose within 0.5 m of the tracked one is applied directly as a correction | same margin |
| The matcher corrects only when the scan already mostly agrees with the pose, otherwise dead reckoning | `match_quality` 0.6 |
| Only returns beyond 1 m count as evidence about where the robot is | `evidence_range` 1.0 m (nearby clutter matches any tight spot) |

While a search runs the tracked pose keeps being updated and reported; after an accepted relocation the
dead-reckoned pose is reported with confidence <= 0.1 until the filter has converged.

The caller may also stop calling `update` for a while (the robot agent does so while docking) and dead
reckon from the last pose; the next call applies the whole odometry increment.

## Results

From `results/slam_eval.json` (12-thread x86 CPU, one thread used). Mapping: 3 seeds with 8 people and
2 forklifts moving; ranges are min to max over seeds.

| Mapping | SLAM | Odometry only |
| --- | --- | --- |
| ATE RMSE after SE(2) alignment | 0.4 to 2.1 cm | 0.67 to 2.52 m |
| ATE max | 3 to 19 cm | 1.59 to 4.86 m |
| Map precision, 1 cell (5 cm) | 0.988 to 0.999 | 0.208 to 0.395 |
| Map recall, 1 cell (5 cm) | 0.947 to 0.948 | 0.077 to 0.256 |
| Map F1, 1 cell (5 cm) | 0.967 to 0.972 | 0.113 to 0.311 |
| Map precision, 2 cell (10 cm) | 0.988 to 0.999 | 0.229 to 0.423 |
| Map recall, 2 cell (10 cm) | 0.952 to 0.953 | 0.107 to 0.307 |
| Map F1, 2 cell (10 cm) | 0.970 to 0.975 | 0.146 to 0.356 |

Online estimate (before later loop closures): ATE RMSE 0.9 to 8.5 cm, max 4 to 103 cm.
Loop closures per run: 237 to 455; drive 413 to 645 m, all 95 lane segments, 30 to 51 s wall time.
Saved map `maps/hall_1` at 1 cell: precision 0.999, recall 0.947, F1 0.972.

Tracking on the saved map: 6 robots at once, 5 seeds of 120 s, 6 unmapped pallets, 36030 updates.

| Tracking | mean | p95 | max |
| --- | --- | --- | --- |
| Position error (cm) | 1.7 | 2.9 | 6.2 |
| Yaw error (deg) | 0.05 | 0.12 | 0.36 |
| Update time (ms) | 1.4 | 1.9 | 36 |
| All 6 robots, one tick (ms) | 8.2 | 10.2 | 43 |
| Odometry only, position error (cm) | 16.3 | 57.6 | 112 |

Confident (> 0.5) on 98.5 % of updates. Relocations: 0; searches started: 5.

| Recovery (50 trials, success: under 30 cm / 10 deg within 30 s and staying) | Unknown initial pose | Kidnapped |
| --- | --- | --- |
| Success | 47/50 | 49/50 |
| Time to localise, median (s) | 2.8 | 6.2 |
| Time to localise, p90 (s) | 2.8 | 8.2 |
| Time to localise, max (s) | 24.8 | 13.0 |
| Error afterwards, mean / p95 (cm) | 1.7 / 2.8 | 1.7 / 2.8 |
| Updates that were wrong yet confidence > 0.5 | 3.9 % | 1.3 % |
| Update time while searching, mean / p95 / max (ms) | 4.2 / 7.3 / 37 | 5.2 / 7.4 / 37 |

| Robustness | Result |
| --- | --- |
| Pallet 0.3-0.7 m ahead plus 5 people, stand 10 s then back away (50 trials) | worst error 3.8 cm, 0 trials over 30 cm, 0 relocations |
| 216 deg of every scan random (0.2-3 m) for 10 s while driving (40 trials) | error p95 5.5 cm, max 13.8 cm; after clean scans return max 3.3 cm; 0 relocations |
| Odometry jump 0.25 m / 3 deg (30 trials) | 30/30 back under 10 cm within 22 s, worst remaining 3 cm |
| Odometry jump 0.8 m / 8 deg (30 trials) | 29/30 back under 10 cm within 22 s, worst remaining 194 cm |
| Odometry jump 1.5 m / 15 deg (30 trials) | 28/30 back under 10 cm within 22 s, worst remaining 420 cm |

## Limitations

- Results come from a 2D simulator: flat floor, 1 cm range noise, no reflective or transparent surfaces, no
  motion distortion within a scan, no lidar mounting error, and odometry with scale error and white noise.
  Expect worse numbers on a real vehicle.
- The hall is rich in features at a 20 m lidar range. Long bare corridors, or two truly identical areas,
  can leave the pose unobservable or make global localisation confidently wrong until the robot sees
  something distinctive. The lost detector only fires when the scan disagrees with the map.
- Global localisation and kidnapped recovery do not always succeed, and a few percent of updates are wrong
  while confidence is above 0.5 (see the table). Similar-looking rack aisles are the likely cause, not checked
  trial by trial: do not treat `confidence` as proof right after a global search.
- A large odometry jump is not always repaired within the 22 s test window (see the robustness table).
- While mapping, the online estimate can be far worse than the final one until a loop is closed.
- The map is static. Racks that are moved, or large amounts of unmapped stock, lower the confidence and
  can trigger needless global searches. There is no lifelong map update.
- Walls are only as precise as the 5 cm grid used for localisation.
- A robot carried to another place is noticed only once it drives again, by design, and recovery takes
  several seconds. Until then it reports the old pose.
- Loop closure searches near the current estimate; drift larger than the search window (not seen here)
  would need appearance-based place recognition.
- Pure Python: SLAM runs one robot at a time; there is no multi-robot map merging.
- The commissioning driver is a script that uses ground truth to steer around people.

## Relation to ROS 2

The saved map is a standard `map_server` pair, so it can be exchanged in both directions.

| Here | ROS 2 counterpart |
| --- | --- |
| `GraphSlam` (correlative matching, pose graph, loop closure) | `slam_toolbox` (same family of methods) |
| `Localizer` particle filter and likelihood field | Nav2 AMCL (likelihood-field model, KLD-adaptive particles) |
| Global search and automatic recovery | AMCL's global localisation service and random-particle recovery |
| `map_io.save_map` / `load_map` | `nav2_map_server` map saver and map server |

The ROS 2 bridge of this project can run those tools on the same sensor data; the in-process versions here
exist so that the whole fleet simulation runs without a ROS installation.
