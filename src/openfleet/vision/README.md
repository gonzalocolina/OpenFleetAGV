# Vision layer

Robots find pallets and kitting carts with their forward camera, estimate their pose to
dock to them, and detect people, manual forklifts and other robots. Everything runs on a
CPU: the images come from a renderer (OpenGL when a GPU is available, a software
rasteriser otherwise), the detector is trained on them and shipped as ONNX.

```
World ──► render.py ──► 320×240 BGR frame ──► perception.py ──► detections
          (camera.py)    + ground truth        (onnxruntime)    ├─ loads: keypoints ─► PnP + 3-DoF fit ─► Pose2D
                                                                └─ others: box bottom ─► floor point
```

## Using it

```python
from openfleet.vision.camera import RobotCamera, encode_jpeg_with_detections
from openfleet.vision.perception import Perception

camera = RobotCamera(world, "AMR-01")
perception = Perception()  # loads models/vision/detector.onnx on first use
image, _ground_truth = camera.capture(ground_truth=False)
detections = perception.detect(image)
for det in detections:
    if det.cls in ("pallet", "cart"):
        pose, quality = perception.estimate_load_pose(det, camera.intrinsics, camera.mount)
        # pose: Pose2D in the robot frame, or None
    else:
        x, y = perception.ground_position(det, camera.intrinsics, camera.mount)  # or (None, None)
jpeg = encode_jpeg_with_detections(image, detections)
```

The runtime needs numpy, OpenCV and onnxruntime only. `OPENFLEET_VISION_MODEL` overrides
the model path.

Conventions: images are BGR `uint8`; the returned load pose is the **load centre in the
robot frame**, with `theta` pointing from the visible entry face into the load (the
direction the forks or the under-ride robot enter). This resolves the 180° ambiguity of
pallets (and of carts, which look the same from both ends) towards the camera. `quality`
is in [0, 1]; 0 means the keypoints were unusable (the `Perception` method then returns
`None`; the module function `perception.estimate_load_pose` returns a rough guess).

## Pipeline

| File | Content |
|---|---|
| `camera_model.py` | intrinsics (320×240, 70° HFOV), camera mount, classes, load keypoints |
| `meshes.py` | procedural geometry: EUR pallet (boards, 9 blocks, fork pockets), goods, cart, people, forklift, robots, racking, conveyors, walls, roof, signs, distractors |
| `render.py` | scene assembly, domain randomisation, lens warp, ground truth (boxes, visibility, keypoints, poses) |
| `shading.py`, `gpu.py` | lighting, textures and the CPU (Numba) and GPU (OpenGL) shading backends |
| `camera.py` | `RobotCamera`, overlay drawing, JPEG encoding |
| `targets.py`, `model.py` | target encoding; network and losses (torch, training only) |
| `perception.py` | ONNX inference, decoding, load pose, ground projection |

### Renderer

Geometry is procedural (`meshes.py`): racking with beam labels and end protectors, pallets,
goods, carts, people, forklifts, robots, walls in three construction styles (precast,
block, sandwich panel) with doors, fittings and services, a roof structure (trusses or
rafters, purlins, sprinkler lines, ducts, cable trays), aisle signs and floor clutter.

Two backends draw it with the same lighting model, picked by `OPENFLEET_RENDER=auto|gpu|cpu`:
headless OpenGL through EGL (`gpu.py`, with anti-aliasing and screen-space ambient
occlusion) and a Numba software rasteriser (`shading.py`) as the fallback. Light comes
from a per-plant look: linear or round lamps on a grid with a tint (neutral, cool, warm,
sodium), and in daytime plants skylights and sun through open dock doors. It is precomputed
per plant as an irradiance grid and combined with baked occlusion from static structure.
Surfaces get procedural textures (concrete, blockwork, panel ribs, wood, cardboard, stretch
wrap) and wear (grime at the foot of walls, scuffs on painted guards, dirt on the floor
along walls and obstacles). The ground truth always comes from the CPU rasteriser, which
depth tests every polygon, so labels do not depend on the backend.

Dataset frames are rendered at twice the resolution and downsampled. Domain randomisation
covers materials, exposure, gamma, blur, motion blur, noise, vignetting, lens distortion,
rolling shutter, and camera pitch, roll and height jitter; boxes, keypoints and masks are
warped with the image. The robots' live camera shows a clean frame with light sensor noise only.
A robot does not see its own body or the load it carries.

### Keypoints and pose

* **Pallet (6):** the four corners of the entry face and the two fork-pocket centres.
  All lie in one plane, so the fit uses the floor constraint (z = 0, no roll or pitch)
  to avoid the planar PnP ambiguity.
* **Cart (8):** the four legs at floor and top-frame height. Non-planar and spread over
  the whole footprint, which constrains yaw much better than the end face alone.

`cv2.solvePnP` (SQPnP) provides one initial guess; the final answer is a Huber-robust,
confidence-weighted Levenberg–Marquardt fit of the planar pose `x, y, yaw`. One extra
nuisance parameter, a vertical image shift with a tight prior (0.8°), absorbs camera pitch
error: with the camera only 0.25–0.35 m above the floor, a third of a degree of pitch
otherwise biases the range of a far load by tens of centimetres. The prior width was
chosen on the validation split.

`quality` is a heuristic from detector and keypoint confidence, the median reprojection
error relative to the apparent size, and the apparent width. It was also chosen on the
validation split; it is good at flagging gross failures, not a calibrated error estimate.

### Detector

CenterNet-style, anchor-free: class-centre heatmaps, box size and offset, keypoint offsets
from the centre, keypoint visibility, and keypoint heatmaps used to snap the regressed
points to sub-cell accuracy. Backbone MobileNetV3-Small with a small top-down feature
pyramid to stride 4, about 1.0 M parameters. Trained from scratch except the ImageNet
backbone weights, on random 256×192 crops; inference runs on the full 320×240 frame.

### Licensing choice

This project is MIT licensed. The popular YOLO packages from Ultralytics are AGPL-3.0,
whose copyleft would extend to a product or network service built on them, so they are
**not** used, neither as code nor as weights. The detector is written in this repository,
and the only third-party weights are torchvision's MobileNetV3-Small ImageNet weights
(torchvision is BSD-3-Clause).

## Dataset

Fully synthetic, written to `data/vision/` (not committed). Two sources, each with its
own held-out test set and seeds:

* **realistic:** the reference warehouse `World`; 62 % docking approaches (0.8–5 m from
  the entry face, lateral and heading offsets) and 38 % navigation views along the lanes
  with people, forklifts and robots nearby.
* **clutter:** random floors, walls and colours with loads, actors and unlabelled
  distractors.

| Split | Source | Images | Seed |
|---|---|---|---|
| train_realistic | realistic | 9000 | 1000 |
| train_clutter | clutter | 6000 | 2000 |
| val | realistic | 400 | 3000 |
| test_realistic | realistic | 2000 | 7000 |
| test_clutter | clutter | 1000 | 8000 |

The pallet box and keypoints cover the wooden pallet only, not the goods on it. Objects
less than 20 % visible or smaller than 4 px are ignored in training and evaluation.

## Reproducing

```bash
uv run python scripts/gen_vision_dataset.py                       # a few minutes
uv run --group train python scripts/train_detector.py --minutes 60   # add --resume to continue
uv run --group train python scripts/eval_vision.py                # results/vision_eval.json, docs/img/vision_*
uv run pytest tests/vision
```

## Results

All numbers come from `scripts/eval_vision.py` ([`results/vision_eval.json`](../../../results/vision_eval.json)) on held-out synthetic data.

Training: 16.5 epochs (247 248 images seen) on the integrated **AMD Radeon 680M via ROCm**, 78 min in fp16 mixed
precision, continuing from the previous weights (see `docs/benchmarks.md`); the ONNX file is 4.4 MB and inference
stays on the CPU.

The data comes from the shaded renderer (lamps and daylight, walls, roof structure, clutter, wear, lens
distortion and rolling shutter) with the detailed forklift, robot and people meshes. The previous model, trained
on the earlier, blockier meshes, scores mAP 0.70 (realistic) and 0.74 (clutter) on these test sets, against 0.79
and 0.81 on its own; it loses most on robots (AP 0.43 realistic), whose shape changed the most. This model, in
turn, scores 0.71 and 0.74 on the old test sets (robot AP 0.48), so the two looks do not transfer to each
other. These are single training runs; differences of 1–2 points may be noise.

### Detection (AP@0.5)

| Test set | pallet | cart | person | forklift | robot | **mAP** |
|---|---|---|---|---|---|---|
| realistic (2000) | 0.83 | 0.80 | 0.79 | 0.85 | 0.75 | **0.80** |
| clutter (1000) | 0.83 | 0.87 | 0.79 | 0.88 | 0.75 | **0.83** |
| realistic: recall at conf 0.35 | 0.79 | 0.75 | 0.74 | 0.78 | 0.69 | |

Keypoint error on matched, visible keypoints (median / p95 px): pallet 1.39 / 20.46 (realistic), 4.74 / 37.84 (clutter); cart 1.72 / 18.68 (realistic), 6.78 / 47.08 (clutter).

### Load pose (realistic test set, median / p95)

Loads whose entry face is within 45° of the line of sight, with at least 4 visible keypoints. Distance is camera to
load centre. *Entry face* is the lateral error of the face centre, where the forks go in.

| Load, distance (n) | Method | lateral cm | longitudinal cm | yaw deg | entry face cm |
|---|---|---|---|---|---|
| pallet 1–2 m (91/92) | keypoints + fit | 1.1 / 8.2 | 1.1 / 11.5 | 1.3 / 10.4 | 0.4 / 2.2 |
| | naive box baseline | 4.6 / 21.7 | 46.8 / 60.0 | 6.4 / 25.0 | 2.6 / 7.8 |
| pallet 2–3 m (184/185) | keypoints + fit | 2.1 / 9.3 | 1.6 / 8.2 | 2.2 / 9.7 | 0.5 / 2.3 |
| | naive box baseline | 4.2 / 15.2 | 19.8 / 51.3 | 4.5 / 20.4 | 3.7 / 12.7 |
| pallet 3–5 m (307/310) | keypoints + fit | 5.2 / 23.5 | 7.3 / 35.0 | 5.3 / 20.5 | 1.3 / 10.9 |
| | naive box baseline | 5.7 / 30.3 | 38.4 / 124.6 | 5.2 / 22.0 | 9.7 / 35.7 |
| cart 1–2 m (76/76) | keypoints + fit | 0.2 / 1.1 | 0.7 / 3.8 | 0.2 / 1.1 | 0.2 / 0.9 |
| | naive box baseline | 3.6 / 10.2 | 16.9 / 31.2 | 6.2 / 19.7 | 4.2 / 9.9 |
| cart 2–3 m (134/137) | keypoints + fit | 0.3 / 1.8 | 1.1 / 5.1 | 0.4 / 2.4 | 0.3 / 1.2 |
| | naive box baseline | 3.4 / 12.4 | 17.8 / 41.0 | 5.6 / 21.6 | 3.5 / 10.7 |
| cart 3–5 m (294/299) | keypoints + fit | 0.8 / 10.7 | 3.9 / 25.8 | 0.8 / 21.7 | 0.8 / 9.3 |
| | naive box baseline | 3.5 / 19.0 | 16.8 / 54.0 | 6.6 / 23.0 | 6.6 / 20.8 |

What keypoints buy: range error drops by roughly 4–45× at the median and the entry-face error by 7–18×. For pallets at
3–5 m the centre lateral error is only just below the naive guess and the yaw error matches the naive guess of yaw = 0,
which is flattered by approach views in which the true yaw is small. Pallet yaw from one frame is the weakest output.

With ground-truth keypoints the same fit gives, at the median over all bins, at most 1.3° of yaw and 0.2 cm at the
entry face, so almost all of the remaining error comes from the detector, not from the geometry.

The clutter set is much harder (oblique views, wild colours, strong effects): median entry-face error pallet 1.2–7.5 cm, cart 0.7–6.3 cm.

### People and vehicles by distance (realistic test set)

| | 0–3 m | 3–5 m | 5–8 m |
|---|---|---|---|
| person recall | 0.84 | 0.86 | 0.72 |
| forklift recall | 0.90 | 0.89 | 0.78 |
| robot recall | 0.84 | 0.80 | 0.62 |
| person floor position error, median / p95 m | 0.27 / 0.86 | 0.50 / 2.13 | 1.11 / 3.38 |
| forklift floor position error, median / p95 m | 0.83 / 1.27 | 1.01 / 1.86 | 1.08 / 4.22 |

### Speed (AMD Ryzen 5 6600H with Radeon Graphics, load average ≈ 2)

| Step | median | p95 |
|---|---|---|
| `detect`, 1 thread | 6.11 ms | 6.52 ms |
| `detect`, 4 threads | 3.71 ms | 4.39 ms |
| load pose fit, per load | 2.74 ms | 6.69 ms |
| render a training frame with ground truth, GPU | 48.9 ms | 96.0 ms |
| render a training frame with ground truth, CPU | 74.1 ms | 132.0 ms |

Training frames are rendered at twice the resolution with every effect and then downsampled, and their labels come
from the CPU rasteriser; the robots' own camera, without labels or effects, takes about 11 ms per frame on the GPU and
37 ms on the CPU.

![samples](../../../docs/img/vision_samples.jpg)
![pose error](../../../docs/img/vision_pose_error.png)

### Zero-shot on real warehouse images (LOCO)

To measure the sim-to-real gap rather than just state it, `scripts/eval_vision_real.py` evaluates the exact same
`models/vision/detector.onnx` **zero-shot** (no real-image training or fine-tuning) on the public-domain (CC0 1.0)
[LOCO](https://github.com/tum-fml/loco) (*Logistics Objects in Context*) dataset: 5,097 annotated frames across five
real warehouses. Only `pallet` and `forklift` overlap with OpenFleetAGV's classes (`cart` and `robot` are specific to
this simulator, and LOCO does not annotate people). Results are in [`results/vision_real_eval.json`](../../../results/vision_real_eval.json).

```bash
uv run python scripts/eval_vision_real.py --download   # fetches LOCO (~733 MB, CC0 1.0) into data/loco/
```

| Evaluation slice (5,097 images) | pallet AP@0.5 | forklift AP@0.5 | shared mAP@0.5 | pallet P / R @ 0.35 | forklift P / R @ 0.35 |
|---|---|---|---|---|---|
| Full LOCO (`all`, min side ≥ 4 px) | 0.019 | 0.042 | **0.030** | 0.40 / 0.012 | 0.18 / 0.075 |
| Near floor-level (`near_floor`) | 0.098 | 0.052 | **0.075** | 0.38 / 0.087 | 0.18 / 0.101 |
| Near floor-level, center-cropped 4:3 | 0.101 | 0.058 | **0.080** | 0.37 / 0.100 | 0.21 / 0.123 |

What the numbers and samples show:

* **Making the synthetic generator more warehouse-like nearly doubled zero-shot mAP on real images** (from `0.016` /
  `0.041` to `0.030` / `0.075` on `all` / `near_floor`, and `0.080` center-cropped 4:3), while keeping synthetic
  `test_realistic` mAP at `0.75` (`0.80` on pallets, `0.79` on forklifts) and sub-centimetre docking entry-face
  accuracy (`0.55 cm` median for pallets and `0.23 cm` for carts at 1–2 m). Improving warehouse geometry, materials,
  lighting, camera response, reach-truck forklifts, weathered wood, stacked empty pallets, elevated/pitched camera
  viewpoints in `train_clutter`, and hard-negative distractors (pallet trucks, wire stillages, yellow rack guards) cut
  background `forklift` false positives by 84 % (761 → 124, tripling precision from 6.1 % to 18.4 %, or 21.1 % in 4:3)
  and more than doubled `near_floor` pallet recall at `conf ≥ 0.10` (14.5 % → 33.1 %, 34.6 % in 4:3).
* **Even after those improvements, the sim-to-real gap remains large** (`0.075` near-floor vs `0.79–0.80` in
  simulation) for a 100 % synthetic 1 M-parameter detector at 320×240. Center-cropping 16:9 frames to 4:3 moves the
  score only slightly (`0.075 → 0.080`), confirming that visual domain shift — not aspect ratio — is the remaining
  bottleneck.
* **Pallets keep ~0.40 precision at IoU 0.5** (2,133 `pallet` predictions overlap a real LOCO pallet at IoU ≥ 0.3,
  crossing `0.10` AP@0.5 on 4:3 near-floor frames) and fire on stacked empty pallets as well as single floor pallets,
  though recall is still low in dense racking. **Forklifts** reach 45.2 % recall at `conf ≥ 0.10` (`near_floor`, 49.3 %
  in 4:3), with remaining false positives mostly on racks and 53 `pallet_truck` instances.

![real warehouse zero-shot samples](../../../docs/img/vision_real_samples.jpg)

*Top row: zero-shot hits; middle row: mixed frames (hits + misses/FPs); bottom row: typical failure modes (stacked
empty pallets, rack guards and clutter). Thin white boxes: LOCO ground truth (`near_floor`); coloured boxes:
`detector.onnx` at `conf ≥ 0.35`. Images from LOCO (CC0 1.0).*

## Limitations and the sim-to-real gap

* **Everything is synthetic.** The test sets come from the same renderer as the training
  data (other seeds, other layouts of objects), so these numbers measure the method inside
  the simulator, not performance on a real camera.
* The renderer is a rasteriser with a hand-built lighting model (lamps, daylight through
  skylights and open doors, baked occlusion, floor reflections) and procedural textures and
  wear, not a path tracer: light bounces only off the floor, there is no reflective stretch
  film or transparent material, the people are simple figures, and there is one pallet type
  and one cart design (see `docs/limitations.md`). Lens distortion and rolling shutter appear
  only in the training data.
* Pose accuracy depends on the camera calibration: the floor constraint assumes the
  nominal height and zero pitch and roll (see the ground-truth-keypoint rows in the JSON
  for the error floor this causes).
* Yaw from a 0.8 m pallet face at 320×240 degrades quickly with distance. A docking
  controller should keep re-estimating while it closes in, gate on `quality`, filter over
  time with odometry, and verify with the lidar or a fork-tip sensor. For pallets, the
  entry-face centre (`pose` minus 0.6 m along `theta`) is far more accurate than `theta`
  or the load centre; anchoring on it and combining `theta` with the station's nominal
  heading is advisable.
* Below about 0.8 m the load leaves the field of view; the last part of the insertion has
  to rely on odometry.
* `ground_position` uses the bottom of the box, which lies close to the horizon for a
  camera this low: the range of anything beyond about 3 m is coarse (see the table), and
  it is not valid when the feet are outside the image.
* Recall for people is well below 1 even at close range. **The camera is not a safety
  sensor**: stopping for people must rely on the lidar and certified safety scanners.
* The detector saw 12.7 epochs; longer training is still the cheapest improvement,
  notably for robots, duplicate boxes on large objects, and keypoint outliers.

Closing the gap on a real robot would take: calibrating intrinsics and extrinsics;
fine-tuning on a few thousand labelled real frames (pose labels can be bootstrapped from
fiducial markers on the loads); richer synthetic data (physically based rendering,
more load types and human poses); a depth camera or 3D ToF to measure
the entry face directly and to give people a reliable range; and tracking over time.
