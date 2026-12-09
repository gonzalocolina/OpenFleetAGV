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

Training: 12.7 epochs (190 344 images seen) on the integrated **AMD Radeon 680M via ROCm**, 75 min in fp32
(see `docs/benchmarks.md`); the ONNX file is 4.4 MB and inference stays on the CPU.

The data comes from the shaded renderer (lamps and daylight, walls, roof structure, clutter, wear, lens
distortion and rolling shutter). The previous model, trained on the earlier flat-shaded renderer, scores mAP
0.67 (realistic) and 0.73 (clutter) on these test sets; this model scores 0.75 and 0.79 on that model's old
test sets, against 0.77 and 0.78 for the old model itself. So the new data covers the old look almost
entirely, but not the other way round. These are single training runs; differences of 1–2 points may be noise.

### Detection (AP@0.5)

| Test set | pallet | cart | person | forklift | robot | **mAP** |
|---|---|---|---|---|---|---|
| realistic (2000) | 0.82 | 0.77 | 0.78 | 0.84 | 0.74 | **0.79** |
| clutter (1000) | 0.85 | 0.85 | 0.77 | 0.86 | 0.70 | **0.81** |
| realistic: recall at conf 0.35 | 0.79 | 0.72 | 0.73 | 0.76 | 0.67 | |

Keypoint error on matched, visible keypoints (median / p95 px): pallet 1.49 / 21.27 (realistic), 5.94 / 42.41 (clutter); cart 1.68 / 18.26 (realistic), 7.33 / 48.51 (clutter).

### Load pose (realistic test set, median / p95)

Loads whose entry face is within 45° of the line of sight, with at least 4 visible keypoints. Distance is camera to
load centre. *Entry face* is the lateral error of the face centre, where the forks go in.

| Load, distance (n) | Method | lateral cm | longitudinal cm | yaw deg | entry face cm |
|---|---|---|---|---|---|
| pallet 1–2 m (90/92) | keypoints + fit | 1.1 / 11.9 | 0.8 / 8.8 | 1.4 / 11.6 | 0.5 / 3.0 |
| | naive box baseline | 4.9 / 17.9 | 35.6 / 60.8 | 6.4 / 25.0 | 2.9 / 10.3 |
| pallet 2–3 m (185/186) | keypoints + fit | 2.2 / 8.8 | 2.2 / 7.1 | 2.4 / 10.2 | 0.5 / 2.7 |
| | naive box baseline | 4.7 / 14.6 | 14.1 / 49.0 | 4.5 / 20.7 | 4.9 / 15.4 |
| pallet 3–5 m (307/311) | keypoints + fit | 4.6 / 19.2 | 7.6 / 33.9 | 4.9 / 18.7 | 1.5 / 10.7 |
| | naive box baseline | 5.5 / 21.4 | 27.9 / 103.0 | 5.1 / 22.0 | 9.7 / 31.6 |
| cart 1–2 m (76/76) | keypoints + fit | 0.2 / 1.3 | 0.8 / 4.2 | 0.3 / 1.5 | 0.4 / 1.2 |
| | naive box baseline | 3.2 / 9.7 | 18.8 / 35.2 | 6.2 / 19.7 | 4.5 / 9.2 |
| cart 2–3 m (135/138) | keypoints + fit | 0.3 / 2.9 | 1.1 / 7.2 | 0.3 / 2.9 | 0.3 / 2.6 |
| | naive box baseline | 4.1 / 12.5 | 17.7 / 42.4 | 5.4 / 21.6 | 3.7 / 9.5 |
| cart 3–5 m (294/299) | keypoints + fit | 0.9 / 10.0 | 4.0 / 31.9 | 0.8 / 18.1 | 0.8 / 11.1 |
| | naive box baseline | 3.3 / 16.7 | 13.5 / 60.8 | 6.6 / 23.0 | 6.0 / 19.9 |

What keypoints buy: range error drops by roughly 3–50× at the median and the entry-face error by 6–12×. For pallets at
3–5 m the centre lateral and yaw errors are only just below the naive guess of yaw = 0, which is flattered by approach
views in which the true yaw is small. Pallet yaw from one frame is the weakest output.

With ground-truth keypoints the same fit gives, at the median over all bins, at most 1.3° of yaw and 0.2 cm at the
entry face, so almost all of the remaining error comes from the detector, not from the geometry.

The clutter set is much harder (oblique views, wild colours, strong effects): median entry-face error pallet 1.4–7.6 cm, cart 2.6–8.0 cm.

### People and vehicles by distance (realistic test set)

| | 0–3 m | 3–5 m | 5–8 m |
|---|---|---|---|
| person recall | 0.84 | 0.83 | 0.70 |
| forklift recall | 0.90 | 0.84 | 0.76 |
| robot recall | 0.82 | 0.77 | 0.60 |
| person floor position error, median / p95 m | 0.28 / 0.96 | 0.56 / 1.89 | 1.11 / 4.62 |
| forklift floor position error, median / p95 m | 0.77 / 1.20 | 0.98 / 2.09 | 1.44 / 5.89 |

### Speed (AMD Ryzen 5 6600H with Radeon Graphics, load average ≈ 2)

| Step | median | p95 |
|---|---|---|
| `detect`, 1 thread | 6.67 ms | 6.95 ms |
| `detect`, 4 threads | 4.87 ms | 5.50 ms |
| load pose fit, per load | 3.19 ms | 8.04 ms |
| render a training frame with ground truth, GPU | 37.8 ms | 59.3 ms |
| render a training frame with ground truth, CPU | 61.7 ms | 92.3 ms |

Training frames are rendered at twice the resolution with every effect and then downsampled, and their labels come
from the CPU rasteriser; the robots' own camera, without labels or effects, takes about 11 ms per frame on the GPU and
37 ms on the CPU.

![samples](../../../docs/img/vision_samples.jpg)
![pose error](../../../docs/img/vision_pose_error.png)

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
