# Vision layer

Robots find pallets and kitting carts with their forward camera, estimate their pose to
dock to them, and detect people, manual forklifts and other robots. Everything runs on a
CPU: the images come from a small software renderer, the detector is trained on them and
shipped as ONNX.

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
| `meshes.py` | procedural geometry: EUR pallet (boards, 9 blocks, fork pockets), goods, cart, people, forklift, robots, racking, conveyors, distractors |
| `render.py` | renderer, domain randomisation, ground truth (boxes, visibility, keypoints, poses) |
| `camera.py` | `RobotCamera`, overlay drawing, JPEG encoding |
| `targets.py`, `model.py` | target encoding; network and losses (torch, training only) |
| `perception.py` | ONNX inference, decoding, load pose, ground projection |

### Renderer

The floor is drawn by mapping each pixel ray onto a painted floor texture (lanes, zones,
walkways, load spots). All other surfaces are flat-shaded quads with a directional plus
ambient light: back-face culling, near-plane clipping, OpenCV polygon fill. Instead of a
pure painter's algorithm each polygon is depth tested (inverse depth of a plane is affine
in pixel coordinates), because long racks and walls cannot be ordered reliably against
small objects and the ground truth needs exact occlusion. Domain randomisation covers
light direction and colour, materials, exposure, gamma, blur, motion blur, noise,
vignetting and camera pitch, roll and height jitter. A robot does not see its own body or
the load it carries.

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

Training: 4.6 epochs on a shared 6-core CPU (60 min), then continued for 8 more epochs on the integrated
**AMD Radeon 680M via ROCm** (45 min, ≈3× faster per image than the CPU; see `docs/benchmarks.md`).
In total 12.7 epochs, 190 344 images seen; the ONNX file is 4.4 MB and inference stays on the CPU.

> The detection table below and `results/vision_eval.json` are for the final (GPU-continued) model. The
> distance-binned pose tables further down were written for the earlier CPU checkpoint; the final model
> is better in every bin (e.g. pallet yaw at 1–2 m 2.0° → 1.7°, cart lateral 0.41 → 0.19 cm, person
> recall within 3 m 0.77 → 0.84) — the JSON has the exact current values.

### Detection (AP@0.5)

| Test set | pallet | cart | person | forklift | robot | **mAP** |
|---|---|---|---|---|---|---|
| realistic (2000) | 0.83 | 0.78 | 0.77 | 0.81 | 0.67 | **0.77** |
| clutter (1000) | 0.81 | 0.80 | 0.79 | 0.88 | 0.63 | **0.78** |
| realistic: recall at conf 0.35 | 0.76 | 0.70 | 0.65 | 0.59 | 0.46 | |

Keypoint error on matched, visible keypoints (median / p95 px): pallet 1.86 / 21.75 (realistic), 9.21 / 57.65 (clutter); cart 2.83 / 22.27 (realistic), 9.26 / 48.93 (clutter).

### Load pose (realistic test set, median / p95)

Loads whose entry face is within 45° of the line of sight, with at least 4 visible keypoints. Distance is camera to
load centre. *Entry face* is the lateral error of the face centre, where the forks go in.

| Load, distance (n) | Method | lateral cm | longitudinal cm | yaw deg | entry face cm |
|---|---|---|---|---|---|
| pallet 1–2 m (104/104) | keypoints + fit | 1.6 / 9.8 | 1.2 / 9.2 | 2.0 / 10.1 | 0.5 / 2.8 |
| | naive box baseline | 4.8 / 16.0 | 49.2 / 71.8 | 5.3 / 21.4 | 2.3 / 8.5 |
| pallet 2–3 m (167/168) | keypoints + fit | 3.4 / 14.9 | 2.4 / 15.2 | 3.7 / 16.9 | 0.7 / 3.4 |
| | naive box baseline | 4.8 / 15.7 | 27.4 / 57.4 | 5.4 / 21.7 | 4.2 / 16.4 |
| pallet 3–5 m (328/344) | keypoints + fit | 8.3 / 27.9 | 8.9 / 41.9 | 7.8 / 32.9 | 1.7 / 12.4 |
| | naive box baseline | 6.4 / 23.8 | 34.9 / 120.2 | 5.9 / 24.6 | 8.5 / 31.3 |
| cart 1–2 m (80/81) | keypoints + fit | 0.4 / 10.6 | 1.2 / 5.4 | 0.3 / 16.3 | 0.3 / 2.4 |
| | naive box baseline | 3.7 / 13.4 | 24.4 / 42.4 | 5.7 / 21.8 | 2.7 / 7.9 |
| cart 2–3 m (139/140) | keypoints + fit | 0.6 / 7.1 | 1.8 / 11.2 | 0.5 / 10.8 | 0.5 / 3.4 |
| | naive box baseline | 3.3 / 16.4 | 19.2 / 53.6 | 7.3 / 20.4 | 4.0 / 11.1 |
| cart 3–5 m (255/265) | keypoints + fit | 1.5 / 11.7 | 5.8 / 34.6 | 1.6 / 12.9 | 1.3 / 8.1 |
| | naive box baseline | 3.8 / 13.3 | 18.5 / 69.0 | 5.9 / 21.5 | 5.8 / 20.2 |

What keypoints buy: range error drops by roughly 3–40× at the median and the entry-face error by 4–9×. They do **not**
win everywhere: for pallets at 3–5 m the centre lateral and yaw errors are *worse* than the naive guess of yaw = 0, which
is flattered by approach views in which the true yaw is small. Pallet yaw from one frame is the weakest output.

With ground-truth keypoints the same fit gives, at the median over all bins, at most 1.2° of yaw and 0.14 cm at the
entry face, so almost all of the remaining error comes from the detector, not from the geometry.

The clutter set is much harder (oblique views, wild colours, strong effects): median entry-face error pallet 3–11 cm, cart 2–7 cm.

### People and vehicles by distance (realistic test set)

| | 0–3 m | 3–5 m | 5–8 m |
|---|---|---|---|
| person recall | 0.77 | 0.76 | 0.68 |
| forklift recall | 0.65 | 0.69 | 0.64 |
| robot recall | 0.60 | 0.54 | 0.37 |
| person floor position error, median / p95 m | 0.34 / 1.02 | 0.61 / 3.90 | 1.33 / 7.32 |
| forklift floor position error, median / p95 m | 0.81 / 1.42 | 0.84 / 4.93 | 1.65 / 5.35 |

### Speed (AMD Ryzen 5 6600H with Radeon Graphics, load average ≈ 10 from other jobs)

| Step | median | p95 |
|---|---|---|
| `detect`, 1 thread | 7.23 ms | 8.36 ms |
| `detect`, 4 threads | 7.69 ms | 10.44 ms |
| load pose fit, per load | 6.25 ms | 14.04 ms |
| render frame with ground truth | 18.18 ms | 48.91 ms |

The renderer meets 25 ms per frame at the median (mean 24.18 ms) but not in rack aisles, which hold the most polygons.

![samples](../../../docs/img/vision_samples.jpg)
![pose error](../../../docs/img/vision_pose_error.png)

## Limitations and the sim-to-real gap

* **Everything is synthetic.** The test sets come from the same renderer as the training
  data (other seeds, other layouts of objects), so these numbers measure the method inside
  the simulator, not performance on a real camera.
* The renderer has flat shading, no shadows, reflections or texture on objects, simple
  human shapes, one pallet type and one cart design, and an ideal pinhole lens.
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
textures, shadows, lens distortion, more load types); a depth camera or 3D ToF to measure
the entry face directly and to give people a reliable range; and tracking over time.
