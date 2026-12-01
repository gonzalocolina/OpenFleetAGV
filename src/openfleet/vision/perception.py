"""Runtime perception: ONNX detector, load pose estimation and ground projection.

Needs numpy, OpenCV and onnxruntime only (no torch).

    perception = Perception()
    for det in perception.detect(image):                    # BGR uint8
        if det.cls in ("pallet", "cart"):
            pose, quality = perception.estimate_load_pose(det, intrinsics, mount)  # pose may be None
        else:
            x, y = perception.ground_position(det, intrinsics, mount)              # may be (None, None)
"""

from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from openfleet.common.geometry import Pose2D, wrap_angle
from openfleet.vision.camera_model import (
    CLASSES,
    DEFAULT_INTRINSICS,
    KEYPOINTS_3D,
    LOAD_CLASSES,
    CameraIntrinsics,
    CameraMount,
    camera_rotation,
    pixel_to_ground,
)
from openfleet.vision.targets import KP_CHANNEL, OUTPUT_CHANNELS, STRIDE

DEFAULT_MODEL = Path(__file__).resolve().parents[3] / "models" / "vision" / "detector.onnx"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
# Uncertainty of the camera pitch (mount calibration, suspension) assumed by the pose fit.
PITCH_PRIOR_RAD = math.radians(0.8)
KEYPOINT_SIGMA_PX = 1.0


@dataclass
class Detection:
    cls: str
    conf: float
    bbox: tuple[float, float, float, float]  # x0, y0, x1, y1 (pixels)
    keypoints: np.ndarray | None = None  # (K,2), loads only
    kp_conf: np.ndarray | None = None  # (K,)


# ---------------------------------------------------------------- decoding
def _iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _refine_keypoint(heat: np.ndarray, kpoff: np.ndarray, u: float, v: float, radius: float):
    """Best heatmap peak near the regressed position (cell units): (u, v, score) or None."""
    h, w = heat.shape
    x0, x1 = max(0, int(u - radius)), min(w, int(u + radius) + 2)
    y0, y1 = max(0, int(v - radius)), min(h, int(v + radius) + 2)
    if x0 >= x1 or y0 >= y1:
        return None
    roi = heat[y0:y1, x0:x1]
    dist2 = (np.arange(x0, x1)[None, :] + 0.5 - u) ** 2 + (np.arange(y0, y1)[:, None] + 0.5 - v) ** 2
    iy, ix = divmod(int(np.argmax(roi * np.exp(-dist2 / (2 * radius**2)))), x1 - x0)
    px, py = x0 + ix, y0 + iy
    score = float(heat[py, px])
    local_max = heat[max(0, py - 1) : py + 2, max(0, px - 1) : px + 2].max()
    if score < 0.15 or score < local_max:
        return None
    return px + float(np.clip(kpoff[0, py, px], 0, 1)), py + float(np.clip(kpoff[1, py, px], 0, 1)), score


def decode(
    out: dict[str, np.ndarray], conf_threshold: float = 0.35, max_detections: int = 40, nms_iou: float = 0.55
) -> list[Detection]:
    """Turn network maps (C,h,w), sigmoids already applied, into detections in input pixels."""
    heat = out["heat"]
    kernel = np.ones((3, 3), np.uint8)
    peaks = []
    for c in range(heat.shape[0]):
        local = heat[c] >= cv2.dilate(heat[c], kernel)
        ys, xs = np.nonzero(local & (heat[c] >= conf_threshold))
        peaks.extend((float(heat[c, y, x]), c, int(x), int(y)) for y, x in zip(ys, xs, strict=True))
    peaks.sort(reverse=True)

    img_w, img_h = heat.shape[2] * STRIDE, heat.shape[1] * STRIDE
    dets: list[Detection] = []
    for score, c, x, y in peaks:
        if len(dets) >= max_detections:
            break
        cx, cy = x + float(out["off"][0, y, x]), y + float(out["off"][1, y, x])
        bw, bh = (float(math.exp(min(6.0, v))) for v in out["wh"][:, y, x])
        box = (
            max(0.0, (cx - bw / 2) * STRIDE),
            max(0.0, (cy - bh / 2) * STRIDE),
            min(float(img_w), (cx + bw / 2) * STRIDE),
            min(float(img_h), (cy + bh / 2) * STRIDE),
        )
        name = CLASSES[c]
        if any(d.cls == name and _iou(d.bbox, box) > nms_iou for d in dets):
            continue
        det = Detection(name, score, box)
        if name in LOAD_CLASSES:
            n = len(KEYPOINTS_3D[name])
            pts, conf = np.zeros((n, 2)), np.zeros(n)
            radius = float(np.clip(0.08 * max(bw, bh), 1.0, 4.0))
            for k in range(n):
                u = x + float(out["kps"][2 * k, y, x])
                v = y + float(out["kps"][2 * k + 1, y, x])
                visible = float(out["kpvis"][k, y, x])
                ch = KP_CHANNEL[name] + k
                hit = _refine_keypoint(out["kpheat"][ch], out["kpoff"], u, v, radius)
                if hit is not None:
                    u, v = hit[0], hit[1]
                    conf[k] = 0.5 * (visible + hit[2])
                else:
                    conf[k] = 0.4 * visible
                pts[k] = (u * STRIDE, v * STRIDE)
            det.keypoints, det.kp_conf = pts, conf
        dets.append(det)
    return dets


# ---------------------------------------------------------------- detector
class Perception:
    """Lazily loaded ONNX detector. The model path may be set with OPENFLEET_VISION_MODEL."""

    def __init__(
        self, model_path: str | Path | None = None, conf_threshold: float = 0.35, threads: int = 2
    ) -> None:
        self.model_path = Path(model_path or os.environ.get("OPENFLEET_VISION_MODEL") or DEFAULT_MODEL)
        self.conf_threshold = conf_threshold
        self.threads = threads
        self._session = None
        self.meta: dict = {}

    @property
    def available(self) -> bool:
        return self.model_path.is_file()

    def _load(self):
        if self._session is None:
            import onnxruntime as ort

            if not self.available:
                raise FileNotFoundError(
                    f"detector model not found: {self.model_path} (run scripts/train_detector.py)"
                )
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = self.threads
            opts.inter_op_num_threads = 1
            # busy-waiting threads would steal CPU from the rest of the simulator
            opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
            self._session = ort.InferenceSession(
                str(self.model_path), opts, providers=["CPUExecutionProvider"]
            )
            meta_path = self.model_path.with_suffix(".json")
            self.meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
        return self._session

    def preprocess(self, img: np.ndarray) -> tuple[np.ndarray, float, float]:
        """BGR uint8 -> normalised (1,3,H,W) float32 and the image/input scale factors."""
        size = self.meta.get("input", {})
        w, h = size.get("width", DEFAULT_INTRINSICS.width), size.get("height", DEFAULT_INTRINSICS.height)
        sx, sy = img.shape[1] / w, img.shape[0] / h
        if (img.shape[1], img.shape[0]) != (w, h):
            img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        norm = self.meta.get("normalisation", {})
        mean = np.array(norm.get("mean", IMAGENET_MEAN), np.float32)
        std = np.array(norm.get("std", IMAGENET_STD), np.float32)
        x = (img[..., ::-1].astype(np.float32) / 255.0 - mean) / std
        return x.transpose(2, 0, 1)[None].copy(), sx, sy

    def detect(self, img: np.ndarray, conf_threshold: float | None = None) -> list[Detection]:
        session = self._load()
        x, sx, sy = self.preprocess(img)
        raw = session.run(list(OUTPUT_CHANNELS), {session.get_inputs()[0].name: x})
        out = {k: v[0] for k, v in zip(OUTPUT_CHANNELS, raw, strict=True)}
        dets = decode(out, self.conf_threshold if conf_threshold is None else conf_threshold)
        if sx != 1.0 or sy != 1.0:
            for d in dets:
                d.bbox = (d.bbox[0] * sx, d.bbox[1] * sy, d.bbox[2] * sx, d.bbox[3] * sy)
                if d.keypoints is not None:
                    d.keypoints = d.keypoints * np.array([sx, sy])
        return dets

    # The geometry helpers below need no model; they are exposed here so that a robot only
    # has to hold a `Perception` object. Unlike the module functions they signal "no usable
    # result" with None values.
    @staticmethod
    def estimate_load_pose(
        det: Detection, intrinsics: CameraIntrinsics, camera_mount: CameraMount
    ) -> tuple[Pose2D | None, float]:
        """(load pose in the robot frame, quality), or (None, 0.0) if it cannot be estimated."""
        if det.cls not in LOAD_CLASSES:
            return None, 0.0
        pose, quality = estimate_load_pose(det, intrinsics, camera_mount)
        return (pose, quality) if quality > 0 else (None, 0.0)

    @staticmethod
    def ground_position(
        det: Detection, intrinsics: CameraIntrinsics, camera_mount: CameraMount
    ) -> tuple[float, float] | tuple[None, None]:
        """Robot-frame (x, y) of the floor contact, or (None, None). See `ground_position`."""
        xy = ground_position(det, intrinsics, camera_mount)
        return xy if xy is not None else (None, None)


# ---------------------------------------------------------------- geometry
def ground_position(
    det: Detection, intrinsics: CameraIntrinsics, camera_mount: CameraMount
) -> tuple[float, float] | None:
    """Robot-frame (x, y) of the floor point under the bottom-centre of the box.

    This is the nearest contact with the floor, slightly short of the object centre.
    If the feet are below the image border the true distance is shorter than the
    returned one. None if the box bottom is not below the horizon.
    """
    x0, _y0, x1, y1 = det.bbox
    return pixel_to_ground((x0 + x1) / 2, y1, intrinsics, camera_mount)


class _PlanarProblem:
    """Reprojection of a load model standing on the floor.

    Unknowns: x, y, yaw of the load, plus a vertical image shift `dv` that absorbs a
    small camera pitch error. Without it, half a degree of pitch biases the range read
    from the floor contact by several percent. `dv` has a zero-mean Gaussian prior.
    """

    HUBER = 2.0  # px

    def __init__(self, model, uv, weights, intrinsics: CameraIntrinsics, mount: CameraMount) -> None:
        self.model, self.uv, self.w = model, uv, np.sqrt(weights)[:, None]
        self.intr = intrinsics
        self.rot = camera_rotation(0.0, mount.pitch, mount.roll)
        self.origin = np.array([mount.x, 0.0, mount.height])
        self.dv_sigma = max(1e-3, intrinsics.fy * PITCH_PRIOR_RAD)

    def residuals(self, p: np.ndarray) -> np.ndarray:
        """Pixel errors (N,2)."""
        x, y, th, dv = p
        c, s = math.cos(th), math.sin(th)
        pts = np.empty_like(self.model)
        pts[:, 0] = x + c * self.model[:, 0] - s * self.model[:, 1]
        pts[:, 1] = y + s * self.model[:, 0] + c * self.model[:, 1]
        pts[:, 2] = self.model[:, 2]
        cam = (pts - self.origin) @ self.rot.T
        z = np.maximum(cam[:, 2], 0.05)
        pred = np.stack(
            [self.intr.fx * cam[:, 0] / z + self.intr.cx, self.intr.fy * cam[:, 1] / z + self.intr.cy + dv],
            axis=1,
        )
        return pred - self.uv

    def _evaluate(self, p: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
        """Weighted residual vector, per-row weights (Huber as IRLS) and robust cost."""
        r = self.residuals(p)
        norm = np.linalg.norm(r, axis=1, keepdims=True)
        scale = self.w * np.where(norm <= self.HUBER, 1.0, np.sqrt(self.HUBER / np.maximum(norm, 1e-9)))
        cost = np.where(norm <= self.HUBER, 0.5 * norm**2, self.HUBER * (norm - 0.5 * self.HUBER))
        prior = p[3] / self.dv_sigma * KEYPOINT_SIGMA_PX
        return (
            np.append((r * scale).ravel(), prior),
            scale,
            float((cost * self.w**2).sum() + 0.5 * prior**2),
        )

    def jacobian(self, p: np.ndarray) -> np.ndarray:
        """d residuals (N,2) / d (x, y, yaw, dv) as (N,2,4)."""
        x, y, th, _ = p
        c, s = math.cos(th), math.sin(th)
        mx, my = self.model[:, 0], self.model[:, 1]
        pts = np.stack([x + c * mx - s * my, y + s * mx + c * my, self.model[:, 2]], axis=1)
        cam = (pts - self.origin) @ self.rot.T
        z = np.maximum(cam[:, 2], 0.05)
        d_pts = np.zeros((len(mx), 3, 3))  # point, parameter (x, y, yaw), coordinate
        d_pts[:, 0, 0] = 1.0
        d_pts[:, 1, 1] = 1.0
        d_pts[:, 2, 0] = -s * mx - c * my
        d_pts[:, 2, 1] = c * mx - s * my
        d_cam = d_pts @ self.rot.T
        jac = np.zeros((len(mx), 2, 4))
        jac[:, 0, :3] = self.intr.fx * (
            d_cam[..., 0] / z[:, None] - (cam[:, 0] / z**2)[:, None] * d_cam[..., 2]
        )
        jac[:, 1, :3] = self.intr.fy * (
            d_cam[..., 1] / z[:, None] - (cam[:, 1] / z**2)[:, None] * d_cam[..., 2]
        )
        jac[:, 1, 3] = 1.0
        return jac

    def solve(self, p0: np.ndarray, iterations: int = 20) -> tuple[np.ndarray, float]:
        """Levenberg-Marquardt from an initial (x, y, yaw)."""
        p = np.append(np.array(p0, float), 0.0)
        r, scale, cost = self._evaluate(p)
        lam = 1e-2
        prior_row = np.array([[0.0, 0.0, 0.0, KEYPOINT_SIGMA_PX / self.dv_sigma]])
        for _ in range(iterations):
            jac = np.vstack([(self.jacobian(p) * scale[:, :, None]).reshape(-1, 4), prior_row])
            g = jac.T @ r
            h = jac.T @ jac
            try:
                step = np.linalg.solve(h + lam * np.diag(np.diag(h) + 1e-6), -g)
            except np.linalg.LinAlgError:
                break
            r_new, scale_new, cost_new = self._evaluate(p + step)
            if cost_new < cost:
                converged = np.abs(step).max() < 1e-4 or cost - cost_new < 1e-6 * cost
                p, r, scale, cost, lam = p + step, r_new, scale_new, cost_new, lam / 3
                if converged:
                    break
            else:
                lam *= 8
                if lam > 1e5:
                    break
        return p, cost


def _pnp_initial(model, uv, intrinsics: CameraIntrinsics, mount: CameraMount) -> np.ndarray | None:
    """6-DoF `cv2.solvePnP`, projected onto the floor plane."""
    if len(model) < 4:
        return None
    try:
        ok, rvec, tvec = cv2.solvePnP(
            model.astype(np.float64), uv.astype(np.float64), intrinsics.matrix, None, flags=cv2.SOLVEPNP_SQPNP
        )
    except cv2.error:
        return None
    if not ok:
        return None
    rot_cl = cv2.Rodrigues(rvec)[0]
    cam = camera_rotation(0.0, mount.pitch, mount.roll)
    rot_rl = cam.T @ rot_cl
    t = cam.T @ tvec.ravel() + np.array([mount.x, 0.0, mount.height])
    return np.array([t[0], t[1], math.atan2(rot_rl[1, 0], rot_rl[0, 0])])


def estimate_load_pose(
    det: Detection,
    intrinsics: CameraIntrinsics,
    camera_mount: CameraMount,
    min_kp_conf: float = 0.2,
) -> tuple[Pose2D, float]:
    """Pose of the load centre in the robot frame and a quality in [0, 1].

    theta points from the visible entry face into the load (the direction in which
    forks / the under-ride robot enter), which resolves the 180 deg ambiguity of
    pallets and carts towards the camera. `cv2.solvePnP` provides one initial guess
    for a planar 3-DoF (x, y, yaw) robust refinement with the load standing on the floor
    (z = 0, no roll or pitch), which also estimates a small camera pitch error.
    Quality 0 means the keypoints were unusable and the pose is a rough guess from
    the box (heading unknown).
    """
    if det.cls not in LOAD_CLASSES:
        raise ValueError(f"no load model for class {det.cls!r}")
    rough = ground_position(det, intrinsics, camera_mount)
    half = abs(float(KEYPOINTS_3D[det.cls][0, 0]))
    if rough is None:
        rough = (camera_mount.x + 3.0, 0.0)
    bearing = math.atan2(rough[1], rough[0] - camera_mount.x)
    guess = Pose2D(rough[0] + half * math.cos(bearing), rough[1] + half * math.sin(bearing), bearing)
    if det.keypoints is None or det.kp_conf is None:
        return guess, 0.0
    conf = np.asarray(det.kp_conf, float)
    use = conf >= min_kp_conf
    if use.sum() < 3:
        use = np.zeros_like(use)
        use[np.argsort(conf)[-4:]] = conf[np.argsort(conf)[-4:]] > 0.02
    model, uv = KEYPOINTS_3D[det.cls][use], np.asarray(det.keypoints, float)[use]
    if use.sum() < 3 or np.ptp(model[:, :2], axis=0).max() < 0.2:
        return guess, 0.0
    weights = np.clip(conf[use], 0.05, 1.0) ** 2
    problem = _PlanarProblem(model, uv, weights, intrinsics, camera_mount)

    starts = [np.array([guess.x, guess.y, bearing + d]) for d in (0.0, -0.5, 0.5)]
    pnp = _pnp_initial(model, uv, intrinsics, camera_mount)
    if pnp is not None:
        starts.insert(0, pnp)
    best, best_cost = None, math.inf
    for p0 in starts:
        p, cost = problem.solve(p0)
        # the entry face must be the one seen by the camera
        to_load = math.atan2(p[1], p[0] - camera_mount.x)
        if abs(wrap_angle(float(p[2]) - to_load)) > math.radians(100) or p[0] - camera_mount.x < 0.1:
            continue
        if cost < best_cost:
            best, best_cost = p, cost
        if best_cost < 0.25 * weights.sum():  # already a sub-pixel fit
            break
    if best is None:
        return guess, 0.0
    pose = Pose2D(float(best[0]), float(best[1]), float(wrap_angle(float(best[2]))))
    return pose, _quality(det, conf[use], uv, problem.residuals(best))


def _quality(det: Detection, kp_conf: np.ndarray, uv: np.ndarray, residuals: np.ndarray) -> float:
    """Heuristic trust in a pose fit, chosen on the validation split.

    Combines detector and keypoint confidence, the median reprojection error relative to
    the apparent size, and the apparent width (precision drops with range).
    """
    size = max(det.bbox[2] - det.bbox[0], det.bbox[3] - det.bbox[1])
    misfit = float(np.median(np.linalg.norm(residuals, axis=1)))
    span = float(np.ptp(uv[:, 0]))
    quality = (
        math.sqrt(max(0.0, det.conf) * float(kp_conf.mean()))
        * math.exp(-misfit / (2.0 + 0.03 * size))
        * math.sqrt(min(1.0, span / 60.0))
    )
    return float(min(1.0, quality))
