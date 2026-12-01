"""Training-target encoding for the CenterNet-style detector (numpy only).

All maps live on a grid `STRIDE` times coarser than the image:
  heat    (C,h,w)   class centre heatmaps
  wh      (2,h,w)   log of box width/height in cells
  off     (2,h,w)   box centre minus cell index
  kps     (2K,h,w)  keypoint position minus cell index (K = MAX_KEYPOINTS)
  kpvis   (K,h,w)   keypoint visible (not occluded, inside the image)
  kpheat  (J,h,w)   one heatmap per (load class, keypoint)
  kpoff   (2,h,w)   keypoint sub-cell offset at keypoint cells
"""

from __future__ import annotations

import math

import numpy as np

from openfleet.vision.camera_model import CLASSES, KEYPOINT_NAMES, LOAD_CLASSES, MAX_KEYPOINTS

STRIDE = 4
NUM_CLASSES = len(CLASSES)

# first kpheat channel of each load class
KP_CHANNEL: dict[str, int] = {}
_c = 0
for _name in LOAD_CLASSES:
    KP_CHANNEL[_name] = _c
    _c += len(KEYPOINT_NAMES[_name])
NUM_KP_CHANNELS = _c

OUTPUT_CHANNELS = {
    "heat": NUM_CLASSES,
    "wh": 2,
    "off": 2,
    "kps": 2 * MAX_KEYPOINTS,
    "kpvis": MAX_KEYPOINTS,
    "kpheat": NUM_KP_CHANNELS,
    "kpoff": 2,
}

MIN_VISIBILITY = 0.2
MIN_SIDE_PX = 4.0


def is_ignored(obj: dict) -> bool:
    """Barely visible or tiny objects are neither positives nor negatives."""
    x0, y0, x1, y1 = obj["bbox"]
    return obj["vis"] < MIN_VISIBILITY or min(x1 - x0, y1 - y0) < MIN_SIDE_PX


def _gaussian(target: np.ndarray, cx: float, cy: float, sx: float, sy: float) -> None:
    h, w = target.shape
    ix, iy = int(cx), int(cy)
    rx, ry = int(3 * sx) + 1, int(3 * sy) + 1
    x0, x1 = max(0, ix - rx), min(w, ix + rx + 1)
    y0, y1 = max(0, iy - ry), min(h, iy + ry + 1)
    if x0 >= x1 or y0 >= y1:
        return
    gx = np.exp(-((np.arange(x0, x1) - ix) ** 2) / (2 * sx * sx))
    gy = np.exp(-((np.arange(y0, y1) - iy) ** 2) / (2 * sy * sy))
    roi = target[y0:y1, x0:x1]
    np.maximum(roi, np.outer(gy, gx).astype(np.float32), out=roi)


def encode(objects: list[dict], width: int, height: int) -> dict[str, np.ndarray]:
    """`objects`: dicts with cls (index), bbox, vis and, for loads, kp (K,2) and kpv (K,)."""
    gw, gh = width // STRIDE, height // STRIDE
    out = {k: np.zeros((c, gh, gw), np.float32) for k, c in OUTPUT_CHANNELS.items()}
    out["heat_ignore"] = np.zeros((NUM_CLASSES, gh, gw), np.float32)
    out["reg_w"] = np.zeros((1, gh, gw), np.float32)
    out["kps_w"] = np.zeros((MAX_KEYPOINTS, gh, gw), np.float32)
    out["kpvis_w"] = np.zeros((MAX_KEYPOINTS, gh, gw), np.float32)
    out["kpheat_ignore"] = np.zeros((NUM_KP_CHANNELS, gh, gw), np.float32)
    out["kpoff_w"] = np.zeros((1, gh, gw), np.float32)

    # draw large objects first so small ones keep their regression targets
    def area(o: dict) -> float:
        return (o["bbox"][2] - o["bbox"][0]) * (o["bbox"][3] - o["bbox"][1])

    for o in sorted(objects, key=area, reverse=True):
        c = o["cls"]
        x0, y0, x1, y1 = (v / STRIDE for v in o["bbox"])
        if is_ignored(o):
            out["heat_ignore"][c, max(0, int(y0)) : math.ceil(y1), max(0, int(x0)) : math.ceil(x1)] = 1
            continue
        bw, bh = max(x1 - x0, 0.5), max(y1 - y0, 0.5)
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        ix, iy = min(gw - 1, max(0, int(cx))), min(gh - 1, max(0, int(cy)))
        _gaussian(out["heat"][c], ix, iy, max(0.6, bw / 10), max(0.6, bh / 10))
        name = CLASSES[c]
        kp = np.asarray(o["kp"], float) / STRIDE if "kp" in o and name in LOAD_CLASSES else None
        # supervise the regression heads on the 3x3 neighbourhood of the centre cell
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                x, y = ix + dx, iy + dy
                weight = 1.0 if dx == 0 and dy == 0 else 0.25
                if not (0 <= x < gw and 0 <= y < gh) or out["reg_w"][0, y, x] > weight:
                    continue
                out["reg_w"][0, y, x] = weight
                out["wh"][:, y, x] = (math.log(bw), math.log(bh))
                out["off"][:, y, x] = (cx - x, cy - y)
                out["kps_w"][:, y, x] = 0
                out["kpvis_w"][:, y, x] = 0
                if kp is None:
                    continue
                for k, ((u, v), flag) in enumerate(zip(kp, o["kpv"], strict=True)):
                    out["kpvis_w"][k, y, x] = weight
                    out["kpvis"][k, y, x] = float(flag == 2)
                    if flag > 0:
                        out["kps_w"][k, y, x] = weight
                        out["kps"][2 * k : 2 * k + 2, y, x] = (u - x, v - y)
        if kp is None:
            continue
        for k, ((u, v), flag) in enumerate(zip(kp, o["kpv"], strict=True)):
            gu, gv = int(math.floor(u)), int(math.floor(v))
            if flag == 0 or not (0 <= gu < gw and 0 <= gv < gh):
                continue
            ch = KP_CHANNEL[name] + k
            if flag == 2:
                _gaussian(out["kpheat"][ch], gu, gv, 1.0, 1.0)
                out["kpoff"][:, gv, gu] = (u - gu, v - gv)
                out["kpoff_w"][0, gv, gu] = 1
            else:  # occluded: the network may or may not fire there
                out["kpheat_ignore"][ch, max(0, gv - 2) : gv + 3, max(0, gu - 2) : gu + 3] = 1
    return out
