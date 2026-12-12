#!/usr/bin/env python
"""Evaluate the exported detector and pose estimator on the held-out test sets.

Writes results/vision_eval.json, docs/img/vision_samples.jpg and
docs/img/vision_pose_error.png (the plot needs matplotlib, from the `train` group).

    uv run --group train python scripts/eval_vision.py
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from openfleet.common.geometry import wrap_angle
from openfleet.vision.camera import draw_detections
from openfleet.vision.camera_model import (
    CLASSES,
    KEYPOINTS_3D,
    LOAD_CLASSES,
    CameraIntrinsics,
    CameraMount,
)
from openfleet.vision.perception import Detection, Perception, estimate_load_pose, ground_position
from openfleet.vision.targets import is_ignored

ROOT = Path(__file__).resolve().parents[1]
BINS = ((1.0, 2.0), (2.0, 3.0), (3.0, 5.0))
ACTOR_BINS = ((0.0, 3.0), (3.0, 5.0), (5.0, 8.0))
ACTORS = ("person", "forklift", "robot")


def actor_bin(dist: float) -> str | None:
    return next((f"{lo:g}-{hi:g}m" for lo, hi in ACTOR_BINS if lo <= dist < hi), None)


OPERATING_CONF = 0.35
MAX_VIEW_ANGLE = math.radians(45)
MIN_VISIBLE_KP = 4
QUALITY_GATE = 0.4


def load_split(path: Path) -> tuple[CameraIntrinsics, list[dict]]:
    data = json.loads((path / "labels.json").read_text())
    for r in data["images"]:
        r["path"] = str(path / r["file"])
    return CameraIntrinsics(**data["meta"]["intrinsics"]), data["images"]


def iou_and_ioa(det, gt) -> tuple[float, float]:
    ix = max(0.0, min(det[2], gt[2]) - max(det[0], gt[0]))
    iy = max(0.0, min(det[3], gt[3]) - max(det[1], gt[1]))
    inter = ix * iy
    area_d = (det[2] - det[0]) * (det[3] - det[1])
    union = area_d + (gt[2] - gt[0]) * (gt[3] - gt[1]) - inter
    return inter / max(union, 1e-9), inter / max(area_d, 1e-9)


def match(dets: list[Detection], objects: list[dict]) -> list[tuple[Detection, str, dict | None]]:
    """Greedy IoU>=0.5 matching; each detection becomes 'tp', 'fp' or 'ignore'."""
    used: set[int] = set()
    out = []
    for d in sorted(dets, key=lambda d: -d.conf):
        c = CLASSES.index(d.cls)
        best, best_iou = None, 0.5
        for i, o in enumerate(objects):
            if o["cls"] == c and i not in used and not is_ignored(o):
                v = iou_and_ioa(d.bbox, o["bbox"])[0]
                if v >= best_iou:
                    best, best_iou = i, v
        if best is not None:
            used.add(best)
            out.append((d, "tp", objects[best]))
            continue
        # hits on barely visible / tiny objects do not count either way
        ignored = any(
            o["cls"] == c and is_ignored(o) and max(iou_and_ioa(d.bbox, o["bbox"])) >= 0.5 for o in objects
        )
        out.append((d, "ignore" if ignored else "fp", None))
    return out


def average_precision(scores: list[float], hits: list[bool], n_gt: int) -> float:
    if n_gt == 0:
        return float("nan")
    if not scores:
        return 0.0
    order = np.argsort(-np.array(scores), kind="stable")
    tp = np.cumsum(np.array(hits)[order])
    recall = tp / n_gt
    precision = tp / np.arange(1, len(tp) + 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    return float(np.sum(np.diff(np.concatenate([[0.0], recall])) * precision))


def _stats(values: list[float], digits: int = 2) -> dict:
    if not values:
        return {"median": None, "p95": None}
    return {
        "median": round(float(np.median(values)), digits),
        "p95": round(float(np.percentile(values, 95)), digits),
    }


def pose_errors(est: tuple[float, float, float], gt: list[float], half: float) -> dict:
    ex, ey, eth = est
    gx, gy, gth = gt
    face_y = lambda y, th: y - half * math.sin(th)  # noqa: E731
    return {
        "lateral_cm": abs(ey - gy) * 100,
        "longitudinal_cm": abs(ex - gx) * 100,
        "yaw_deg": abs(math.degrees(wrap_angle(eth - gth))),
        "face_lateral_cm": abs(face_y(ey, eth) - face_y(gy, gth)) * 100,
    }


def naive_pose(
    det: Detection, intr: CameraIntrinsics, mount: CameraMount, k: float
) -> tuple[float, float, float]:
    """Baseline: bearing of the box centre, range from the box height, yaw = 0."""
    x0, y0, x1, y1 = det.bbox
    bearing = math.atan(-((x0 + x1) / 2 - intr.cx) / intr.fx)
    dist = k / max(y1 - y0, 1.0)
    return mount.x + dist * math.cos(bearing), dist * math.sin(bearing), 0.0


def summarise_pose(samples: list[dict]) -> dict:
    n = len(samples)
    found = [s for s in samples if s["pnp"] is not None]
    gated = [s for s in found if s["quality"] >= QUALITY_GATE]
    out = {"n": n, "detected": len(found), "detection_rate": round(len(found) / n, 4) if n else None}
    for method in ("pnp", "naive", "oracle"):
        pool = found
        out[{"pnp": "keypoints_pnp", "naive": "naive_baseline", "oracle": "gt_keypoints_pnp"}[method]] = {
            key: _stats([s[method][key] for s in pool])
            for key in ("lateral_cm", "longitudinal_cm", "yaw_deg", "face_lateral_cm")
        }
    # the robot's docking code accepts measurements above this quality
    out["fraction_quality_above_0.2"] = (
        round(sum(s["quality"] > 0.2 for s in found) / len(found), 4) if found else None
    )
    out["keypoints_pnp_quality_gated"] = {
        "min_quality": QUALITY_GATE,
        "kept_fraction_of_detected": round(len(gated) / len(found), 4) if found else None,
        **{
            key: _stats([s["pnp"][key] for s in gated])
            for key in ("lateral_cm", "longitudinal_cm", "yaw_deg", "face_lateral_cm")
        },
    }
    return out


def evaluate(split: Path, perception: Perception, baseline_k: dict) -> tuple[dict, list]:
    intr, records = load_split(split)
    scores = {c: [] for c in CLASSES}
    hits = {c: [] for c in CLASSES}
    n_gt = dict.fromkeys(CLASSES, 0)
    op = {c: [0, 0] for c in CLASSES}  # true / false positives at the operating point
    kp_err = {c: [] for c in LOAD_CLASSES}
    pose_samples: list[dict] = []
    ground_err = {c: {} for c in ("person", "forklift")}
    actor_recall = {c: {} for c in ACTORS}  # distance bin -> [found, total]
    gallery = []
    for r in records:
        img = cv2.imread(r["path"])
        objects = r["objects"]
        mount = CameraMount(x=r["mount"][0], height=r["mount"][1])
        dets = perception.detect(img, conf_threshold=0.02)
        for o in objects:
            if not is_ignored(o):
                n_gt[CLASSES[o["cls"]]] += 1
        matched = match(dets, objects)
        found: dict[int, Detection] = {}
        for d, status, o in matched:
            if status == "ignore":
                continue
            scores[d.cls].append(d.conf)
            hits[d.cls].append(status == "tp")
            if d.conf < OPERATING_CONF:
                continue
            op[d.cls][0 if status == "tp" else 1] += 1
            if o is None:
                continue
            found[id(o)] = d
            if d.cls in LOAD_CLASSES and "kp" in o:
                for (u, v), flag, pred in zip(o["kp"], o["kpv"], d.keypoints, strict=True):
                    if flag == 2:
                        kp_err[d.cls].append(math.hypot(pred[0] - u, pred[1] - v))
            elif d.cls in ground_err and o["bbox"][3] < intr.height - 1 and (key := actor_bin(o["dist"])):
                # feet / wheels inside the frame; the head or mast may be cut off
                xy = ground_position(d, intr, mount)
                if xy is not None:
                    ground_err[d.cls].setdefault(key, []).append(
                        math.hypot(xy[0] - o["pos"][0], xy[1] - o["pos"][1])
                    )
        for o in objects:
            name = CLASSES[o["cls"]]
            if name in ACTORS and not is_ignored(o) and (key := actor_bin(o["dist"])):
                tally = actor_recall[name].setdefault(key, [0, 0])
                tally[0] += id(o) in found
                tally[1] += 1
        for o in objects:
            name = CLASSES[o["cls"]]
            if name not in LOAD_CLASSES or is_ignored(o) or "kp" not in o or o["view_angle"] > MAX_VIEW_ANGLE:
                continue
            if sum(f == 2 for f in o["kpv"]) < MIN_VISIBLE_KP:
                continue
            half = abs(float(KEYPOINTS_3D[name][0, 0])) if name == "cart" else 0.6
            sample = {"cls": name, "dist": o["dist"], "view": r["view"], "pnp": None}
            d = found.get(id(o))
            if d is not None:
                pose, quality = estimate_load_pose(d, intr, mount)
                oracle_det = Detection(
                    name, 1.0, tuple(o["bbox"]), np.array(o["kp"]), (np.array(o["kpv"]) == 2).astype(float)
                )
                oracle, _ = estimate_load_pose(oracle_det, intr, mount)
                sample["pnp"] = pose_errors(pose.as_tuple(), o["pose"], half)
                sample["quality"] = quality
                sample["naive"] = pose_errors(naive_pose(d, intr, mount, baseline_k[name]), o["pose"], half)
                sample["oracle"] = pose_errors(oracle.as_tuple(), o["pose"], half)
            pose_samples.append(sample)
        if len(gallery) < 400:
            gallery.append((r, img, [d for d, _, _ in matched if d.conf >= OPERATING_CONF], intr, mount))

    ap = {c: average_precision(scores[c], hits[c], n_gt[c]) for c in CLASSES}
    result = {
        "images": len(records),
        "objects": n_gt,
        "AP50": {c: round(v, 4) for c, v in ap.items()},
        "mAP50": round(float(np.nanmean(list(ap.values()))), 4),
        "operating_point": {
            "conf": OPERATING_CONF,
            "precision": {c: round(op[c][0] / max(1, sum(op[c])), 4) for c in CLASSES},
            "recall": {c: round(op[c][0] / max(1, n_gt[c]), 4) for c in CLASSES},
        },
        "keypoint_error_px": {
            c: {
                "n": len(v),
                **_stats(v),
                "mean": round(float(np.mean(v)), 2) if v else None,
                "within_3px": round(float(np.mean(np.array(v) < 3)), 4) if v else None,
            }
            for c, v in kp_err.items()
        },
        "load_pose": {},
        "recall_by_distance": {
            c: {k: {"n": t, "recall": round(f / t, 4)} for k, (f, t) in sorted(v.items())}
            for c, v in actor_recall.items()
        },
        "ground_position_error_m": {
            c: {k: {"n": len(e), **_stats(e, 3)} for k, e in sorted(v.items())} for c, v in ground_err.items()
        },
    }
    for name in LOAD_CLASSES:
        mine = [s for s in pose_samples if s["cls"] == name]
        result["load_pose"][name] = {
            f"{lo:g}-{hi:g}m": summarise_pose([s for s in mine if lo <= s["dist"] < hi]) for lo, hi in BINS
        }
        if any(s["view"] == "approach" for s in mine):
            result["load_pose"][name]["approach_views_1-5m"] = summarise_pose(
                [s for s in mine if s["view"] == "approach" and 1 <= s["dist"] < 5]
            )
    return result, gallery


def latency(model_path: Path | None, gallery: list, n: int = 150) -> dict:
    out = {}
    images = [g[1] for g in gallery[:n]]
    for threads in (1, 4):
        p = Perception(model_path, threads=threads)
        for img in images[:10]:
            p.detect(img)
        full, net = [], []
        session = p._load()
        for img in images:
            t = time.perf_counter()
            p.detect(img)
            full.append((time.perf_counter() - t) * 1000)
            x = p.preprocess(img)[0]
            t = time.perf_counter()
            session.run(None, {session.get_inputs()[0].name: x})
            net.append((time.perf_counter() - t) * 1000)
        out[f"{threads}_threads"] = {"detect_ms": _stats(full), "onnx_only_ms": _stats(net)}
    pose_ms = []
    for _, _, dets, intr, mount in gallery:
        for d in dets:
            if d.cls in LOAD_CLASSES:
                t = time.perf_counter()
                estimate_load_pose(d, intr, mount)
                pose_ms.append((time.perf_counter() - t) * 1000)
    out["load_pose_ms"] = _stats(pose_ms[:300])
    return out


def render_timing(n: int = 200) -> dict:
    sys.path.insert(0, str(ROOT / "scripts"))
    from gen_vision_dataset import RealisticEpisode

    from openfleet.vision.render import Renderer

    cv2.setNumThreads(1)
    episode, renderer = RealisticEpisode(99), Renderer()
    episode.frame(renderer)
    times = []
    for _ in range(n):
        t = time.perf_counter()
        episode.frame(renderer)
        times.append((time.perf_counter() - t) * 1000)
    return {
        "frames": n,
        "ms_per_frame_with_ground_truth": _stats(times),
        "mean_ms": round(float(np.mean(times)), 2),
    }


# ---------------------------------------------------------------- figures
def sample_grid(galleries: list[list], path: Path) -> None:
    """Frames with predicted boxes, keypoints and estimated load poses."""
    tiles = []
    for gallery, count in galleries:

        def score(item):
            dets = item[2]
            return len({d.cls for d in dets}) + 2 * any(
                d.cls in LOAD_CLASSES and d.bbox[2] - d.bbox[0] > 40 for d in dets
            )

        # a deterministic, varied selection: best-populated frame of consecutive chunks
        chunk = max(1, len(gallery) // count)
        for i in range(count):
            part = gallery[i * chunk : (i + 1) * chunk]
            if not part:
                continue
            _, img, dets, intr, mount = max(part, key=score)
            poses = {}
            for k, d in enumerate(dets):
                if d.cls in LOAD_CLASSES and d.bbox[2] - d.bbox[0] > 30:
                    pose, quality = estimate_load_pose(d, intr, mount)
                    if quality > 0.2:
                        poses[k] = (pose, quality)
            tiles.append(draw_detections(img, dets, poses, intr, mount, scale=2))
    cols = 3
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)]
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


def pose_plot(result: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid, surface = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    series = (
        ("keypoints_pnp", "keypoints + PnP", "#2a78d6"),
        ("naive_baseline", "naive box baseline", "#eb6834"),
    )
    metrics = (
        ("lateral_cm", "lateral error (cm)"),
        ("longitudinal_cm", "longitudinal error (cm)"),
        ("yaw_deg", "yaw error (deg)"),
    )
    labels = [f"{lo:g}-{hi:g} m" for lo, hi in BINS]
    fig, axes = plt.subplots(
        len(metrics), len(LOAD_CLASSES), figsize=(9, 8.4), facecolor=surface, sharex=True
    )
    x = np.arange(len(BINS))
    for col, name in enumerate(LOAD_CLASSES):
        bins = [result["load_pose"][name][f"{lo:g}-{hi:g}m"] for lo, hi in BINS]
        for row, (key, title) in enumerate(metrics):
            ax = axes[row][col]
            ax.set_facecolor(surface)
            for i, (method, label, color) in enumerate(series):
                med = np.array([b[method][key]["median"] or 0 for b in bins])
                p95 = np.array([b[method][key]["p95"] or 0 for b in bins])
                pos = x + (i - 0.5) * 0.34
                ax.bar(pos, med, 0.30, color=color, label=f"{label}: median", zorder=2)
                ax.vlines(pos, med, p95, color=color, linewidth=2, zorder=2)
                ax.plot(
                    pos,
                    p95,
                    "_",
                    color=color,
                    markersize=11,
                    markeredgewidth=2,
                    label=f"{label}: p95",
                    zorder=3,
                )
                for px, m in zip(pos, med, strict=True):
                    ax.annotate(
                        f"{m:.1f}",
                        (px, m),
                        xytext=(-9, 2),
                        textcoords="offset points",
                        ha="center",
                        fontsize=7,
                        color=ink,
                    )
            ax.set_title(f"{name}: {title}", fontsize=10, color=ink, loc="left")
            ax.set_xticks(x, [f"{lab}\nn={b['detected']}" for lab, b in zip(labels, bins, strict=True)])
            ax.tick_params(colors=muted, labelsize=8, length=0)
            ax.grid(axis="y", color=grid, linewidth=0.8, zorder=0)
            ax.set_ylim(bottom=0)
            for spine in ax.spines.values():
                spine.set_visible(False)
    handles, names = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=2, frameon=False, fontsize=9, labelcolor=ink)
    fig.suptitle(
        "Load centre pose error by camera-to-load distance (realistic test set)", fontsize=11, color=ink
    )
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    fig.savefig(path, dpi=130, facecolor=surface)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "vision")
    ap.add_argument("--model", type=Path, default=ROOT / "models" / "vision" / "detector.onnx")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "vision_eval.json")
    ap.add_argument("--img", type=Path, default=ROOT / "docs" / "img")
    args = ap.parse_args()
    perception = Perception(args.model, threads=4)
    perception._load()
    k = perception.meta["naive_baseline_k_m_px"]
    result = {
        "model": {
            "file": args.model.name,
            "size_mb": round(args.model.stat().st_size / 1e6, 2),
            "training": perception.meta.get("training"),
        },
        "protocol": {
            "AP": "IoU 0.5, all-point interpolation; objects with visibility < 0.2 or side < 4 px are ignored",
            "load_pose": f"detections with conf >= {OPERATING_CONF} matched to loads whose entry face is within "
            f"{math.degrees(MAX_VIEW_ANGLE):.0f} deg and with >= {MIN_VISIBLE_KP} visible keypoints; bins on horizontal "
            "camera-to-load-centre distance; errors in the robot frame",
            "camera": "nominal mount assumed by the estimator; rendered frames carry random pitch/roll/height jitter",
            "naive_baseline": "bearing of box centre, range = k / box height with k fitted on training labels, yaw = 0",
        },
    }
    galleries = {}
    for name in ("test_realistic", "test_clutter"):
        result[name], galleries[name] = evaluate(args.data / name, perception, k)
        print(f"{name}: mAP50 {result[name]['mAP50']}  AP {result[name]['AP50']}", flush=True)
    result["latency"] = latency(args.model, galleries["test_realistic"])
    result["renderer"] = render_timing()
    result["machine"] = {
        "cpu": next(
            (
                ln.split(":", 1)[1].strip()
                for ln in Path("/proc/cpuinfo").read_text().splitlines()
                if ln.startswith("model name")
            ),
            platform.processor(),
        ),
        "logical_cpus": os.cpu_count(),
        "load_average_during_eval": [round(v, 1) for v in os.getloadavg()],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    sample_grid(
        [(galleries["test_realistic"], 9), (galleries["test_clutter"], 3)], args.img / "vision_samples.jpg"
    )
    pose_plot(result["test_realistic"], args.img / "vision_pose_error.png")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
