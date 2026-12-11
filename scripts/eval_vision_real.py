#!/usr/bin/env python
"""Zero-shot evaluation of the synthetic-trained vision detector on real warehouse images.

Evaluates `models/vision/detector.onnx` on the public-domain (CC0 1.0) LOCO
(Logistics Objects in Context) dataset for the two classes shared with
OpenFleetAGV (`pallet`, `forklift`).

Writes `results/vision_real_eval.json` and `docs/img/vision_real_samples.jpg`.

    uv run python scripts/eval_vision_real.py --download
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from openfleet.vision.camera import CLASS_COLORS
from openfleet.vision.camera_model import CLASSES, DEFAULT_INTRINSICS
from openfleet.vision.perception import Detection, Perception

ROOT = Path(__file__).resolve().parents[1]
LOCO_ZIP_URL = "https://go.mytum.de/239870"
LOCO_JSON_URL = "https://raw.githubusercontent.com/tum-fml/loco/master/rgb/loco-all-v1.json"

SHARED_CLASSES = ("pallet", "forklift")
OPERATING_CONF = 0.35
LOW_CONF = 0.10
INPUT_W = DEFAULT_INTRINSICS.width
INPUT_H = DEFAULT_INTRINSICS.height


def download_loco(dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    ann_path = dest / "loco-all-v1.json"
    if not ann_path.is_file():
        print(f"Downloading LOCO annotations -> {ann_path}", flush=True)
        urllib.request.urlretrieve(LOCO_JSON_URL, ann_path)
    dataset_dir = dest / "dataset"
    if not dataset_dir.is_dir():
        zip_path = dest / "dataset.zip"
        print(f"Downloading LOCO images (~733 MB) -> {zip_path}", flush=True)
        urllib.request.urlretrieve(LOCO_ZIP_URL, zip_path)
        print(f"Extracting {zip_path} ...", flush=True)
        with zipfile.ZipFile(zip_path) as zf:
            zf.extractall(dest)
        zip_path.unlink()


def iou_and_ioa(
    det: tuple[float, float, float, float], gt: tuple[float, float, float, float]
) -> tuple[float, float]:
    ix = max(0.0, min(det[2], gt[2]) - max(det[0], gt[0]))
    iy = max(0.0, min(det[3], gt[3]) - max(det[1], gt[1]))
    inter = ix * iy
    area_d = max(0.0, (det[2] - det[0]) * (det[3] - det[1]))
    area_g = max(0.0, (gt[2] - gt[0]) * (gt[3] - gt[1]))
    union = area_d + area_g - inter
    return inter / max(union, 1e-9), inter / max(area_d, 1e-9)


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


def _is_ignored(cls_name: str, box_320: tuple[float, float, float, float], mode: str) -> bool:
    w = box_320[2] - box_320[0]
    h = box_320[3] - box_320[1]
    if min(w, h) < 4.0:
        return True
    if mode == "all":
        return False
    if mode == "near_floor":
        if cls_name == "pallet":
            # Near floor-level pallets comparable to robot docking range (1-5 m)
            return w < 28.0 or h < 8.0 or (box_320[3] / INPUT_H) < 0.55
        if cls_name == "forklift":
            return h < 40.0 or w < 16.0
    return False


def _center_crop_4_3(img: np.ndarray) -> tuple[np.ndarray, int, int]:
    """Center-crop a wider-than-4:3 image to 4:3; returns (crop, x_offset, y_offset)."""
    h, w = img.shape[:2]
    target_w = round(h * 4 / 3)
    if target_w < w:
        x0 = (w - target_w) // 2
        return img[:, x0 : x0 + target_w], x0, 0
    return img, 0, 0


def _scale_box(
    bbox_xywh: list[float], img_w: int, img_h: int, x_off: int = 0, y_off: int = 0
) -> tuple[float, float, float, float] | None:
    x0 = max(0.0, bbox_xywh[0] - x_off)
    y0 = max(0.0, bbox_xywh[1] - y_off)
    x1 = min(float(img_w), bbox_xywh[0] + bbox_xywh[2] - x_off)
    y1 = min(float(img_h), bbox_xywh[1] + bbox_xywh[3] - y_off)
    if x1 <= x0 or y1 <= y0:
        return None
    sx, sy = INPUT_W / img_w, INPUT_H / img_h
    return (x0 * sx, y0 * sy, x1 * sx, y1 * sy)


def _match_class(
    dets: list[Detection],
    gt_boxes: list[tuple[tuple[float, float, float, float], bool]],
    cls_name: str,
    iou_thresh: float = 0.5,
) -> list[tuple[Detection, str]]:
    """Greedy IoU matching for a single class; each detection is 'tp', 'fp', or 'ignore'."""
    used: set[int] = set()
    out: list[tuple[Detection, str]] = []
    cls_dets = sorted((d for d in dets if d.cls == cls_name), key=lambda d: -d.conf)
    for d in cls_dets:
        best_i, best_iou = None, iou_thresh
        for i, (gbox, ignored) in enumerate(gt_boxes):
            if ignored or i in used:
                continue
            v = iou_and_ioa(d.bbox, gbox)[0]
            if v >= best_iou:
                best_i, best_iou = i, v
        if best_i is not None:
            used.add(best_i)
            out.append((d, "tp"))
            continue
        if any(ignored and max(iou_and_ioa(d.bbox, gbox)) >= iou_thresh for gbox, ignored in gt_boxes):
            out.append((d, "ignore"))
        else:
            out.append((d, "fp"))
    return out


class _Accumulator:
    def __init__(self, mode: str) -> None:
        self.mode = mode
        self.images = 0
        self.n_gt = dict.fromkeys(SHARED_CLASSES, 0)
        self.n_ignored = dict.fromkeys(SHARED_CLASSES, 0)
        self.scores: dict[str, list[float]] = {c: [] for c in SHARED_CLASSES}
        self.hits: dict[str, list[bool]] = {c: [] for c in SHARED_CLASSES}
        self.op: dict[str, list[int]] = {c: [0, 0] for c in SHARED_CLASSES}
        self.low: dict[str, list[int]] = {c: [0, 0] for c in SHARED_CLASSES}

    def update(
        self, dets_320: list[Detection], gts_by_cls: dict[str, list[tuple[float, float, float, float]]]
    ) -> None:
        self.images += 1
        for c in SHARED_CLASSES:
            tagged = [(b, _is_ignored(c, b, self.mode)) for b in gts_by_cls.get(c, ())]
            for _, ign in tagged:
                if ign:
                    self.n_ignored[c] += 1
                else:
                    self.n_gt[c] += 1
            for d, status in _match_class(dets_320, tagged, c):
                if status == "ignore":
                    continue
                is_tp = status == "tp"
                self.scores[c].append(d.conf)
                self.hits[c].append(is_tp)
                if d.conf >= OPERATING_CONF:
                    self.op[c][0 if is_tp else 1] += 1
                if d.conf >= LOW_CONF:
                    self.low[c][0 if is_tp else 1] += 1

    def summarise(self) -> dict:
        ap = {c: average_precision(self.scores[c], self.hits[c], self.n_gt[c]) for c in SHARED_CLASSES}
        return {
            "images": self.images,
            "objects": self.n_gt,
            "ignored_objects": self.n_ignored,
            "AP50": {c: round(v, 4) for c, v in ap.items()},
            "mAP50_shared": round(float(np.nanmean(list(ap.values()))), 4),
            "operating_point": {
                "conf": OPERATING_CONF,
                "tp": {c: self.op[c][0] for c in SHARED_CLASSES},
                "fp": {c: self.op[c][1] for c in SHARED_CLASSES},
                "precision": {c: round(self.op[c][0] / max(1, sum(self.op[c])), 4) for c in SHARED_CLASSES},
                "recall": {c: round(self.op[c][0] / max(1, self.n_gt[c]), 4) for c in SHARED_CLASSES},
            },
            "low_conf_point": {
                "conf": LOW_CONF,
                "precision": {c: round(self.low[c][0] / max(1, sum(self.low[c])), 4) for c in SHARED_CLASSES},
                "recall": {c: round(self.low[c][0] / max(1, self.n_gt[c]), 4) for c in SHARED_CLASSES},
            },
        }


def _draw_tile(
    img_bgr: np.ndarray,
    dets_320: list[Detection],
    gt_boxes_320: dict[str, list[tuple[float, float, float, float]]],
    tag: str,
) -> np.ndarray:
    canvas = cv2.resize(img_bgr, (INPUT_W * 2, INPUT_H * 2), interpolation=cv2.INTER_AREA)
    # Draw ground truth (thin white boxes, near_floor only for pallet to keep tile readable)
    for cls_name in SHARED_CLASSES:
        for b in gt_boxes_320.get(cls_name, ()):
            if _is_ignored(cls_name, b, "near_floor"):
                continue
            p0 = (int(round(b[0] * 2)), int(round(b[1] * 2)))
            p1 = (int(round(b[2] * 2)), int(round(b[3] * 2)))
            cv2.rectangle(canvas, p0, p1, (240, 240, 240), 1, cv2.LINE_AA)
            cv2.putText(
                canvas,
                f"GT:{cls_name}",
                (p0[0] + 2, max(12, p0[1] - 3)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (240, 240, 240),
                1,
                cv2.LINE_AA,
            )
    # Draw predictions (colored boxes)
    for d in dets_320:
        if d.conf < OPERATING_CONF:
            continue
        color = CLASS_COLORS[d.cls]
        p0 = (int(round(d.bbox[0] * 2)), int(round(d.bbox[1] * 2)))
        p1 = (int(round(d.bbox[2] * 2)), int(round(d.bbox[3] * 2)))
        cv2.rectangle(canvas, p0, p1, color, 2, cv2.LINE_AA)
        label = f"{d.cls} {d.conf:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
        y_top = max(th + 4, p0[1])
        cv2.rectangle(canvas, (p0[0], y_top - th - 4), (p0[0] + tw + 4, y_top), (15, 15, 15), -1)
        cv2.putText(
            canvas, label, (p0[0] + 2, y_top - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA
        )
        if d.keypoints is not None and d.kp_conf is not None:
            for (u, v), kc in zip(d.keypoints, d.kp_conf, strict=True):
                if kc >= 0.2:
                    cv2.circle(canvas, (int(round(u * 2)), int(round(v * 2))), 3, color, -1, cv2.LINE_AA)
    # Banner in top-left
    cv2.rectangle(canvas, (0, 0), (len(tag) * 7 + 12, 20), (15, 15, 15), -1)
    cv2.putText(canvas, tag, (6, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (235, 235, 235), 1, cv2.LINE_AA)
    return canvas


def evaluate_loco(
    loco_dir: Path,
    perception: Perception,
    crop_4_3: bool = False,
    limit: int | None = None,
) -> tuple[dict, list[tuple[str, str, int, np.ndarray, list[Detection], dict]]]:
    data = json.loads((loco_dir / "loco-all-v1.json").read_text())
    cats = {c["id"]: c["name"] for c in data["categories"]}
    anns_by_img: dict[int, list[dict]] = defaultdict(list)
    for a in data["annotations"]:
        anns_by_img[a["image_id"]].append(a)

    acc_all = _Accumulator("all")
    acc_near = _Accumulator("near_floor")
    acc_43_all = _Accumulator("all")
    acc_43_near = _Accumulator("near_floor")
    pred_counts = Counter()
    confusion: dict[str, Counter] = defaultdict(Counter)
    subset_acc: dict[str, _Accumulator] = defaultdict(lambda: _Accumulator("near_floor"))

    # Collect candidates per subset for an honest 3x3 visual sample grid (hits, mixed, misses/FPs)
    hits_pool: dict[str, list[tuple]] = defaultdict(list)
    mixed_pool: dict[str, list[tuple]] = defaultdict(list)
    fail_pool: dict[str, list[tuple]] = defaultdict(list)

    images = data["images"][:limit] if limit else data["images"]
    for idx, im in enumerate(images):
        rel = im["path"].lstrip("/")
        img_path = loco_dir / rel
        if not img_path.is_file():
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        orig_h, orig_w = img.shape[:2]
        native_43 = abs(orig_w / orig_h - 4 / 3) < 0.02
        subset = rel.split("/")[1] if "/" in rel else "unknown"

        if crop_4_3:
            img_in, x_off, y_off = _center_crop_4_3(img)
        else:
            img_in, x_off, y_off = img, 0, 0
        in_h, in_w = img_in.shape[:2]

        # Run detector on a 320x240 frame so boxes are already in 320x240 coordinates
        img_320 = cv2.resize(img_in, (INPUT_W, INPUT_H), interpolation=cv2.INTER_AREA)
        dets = perception.detect(img_320, conf_threshold=0.02)

        gts_by_cls: dict[str, list[tuple[float, float, float, float]]] = defaultdict(list)
        all_gts: list[tuple[str, tuple[float, float, float, float]]] = []
        for a in anns_by_img[im["id"]]:
            cname = cats[a["category_id"]]
            b320 = _scale_box(a["bbox"], in_w, in_h, x_off, y_off)
            if b320 is None:
                continue
            all_gts.append((cname, b320))
            if cname in SHARED_CLASSES:
                gts_by_cls[cname].append(b320)

        acc_all.update(dets, gts_by_cls)
        acc_near.update(dets, gts_by_cls)
        subset_acc[subset].update(dets, gts_by_cls)
        if native_43:
            acc_43_all.update(dets, gts_by_cls)
            acc_43_near.update(dets, gts_by_cls)

        op_dets = [d for d in dets if d.conf >= OPERATING_CONF]
        for d in op_dets:
            pred_counts[d.cls] += 1
            best_cls, best_iou = "background", 0.3
            for cname, gbox in all_gts:
                v = iou_and_ioa(d.bbox, gbox)[0]
                if v >= best_iou:
                    best_cls, best_iou = cname, v
            confusion[d.cls][best_cls] += 1

        # Track gallery candidates (only on full run, deterministic spacing)
        if not crop_4_3:
            near_pallets = [b for b in gts_by_cls["pallet"] if not _is_ignored("pallet", b, "near_floor")]
            near_forks = [b for b in gts_by_cls["forklift"] if not _is_ignored("forklift", b, "near_floor")]
            if near_pallets or near_forks:
                tp_p = sum(
                    1
                    for d, st in _match_class(op_dets, [(b, False) for b in near_pallets], "pallet")
                    if st == "tp"
                )
                tp_f = sum(
                    1
                    for d, st in _match_class(op_dets, [(b, False) for b in near_forks], "forklift")
                    if st == "tp"
                )
                n_near = len(near_pallets) + len(near_forks)
                n_tp = tp_p + tp_f
                n_fp = sum(1 for d in op_dets if d.cls in SHARED_CLASSES) - n_tp
                item = (subset, rel, idx, img_in, op_dets, dict(gts_by_cls))
                if n_tp >= 1 and n_fp == 0 and len(hits_pool[subset]) < 20:
                    hits_pool[subset].append((tp_f * 3 + tp_p, item))
                elif n_tp >= 1 and (n_tp < n_near or n_fp > 0) and len(mixed_pool[subset]) < 20:
                    mixed_pool[subset].append((n_tp + n_near, item))
                elif (
                    n_tp == 0 and (n_near >= 1 and (n_fp >= 1 or near_forks)) and len(fail_pool[subset]) < 20
                ):
                    fail_pool[subset].append((len(near_forks) * 2 + n_near + n_fp, item))

        if (idx + 1) % 1000 == 0:
            print(f"  processed {idx + 1}/{len(images)} images...", flush=True)

    summary = {
        "all": acc_all.summarise(),
        "near_floor": acc_near.summarise(),
        "native_4_3_all": acc_43_all.summarise(),
        "native_4_3_near_floor": acc_43_near.summarise(),
        "by_subset_near_floor": {s: a.summarise() for s, a in sorted(subset_acc.items())},
        "predictions_at_operating_conf": {c: pred_counts[c] for c in CLASSES},
        "prediction_overlap_with_loco_gt_iou03": {
            c: dict(confusion[c].most_common()) for c in CLASSES if confusion[c]
        },
    }

    # Select 3 hits, 3 mixed, 3 failures across distinct subsets where possible
    def _pick(pool_by_subset: dict[str, list[tuple]], k: int, label: str) -> list[tuple]:
        picked: list[tuple] = []
        # One best item per subset first, preferring subsets with highest score
        best_per_subset = [
            max(items, key=lambda t: (t[0], -t[1][2])) for items in pool_by_subset.values() if items
        ]
        for _, item in sorted(best_per_subset, key=lambda t: (-t[0], t[1][0])):
            if len(picked) >= k:
                break
            picked.append((label, *item))
        if len(picked) < k:
            flat = [entry for items in pool_by_subset.values() for entry in items]
            for _, item in sorted(flat, key=lambda t: (-t[0], t[1][2])):
                if len(picked) >= k:
                    break
                if all(p[2] != item[1] for p in picked):
                    picked.append((label, *item))
        return picked

    gallery = _pick(hits_pool, 3, "hit") + _pick(mixed_pool, 3, "mixed") + _pick(fail_pool, 3, "miss/fp")
    return summary, gallery


def save_sample_grid(gallery: list[tuple], out_path: Path) -> None:
    if not gallery:
        return
    tiles = [
        _draw_tile(img, dets, gts, f"{kind} ({subset})")
        for kind, subset, _rel, _idx, img, dets, gts in gallery
    ]
    cols = 3
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "loco")
    ap.add_argument("--model", type=Path, default=ROOT / "models" / "vision" / "detector.onnx")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "vision_real_eval.json")
    ap.add_argument("--img", type=Path, default=ROOT / "docs" / "img" / "vision_real_samples.jpg")
    ap.add_argument(
        "--download", action="store_true", help="Download LOCO dataset (CC0 1.0, ~733 MB) if missing."
    )
    ap.add_argument("--limit", type=int, default=None, help="Optional cap on images for a quick smoke check.")
    args = ap.parse_args()

    if args.download:
        download_loco(args.data)
    if not (args.data / "loco-all-v1.json").is_file() or not (args.data / "dataset").is_dir():
        print(
            f"LOCO dataset not found in {args.data}. Run with --download to fetch it (~733 MB, CC0 1.0).",
            file=sys.stderr,
        )
        raise SystemExit(2)

    perception = Perception(args.model, threads=4)
    perception._load()

    print("Evaluating zero-shot on LOCO (direct resize to 320x240)...", flush=True)
    direct, gallery = evaluate_loco(args.data, perception, crop_4_3=False, limit=args.limit)
    print(
        f"  all:        AP50 {direct['all']['AP50']}  mAP50 {direct['all']['mAP50_shared']}",
        flush=True,
    )
    print(
        f"  near_floor: AP50 {direct['near_floor']['AP50']}  mAP50 {direct['near_floor']['mAP50_shared']}",
        flush=True,
    )

    print("Evaluating zero-shot on LOCO (center-cropped 4:3 -> 320x240)...", flush=True)
    cropped, _ = evaluate_loco(args.data, perception, crop_4_3=True, limit=args.limit)
    print(
        f"  all (4:3):        AP50 {cropped['all']['AP50']}  mAP50 {cropped['all']['mAP50_shared']}",
        flush=True,
    )
    print(
        f"  near_floor (4:3): AP50 {cropped['near_floor']['AP50']}  mAP50 {cropped['near_floor']['mAP50_shared']}",
        flush=True,
    )

    result = {
        "dataset": {
            "name": "LOCO (Logistics Objects in Context) v1",
            "license": "CC0-1.0",
            "source": "https://github.com/tum-fml/loco",
            "shared_classes": list(SHARED_CLASSES),
            "note": "Zero-shot evaluation of the synthetic-trained model with no real-image fine-tuning.",
        },
        "model": {
            "file": args.model.name,
            "size_mb": round(args.model.stat().st_size / 1e6, 2),
            "training": perception.meta.get("training"),
        },
        "protocol": {
            "AP": "IoU 0.5, all-point interpolation, matching scripts/eval_vision.py.",
            "all": "All LOCO images; GT boxes with min(w, h) < 4 px at 320x240 are ignored.",
            "near_floor": (
                "Same images; only floor-level near pallets (w >= 28 px, h >= 8 px, bottom_y/H >= 0.55) "
                "and near forklifts (h >= 40 px, w >= 16 px) are scored; smaller or high-rack boxes are ignored."
            ),
            "operating_conf": OPERATING_CONF,
            "low_conf": LOW_CONF,
        },
        "direct_resize": direct,
        "center_crop_4_3": {
            "all": cropped["all"],
            "near_floor": cropped["near_floor"],
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    save_sample_grid(gallery, args.img)
    print(f"wrote {args.out} and {args.img}")


if __name__ == "__main__":
    main()
