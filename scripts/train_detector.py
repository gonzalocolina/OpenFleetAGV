#!/usr/bin/env python
"""Train the detector on data/vision and export it to models/vision/detector.onnx.

uv run --group train python scripts/train_detector.py --minutes 45 --threads 4

With `--device auto` (the default) training runs on the GPU when PyTorch sees one. If the
current interpreter only has a CPU build of PyTorch (the `uv` environment), the script
re-runs itself with a GPU-enabled one: `$OPENFLEET_GPU_PYTHON`, or `.venv-rocm/bin/python`
(see docs/benchmarks.md). On the GPU it trains in mixed precision (fp16) unless `--amp off`.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

# idle OpenMP threads must sleep, not spin: the machine is usually shared
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from openfleet.vision.camera_model import (
    CLASSES,
    KEYPOINT_FLIP,
    KEYPOINT_NAMES,
    KEYPOINTS_3D,
    LOAD_CLASSES,
)
from openfleet.vision.model import Detector, ExportWrapper, detection_loss
from openfleet.vision.perception import IMAGENET_MEAN, IMAGENET_STD
from openfleet.vision.targets import MIN_VISIBILITY, OUTPUT_CHANNELS, STRIDE, encode

ROOT = Path(__file__).resolve().parents[1]


def load_split(path: Path) -> tuple[dict, list[dict]]:
    data = json.loads((path / "labels.json").read_text())
    for r in data["images"]:
        r["path"] = str(path / r["file"])
    return data["meta"], data["images"]


# ---------------------------------------------------------------- augmentation
def augment(
    img: np.ndarray, objects: list[dict], rng: np.random.Generator, size: tuple[int, int]
) -> tuple[np.ndarray, list[dict]]:
    """Flip, scale, random crop to `size` (width, height) and photometric jitter."""
    ih, iw = img.shape[:2]
    w, h = size
    flip = rng.random() < 0.5
    s = float(math.exp(rng.uniform(math.log(0.75), math.log(1.3)))) if rng.random() < 0.7 else 1.0
    # crop window position inside the scaled image (a little beyond it, to simulate truncation)
    tx = -float(rng.uniform(min(0.0, s * iw - w) - 0.05 * w, max(0.0, s * iw - w) + 0.05 * w))
    ty = -float(rng.uniform(min(0.0, s * ih - h) - 0.03 * h, max(0.0, s * ih - h) + 0.03 * h))
    m = np.array([[-s if flip else s, 0, (iw - 1) * s + tx if flip else tx], [0, s, ty]], np.float32)
    img = cv2.warpAffine(
        img, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=tuple(int(v) for v in rng.integers(0, 200, 3))
    )

    out = []
    for o in objects:
        x0, y0, x1, y1 = o["bbox"]
        xs = sorted(
            (m[0, 0] * x0 + m[0, 2] + (1 if flip else 0), m[0, 0] * x1 + m[0, 2] + (1 if flip else 0))
        )
        ys = (s * y0 + ty, s * y1 + ty)
        cx0, cx1 = max(0.0, xs[0]), min(float(w), xs[1])
        cy0, cy1 = max(0.0, ys[0]), min(float(h), ys[1])
        if cx1 - cx0 < 1 or cy1 - cy0 < 1:
            continue
        kept = (cx1 - cx0) * (cy1 - cy0) / max(1e-6, (xs[1] - xs[0]) * (ys[1] - ys[0]))
        new = {"cls": o["cls"], "bbox": [cx0, cy0, cx1, cy1], "vis": o["vis"] * kept}
        if "kp" in o:
            kp = np.asarray(o["kp"], np.float32) @ m[:, :2].T + m[:, 2]
            kpv = np.array(o["kpv"])
            kpv[(kp[:, 0] < -0.5) | (kp[:, 0] >= w - 0.5) | (kp[:, 1] < -0.5) | (kp[:, 1] >= h - 0.5)] = 0
            if flip:
                perm = list(KEYPOINT_FLIP[CLASSES[o["cls"]]])
                kp, kpv = kp[perm], kpv[perm]
            new["kp"], new["kpv"] = kp, kpv.tolist()
        out.append(new)

    # photometric (stronger colour/contrast jitter reduces overfitting to synthetic textures)
    img = img.astype(np.float32)
    img *= (
        rng.uniform(0.65, 1.35, 3).astype(np.float32) if rng.random() < 0.6 else float(rng.uniform(0.6, 1.4))
    )
    img += float(rng.uniform(-28, 28))
    if rng.random() < 0.45:
        gray = img.mean(2, keepdims=True)
        sat = 0.0 if rng.random() < 0.12 else float(rng.uniform(0.2, 1.6))
        img = gray + (img - gray) * sat
    if rng.random() < 0.25:
        img += rng.standard_normal((h, w, 1), dtype=np.float32) * float(rng.uniform(1, 10))
    img = np.clip(img, 0, 255).astype(np.uint8)
    if rng.random() < 0.25:
        img = cv2.GaussianBlur(img, (3, 3), float(rng.uniform(0.3, 1.4)))
    return img, out


class VisionDataset(Dataset):
    def __init__(self, records: list[dict], train: bool, crop: tuple[int, int] = (256, 192)) -> None:
        self.records = records
        self.train = train
        self.crop = crop

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, i: int):
        r = self.records[i]
        img = cv2.imread(r["path"])
        objects = r["objects"]
        if self.train:
            img, objects = augment(
                img, objects, np.random.default_rng(int(torch.randint(1 << 31, (1,)))), self.crop
            )
        targets = encode(objects, img.shape[1], img.shape[0])
        x = (img[..., ::-1].astype(np.float32) / 255.0 - np.array(IMAGENET_MEAN, np.float32)) / np.array(
            IMAGENET_STD, np.float32
        )
        return x.transpose(2, 0, 1).copy(), targets


def _to(obj, dev):
    """Move a (nested) batch of tensors to the training device."""
    if isinstance(obj, torch.Tensor):
        return obj.to(dev, non_blocking=True)
    if isinstance(obj, dict):
        return {k: _to(v, dev) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return type(obj)(_to(v, dev) for v in obj)
    return obj


def _gpu_python() -> str | None:
    """Another interpreter whose PyTorch sees a GPU, or None."""
    candidates = [os.environ.get("OPENFLEET_GPU_PYTHON", ""), str(ROOT / ".venv-rocm" / "bin" / "python")]
    for exe in filter(None, candidates):
        path = Path(exe)
        if not path.is_file() or path.absolute() == Path(sys.executable).absolute():
            continue
        probe = "import sys, torch; sys.exit(0 if torch.cuda.is_available() else 1)"
        try:
            if subprocess.run([exe, "-c", probe], capture_output=True, timeout=120).returncode == 0:
                return exe
        except (OSError, subprocess.TimeoutExpired):
            continue
    return None


def _worker_init(_):
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


# ---------------------------------------------------------------- export
def baseline_calibration(records: list[dict]) -> dict:
    """Constant k of the naive range estimate distance = k / box_height (px), per load class."""
    out = {}
    for name in LOAD_CLASSES:
        c = CLASSES.index(name)
        ks = [
            o["dist"] * (o["bbox"][3] - o["bbox"][1])
            for r in records
            for o in r["objects"]
            if o["cls"] == c and o["vis"] >= 0.5 and o["trunc"] < 0.05 and 1.0 <= o["dist"] <= 5.0
        ]
        out[name] = float(np.median(ks))
    return out


def export(model: Detector, out_dir: Path, meta: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    wrapper = ExportWrapper(model).eval().to(memory_format=torch.contiguous_format)
    intr = meta["intrinsics"]
    path = out_dir / "detector.onnx"
    torch.onnx.export(
        wrapper,
        (torch.zeros(1, 3, intr["height"], intr["width"]),),
        str(path),
        input_names=["image"],
        output_names=list(OUTPUT_CHANNELS),
        opset_version=18,
        dynamo=True,
        external_data=False,
    )
    (out_dir / "detector.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"exported {path} ({path.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "vision")
    ap.add_argument("--out", type=Path, default=ROOT / "models" / "vision")
    ap.add_argument("--minutes", type=float, default=45.0, help="wall-clock training budget")
    ap.add_argument("--epochs", type=float, default=40.0, help="upper bound")
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument(
        "--crop",
        type=int,
        nargs=2,
        default=(256, 192),
        metavar=("W", "H"),
        help="training crop (multiples of 32); inference runs on the full frame",
    )
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument(
        "--backbone-lr-scale",
        type=float,
        default=0.15,
        help="LR multiplier for the ImageNet-pretrained backbone (lower preserves real-image features)",
    )
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--resume", action="store_true", help="start from the weights of the last checkpoint")
    ap.add_argument("--export-only", action="store_true", help="export the last checkpoint")
    ap.add_argument(
        "--device",
        default="auto",
        help="auto | cpu | cuda. 'cuda' also covers AMD GPUs with a ROCm build of PyTorch (see docs/benchmarks.md). "
        "'auto' switches to $OPENFLEET_GPU_PYTHON or .venv-rocm when this interpreter has no GPU",
    )
    ap.add_argument(
        "--amp",
        choices=("auto", "on", "off"),
        default="auto",
        help="mixed precision (fp16 autocast + gradient scaling); auto = on for GPU training",
    )
    args = ap.parse_args()
    if args.device == "auto" and not args.export_only and not torch.cuda.is_available():
        exe = _gpu_python()
        if exe:
            print(f"no GPU in this PyTorch; re-running with {exe}", flush=True)
            os.execv(exe, [exe, str(Path(__file__).resolve()), *sys.argv[1:]])
    dev = torch.device("cuda" if args.device in ("auto", "cuda") and torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda" and args.amp != "off"
    print(
        f"training on {dev}"
        + (
            f" ({torch.cuda.get_device_name(0)}, {'fp16 mixed precision' if amp else 'fp32'})"
            if dev.type == "cuda"
            else ""
        ),
        flush=True,
    )
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)

    meta_a, real = load_split(args.data / "train_realistic")
    _, clutter = load_split(args.data / "train_clutter")
    _, val = load_split(args.data / "val")
    records = real + clutter
    ckpt = args.data / "checkpoint.pt"
    info_path = args.data / "train_log.json"

    model = Detector(pretrained=not (args.export_only or args.resume))
    history: list[dict] = []
    if args.export_only:
        state = torch.load(ckpt, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        training = json.loads(info_path.read_text())
    else:
        previous: dict = {}
        if args.resume:
            model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
            if info_path.is_file():
                previous = json.loads(info_path.read_text())
        model = model.to(dev, memory_format=torch.channels_last)
        ema = copy.deepcopy(model).eval()
        loader = DataLoader(
            VisionDataset(records, True, tuple(args.crop)),
            batch_size=args.batch,
            shuffle=True,
            num_workers=args.workers,
            drop_last=True,
            persistent_workers=args.workers > 0,
            worker_init_fn=_worker_init,
        )
        val_loader = DataLoader(VisionDataset(val, False), batch_size=args.batch, num_workers=0)
        backbone = list(model.backbone.parameters())
        rest = [p for n, p in model.named_parameters() if not n.startswith("backbone")]
        opt = torch.optim.AdamW(
            [{"params": backbone, "scale": args.backbone_lr_scale}, {"params": rest, "scale": 1.0}],
            lr=args.lr,
            weight_decay=0.02,
        )
        scaler = torch.amp.GradScaler(dev.type, enabled=amp)

        def forward(x: torch.Tensor) -> dict[str, torch.Tensor]:
            # the network runs in fp16 under autocast; the loss is always computed in fp32
            with torch.autocast(dev.type, dtype=torch.float16, enabled=amp):
                out = model(x.to(dev, memory_format=torch.channels_last))
            return {k: v.float() for k, v in out.items()}

        total_steps = int(args.epochs * len(loader))
        t0 = time.time()
        step, epoch, done, running = 0, 0, False, []
        while not done:
            epoch += 1
            model.train()
            for x, tgt in loader:
                # progress follows whichever budget (time or epochs) runs out first
                frac = max((time.time() - t0) / (args.minutes * 60), step / total_steps)
                if frac >= 1.0:
                    done = True
                    break
                warm = min(1.0, (step + 1) / 200)
                lr = args.lr * warm * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * frac)))
                for g in opt.param_groups:
                    g["lr"] = lr * g["scale"]
                loss, parts = detection_loss(forward(x), _to(tgt, dev))
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 20.0)
                scaler.step(opt)
                scaler.update()
                step += 1
                decay = min(0.995, step / (step + 20))
                with torch.no_grad():
                    for a, b in zip(ema.state_dict().values(), model.state_dict().values(), strict=True):
                        if a.is_floating_point():
                            a.lerp_(b, 1 - decay)
                        else:
                            a.copy_(b)
                running.append(float(loss.detach()))
                if step % 50 == 0:
                    el = time.time() - t0
                    print(
                        f"step {step:5d} ep {epoch} t {el / 60:5.1f} min  {step * args.batch / el:5.1f} img/s  lr {lr:.2e}  "
                        f"loss {np.mean(running[-50:]):.3f}  "
                        + " ".join(f"{k}={v:.2f}" for k, v in parts.items()),
                        flush=True,
                    )
            ema.eval()
            with torch.no_grad():
                vl = float(
                    np.mean(
                        [
                            float(
                                detection_loss(
                                    ema(x.to(dev, memory_format=torch.channels_last)), _to(t, dev)
                                )[0]
                            )
                            for x, t in val_loader
                        ]
                    )
                )
            el = (time.time() - t0) / 60
            history.append(
                {
                    "epoch": epoch,
                    "step": step,
                    "minutes": round(el, 2),
                    "train_loss": round(float(np.mean(running)), 4),
                    "val_loss": round(vl, 4),
                }
            )
            running = []
            print(f"== epoch {epoch}: val loss {vl:.3f} ({el:.1f} min)", flush=True)
            torch.save(ema.state_dict(), ckpt)
        model = ema.cpu()
        training = {
            "minutes": round((time.time() - t0) / 60, 1),
            "steps": step,
            "images_seen": step * args.batch,
            "epochs": round(step / len(loader), 2),
            "train_images": len(records),
            "threads": args.threads,
            "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
            "mixed_precision": amp,
            "batch": args.batch,
            "train_crop": list(args.crop),
            "parameters": sum(p.numel() for p in model.parameters()),
            "history": history,
        }
        if previous:  # accumulate over the runs that produced the weights
            for key in ("minutes", "steps", "images_seen", "epochs"):
                training[key] = round(training[key] + previous[key], 2)
            training["history"] = previous["history"] + history
        info_path.write_text(json.dumps(training, indent=1))

    intr = meta_a["intrinsics"]
    meta = {
        "architecture": "CenterNet-style anchor-free detector, MobileNetV3-Small backbone (torchvision, ImageNet weights)",
        "license": "MIT (this project); backbone weights from torchvision (BSD-3-Clause)",
        "input": {"width": intr["width"], "height": intr["height"], "channel_order": "RGB", "layout": "NCHW"},
        "normalisation": {"scale": 1 / 255, "mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD)},
        "stride": STRIDE,
        "outputs": OUTPUT_CHANNELS,
        "classes": list(CLASSES),
        "keypoints": {
            k: {"names": list(KEYPOINT_NAMES[k]), "xyz_load_frame_m": KEYPOINTS_3D[k].tolist()}
            for k in LOAD_CLASSES
        },
        "intrinsics": intr,
        "min_visibility_label": MIN_VISIBILITY,
        "naive_baseline_k_m_px": baseline_calibration(real),
        "training": {k: v for k, v in training.items() if k != "history"},
    }
    export(model, args.out, meta)


if __name__ == "__main__":
    main()
