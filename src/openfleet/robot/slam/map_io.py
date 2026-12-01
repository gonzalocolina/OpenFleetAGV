"""Occupancy maps in the ROS `map_server` format (PGM image + YAML metadata).

In memory a map is a `GridMap`: tri-state `int8` cells with row 0 at the *south*
edge (same convention as `nav_msgs/OccupancyGrid` and `Layout.occupancy_grid`).
On disk the PGM is stored top row first (north up), as `map_server` expects.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageDraw

FREE, OCCUPIED, UNKNOWN = 0, 100, -1

# Grey levels written to the PGM (the values used by the common ROS map savers).
_PGM_FREE, _PGM_OCCUPIED, _PGM_UNKNOWN = 254, 0, 205
OCCUPIED_THRESH = 0.65
FREE_THRESH = 0.196  # strictly below (255 - 205) / 255, so unknown cells stay unknown


@dataclass
class GridMap:
    """2D occupancy map. `origin` is the world position of the corner of cell (0, 0)."""

    data: np.ndarray  # (H, W) int8: FREE, OCCUPIED or UNKNOWN
    resolution: float
    origin: tuple[float, float] = (0.0, 0.0)
    cache: dict = field(default_factory=dict, repr=False, compare=False)  # derived fields, shared by users

    @property
    def shape(self) -> tuple[int, int]:
        return self.data.shape

    @property
    def occupied(self) -> np.ndarray:
        return self.data == OCCUPIED

    @property
    def free(self) -> np.ndarray:
        return self.data == FREE

    def cell_to_world(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        """Centres (N, 2) of the given cells."""
        x = self.origin[0] + (np.asarray(cols) + 0.5) * self.resolution
        y = self.origin[1] + (np.asarray(rows) + 0.5) * self.resolution
        return np.stack([x, y], axis=-1)

    def world_to_cell(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(rows, cols) of world points (N, 2); not bounds-checked."""
        p = np.floor((np.asarray(points) - np.asarray(self.origin)) / self.resolution).astype(np.int64)
        return p[..., 1], p[..., 0]


def save_map(grid: GridMap, path: str | Path) -> tuple[Path, Path]:
    """Write `<path>.pgm` and `<path>.yaml` (any suffix of `path` is ignored)."""
    base = Path(path).with_suffix("")
    base.parent.mkdir(parents=True, exist_ok=True)
    pgm, meta = base.with_suffix(".pgm"), base.with_suffix(".yaml")
    img = np.full(grid.shape, _PGM_UNKNOWN, np.uint8)
    img[grid.free] = _PGM_FREE
    img[grid.occupied] = _PGM_OCCUPIED
    Image.fromarray(np.flipud(img)).save(pgm, format="PPM")  # mode "L" is written as binary PGM (P5)
    info = {
        "image": pgm.name,
        "mode": "trinary",
        "resolution": float(grid.resolution),
        "origin": [float(round(grid.origin[0], 6)), float(round(grid.origin[1], 6)), 0.0],
        "negate": 0,
        "occupied_thresh": OCCUPIED_THRESH,
        "free_thresh": FREE_THRESH,
    }
    meta.write_text(yaml.safe_dump(info, sort_keys=False, default_flow_style=None))
    return pgm, meta


def load_map(path: str | Path) -> GridMap:
    """Load a `map_server` YAML (or its base name) and its image."""
    meta = Path(path)
    if meta.suffix != ".yaml":
        meta = meta.with_suffix(".yaml")
    info = yaml.safe_load(meta.read_text())
    origin = info["origin"]
    if len(origin) > 2 and abs(origin[2]) > 1e-9:
        raise ValueError("maps with a rotated origin are not supported")
    image = Path(info["image"])
    if not image.is_absolute():
        image = meta.parent / image
    grey = np.asarray(Image.open(image).convert("L"), np.float32)
    p = grey / 255.0 if info.get("negate", 0) else (255.0 - grey) / 255.0
    data = np.full(p.shape, UNKNOWN, np.int8)
    data[p > info.get("occupied_thresh", OCCUPIED_THRESH)] = OCCUPIED
    data[p < info.get("free_thresh", FREE_THRESH)] = FREE
    return GridMap(np.flipud(data).copy(), float(info["resolution"]), (float(origin[0]), float(origin[1])))


def map_to_png(
    grid: GridMap,
    path: str | Path,
    trajectories: list[tuple[np.ndarray, tuple[int, int, int]]] | None = None,
    scale: int = 1,
) -> Path:
    """Render the map (north up) with optional trajectories [((N, >=2) xy, rgb), ...]."""
    grey = np.full(grid.shape, 190, np.uint8)
    grey[grid.free] = 255
    grey[grid.occupied] = 20
    img = Image.fromarray(np.flipud(grey)).convert("RGB")
    if scale != 1:
        img = img.resize((img.width * scale, img.height * scale), Image.Resampling.NEAREST)
    draw = ImageDraw.Draw(img)
    for xy, colour in trajectories or []:
        px = (np.asarray(xy)[:, :2] - np.asarray(grid.origin)) / grid.resolution * scale
        px[:, 1] = img.height - px[:, 1]
        draw.line([tuple(p) for p in px], fill=colour, width=2 * scale)
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    img.save(out)
    return out
