"""Fast software renderer (numpy + OpenCV) of the warehouse as seen by a robot camera.

Pipeline per frame: floor by inverse ray/plane mapping of a painted texture, then
every other surface as flat-shaded quads: back-face culling, near-plane clipping,
OpenCV polygon fill and a per-polygon inverse-depth test (a painter's algorithm
alone cannot order long racks and walls against small objects, and the ground truth
needs exact occlusion). The same buffers give visible boxes, occlusion fractions
and keypoint visibility.

Images are uint8 BGR (OpenCV convention).
"""

from __future__ import annotations

import functools
import math
import zlib
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np

from openfleet.common.geometry import Pose2D, wrap_angle
from openfleet.common.specs import SPECS
from openfleet.vision import gpu, meshes, shading
from openfleet.vision.camera_model import (
    DEFAULT_INTRINSICS,
    KEYPOINTS_3D,
    LOAD_CLASSES,
    CameraIntrinsics,
    CameraMount,
    camera_rotation,
    load_points,
)
from openfleet.vision.raster import compose, raster_faces, to_camera

NEAR = 0.05
FAR = 40.0
FLOOR_RES = 0.02  # m per floor texel
REFL_SHARP = 1.0 / 90.0  # vertical smear of reflections in a smooth floor, fraction of the image height
_SHIFT = 4
KP_FACE_MAX_ANGLE = math.radians(78)  # beyond this the entry face is edge-on: no keypoints


# ---------------------------------------------------------------------- types
@dataclass
class Lighting:
    direction: tuple[float, float, float] = (0.35, -0.25, 0.9)
    ambient: float = 0.55
    diffuse: float = 0.5
    tint: tuple[float, float, float] = (1.0, 1.0, 1.0)


@dataclass
class Effects:
    """Sensor effects applied to the finished frame."""

    gain: float = 1.0
    gamma: float = 1.0
    blur_sigma: float = 0.0
    motion_blur: int = 0
    noise_sigma: float = 2.0  # output levels at mid grey (stronger in the shadows, shaded style)
    vignette: float = 0.1
    # shaded style only
    aberration: float = 0.0  # lateral chromatic aberration: relative magnification red vs blue
    saturation: float = 1.0  # colour processing of the camera
    sharpen: float = 0.0  # unsharp mask of the camera's processing, at the output resolution
    jpeg_quality: int = 0  # 0 = uncompressed
    # geometry of a real camera (both styles; the ground truth follows it)
    k1: float = 0.0  # radial lens distortion, < 0 barrel
    k2: float = 0.0
    rolling: float = 0.0  # rolling shutter: horizontal shift (output pixels) of the last row vs the first
    auto_meter: bool = False

    @property
    def warped(self) -> bool:
        return self.k1 != 0.0 or self.k2 != 0.0 or self.rolling != 0.0


@dataclass
class DomainParams:
    """Appearance of one frame. `style` "shaded" is the lit renderer of `shading.py`
    (supersampled `supersample` times per axis); "flat" is the original flat-shaded one,
    kept for comparison and as extra variety in the training data."""

    lighting: Lighting = field(default_factory=Lighting)
    effects: Effects = field(default_factory=Effects)
    pitch: float = 0.0
    roll: float = 0.0
    height_offset: float = 0.0
    style: str = "shaded"
    shading: shading.Shading = field(default_factory=shading.Shading)
    supersample: int = 2

    @staticmethod
    def sample(rng: np.random.Generator, strength: float = 1.0, flat_fraction: float = 0.0) -> DomainParams:
        """`strength` 1.0 = plausible plant conditions; > 1 widens every range.

        A fraction `flat_fraction` of the frames uses the flat renderer."""
        s = strength
        az, el = rng.uniform(0, 2 * math.pi), rng.uniform(0.5, 1.45)
        light = Lighting(
            (math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)),
            float(rng.uniform(0.6 - 0.2 * s, 0.7)),
            float(rng.uniform(0.3, 0.45 + 0.15 * s)),
            tuple((1 + rng.uniform(-0.07 * s, 0.07 * s, 3)).tolist()),
        )
        fx = Effects(
            gain=float(math.exp(rng.uniform(-0.3 * s, 0.22 * s))),
            gamma=float(math.exp(rng.uniform(-0.18 * s, 0.18 * s))),
            blur_sigma=float(rng.uniform(0, 0.8 * s)) if rng.random() < 0.35 else 0.0,
            motion_blur=int(rng.integers(3, 3 + int(3 * s))) if rng.random() < 0.08 * s else 0,
            noise_sigma=float(rng.uniform(0.5, 5.0 * s)),
            vignette=float(rng.uniform(0, 0.22 * s)),
        )
        out = DomainParams(
            light,
            fx,
            pitch=float(np.clip(rng.normal(0, 0.006 * s), -0.03, 0.03)),
            roll=float(np.clip(rng.normal(0, 0.004 * s), -0.02, 0.02)),
            height_offset=float(np.clip(rng.normal(0, 0.006 * s), -0.025, 0.025)),
        )
        # drawn after the original parameters, so those keep their random stream
        out.style = "flat" if rng.random() < flat_fraction else "shaded"
        out.shading = shading.Shading.sample(rng, s)
        # camera processing: training data only, kept subtle (the live view uses none of it)
        fx.aberration = float(rng.uniform(-0.0015, 0.0015) * s)
        fx.saturation = float(math.exp(rng.uniform(-0.12 * s, 0.08 * s)))
        fx.sharpen = float(rng.uniform(0.0, 0.5)) if rng.random() < 0.5 else 0.0
        fx.jpeg_quality = int(rng.integers(70, 96)) if rng.random() < 0.3 else 0
        if out.style == "shaded":  # its noise is stronger in the shadows: a lower level at mid grey
            fx.noise_sigma *= 0.34
            fx.auto_meter = True
            fx.saturation *= 0.84
        if rng.random() < 0.6:  # residual distortion of a cheap or badly calibrated lens
            fx.k1 = float(rng.uniform(-0.05, 0.04) * s)  # stronger barrel would smear the corners
            fx.k2 = float(rng.uniform(-0.02, 0.02) * s)
        if rng.random() < 0.4:  # the robot turning while the sensor reads out row by row
            fx.rolling = float(np.clip(rng.normal(0.0, 2.5), -6.0, 6.0) * s)
        return out


@dataclass
class Entity:
    """A piece of geometry in world coordinates; `cls` set means it is annotated."""

    verts: np.ndarray  # (N,4,3)
    colors: np.ndarray  # (N,3)
    cls: str | None = None
    id: str = ""
    pose: Pose2D | None = None  # entity pose on the floor (world); None for static plant
    mats: np.ndarray | None = None  # (N,) material per quad (meshes.M_*), None = plain
    smooth: np.ndarray | None = None  # (N,) quad of a rounded surface (GPU backend), None = none
    casts: np.ndarray | None = None  # (N,) quad casts baked static shadows, None = all
    vnormals: np.ndarray | None = None  # (N,4,3) corner normals of smooth quads (filled on first use)
    standard_load: bool = True  # non-EUR pallets have boxes but no calibrated docking points

    def corner_normals(self) -> np.ndarray | None:
        """Normals at the four corners of every quad, averaged where rounded (smooth) quads
        meet, so the shaded renderers interpolate them; None when nothing is smooth."""
        if self.vnormals is None and self.smooth is not None and self.smooth.any():
            v = np.asarray(self.verts, float)
            self.vnormals = gpu.vertex_normals(v, gpu.face_normals(v), self.smooth)
        return self.vnormals


@dataclass
class Floor:
    texture: np.ndarray
    wrap: bool = False
    origin: tuple[float, float] = (0.0, 0.0)
    finish: np.ndarray | None = None  # (H, W, 4) uint8, see `FINISHES`; None = polished concrete


@dataclass
class Scene:
    entities: list[Entity]
    floor: Floor
    background: tuple[int, int, int] = (70, 68, 66)
    plant: shading.PlantLights | None = None  # lamps, roof and static shadows (shaded style)
    shaded_floor: Floor | None = None  # the shaded style's own floor (default: `floor`)


@dataclass(frozen=True)
class CameraPose:
    x: float
    y: float
    z: float
    yaw: float
    pitch: float = 0.0
    roll: float = 0.0


@dataclass
class Annotation:
    cls: str
    id: str
    bbox: tuple[float, float, float, float]  # visible part, x0 y0 x1 y1 pixels
    visibility: float  # visible pixels / pixels of the whole object (occlusion and truncation)
    truncation: float  # fraction of the amodal box outside the image
    distance: float  # horizontal camera-to-object-centre distance (m)
    position: tuple[float, float]  # object centre on the floor, robot frame
    keypoints: np.ndarray | None = None  # (K,2) pixels, loads only
    kp_vis: np.ndarray | None = None  # (K,) 0 outside/not facing, 1 occluded, 2 visible
    kp_3d: np.ndarray | None = None  # (K,3) in the canonical load frame
    pose: tuple[float, float, float] | None = None  # canonical load pose in the robot frame
    view_angle: float | None = None  # angle between entry-face normal and the ray to the camera


@dataclass
class FrameGT:
    annotations: list[Annotation]
    intrinsics: CameraIntrinsics
    mount: CameraMount  # nominal mount (what the robot believes)
    true_mount: CameraMount  # with calibration / suspension jitter


@dataclass
class _Raster:
    image: np.ndarray
    zinv: np.ndarray
    ids: np.ndarray  # entity index per pixel, -1 = floor/background
    polys: dict[int, list[np.ndarray]]  # annotated entity index -> projected polygons


@dataclass
class _Geometry:
    """Rasterised faces: `face_buf` holds k + 1 for face `keep[k]` (0 = no face)."""

    zinv: np.ndarray
    face_buf: np.ndarray
    ids: np.ndarray
    polys: dict[int, list[np.ndarray]]
    keep: np.ndarray | None = None
    normals: np.ndarray | None = None  # (K,3) unit, world frame
    owner: np.ndarray | None = None  # (K,) entity index
    colors: np.ndarray | None = None  # (K,3) BGR 0..255
    compiled: bool = False


# ---------------------------------------------------------------------- floor
@functools.lru_cache(maxsize=1)
def _concrete_detail() -> np.ndarray:
    # CC0 https://polyhaven.com/a/concrete_floor_02 (grayscale diffuse).
    path = Path(__file__).with_name("concrete_floor_02.jpg")
    tile = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    size = round(4.0 / FLOOR_RES)
    tile = cv2.resize(tile, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    return np.clip(tile - tile.mean(), -65, 65)


def _surface_detail(tex, finish=None):
    tile = _concrete_detail()
    h, w = tex.shape[:2]
    n = len(tile)
    detail = np.tile(tile, ((h + n - 1) // n, (w + n - 1) // n))[:h, :w]
    if finish is not None:
        # Dark, porous patches scatter the lamp reflections more strongly.
        rough = finish[..., 1]
        rough[:] = np.clip(rough + np.maximum(-detail - 18, 0) * 0.65, 0, 255)
    # Hairline cracks on a few slabs, without advancing the scene RNG.
    rng = np.random.default_rng(int(tex[0, 0, 0]) + w * h)
    for _ in range(int(w * h * FLOOR_RES**2 / 55)):
        start = rng.uniform((0, 0), (w, h))
        direction = rng.normal(0, 0.07, 2)
        steps = rng.normal(direction, 0.036, (16, 2)) / FLOOR_RES
        pts = np.rint(start + steps.cumsum(axis=0)).astype(np.int32)
        cv2.polylines(detail, [pts], False, -120.0, 1)
    return np.clip(tex + detail[..., None] * 0.23, 0, 255).astype(np.uint8)


def floor_texture(
    width: float,
    height: float,
    rng: np.random.Generator,
    base: tuple[float, float, float] = (125, 128, 130),
) -> np.ndarray:
    """Concrete floor: blotches, grain, joints and stains. Row index = y / FLOOR_RES."""
    w, h = int(width / FLOOR_RES), int(height / FLOOR_RES)
    tex = np.empty((h, w, 3), np.float32)
    tex[:] = base
    for cell, amp in ((60, 9.0), (12, 6.0), (2, 5.0)):
        n = rng.normal(0, amp, (h // cell + 2, w // cell + 2)).astype(np.float32)
        tex += cv2.resize(n, (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
    tex = np.clip(tex, 0, 255).astype(np.uint8)
    joint = tuple(float(v) * 0.75 for v in base)
    for x in range(0, w, int(5.0 / FLOOR_RES)):
        cv2.line(tex, (x, 0), (x, h), joint, 1)
    for y in range(0, h, int(5.0 / FLOOR_RES)):
        cv2.line(tex, (0, y), (w, y), joint, 1)
    for _ in range(int(width * height / 12)):
        c = (int(rng.integers(w)), int(rng.integers(h)))
        k = float(rng.uniform(0.6, 0.9))
        axes = (int(rng.integers(2, 25)), int(rng.integers(1, 10)))
        cv2.ellipse(tex, c, axes, float(rng.uniform(0, 180)), 0, 360, tuple(v * k for v in base), -1)
    return _surface_detail(tex)


# floor finishes of the shaded style: how strongly and how sharply the floor reflects, and how
# grainy it is. Columns: gloss (x the frame's floor gloss, 0..2), roughness of the reflection
# (0 mirror .. 1 very blurred), grain amplitude (0..2).
FINISHES = {
    "polished": (1.0, 0.55, 1.0),  # power-floated concrete
    "sealed": (0.55, 0.8, 0.8),  # sealed concrete, satin
    "epoxy": (1.6, 0.12, 0.1),  # resin coating: smooth, glossy, coloured
    "raw": (0.08, 1.0, 1.5),  # broom-finished or worn concrete: matte
    "paint": (0.6, 0.6, 0.15),  # painted lines and walkways
    "puddle": (2.0, 0.0, 0.0),  # water or coolant
    "oil": (1.3, 0.25, 0.3),  # fresh oil stain
}
FLOOR_KINDS = ("polished", "sealed", "epoxy", "raw")
# epoxy coatings (BGR): greys, industrial green, blue-grey, red oxide, sand
EPOXY_COLOURS = [
    (125, 128, 128), (172, 172, 168), (85, 120, 90), (150, 135, 118), (70, 80, 140), (140, 170, 185),
]  # fmt: skip


def finish_value(name: str) -> np.ndarray:
    """RGBA8 texel of the finish texture: gloss / 2, roughness, grain / 2, 255."""
    g, r, s = FINISHES[name]
    return np.array([round(g / 2 * 255), round(r * 255), round(s / 2 * 255), 255], np.uint8)


DEFAULT_FINISH = finish_value("polished")


def _noise_field(rng: np.random.Generator, w: int, h: int, octaves) -> np.ndarray:
    """Sum of smooth noise octaves `(cell size in texels, amplitude)`, float32 (h, w)."""
    out = np.zeros((h, w), np.float32)
    for cell, amp in octaves:
        n = rng.normal(0, amp, (h // cell + 2, w // cell + 2)).astype(np.float32)
        out += cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)
    return out


def _floor_regions(layout, rng: np.random.Generator, shape) -> tuple[np.ndarray, list[tuple[str, tuple]]]:
    """Which floor where: the plant's main floor, other finishes in some zones and in bays
    refloored at another time. Returns a region index per texel and (kind, colour) per region."""
    h, w = shape
    weights = {"polished": 0.4, "sealed": 0.2, "epoxy": 0.28, "raw": 0.12}

    def draw(prefer: str | None = None, boost: float = 0.0) -> str:
        p = np.array([weights[k] + (boost if k == prefer else 0.0) for k in FLOOR_KINDS])
        return FLOOR_KINDS[int(rng.choice(len(FLOOR_KINDS), p=p / p.sum()))]

    def colour(kind: str) -> tuple:
        if kind == "epoxy":
            return meshes.jitter(rng, meshes.pick(rng, EPOXY_COLOURS), 10.0)
        return ()  # concrete: the plant's base colour

    regions = [(draw(), ())]
    regions[0] = (regions[0][0], colour(regions[0][0]))
    region = np.zeros((h, w), np.uint8)
    pour = 6.0
    for _ in range(int(rng.integers(0, 3))):  # bays along x, whole slabs
        x0 = pour * int(rng.integers(0, max(1, int(layout.width / pour))))
        x1 = x0 + pour * int(rng.integers(2, 5))
        y0 = 0.0 if rng.random() < 0.6 else pour * int(rng.integers(0, max(1, int(layout.height / pour))))
        y1 = layout.height if y0 == 0.0 else y0 + pour * int(rng.integers(2, 4))
        kind = draw()
        regions.append((kind, colour(kind)))
        cv2.rectangle(region, _px(x0, y0), _px(x1, y1), len(regions) - 1, -1)
    for z in layout.zones:
        if rng.random() < 0.5:
            continue
        # production and pedestrian areas are often coated, dock areas worn
        kind = draw("epoxy", 0.5) if z.kind == "pedestrian" else draw("raw", 0.25)
        regions.append((kind, colour(kind)))
        pts = np.array([_px(x, y) for x, y in z.polygon], np.int32)
        cv2.fillPoly(region, [pts], len(regions) - 1)
    return region, regions


def shaded_floor_textures(
    layout,
    rng: np.random.Generator,
    base: tuple[float, float, float] = (125, 128, 130),
) -> tuple[np.ndarray, np.ndarray]:
    """Floor of the shaded style: albedo (uint8 BGR) and finish (uint8 RGBA, see `FINISHES`).

    Polished, sealed or raw concrete and coloured epoxy in different parts of the plant, with
    a tone per pour, saw-cut joints, worn coating, stains, puddles, painted lines and tyre
    marks along the driving lanes."""
    w, h = int(layout.width / FLOOR_RES), int(layout.height / FLOOR_RES)
    region, regions = _floor_regions(layout, rng, (h, w))
    kinds = np.array([FLOOR_KINDS.index(k) for k, _ in regions], np.uint8)[region]
    colours = np.array(
        [
            c if c else tuple(float(v) * {"sealed": 0.93, "raw": 1.04}.get(k, 1.0) for v in base)
            for k, c in regions
        ],
        np.float32,
    )
    octaves = {
        "polished": ((150, 4.0), (40, 2.5), (8, 1.0), (2, 1.2)),
        "sealed": ((150, 6.0), (40, 4.0), (8, 1.5), (2, 1.2)),
        "epoxy": ((150, 1.5), (40, 0.8), (2, 0.5)),
        "raw": ((60, 9.0), (12, 6.0), (2, 5.0)),
    }
    var = np.ones((h, w), np.float32)
    for i, kind in enumerate(FLOOR_KINDS):
        mask = kinds == i
        if mask.any():
            np.copyto(var, 1.0 + _noise_field(rng, w, h, octaves[kind]) / 128.0, where=mask)
    epoxy = kinds == FLOOR_KINDS.index("epoxy")
    if epoxy.any():  # roller marks in the coating
        a = float(rng.uniform(0, math.pi))
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        u = (xx * math.cos(a) + yy * math.sin(a)) / (0.5 / FLOOR_RES)
        var += np.where(epoxy, 0.012 * np.sin(u + 0.6 * np.sin(u * 0.13)), 0).astype(np.float32)
        del yy, xx, u
    tex = colours[region] * var[..., None]
    del var
    pour = int(6.0 / FLOOR_RES)
    concrete = ~epoxy
    for y0 in range(0, h, pour):
        for x0 in range(0, w, pour):
            blk = (slice(y0, y0 + pour), slice(x0, x0 + pour))
            tex[blk] *= np.where(concrete[blk], float(rng.uniform(0.97, 1.03)), 1.0)[..., None]
    cut = np.where(epoxy, 0.85, 0.62).astype(np.float32)  # coated-over joints show less
    for x in range(0, w, pour):  # saw cuts: a dark groove with a lit edge
        tex[:, x] *= cut[:, x, None]
        tex[:, min(x + 1, w - 1)] *= 1.04
    for y in range(0, h, pour):
        tex[y] *= cut[y, :, None]
        tex[min(y + 1, h - 1)] *= 1.04
    edge = np.zeros((h, w), bool)  # where one floor meets another: a joint
    edge[:, 1:] |= region[:, 1:] != region[:, :-1]
    edge[1:, :] |= region[1:, :] != region[:-1, :]
    edge = cv2.dilate(edge.astype(np.uint8), np.ones((2, 2), np.uint8)) > 0
    tex[edge] *= 0.7
    finish = np.stack([finish_value(k) for k in FLOOR_KINDS])[kinds]

    # traffic wears the coating off along the lanes, down to the concrete
    lanes = np.zeros((h, w), np.float32)
    nodes = layout.graph.nodes
    edges = {tuple(sorted(e[:2])) for e in layout.graph.edges if e[0] != e[1]}
    for a, b in edges:
        cv2.line(lanes, _px(*nodes[a]), _px(*nodes[b]), 1.0, int(0.9 / FLOOR_RES))
    wear = float(rng.uniform(0.0, 0.5))
    if epoxy.any() and wear > 0.05:
        lanes_soft = cv2.GaussianBlur(lanes, (0, 0), 0.6 / FLOOR_RES)
        n = _noise_field(rng, w, h, ((25, 1.0), (6, 0.5)))
        # a soft edge (a few texels wide): the texture is magnified a lot right in front of the
        # camera, where a hard texel edge would show as steps
        alpha = np.clip((n + 3.0 * (lanes_soft - 0.5) - (2.6 - 2.0 * wear)) / 0.15, 0.0, 1.0)
        alpha *= epoxy
        sel = alpha > 0
        a = alpha[sel, None]
        worn_col = np.array(base, np.float32) * (0.92 + 0.04 * n[sel, None])
        tex[sel] = tex[sel] * (1.0 - a) + worn_col * a
        finish[sel] = np.rint(finish[sel] * (1.0 - a) + finish_value("raw") * a).astype(np.uint8)
        del lanes_soft, n, alpha

    # stains: dark blotches on concrete, a few still-fresh glossy oil spots, the odd puddle
    tex = np.clip(tex, 0, 255).astype(np.uint8)
    blot = np.zeros((h, w), np.float32)
    oil = np.zeros((h, w), np.uint8)
    for _ in range(int(layout.width * layout.height / 25)):
        c = (int(rng.integers(w)), int(rng.integers(h)))
        axes = (int(rng.integers(3, 30)), int(rng.integers(2, 12)))
        ang = float(rng.uniform(0, 180))
        cv2.ellipse(blot, c, axes, ang, 0, 360, float(rng.uniform(0.08, 0.35)), -1)
        if rng.random() < 0.15:
            cv2.ellipse(oil, c, axes, ang, 0, 360, 1, -1)
    blot = cv2.GaussianBlur(blot, (0, 0), 2.0) * np.where(epoxy, 0.4, 1.0).astype(np.float32)
    # dirt swept against the walls and round everything that stands on the floor
    free = np.full((h, w), 255, np.uint8)
    free[[0, -1], :] = 0
    free[:, [0, -1]] = 0
    for b in layout.boxes:
        if b.kind in ("wall", "dock_door"):
            continue
        c, s_ = math.cos(b.theta), math.sin(b.theta)
        pts = [
            _px(b.x + c * hx - s_ * hy, b.y + s_ * hx + c * hy)
            for hx, hy in (
                (-b.length / 2, -b.width / 2),
                (b.length / 2, -b.width / 2),
                (b.length / 2, b.width / 2),
                (-b.length / 2, b.width / 2),
            )
        ]
        cv2.fillConvexPoly(free, np.array(pts, np.int32), 0)
    dist = cv2.distanceTransform(free, cv2.DIST_L2, 5) * FLOOR_RES
    n = _noise_field(rng, w, h, ((30, 1.0), (5, 0.6)))
    grime = float(rng.uniform(0.08, 0.3)) * np.exp(-dist / 0.3) * np.clip(0.6 + 0.4 * n, 0.0, 1.5)
    blot += grime.astype(np.float32)
    del free, dist, n, grime
    tex = np.clip(tex * (1.0 - blot[..., None]), 0, 255).astype(np.uint8)
    sel, fo = oil > 0, finish_value("oil")  # oil: glossier and smoother than what it is on
    finish[sel, 0] = np.maximum(finish[sel, 0], fo[0])
    finish[sel, 1:3] = np.minimum(finish[sel, 1:3], fo[1:3])
    doors = [b for b in layout.boxes if b.kind == "dock_door"]
    for _ in range(int(rng.integers(0, 4))):
        if doors and rng.random() < 0.7:  # rain blown in at a dock door
            d = doors[int(rng.integers(len(doors)))]
            ox, oy = shading._outward(d, layout)
            along, inward = float(rng.normal(0, 1.0)), float(rng.uniform(0.5, 3.0))
            cx = d.x + along * abs(oy) - inward * ox  # inside the hall, in front of the door
            cy = d.y + along * abs(ox) - inward * oy
        else:
            cx, cy = float(rng.uniform(0, layout.width)), float(rng.uniform(0, layout.height))
        r = float(rng.uniform(0.3, 1.5))
        x0, y0 = _px(cx - r * 1.6, cy - r * 1.6)
        x1, y1 = _px(cx + r * 1.6, cy + r * 1.6)
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
        if x1 - x0 < 4 or y1 - y0 < 4:
            continue
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32) * FLOOR_RES
        d2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / (r * r)
        n = _noise_field(rng, x1 - x0, y1 - y0, ((max(2, int(0.4 / FLOOR_RES)), 0.35), (6, 0.1)))
        a = np.clip((1.0 - d2 - n) / 0.12, 0.0, 1.0)[..., None]  # soft rim, see the worn coating
        tex[y0:y1, x0:x1] = np.rint(tex[y0:y1, x0:x1] * (1.0 - 0.22 * a)).astype(np.uint8)
        fin = finish[y0:y1, x0:x1].astype(np.float32)
        finish[y0:y1, x0:x1] = np.rint(fin * (1.0 - a) + finish_value("puddle") * a).astype(np.uint8)

    tex = _surface_detail(tex, finish)
    painted = np.zeros((h, w), bool)
    tex = paint_layout(tex, layout, rng, painted)
    finish[painted] = finish_value("paint")
    tex = _tyre_marks(tex, layout, rng)
    return tex, np.ascontiguousarray(finish)


def polished_floor_texture(
    layout,
    rng: np.random.Generator,
    base: tuple[float, float, float] = (125, 128, 130),
) -> np.ndarray:
    """Albedo of `shaded_floor_textures` (kept for callers that only need the colours)."""
    return shaded_floor_textures(layout, rng, base)[0]


def _tyre_marks(tex: np.ndarray, layout, rng: np.random.Generator) -> np.ndarray:
    """Robots and forklifts run on the lane centrelines, wheels either side; they scuff
    the floor where they turn."""
    h, w = tex.shape[:2]
    marks = np.zeros((h, w), np.float32)
    nodes = layout.graph.nodes
    for a, b in {tuple(sorted(e[:2])) for e in layout.graph.edges if e[0] != e[1]}:
        pa, pb = np.array(nodes[a], float), np.array(nodes[b], float)
        d = pb - pa
        n = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9)
        for off in (-0.27, 0.27, -0.45, 0.45):
            if abs(off) > 0.3 and rng.random() < 0.6:
                continue
            o = off + float(rng.normal(0, 0.04))
            p0 = (pa + n * o) / FLOOR_RES
            p1 = (pb + n * o) / FLOOR_RES
            cv2.line(
                marks,
                tuple(int(v) for v in np.round(p0 * 16)),
                tuple(int(v) for v in np.round(p1 * 16)),
                float(rng.uniform(0.04, 0.1)),
                int(rng.integers(3, 6)),
                cv2.LINE_AA,
                4,
            )
    for xy in nodes.values():  # turning scuffs at the junctions
        c = tuple(int(v) for v in np.round(np.array(xy) / FLOOR_RES * 16))
        for _ in range(int(rng.integers(0, 3))):
            r = int(float(rng.uniform(0.3, 1.0)) / FLOOR_RES * 16)
            a0 = float(rng.uniform(0, 360))
            cv2.ellipse(
                marks, c, (r, r), 0.0, a0, a0 + float(rng.uniform(40, 120)),
                float(rng.uniform(0.04, 0.09)), int(rng.integers(3, 6)), cv2.LINE_AA, 4,
            )  # fmt: skip
    marks = cv2.GaussianBlur(marks, (0, 0), 1.2)
    marks *= 0.6 + 0.8 * cv2.resize(
        rng.random((h // 25 + 2, w // 25 + 2)).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR
    )  # worn in places, faded in others
    return np.clip(tex * (1.0 - marks[..., None]), 0, 255).astype(np.uint8)


def _px(x: float, y: float) -> tuple[int, int]:
    return int(round(x / FLOOR_RES)), int(round(y / FLOOR_RES))


LANE_HALF_WIDTH = 0.65  # m, centreline to the middle of the painted border
LANE_LINE_WIDTH = 0.08  # m


def _lane_borders(graph, shape: tuple[int, int]) -> np.ndarray:
    """Mask of the painted lane borders: the outline of the union of all lanes.

    Painting each edge's two side lines on its own makes them run straight across
    every junction, corner and station spur. Instead the band between the lanes'
    union at half-width +/- half a line width is painted, so borders open where
    lanes meet and join at corners. Dead ends (station spurs) stay open: there the
    inner lane runs past the node, which removes the cap across the lane.
    """
    lo, hi = LANE_HALF_WIDTH - LANE_LINE_WIDTH / 2, LANE_HALF_WIDTH + LANE_LINE_WIDTH / 2
    outer, inner = np.zeros(shape, np.uint8), np.zeros(shape, np.uint8)
    edges = {tuple(sorted(e)) for e in graph.edges if e[0] != e[1]}
    degree: dict[str, int] = {}
    for a, b in edges:
        degree[a] = degree.get(a, 0) + 1
        degree[b] = degree.get(b, 0) + 1
    scale = 1 << _SHIFT

    def strip(mask: np.ndarray, p: np.ndarray, q: np.ndarray, half: float) -> None:
        d = q - p
        n = np.array([-d[1], d[0]]) / (np.linalg.norm(d) + 1e-9) * half
        quad = np.array([p + n, q + n, q - n, p - n]) / FLOOR_RES
        cv2.fillConvexPoly(mask, np.round(quad * scale).astype(np.int32), 1, cv2.LINE_8, _SHIFT)

    for a, b in edges:
        pa, pb = np.array(graph.nodes[a], float), np.array(graph.nodes[b], float)
        u = (pb - pa) / (np.linalg.norm(pb - pa) + 1e-9)
        strip(outer, pa, pb, hi)
        ext_a = u * LANE_LINE_WIDTH if degree[a] == 1 else 0.0
        ext_b = u * LANE_LINE_WIDTH if degree[b] == 1 else 0.0
        strip(inner, pa - ext_a, pb + ext_b, lo)
    for node, deg in degree.items():
        if deg > 1:  # round the joint so corners close without a gap or a spike
            c = tuple(int(v) for v in np.round(np.array(graph.nodes[node]) / FLOOR_RES * scale))
            for mask, r in ((outer, hi), (inner, lo)):
                cv2.circle(mask, c, int(round(r / FLOOR_RES * scale)), 1, -1, cv2.LINE_8, _SHIFT)
    return (outer > 0) & (inner == 0)


def paint_layout(
    tex: np.ndarray, layout, rng: np.random.Generator, painted: np.ndarray | None = None
) -> np.ndarray:
    """Painted zones, driving lanes, load spots and pedestrian walkways. `painted`, if given
    (bool, the texture's shape), is set where lines are painted."""
    overlay = tex.copy()
    tints = {"speed_limit": (60, 170, 200), "pedestrian": (90, 160, 90), "docking": (200, 160, 80)}
    for z in layout.zones:
        pts = np.array([_px(x, y) for x, y in z.polygon], np.int32)
        cv2.fillPoly(overlay, [pts], tints.get(z.kind, (150, 150, 150)))
    tex = cv2.addWeighted(overlay, 0.18, tex, 0.82, 0)
    lines = np.zeros(tex.shape[:2], np.uint8)
    borders = _lane_borders(layout.graph, tex.shape[:2])
    tex[borders] = meshes.jitter(rng, (35, 185, 225))
    lines[borders] = 1
    for a, b in layout.ped_edges:
        pa, pb = _px(*layout.ped_nodes[a]), _px(*layout.ped_nodes[b])
        cv2.line(tex, pa, pb, meshes.jitter(rng, (80, 140, 60)), 22)
        cv2.line(lines, pa, pb, 1, 22)
    for st in layout.stations.values():
        if st.load_pose is None:
            continue
        x, y, th = st.load_pose
        corners = Pose2D(x, y, th).transform_points(
            np.array([[0.8, 0.6], [-0.8, 0.6], [-0.8, -0.6], [0.8, -0.6]])
        )
        pts = [np.array([_px(*c) for c in corners], np.int32)]
        cv2.polylines(tex, pts, True, (225, 225, 225), 4)
        cv2.polylines(lines, pts, True, 1, 4)
    if painted is not None:
        painted |= lines > 0
    return tex


# ---------------------------------------------------------------------- scene from the World
def _seed(*parts: object) -> int:
    return zlib.crc32(":".join(str(p) for p in parts).encode())


def _wall_side(wall, layout) -> tuple[float, list[tuple[float, float]]]:
    """Which local side of a wall faces the hall (+1 or -1), and the spans along it, in
    its local frame, taken by boxes standing against it (docks, chargers, benches)."""
    along_x = wall.length >= wall.width
    short = min(wall.length, wall.width)
    c, s = math.cos(wall.theta), math.sin(wall.theta)

    def local(x: float, y: float) -> tuple[float, float]:
        dx, dy = x - wall.x, y - wall.y
        lx, ly = c * dx + s * dy, -s * dx + c * dy
        return (lx, ly) if along_x else (ly, lx)  # (along, across)

    inner = 1.0 if local(layout.width / 2, layout.height / 2)[1] >= 0 else -1.0
    spans = []
    for b in layout.boxes:
        if b.kind == "wall":
            continue
        cb, sb = math.cos(b.theta), math.sin(b.theta)
        pts = [
            local(b.x + cb * hx - sb * hy, b.y + sb * hx + cb * hy)
            for hx in (-b.length / 2, b.length / 2)
            for hy in (-b.width / 2, b.width / 2)
        ]
        out = [inner * v - short / 2 for _, v in pts]  # distance out from the finished face
        if min(out) < 1.5:
            spans.append((min(u for u, _ in pts), max(u for u, _ in pts)))
    return inner, spans


def _aisle_ends(layout) -> list[tuple[float, float, float, float]]:
    """Entrances of the aisles between parallel racks: (x, y, theta, aisle width), with
    theta along the racks."""
    racks = [b for b in layout.boxes if b.kind == "rack"]
    out = []
    for i, a in enumerate(racks):
        for b in racks[i + 1 :]:
            if abs(math.sin(a.theta - b.theta)) > 0.05:
                continue
            c, s = math.cos(a.theta), math.sin(a.theta)
            along = (b.x - a.x) * c + (b.y - a.y) * s
            across = -(b.x - a.x) * s + (b.y - a.y) * c
            gap = abs(across) - (a.width + b.width) / 2
            lo = max(-a.length / 2, along - b.length / 2)
            hi = min(a.length / 2, along + b.length / 2)
            if not (1.5 < gap < 5.0 and hi - lo > 2.0):
                continue
            if any(  # another rack in between: not the aisle of this pair
                r is not a
                and r is not b
                and 0 < (-(r.x - a.x) * s + (r.y - a.y) * c) / across < 1
                and lo < (r.x - a.x) * c + (r.y - a.y) * s < hi
                for r in racks
            ):
                continue
            for u in (lo - 0.4, hi + 0.4):
                v = across / 2
                out.append((a.x + u * c - v * s, a.y + u * s + v * c, a.theta, gap))
    return out


class WorldScene:
    """Turns a World into a renderable Scene, caching geometry between frames.

    `appearance_seed` fixes colours/goods/textures: the same object looks the same
    in every frame and from every robot.
    """

    def __init__(self, world, appearance_seed: int = 0, max_range: float = 30.0) -> None:
        self.world = world
        self.seed = appearance_seed
        self.max_range = max_range
        self._cache: dict[tuple, tuple[np.ndarray, ...]] = {}
        rng = np.random.default_rng(_seed(appearance_seed, "plant"))
        layout = world.layout
        self.static: list[Entity] = []
        wall_col = meshes.pick(rng, [(190, 195, 195), (170, 180, 190), (150, 150, 150), (200, 210, 215)])
        band = meshes.pick(rng, [(140, 90, 30), (30, 150, 235), (60, 130, 60), (50, 50, 160)])
        look = meshes.wall_look(np.random.default_rng(_seed(appearance_seed, "walls")), wall_col, band)
        self.light = shading.PlantLook.sample(np.random.default_rng(_seed(appearance_seed, "light")), layout)
        for b in layout.boxes:
            brng = np.random.default_rng(_seed(appearance_seed, b.id))
            if b.kind == "wall":
                inner, keepout = _wall_side(b, layout)
                m = meshes.wall(brng, b.length, b.width, b.height, wall_col, band, look, inner, keepout)
            elif b.kind == "dock_door":
                m = meshes.dock_door(brng, b.length, b.width, b.height, b.id in self.light.open_doors)
            else:
                m = meshes.STATIC_BUILDERS[b.kind](brng, b.length, b.width, b.height)
            verts, cols = m.transformed(b.x, b.y, b.theta)
            self.static.append(
                Entity(
                    verts, cols, id=b.id, mats=m.materials(), smooth=m.smooth_flags(), casts=m.shadow_flags()
                )
            )
        walls = [b.height for b in layout.boxes if b.kind == "wall"]
        roof_z = max(walls) if walls else 8.0
        srng = np.random.default_rng(_seed(appearance_seed, "signs"))
        sign_look = (
            meshes.pick(srng, [(25, 195, 240), (150, 90, 30), (60, 140, 40), (235, 235, 235)]),
            meshes.pick(srng, [(30, 30, 30), (240, 240, 240)]),
        )
        for k, (x, y, theta, across) in enumerate(_aisle_ends(layout)):
            m = meshes.aisle_sign(srng, across, float(srng.uniform(4.8, 5.8)), roof_z - 0.25, sign_look)
            verts, cols = m.transformed(x, y, theta)
            self.static.append(
                Entity(
                    verts,
                    cols,
                    id=f"sign_{k}",
                    mats=m.materials(),
                    smooth=m.smooth_flags(),
                    casts=m.shadow_flags(),
                )
            )
        if walls:  # roof structure (the roof itself is a texture: see shading.PlantLights)
            lamps = shading.lamp_positions(layout.width, layout.height, self.light.pitch)
            m = meshes.roof(
                np.random.default_rng(_seed(appearance_seed, "roof")),
                layout.width,
                layout.height,
                max(walls),
                [b.x for b in layout.boxes if b.kind == "column"],
                np.unique(lamps[:, 0]),
                np.unique(lamps[:, 1]),
            )
            verts, cols = m.arrays()
            self.static.append(
                Entity(
                    verts,
                    cols,
                    id="roof",
                    mats=m.materials(),
                    smooth=m.smooth_flags(),
                    casts=m.shadow_flags(),
                )
            )
        base = meshes.pick(rng, [(125, 128, 130), (100, 105, 105), (150, 150, 145), (105, 115, 100)])
        self.floor = Floor(paint_layout(floor_texture(layout.width, layout.height, rng, base), layout, rng))
        self._floor_base = base
        self._plant: shading.PlantLights | None = None
        self._shaded_floor: Floor | None = None

    @property
    def plant(self) -> shading.PlantLights:
        """Lamps, roof and baked static shadows, built on first use (shaded style only)."""
        if self._plant is None:
            self._plant = shading.PlantLights(
                self.world.layout, self.static, _seed(self.seed, "lamps"), self.light
            )
        return self._plant

    @property
    def shaded_floor(self) -> Floor:
        """Concrete and epoxy floors with their finishes, built on first use (shaded style only)."""
        if self._shaded_floor is None:
            rng = np.random.default_rng(_seed(self.seed, "floor"))
            tex, finish = shaded_floor_textures(self.world.layout, rng, self._floor_base)
            self._shaded_floor = Floor(tex, finish=finish)
        return self._shaded_floor

    def _local(self, key: tuple, builder) -> tuple[np.ndarray, ...]:
        if key not in self._cache:
            mesh = builder(np.random.default_rng(_seed(self.seed, *key[:2])))
            verts, cols = mesh.arrays()
            smooth = mesh.smooth_flags()
            vn = gpu.vertex_normals(verts, gpu.face_normals(verts), smooth) if smooth.any() else None
            self._cache[key] = (verts, cols, mesh.materials(), smooth, vn)
        return self._cache[key]

    def _entity(self, key, builder, pose: Pose2D, cls: str | None, oid: str, z: float = 0.0) -> Entity:
        verts, cols, mats, smooth, vn = self._local(key, builder)
        out = meshes.transform(verts, pose.x, pose.y, pose.theta)
        if z:
            out[..., 2] += z
        if vn is not None:
            vn = meshes.transform(vn, 0.0, 0.0, pose.theta)  # rotation only
        return Entity(out, cols, cls, oid, pose, mats, smooth, vnormals=vn)

    def build(self, viewer_id: str | None = None, hide_own_load: bool = True) -> Scene:
        w = self.world
        viewer = w.robots[viewer_id].pose if viewer_id else None

        def near(x: float, y: float) -> bool:
            return viewer is None or math.hypot(x - viewer.x, y - viewer.y) < self.max_range

        ents = list(self.static)
        if len(self._cache) > 500:  # long simulations: forget loads that have left the plant
            gone = [k for k in self._cache if k[1] in ("pallet", "cart", "goods") and k[0] not in w.loads]
            for k in gone:
                del self._cache[k]
        for ld in w.loads.values():
            if not near(ld.pose.x, ld.pose.y) or (hide_own_load and viewer_id and ld.carried_by == viewer_id):
                continue
            z = 0.04 if ld.carried_by else 0.0
            builder = meshes.pallet if ld.kind == "pallet" else meshes.cart
            ents.append(self._entity((ld.id, ld.kind), builder, ld.pose, ld.kind, ld.id, z))
            if ld.kind == "pallet":  # goods are drawn on top but are not part of the pallet annotation
                ents.append(
                    self._entity((ld.id, "goods"), meshes.pallet_goods, ld.pose, None, ld.id + ":goods", z)
                )
        for h in w.humans:
            if near(h.x, h.y):
                phase_bin = (
                    int(((h.x + h.y) * 4.0) % (2 * math.pi) / (2 * math.pi) * 8) if getattr(h, "v", 0) else 0
                )
                phase = phase_bin / 8 * 2 * math.pi
                ents.append(
                    self._entity(
                        (h.id, "person", phase_bin),
                        lambda rng, p=phase: meshes.person(rng, p),
                        Pose2D(h.x, h.y, h.theta),
                        "person",
                        h.id,
                    )
                )
        for f in w.forklifts:
            if near(f.pose.x, f.pose.y):
                ents.append(
                    self._entity(
                        (f.id, "forklift"),
                        lambda rng, f=f: meshes.forklift(rng, f.length, f.width),
                        f.pose,
                        "forklift",
                        f.id,
                    )
                )
        for r in w.robots.values():
            if r.id != viewer_id and near(r.pose.x, r.pose.y):
                s = r.spec
                ents.append(
                    self._entity(
                        (r.id, "robot"),
                        lambda rng, s=s: meshes.robot(rng, s.kind, s.length, s.width, s.height),
                        r.pose,
                        "robot",
                        r.id,
                    )
                )
        return Scene(ents, self.floor, plant=self.plant, shaded_floor=self.shaded_floor)


# ---------------------------------------------------------------------- rasteriser
def _clip_near(poly: np.ndarray) -> np.ndarray:
    """Sutherland-Hodgman against z >= NEAR for a camera-space polygon (N,3)."""
    out = []
    n = len(poly)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        ina, inb = a[2] >= NEAR, b[2] >= NEAR
        if ina:
            out.append(a)
        if ina != inb:
            t = (NEAR - a[2]) / (b[2] - a[2])
            out.append(a + t * (b - a))
    return np.array(out)


class Renderer:
    def __init__(self, intrinsics: CameraIntrinsics = DEFAULT_INTRINSICS) -> None:
        self.intr = intrinsics
        self._super: dict[int, Renderer] = {}
        i = intrinsics
        self._u = np.arange(i.width, dtype=np.float64)
        self._v = np.arange(i.height, dtype=np.float64)
        self._xn = ((self._u - i.cx) / i.fx).astype(np.float32)
        self._yn = ((self._v - i.cy) / i.fy).astype(np.float32)
        self._mask = np.zeros((i.height, i.width), np.uint8)

    def supersampled(self, factor: int) -> Renderer:
        """Renderer of the same camera at `factor` times the resolution (pixel centres line up)."""
        if factor <= 1:
            return self
        if factor not in self._super:
            i = self.intr
            hi = CameraIntrinsics(
                i.width * factor,
                i.height * factor,
                i.fx * factor,
                i.fy * factor,
                (i.cx + 0.5) * factor - 0.5,
                (i.cy + 0.5) * factor - 0.5,
            )
            self._super[factor] = Renderer(hi)
        return self._super[factor]

    def _draw_floor(self, floor: Floor, background, centre: np.ndarray, rot: np.ndarray) -> np.ndarray:
        right, down, fwd = rot.astype(np.float32)
        xn, yn = self._xn[None, :], self._yn[:, None]
        dz = right[2] * xn + down[2] * yn + fwd[2]
        below = dz < -1e-3
        t = np.where(below, -float(centre[2]) / np.where(below, dz, -1.0), 1e4).astype(np.float32)
        mx = (float(centre[0] - floor.origin[0]) + t * (right[0] * xn + down[0] * yn + fwd[0])) / FLOOR_RES
        my = (float(centre[1] - floor.origin[1]) + t * (right[1] * xn + down[1] * yn + fwd[1])) / FLOOR_RES
        border = cv2.BORDER_WRAP if floor.wrap else cv2.BORDER_CONSTANT
        if floor.wrap:
            th, tw = floor.texture.shape[:2]
            mx, my = np.mod(mx, tw).astype(np.float32), np.mod(my, th).astype(np.float32)
        img = cv2.remap(
            floor.texture,
            mx.astype(np.float32),
            my.astype(np.float32),
            cv2.INTER_LINEAR,
            borderMode=border,
            borderValue=background,
        )
        bg = np.array(background).astype(img.dtype)  # what `img[~below] = background` casts to
        np.copyto(img, bg, where=~below[..., None])
        return img

    def render(self, scene: Scene, cam: CameraPose, lighting: Lighting | None = None) -> _Raster:
        """Flat-shaded frame plus the buffers the ground truth is computed from."""
        lighting = lighting or Lighting()
        centre = np.array([cam.x, cam.y, cam.z])
        rot = camera_rotation(cam.yaw, cam.pitch, cam.roll)
        light = np.array(lighting.direction, float)
        light /= np.linalg.norm(light)

        img = self._draw_floor(scene.floor, scene.background, centre, rot)
        floor_gain = np.array(lighting.tint) * (lighting.ambient + lighting.diffuse * light[2])
        img = cv2.multiply(img, (float(floor_gain[0]), float(floor_gain[1]), float(floor_gain[2]), 1.0))

        g = self._geometry(scene, centre, rot)
        if g.keep is None:
            return _Raster(img, g.zinv, g.ids, {})
        shade = lighting.ambient + lighting.diffuse * np.clip(g.normals @ light, 0.0, None)
        face_colors = np.clip(g.colors * shade[:, None] * np.array(lighting.tint), 0, 255).astype(np.uint8)
        ids, face_buf = g.ids, g.face_buf
        if compose is not None and g.compiled:
            compose(img, ids, face_buf, face_colors, g.owner.astype(np.int64))
            return _Raster(img, g.zinv, ids, g.polys)
        drawn = face_buf > 0
        idx = face_buf[drawn] - 1
        img[drawn] = face_colors[idx]
        ids[drawn] = g.owner[idx]
        return _Raster(img, g.zinv, ids, g.polys)

    def render_shaded(self, scene: Scene, cam: CameraPose, look: shading.Shading) -> np.ndarray:
        """Linear HDR frame (h, w, 3) of the shaded renderer (`shading.py`); needs `scene.plant`."""
        plant = scene.plant
        if plant is None:
            raise ValueError("the shaded renderer needs the plant lighting (Scene.plant)")
        intr = self.intr
        centre = np.array([cam.x, cam.y, cam.z])
        rot = camera_rotation(cam.yaw, cam.pitch, cam.roll)
        g = self._geometry(scene, centre, rot)

        # floor albedo and the roof (direct and mirrored in the floor): texture look-ups
        fl = scene.shaded_floor or scene.floor
        floor = self._draw_floor(fl, (0, 0, 0), centre, rot)
        if fl.finish is not None:
            finish = self._draw_floor(
                replace(fl, texture=fl.finish), tuple(DEFAULT_FINISH.tolist()), centre, rot
            )
        else:
            finish = np.empty((*floor.shape[:2], 4), np.uint8)
            finish[:] = DEFAULT_FINISH
        right, down, fwd = rot.astype(np.float32)
        xn, yn = self._xn[None, :], self._yn[:, None]
        d = [right[k] * xn + down[k] * yn + fwd[k] for k in range(3)]
        dz = np.where(np.abs(d[2]) < 1e-6, np.float32(1e-6), d[2])
        sky = self._plane_lookup(plant.roof_tex, centre, d, dz, plant.roof)
        # the mirrored roof is blurred anyway: half resolution (the kernel reads [y >> 1, x >> 1])
        half = [a[::2, ::2] for a in d]
        refl = self._plane_lookup(plant.roof_blur, centre, half, dz[::2, ::2], -plant.roof)
        # a polished floor smears reflections along the view direction (vertical in the image),
        # a coated one much less: the floor's roughness picks between the two
        hr = refl.shape[0]
        refl_sharp = cv2.GaussianBlur(refl, (0, 0), sigmaX=0.5, sigmaY=hr * REFL_SHARP)
        refl = cv2.GaussianBlur(refl, (0, 0), sigmaX=max(0.5, hr / 300), sigmaY=hr / 18)

        n_faces = 0 if g.keep is None else len(g.keep)
        if n_faces:
            ents = scene.entities
            counts = [len(e.verts) for e in ents]
            all_verts = np.concatenate([e.verts for e in ents])[g.keep]
            mats = np.concatenate(
                [e.mats if e.mats is not None else np.zeros(len(e.verts), np.int64) for e in ents]
            )[g.keep]
            seeds = np.concatenate(
                [
                    (np.arange(n, dtype=np.int64) * 7919 + _seed(e.id)) & 0x3FFFFFFF
                    for e, n in zip(ents, counts, strict=True)
                ]
            )[g.keep]
            origin, u, v, ext = shading.face_frames(all_verts, g.normals)
            albedo = shading.SRGB_TO_LINEAR[np.clip(np.rint(g.colors), 0, 255).astype(np.intp)]
            # rounded parts: corner normals and their plane coordinates, for smooth shading
            # (only the visible faces of entities that have any)
            starts = np.concatenate([[0], np.cumsum(counts)])
            local = g.keep - starts[g.owner]
            smooth = np.zeros(n_faces, np.int64)
            corner_n = np.repeat(g.normals[:, None, :], 4, axis=1)
            for o in np.unique(g.owner):
                e = ents[o]
                if e.smooth is None or not e.smooth.any():
                    continue
                sel = np.flatnonzero(g.owner == o)
                sel = sel[e.smooth[local[sel]]]
                if sel.size:
                    smooth[sel] = 1
                    corner_n[sel] = e.corner_normals()[local[sel]]
            rel = all_verts - origin[:, None, :]
            corner_ab = np.stack([np.einsum("fkc,fc->fk", rel, u), np.einsum("fkc,fc->fk", rel, v)], axis=2)
        else:
            origin = u = v = albedo = g.normals = np.zeros((1, 3))
            ext = np.zeros((1, 4))
            mats = seeds = smooth = np.zeros(1, np.int64)
            corner_n, corner_ab = np.zeros((1, 4, 3)), np.zeros((1, 4, 2))
        moving = [e for e in scene.entities if e.pose is not None]
        ahead = (centre[0] + 6.0 * math.cos(cam.yaw), centre[1] + 6.0 * math.sin(cam.yaw))
        dyn, dyn_origin = plant.dynamic_occlusion(moving, *ahead)
        p = plant.vector(look)
        out = np.empty((intr.height, intr.width, 3))
        shading.shade(
            out, g.face_buf, g.zinv, self._xn.astype(np.float64), self._yn.astype(np.float64), centre,
            np.ascontiguousarray(rot), np.ascontiguousarray(g.normals), np.ascontiguousarray(albedo),
            mats.astype(np.int64), origin, u, v, ext, seeds.astype(np.int64), shading.MAT_SPEC,
            smooth, np.ascontiguousarray(corner_n), np.ascontiguousarray(corner_ab),
            floor, finish, shading.SRGB_TO_LINEAR, sky, refl, refl_sharp, plant.occ, *plant.occ_origin, plant.occ_res, plant.wide, *plant.wide_origin, plant.wide_res,
            dyn, *dyn_origin, shading.DYN_RES, shading.OCC_LAYERS, plant.grid, p,
        )  # fmt: skip
        return out

    @staticmethod
    def _plane_lookup(tex: np.ndarray, centre: np.ndarray, d, dz: np.ndarray, z: float) -> np.ndarray:
        """Texture of the horizontal plane at height `z` along every pixel ray."""
        t = np.float32(z - centre[2]) / dz
        res = np.float32(shading.CEIL_RES)
        mx = (np.float32(centre[0]) + t * d[0]) / res
        my = (np.float32(centre[1]) + t * d[1]) / res
        return cv2.remap(tex, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def _geometry(self, scene: Scene, centre: np.ndarray, rot: np.ndarray) -> _Geometry:
        """Visible faces, their inverse depth and the per-pixel face index."""
        intr = self.intr
        w, h = intr.width, intr.height
        zinv = np.zeros((h, w))
        face_buf = np.zeros((h, w), np.int32)  # 0 = no face
        ids = np.full((h, w), -1, np.int32)
        empty = _Geometry(zinv, face_buf, ids, {})
        if not scene.entities:
            return empty
        verts = np.concatenate([e.verts for e in scene.entities])
        colors = np.concatenate([e.colors for e in scene.entities])
        owner = np.repeat(np.arange(len(scene.entities)), [len(e.verts) for e in scene.entities])

        normals = np.cross(verts[:, 2] - verts[:, 0], verts[:, 3] - verts[:, 1])
        facing = np.einsum("ij,ij->i", normals, centre - verts[:, 0]) > 0
        if to_camera is not None and verts.dtype == np.float64:
            cam_v = to_camera(verts, centre, np.ascontiguousarray(rot))
        else:
            cam_v = (verts - centre) @ rot.T
        z = cam_v[..., 2]
        tx = (w / 2 + 2) / intr.fx
        ty = (h / 2 + 2) / intr.fy
        x_c, y_c = cam_v[..., 0], cam_v[..., 1]
        outside = (
            (z < NEAR).all(1)
            | (z > FAR).all(1)
            | (x_c > z * tx).all(1)
            | (x_c < -z * tx).all(1)
            | (y_c > z * ty).all(1)
            | (y_c < -z * ty).all(1)
        )
        keep = np.flatnonzero(facing & ~outside)
        if keep.size == 0:
            return empty
        cam_v, z, normals, owner = cam_v[keep], z[keep], normals[keep], owner[keep]
        normals = normals / (np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12)
        colors = colors[keep]

        # inverse depth of a plane is affine in pixel coordinates: 1/z = a*u + b*v + c
        n_cam = normals @ rot.T
        d = np.einsum("ij,ij->i", n_cam, cam_v[:, 0])
        d = np.where(np.abs(d) < 1e-9, 1e-9, d)
        pa = n_cam[:, 0] / (intr.fx * d)
        pb = n_cam[:, 1] / (intr.fy * d)
        pc = (n_cam[:, 2] - n_cam[:, 0] * intr.cx / intr.fx - n_cam[:, 1] * intr.cy / intr.fy) / d

        zs = np.maximum(z, NEAR)
        proj = np.empty((len(keep), 4, 2))
        proj[..., 0] = intr.fx * cam_v[..., 0] / zs + intr.cx
        proj[..., 1] = intr.fy * cam_v[..., 1] / zs + intr.cy
        needs_clip = (z < NEAR).any(1)
        lo = proj.min(1)
        hi = proj.max(1)

        # skip sub-pixel slivers early (cheap vectorised test instead of a fill call each)
        visible_face = needs_clip | (
            (hi[:, 0] > -1) & (lo[:, 0] < w) & (hi[:, 1] > -1) & (lo[:, 1] < h) & ((hi - lo).max(1) > 1.0)
        )

        annotated = np.array([e.cls is not None for e in scene.entities])
        # pixel bounds and fixed-point vertices for all unclipped faces at once
        box_lo = np.clip(np.floor(lo), 0, (w, h)).astype(int)
        box_hi = np.clip(np.floor(hi) + 2, 0, (w, h)).astype(int)
        fixed = np.rint((proj - box_lo[:, None, :]) * (1 << _SHIFT)).astype(np.int32)
        polys: dict[int, list[np.ndarray]] = {}
        mask_buf = self._mask
        geo = _Geometry(zinv, face_buf, ids, polys, keep, normals, owner, colors)
        if raster_faces is not None:
            self._raster_compiled(
                np.flatnonzero(visible_face), needs_clip, cam_v, proj, fixed, box_lo, box_hi,
                owner, annotated, pa, pb, pc, zinv, face_buf, polys,
            )  # fmt: skip
            geo.compiled = True
            return geo
        # plain Python scalars: indexing numpy arrays one element at a time dominates this loop
        owners, clips, ann = owner.tolist(), needs_clip.tolist(), annotated.tolist()
        lo_l, hi_l = box_lo.tolist(), box_hi.tolist()
        pa_l, pb_l, pc_l = pa.tolist(), pb.tolist(), pc.tolist()
        us, vs = self._u, self._v
        for k in np.flatnonzero(visible_face).tolist():
            o = owners[k]
            if clips[k]:
                c3 = _clip_near(cam_v[k])
                if len(c3) < 3:
                    continue
                pts = np.stack(
                    [intr.fx * c3[:, 0] / c3[:, 2] + intr.cx, intr.fy * c3[:, 1] / c3[:, 2] + intr.cy], axis=1
                )
                u0, v0 = np.clip(np.floor(pts.min(0)), 0, (w, h)).astype(int).tolist()
                u1, v1 = np.clip(np.floor(pts.max(0)) + 2, 0, (w, h)).astype(int).tolist()
                ip = np.rint((pts - (u0, v0)) * (1 << _SHIFT)).astype(np.int32)
            else:
                pts, ip = proj[k], fixed[k]
                u0, v0 = lo_l[k]
                u1, v1 = hi_l[k]
            if ann[o]:
                polys.setdefault(o, []).append(pts)
            if u0 >= u1 or v0 >= v1:
                continue
            mask = mask_buf[v0:v1, u0:u1]
            mask.fill(0)
            cv2.fillConvexPoly(mask, ip, 1, cv2.LINE_8, _SHIFT)
            depth = (pa_l[k] * us[u0:u1])[None, :] + (pb_l[k] * vs[v0:v1] + pc_l[k])[:, None]
            zroi = zinv[v0:v1, u0:u1]
            sel = mask.view(bool)
            sel &= depth > zroi
            np.copyto(zroi, depth, where=sel)
            np.copyto(face_buf[v0:v1, u0:u1], k + 1, where=sel)
        return geo

    def _raster_compiled(
        self, vis, needs_clip, cam_v, proj, fixed, box_lo, box_hi, owner, annotated, pa, pb, pc,
        zinv, face_buf, polys,
    ) -> None:  # fmt: skip
        """The loop of `render` in one compiled call (`raster.raster_faces`), same pixels.

        Faces crossing the near plane are clipped here first (a handful per frame)."""
        intr = self.intr
        h, w = zinv.shape
        verts = np.zeros((len(vis), 8, 2), np.int32)
        verts[:, :4] = fixed[vis]
        nverts = np.full(len(vis), 4, np.int64)
        boxes = np.concatenate([box_lo[vis], box_hi[vis]], axis=1).astype(np.int64)
        keep = np.ones(len(vis), bool)
        clipped: dict[int, np.ndarray] = {}
        for j in np.flatnonzero(needs_clip[vis]).tolist():
            k = int(vis[j])
            c3 = _clip_near(cam_v[k])
            if len(c3) < 3:
                keep[j] = False
                continue
            pts = np.stack(
                [intr.fx * c3[:, 0] / c3[:, 2] + intr.cx, intr.fy * c3[:, 1] / c3[:, 2] + intr.cy], axis=1
            )
            u0, v0 = np.clip(np.floor(pts.min(0)), 0, (w, h)).astype(int).tolist()
            u1, v1 = np.clip(np.floor(pts.max(0)) + 2, 0, (w, h)).astype(int).tolist()
            ip = np.rint((pts - (u0, v0)) * (1 << _SHIFT)).astype(np.int32)
            verts[j, : len(ip)] = ip
            nverts[j] = len(ip)
            boxes[j] = (u0, v0, u1, v1)
            clipped[k] = pts
        for j in np.flatnonzero(keep & annotated[owner[vis]]).tolist():
            k = int(vis[j])
            polys.setdefault(int(owner[k]), []).append(clipped.get(k, proj[k]))
        sel = np.flatnonzero(keep)
        raster_faces(
            verts[sel], nverts[sel], boxes[sel], vis[sel].astype(np.int64),
            np.ascontiguousarray(pa), np.ascontiguousarray(pb), np.ascontiguousarray(pc),
            _SHIFT, zinv, face_buf, self._mask,
        )  # fmt: skip


# ---------------------------------------------------------------------- sensor effects
@functools.lru_cache(maxsize=8)
def _vignette(h: int, w: int, strength: float) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r2 = ((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2
    gain = (1.0 - strength * r2 / 2)[..., None]
    gain.flags.writeable = False
    return gain


def apply_effects(img: np.ndarray, fx: Effects, rng: np.random.Generator) -> np.ndarray:
    h, w = img.shape[:2]
    out = img
    if fx.blur_sigma > 0.05:
        out = cv2.GaussianBlur(out, (0, 0), fx.blur_sigma)
    if fx.motion_blur > 1:
        out = cv2.blur(out, (fx.motion_blur, 1))
    lut = np.clip(((np.arange(256) / 255.0) ** fx.gamma) * 255.0 * fx.gain, 0, 255).astype(np.uint8)
    out = cv2.LUT(out, lut)
    out = out.astype(np.float32)
    if fx.vignette > 0:
        out *= _vignette(h, w, fx.vignette)
    if fx.noise_sigma > 0:
        out += rng.standard_normal((h, w, 1), dtype=np.float32) * fx.noise_sigma
        out += rng.standard_normal((h, w, 3), dtype=np.float32) * (fx.noise_sigma * 0.4)
    return np.clip(out, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------------- ground truth
def annotate(
    scene: Scene,
    raster: _Raster,
    viewer: Pose2D,
    intr: CameraIntrinsics,
    cam: CameraPose,
    mount_x: float,
    min_pixels: int = 12,
    warp: LensWarp | None = None,
) -> list[Annotation]:
    out: list[Annotation] = []
    h, w = raster.ids.shape
    rot = camera_rotation(cam.yaw, cam.pitch, cam.roll)
    centre = np.array([cam.x, cam.y, cam.z])
    counts = np.bincount(raster.ids[raster.ids >= 0], minlength=len(scene.entities))
    full = np.zeros((h, w), np.uint8)
    cam_robot = Pose2D(mount_x, 0.0, 0.0)
    for idx, polys in raster.polys.items():
        visible = int(counts[idx])
        if visible < min_pixels:
            continue
        ent = scene.entities[idx]
        full.fill(0)
        for p in polys:
            q = np.rint(np.clip(p, -1e5, 1e5) * (1 << _SHIFT)).astype(np.int32)
            cv2.fillConvexPoly(full, q, 1, cv2.LINE_8, _SHIFT)
        allpts = np.concatenate(polys)
        (ax0, ay0), (ax1, ay1) = allpts.min(0), allpts.max(0)
        inside = max(0.0, min(ax1, w) - max(ax0, 0)) * max(0.0, min(ay1, h) - max(ay0, 0))
        trunc = 1.0 - inside / max(1e-6, (ax1 - ax0) * (ay1 - ay0))
        bx, by, bw, bh = cv2.boundingRect((raster.ids == idx).view(np.uint8))
        total = int(np.count_nonzero(full))
        # truncation hides pixels too: scale the in-image pixel count back to the whole object
        visibility = min(1.0, visible / max(1, total)) * (1.0 - trunc)
        rel = ent.pose.relative_to(viewer)
        dist = math.hypot(rel.x - mount_x, rel.y)
        ann = Annotation(
            ent.cls,
            ent.id,
            (float(bx), float(by), float(bx + bw), float(by + bh)),
            float(visibility),
            float(trunc),
            float(dist),
            (rel.x, rel.y),
        )
        if ent.cls in LOAD_CLASSES and ent.standard_load:
            local_cam = cam_robot.relative_to(rel)
            theta = wrap_angle(rel.theta + (math.pi if local_cam.x > 0 else 0.0))
            half = abs(KEYPOINTS_3D[ent.cls][0, 0])
            face_half = 0.6 if ent.cls == "pallet" else half
            view = math.atan2(abs(local_cam.y), abs(local_cam.x) - face_half)
            ann.pose = (rel.x, rel.y, theta)
            ann.view_angle = float(view)
            ann.kp_3d = KEYPOINTS_3D[ent.cls].copy()
            lifted = float(ent.verts[..., 2].min())
            wx = ent.pose.theta + (math.pi if local_cam.x > 0 else 0.0)
            pts = load_points(ent.cls, ent.pose.x, ent.pose.y, wx)
            pts[:, 2] += lifted
            pc = (pts - centre) @ rot.T
            zc = np.maximum(pc[:, 2], 1e-3)
            uv = np.stack([intr.fx * pc[:, 0] / zc + intr.cx, intr.fy * pc[:, 1] / zc + intr.cy], axis=1)
            if warp is not None:
                uv = warp.forward(uv)
            vis = np.zeros(len(uv), np.uint8)
            if view < KP_FACE_MAX_ANGLE:
                for k, (u, v) in enumerate(uv):
                    if pc[k, 2] < NEAR or not (-0.5 <= u < w - 0.5 and -0.5 <= v < h - 0.5):
                        continue
                    ui, vi = int(round(u)), int(round(v))
                    patch = raster.zinv[max(0, vi - 1) : vi + 2, max(0, ui - 1) : ui + 2]
                    vis[k] = 2 if patch.min() <= 1.0 / max(NEAR, pc[k, 2] - 0.08) else 1
            ann.keypoints, ann.kp_vis = uv, vis
        out.append(ann)
    return out


def render_scene(
    renderer: Renderer,
    scene: Scene,
    viewer: Pose2D,
    mount: CameraMount,
    params: DomainParams | None = None,
    rng: np.random.Generator | None = None,
    ground_truth: bool = True,
    sensor: bool = False,
):
    """Render `scene` from a robot at `viewer` with a camera at `mount`.

    Returns (image, ground truth) at the resolution of `renderer` (what perception gets).
    The shaded style renders the sensor at `params.supersample` times that resolution,
    applies the sensor effects there and downsamples; with `sensor=True` that full
    sensor frame is returned as a third value (the dashboard view)."""
    params = params or DomainParams()
    rng = rng or np.random.default_rng(0)
    true_mount = replace(
        mount,
        height=mount.height + params.height_offset,
        pitch=mount.pitch + params.pitch,
        roll=mount.roll + params.roll,
    )
    c = viewer.compose(Pose2D(true_mount.x, 0.0, 0.0))
    cam = CameraPose(c.x, c.y, true_mount.height, viewer.theta, true_mount.pitch, true_mount.roll)
    intr = renderer.intr
    warp = LensWarp(intr, params.effects) if params.effects.warped else None
    if params.style == "shaded" and scene.plant is not None:
        k = max(1, params.supersample)
        fx = params.effects
        if k > 1:  # effects are specified at the output resolution
            fx = replace(
                fx,
                blur_sigma=fx.blur_sigma * k,
                motion_blur=fx.motion_blur * k,
                noise_sigma=fx.noise_sigma * k,
            )
        sensor_renderer = renderer.supersampled(k)
        if gpu.available():
            full = gpu.render_sensor(scene, cam, sensor_renderer.intr, params.shading, fx, rng)
        else:
            hdr = sensor_renderer.render_shaded(scene, cam, params.shading)
            full = shading.sensor(hdr, params.shading, fx, rng)
        if warp is not None:  # the optics and the read-out work on the sensor frame
            full = LensWarp(intr, params.effects, k).image(full)
        img = cv2.resize(full, (intr.width, intr.height), interpolation=cv2.INTER_AREA) if k > 1 else full
        img = camera_output(img, params.effects)
        # the ground truth comes from a flat raster at the output resolution: same geometry
        anns = []
        if ground_truth:
            raster = renderer.render(scene, cam)
            raster = warp.raster(raster) if warp is not None else raster
            anns = annotate(scene, raster, viewer, intr, cam, mount.x, warp=warp)
    else:
        raster = renderer.render(scene, cam, params.lighting)
        raster = warp.raster(raster) if warp is not None else raster
        anns = annotate(scene, raster, viewer, intr, cam, mount.x, warp=warp) if ground_truth else []
        img = full = apply_effects(raster.image, params.effects, rng)
    gt = FrameGT(anns, intr, mount, true_mount)
    return (img, gt, full) if sensor else (img, gt)


class LensWarp:
    """Radial distortion and rolling-shutter skew of a camera, as a map from ideal pinhole
    pixels to the pixels of the real image (at `intr`), and back for `cv2.remap`."""

    def __init__(self, intr: CameraIntrinsics, fx: Effects, scale: float = 1.0) -> None:
        self.fx, self.fy = intr.fx * scale, intr.fy * scale
        self.cx, self.cy = (intr.cx + 0.5) * scale - 0.5, (intr.cy + 0.5) * scale - 0.5
        self.w, self.h = int(round(intr.width * scale)), int(round(intr.height * scale))
        self.k1, self.k2 = fx.k1, fx.k2
        self.shift = fx.rolling * scale

    def forward(self, uv: np.ndarray) -> np.ndarray:
        """Ideal pixels (N,2) -> pixels of the distorted, skewed image."""
        uv = np.asarray(uv, float)
        x, y = (uv[:, 0] - self.cx) / self.fx, (uv[:, 1] - self.cy) / self.fy
        r2 = x * x + y * y
        f = 1.0 + self.k1 * r2 + self.k2 * r2 * r2
        u, v = x * f * self.fx + self.cx, y * f * self.fy + self.cy
        return np.stack([u + self.shift * (v / max(1, self.h - 1) - 0.5), v], axis=1)

    def maps(self) -> tuple[np.ndarray, np.ndarray]:
        """For every pixel of the real image, where to sample the ideal one."""
        v, u = np.mgrid[0 : self.h, 0 : self.w].astype(np.float64)
        u = u - self.shift * (v / max(1, self.h - 1) - 0.5)
        xd, yd = (u - self.cx) / self.fx, (v - self.cy) / self.fy
        x, y = xd.copy(), yd.copy()
        for _ in range(6):  # invert the radial model by fixed-point iteration
            r2 = x * x + y * y
            f = 1.0 + self.k1 * r2 + self.k2 * r2 * r2
            x, y = xd / f, yd / f
        return (x * self.fx + self.cx).astype(np.float32), (y * self.fy + self.cy).astype(np.float32)

    def image(self, img: np.ndarray, nearest: bool = False, fill: float = 0) -> np.ndarray:
        mx, my = self.maps()
        interp = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
        border = cv2.BORDER_CONSTANT if nearest else cv2.BORDER_REPLICATE
        return cv2.remap(img, mx, my, interp, borderMode=border, borderValue=fill)

    def raster(self, r: _Raster) -> _Raster:
        """The flat raster the ground truth is read from, seen through this camera."""
        ids = self.image(r.ids.astype(np.float32), nearest=True, fill=-1)
        zinv = self.image(r.zinv.astype(np.float32), nearest=True, fill=0).astype(r.zinv.dtype)
        img = self.image(r.image) if r.image is not None else None
        polys = {k: [self.forward(p) for p in v] for k, v in r.polys.items()}
        return _Raster(img, zinv, ids.astype(r.ids.dtype), polys)


def camera_output(img: np.ndarray, fx: Effects) -> np.ndarray:
    """What the camera's processing does at its output resolution: sharpening (halos at
    edges, amplified noise) and JPEG compression."""
    if fx.auto_meter:
        # Partial grey-world correction: retain the illuminant without letting
        # coloured walls or one bright doorway dominate the camera response.
        sample = cv2.resize(img, (24, 18), interpolation=cv2.INTER_AREA)
        channels = np.clip(sample, 23, 225).mean(axis=(0, 1))
        grey = channels.mean()
        exposure = np.clip((126 / grey) ** 0.62, 0.83, 1.48)
        gain = exposure * np.clip((grey / channels) ** 0.45, 0.89, 1.13)
        signal = np.arange(256)[:, None] * gain
        lut = np.clip((signal - 80) * 1.09 + 80, 0, 255).astype(np.uint8)
        img = cv2.LUT(img, lut.reshape(256, 1, 3))
    if fx.sharpen > 0:
        blur = cv2.GaussianBlur(img, (0, 0), 1.0)
        img = cv2.addWeighted(img, 1.0 + fx.sharpen, blur, -fx.sharpen, 0.0)
    if fx.jpeg_quality > 0:
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(fx.jpeg_quality)])
        if ok:
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    return img


def mount_for(kind: str) -> CameraMount:
    spec = SPECS[kind]
    return CameraMount(x=spec.camera_x, height=spec.camera_height)


def render_view(
    world,
    robot_id: str,
    intrinsics: CameraIntrinsics = DEFAULT_INTRINSICS,
    params: DomainParams | None = None,
    scene_cache: WorldScene | None = None,
    renderer: Renderer | None = None,
    rng: np.random.Generator | None = None,
    ground_truth: bool = True,
) -> tuple[np.ndarray, FrameGT]:
    """One-call rendering of what robot `robot_id` sees (pass the caches when calling repeatedly)."""
    scene_cache = scene_cache or WorldScene(world)
    renderer = renderer or Renderer(intrinsics)
    r = world.robots[robot_id]
    return render_scene(
        renderer, scene_cache.build(robot_id), r.pose, mount_for(r.spec.kind), params, rng, ground_truth
    )
