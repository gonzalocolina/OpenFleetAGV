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

import cv2
import numpy as np

from openfleet.common.geometry import Pose2D, wrap_angle
from openfleet.common.specs import SPECS
from openfleet.vision import meshes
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
    noise_sigma: float = 2.0
    vignette: float = 0.1


@dataclass
class DomainParams:
    lighting: Lighting = field(default_factory=Lighting)
    effects: Effects = field(default_factory=Effects)
    pitch: float = 0.0
    roll: float = 0.0
    height_offset: float = 0.0

    @staticmethod
    def sample(rng: np.random.Generator, strength: float = 1.0) -> DomainParams:
        """`strength` 1.0 = plausible plant conditions; > 1 widens every range."""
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
        return DomainParams(
            light,
            fx,
            pitch=float(np.clip(rng.normal(0, 0.006 * s), -0.03, 0.03)),
            roll=float(np.clip(rng.normal(0, 0.004 * s), -0.02, 0.02)),
            height_offset=float(np.clip(rng.normal(0, 0.006 * s), -0.025, 0.025)),
        )


@dataclass
class Entity:
    """A piece of geometry in world coordinates; `cls` set means it is annotated."""

    verts: np.ndarray  # (N,4,3)
    colors: np.ndarray  # (N,3)
    cls: str | None = None
    id: str = ""
    pose: Pose2D | None = None  # entity pose on the floor (world)


@dataclass
class Floor:
    texture: np.ndarray
    wrap: bool = False
    origin: tuple[float, float] = (0.0, 0.0)


@dataclass
class Scene:
    entities: list[Entity]
    floor: Floor
    background: tuple[int, int, int] = (70, 68, 66)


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


# ---------------------------------------------------------------------- floor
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
    return tex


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


def paint_layout(tex: np.ndarray, layout, rng: np.random.Generator) -> np.ndarray:
    """Painted zones, driving lanes, load spots and pedestrian walkways."""
    overlay = tex.copy()
    tints = {"speed_limit": (60, 170, 200), "pedestrian": (90, 160, 90), "docking": (200, 160, 80)}
    for z in layout.zones:
        pts = np.array([_px(x, y) for x, y in z.polygon], np.int32)
        cv2.fillPoly(overlay, [pts], tints.get(z.kind, (150, 150, 150)))
    tex = cv2.addWeighted(overlay, 0.18, tex, 0.82, 0)
    tex[_lane_borders(layout.graph, tex.shape[:2])] = meshes.jitter(rng, (35, 185, 225))
    for a, b in layout.ped_edges:
        cv2.line(
            tex, _px(*layout.ped_nodes[a]), _px(*layout.ped_nodes[b]), meshes.jitter(rng, (80, 140, 60)), 22
        )
    for st in layout.stations.values():
        if st.load_pose is None:
            continue
        x, y, th = st.load_pose
        corners = Pose2D(x, y, th).transform_points(
            np.array([[0.8, 0.6], [-0.8, 0.6], [-0.8, -0.6], [0.8, -0.6]])
        )
        cv2.polylines(tex, [np.array([_px(*c) for c in corners], np.int32)], True, (225, 225, 225), 4)
    return tex


# ---------------------------------------------------------------------- scene from the World
def _seed(*parts: object) -> int:
    return zlib.crc32(":".join(str(p) for p in parts).encode())


class WorldScene:
    """Turns a World into a renderable Scene, caching geometry between frames.

    `appearance_seed` fixes colours/goods/textures: the same object looks the same
    in every frame and from every robot.
    """

    def __init__(self, world, appearance_seed: int = 0, max_range: float = 30.0) -> None:
        self.world = world
        self.seed = appearance_seed
        self.max_range = max_range
        self._cache: dict[tuple, tuple[np.ndarray, np.ndarray]] = {}
        rng = np.random.default_rng(_seed(appearance_seed, "plant"))
        layout = world.layout
        self.static: list[Entity] = []
        wall_col = meshes.pick(rng, [(190, 195, 195), (170, 180, 190), (150, 150, 150), (200, 210, 215)])
        band = meshes.pick(rng, [(140, 90, 30), (30, 150, 235), (60, 130, 60), (50, 50, 160)])
        for b in layout.boxes:
            brng = np.random.default_rng(_seed(appearance_seed, b.id))
            if b.kind == "wall":
                m = meshes.wall(brng, b.length, b.width, b.height, wall_col, band)
            else:
                m = meshes.STATIC_BUILDERS[b.kind](brng, b.length, b.width, b.height)
            verts, cols = m.transformed(b.x, b.y, b.theta)
            self.static.append(Entity(verts, cols, id=b.id))
        base = meshes.pick(rng, [(125, 128, 130), (100, 105, 105), (150, 150, 145), (105, 115, 100)])
        self.floor = Floor(paint_layout(floor_texture(layout.width, layout.height, rng, base), layout, rng))

    def _local(self, key: tuple, builder) -> tuple[np.ndarray, np.ndarray]:
        if key not in self._cache:
            self._cache[key] = builder(np.random.default_rng(_seed(self.seed, *key[:2]))).arrays()
        return self._cache[key]

    def _entity(self, key, builder, pose: Pose2D, cls: str | None, oid: str, z: float = 0.0) -> Entity:
        verts, cols = self._local(key, builder)
        out = meshes.transform(verts, pose.x, pose.y, pose.theta)
        if z:
            out[..., 2] += z
        return Entity(out, cols, cls, oid, pose)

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
        return Scene(ents, self.floor)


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
        i = intrinsics
        self._u = np.arange(i.width, dtype=np.float64)
        self._v = np.arange(i.height, dtype=np.float64)
        self._xn = ((self._u - i.cx) / i.fx).astype(np.float32)
        self._yn = ((self._v - i.cy) / i.fy).astype(np.float32)
        self._mask = np.zeros((i.height, i.width), np.uint8)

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
        intr = self.intr
        lighting = lighting or Lighting()
        w, h = intr.width, intr.height
        centre = np.array([cam.x, cam.y, cam.z])
        rot = camera_rotation(cam.yaw, cam.pitch, cam.roll)
        light = np.array(lighting.direction, float)
        light /= np.linalg.norm(light)

        img = self._draw_floor(scene.floor, scene.background, centre, rot)
        floor_gain = np.array(lighting.tint) * (lighting.ambient + lighting.diffuse * light[2])
        img = cv2.multiply(img, (float(floor_gain[0]), float(floor_gain[1]), float(floor_gain[2]), 1.0))

        zinv = np.zeros((h, w))
        face_buf = np.zeros((h, w), np.int32)  # 0 = no face
        ids = np.full((h, w), -1, np.int32)
        if not scene.entities:
            return _Raster(img, zinv, ids, {})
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
            return _Raster(img, zinv, ids, {})
        cam_v, z, normals, owner = cam_v[keep], z[keep], normals[keep], owner[keep]
        normals = normals / (np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12)
        shade = lighting.ambient + lighting.diffuse * np.clip(normals @ light, 0.0, None)
        face_colors = np.clip(colors[keep] * shade[:, None] * np.array(lighting.tint), 0, 255).astype(
            np.uint8
        )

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
        if raster_faces is not None:
            self._raster_compiled(
                np.flatnonzero(visible_face), needs_clip, cam_v, proj, fixed, box_lo, box_hi,
                owner, annotated, pa, pb, pc, zinv, face_buf, polys,
            )  # fmt: skip
            compose(img, ids, face_buf, face_colors, owner.astype(np.int64))
            return _Raster(img, zinv, ids, polys)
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

        drawn = face_buf > 0
        idx = face_buf[drawn] - 1
        img[drawn] = face_colors[idx]
        ids[drawn] = owner[idx]
        return _Raster(img, zinv, ids, polys)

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
        if ent.cls in LOAD_CLASSES:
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
) -> tuple[np.ndarray, FrameGT]:
    """Render `scene` from a robot at `viewer` with a camera at `mount`."""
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
    raster = renderer.render(scene, cam, params.lighting)
    anns = annotate(scene, raster, viewer, renderer.intr, cam, mount.x) if ground_truth else []
    img = apply_effects(raster.image, params.effects, rng)
    return img, FrameGT(anns, renderer.intr, mount, true_mount)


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
