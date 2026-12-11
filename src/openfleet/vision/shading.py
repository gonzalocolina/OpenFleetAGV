"""Shaded rendering of the robot camera: materials, plant lighting and soft overhead shadows.

`render.Renderer` rasterises faces into a face-index and inverse-depth buffer. This module
turns that buffer into a lit image (deferred shading), per pixel:

* **Lighting.** A grid of ceiling lamps. Their irradiance is precomputed on a 2D grid for
  five surface orientations (up, +-x, +-y) and interpolated per pixel and normal, plus a
  hemispherical ambient term. Glossy materials get a Blinn-Phong highlight towards the
  dominant lamp direction.
* **Shadows.** The lamps are overhead, so occlusion is looked up in a top-down height map
  ("is anything above this point?"), stored as soft layers at fixed heights. Static
  geometry is baked once per plant, moving actors are splatted around the camera every
  frame. This gives contact shadows under pallets, carts, people and vehicles, and dark
  rack bays.
* **Materials.** Procedural textures (wood grain, cardboard, painted and bare steel,
  concrete, corrugated cladding, fabric, stretch film...) in each face's own plane
  coordinates, so no texture coordinates have to be stored, and darker face edges.
* **Rounded parts.** Quads flagged smooth (people, tyres, helmets, drums) interpolate the
  normals at their corners, averaged with their neighbours, and get no darker edges, so a
  tube or a sphere does not show its facets as a checkerboard.
* **Environment.** A roof with girders and lamps, a polished floor that mirrors it
  (Schlick Fresnel), distance haze.

The image is computed in linear light and returned as HDR; `finish` adds bloom, applies a
filmic tone curve and the sRGB transfer function.

The per-pixel kernel `_shade` is plain Python on top of `jit.jitable` helpers and only
uses operations that round identically in Python and in numba (no transcendental
functions, integer hashing kept below 2**63), so the Python function is the bit-exact
reference of the compiled one (see `openfleet.common.jit`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import cv2
import numpy as np

from openfleet.common.jit import jitable, kernel, prange
from openfleet.vision import meshes as M

# ---------------------------------------------------------------------- constants
OCC_RES = 0.05  # m per cell of the occlusion maps
OCC_SIGMA = 0.16  # m, softness of the overhead shadows
OCC_LAYERS = np.array([0.0, 0.15, 0.35, 0.6, 0.9, 1.3, 1.8, 2.4, 3.2, 4.2, 5.4, 7.0])
DYN_LAYERS = 8  # moving actors are below OCC_LAYERS[7] = 2.4 m
DYN_HALF = 10.0  # m, half size of the per-frame occlusion window
DYN_RES = 0.08  # m per cell of the per-frame occlusion window
DYN_SIGMA = 0.2  # m, softness of the shadows of moving actors
WIDE_RES = 0.2  # m per cell of the wide (ambient) occlusion maps
WIDE_SIGMA = 1.3  # m: tall racks and walls darken the floor and each other this far out
WIDE_HEIGHT = 3.0  # m of occluder above a point that count as fully closed in
LAMP_BEAM = 12  # beam shape of the high-bay lamps: cos ** LAMP_BEAM
GRID_RES = 0.25  # m per cell of the lamp irradiance grid
GRID_DZ = 1.25  # m between the height layers of the lamp irradiance grid
LAMP_DROP = 0.4  # m from the roof down to the lamp fittings
LAMP_AREA = 1.0  # m^2: a fitting is no point light, irradiance stays finite right below it
LAMP_OFF = 0.1  # fraction of lamps that are off; the others vary in output
BOUNCE_SIGMA = 2.5  # m: light bounced off the floor evens out over this distance
BOUNCE_HEIGHT = 2.5  # m above the floor at which the bounced light has halved
CEIL_RES = 0.05  # m per texel of the roof texture
LAMP_PITCH = (6.0, 5.0)  # m between high-bay lamps along x and y
LAMP_RADIANCE = 9.0  # linear radiance of a lamp panel (HDR, blooms)
SKY_GAIN = 0.12  # skylight irradiance per m^2 of panel at `sky` = 1, relative to the lamps

# material table: texture amplitude is coded in `_texture`; these are the highlights
#   columns: specular weight, shininess as a number of squarings (2**n), floor-like
MAT_SPEC = np.zeros((M.N_MATERIALS, 2))
for _m, _ks, _n in (
    (M.M_PAINT, 0.10, 5),
    (M.M_PERFORATED, 0.08, 5),
    (M.M_PLASTIC, 0.12, 5),
    (M.M_CRATE, 0.08, 4),
    (M.M_STEEL, 0.22, 6),
    (M.M_WRAP, 0.45, 7),  # stretch film: crisp highlights
    (M.M_SKIN, 0.03, 3),
    (M.M_RUBBER, 0.03, 3),
    (M.M_CARDBOARD, 0.015, 2),
    (M.M_CONCRETE, 0.01, 2),
    (M.M_CLADDING, 0.06, 4),
    (M.M_PANEL, 0.07, 4),
    (M.M_BLOCK, 0.01, 2),
    (M.M_WOOD, 0.01, 2),
    (M.M_FABRIC, 0.0, 1),
    (M.M_REFLECTIVE, 0.05, 3),
):
    MAT_SPEC[_m] = (_ks, _n)

# indices into the parameter vector handed to the kernel
P_AMBIENT, P_LAMP, P_SHADOW, P_GLOSS, P_HAZE, P_SPEC, P_EDGE, P_AO = range(8)
P_TINT = 8  # 3 values, BGR
P_HAZE_COL = 11  # 3 values, BGR linear
P_ROOF = 14  # roof height (m)
P_SIZE = 15  # plant width and height (m): the roof ends there
P_WIDE = 17  # weight of the wide occlusion
N_PARAMS = 18


def _srgb_to_linear_table() -> np.ndarray:
    c = np.arange(256) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


SRGB_TO_LINEAR = _srgb_to_linear_table().astype(np.float32)
_LIN_STEPS = 4096
LINEAR_TO_SRGB = np.clip(
    np.round(
        255.0
        * np.where(
            (x := np.arange(_LIN_STEPS + 1) / _LIN_STEPS) <= 0.0031308,
            12.92 * x,
            1.055 * x ** (1 / 2.4) - 0.055,
        )
    ),
    0,
    255,
).astype(np.uint8)


# ---------------------------------------------------------------------- appearance parameters
@dataclass
class Shading:
    """Plant lighting and look of the shaded renderer (randomised for training)."""

    ambient: float = 0.24
    lamp: float = 1.0
    shadow: float = 0.85  # 0 = no shadows, 1 = lamps fully blocked
    gloss: float = 0.25  # floor reflection strength at grazing angles
    haze: float = 110.0  # m at which haze reaches 50 %
    spec: float = 1.0
    edge: float = 0.30  # darkening of face edges
    ao: float = 0.35  # darkening of surfaces near the floor
    wide: float = 0.8  # ambient occlusion by tall racks and walls
    tint: tuple[float, float, float] = (1.0, 1.0, 1.0)  # BGR light colour
    bloom: float = 0.18
    exposure: float = 1.25
    # camera effects, randomised for training data only: the live view keeps them off
    auto_exposure: float = 0.0  # 0 = fixed exposure, 1 = the camera fully meters each frame
    glare: float = 0.0  # veiling glare: share of the bright light spread over the frame

    @staticmethod
    def sample(rng: np.random.Generator, strength: float = 1.0) -> Shading:
        s = strength
        warm = float(rng.uniform(-0.08, 0.08) * s)  # colour temperature of the lamps
        return Shading(
            ambient=float(rng.uniform(0.14, 0.36)),
            lamp=float(rng.uniform(0.65, 1.25)),
            shadow=float(rng.uniform(0.5, 0.95)),
            gloss=float(rng.uniform(0.0, 0.5)) if rng.random() < 0.85 else 0.0,
            haze=float(math.exp(rng.uniform(math.log(45.0), math.log(400.0)))),
            spec=float(rng.uniform(0.4, 1.5)),
            edge=float(rng.uniform(0.1, 0.45)),
            ao=float(rng.uniform(0.15, 0.5)),
            wide=float(rng.uniform(0.4, 1.0)),
            tint=(
                1.0 - warm + float(rng.normal(0, 0.02 * s)),
                1.0,
                1.0 + warm + float(rng.normal(0, 0.02 * s)),
            ),
            bloom=float(rng.uniform(0.0, 0.35)),
            exposure=1.25 * float(math.exp(rng.uniform(-0.35 * s, 0.3 * s))),
            auto_exposure=float(rng.uniform(0.3, 0.8)) if rng.random() < 0.7 else 0.0,
            glare=float(rng.uniform(0.0, 0.05)),
        )

    def vector(self) -> np.ndarray:
        p = np.zeros(N_PARAMS)
        p[P_AMBIENT], p[P_LAMP], p[P_SHADOW], p[P_GLOSS] = self.ambient, self.lamp, self.shadow, self.gloss
        p[P_HAZE], p[P_SPEC], p[P_EDGE], p[P_AO] = self.haze, self.spec, self.edge, self.ao
        p[P_TINT : P_TINT + 3] = self.tint
        p[P_WIDE] = self.wide
        haze = np.array([0.30, 0.30, 0.29]) * (self.ambient + 0.45 * self.lamp)
        p[P_HAZE_COL : P_HAZE_COL + 3] = haze * np.array(self.tint)
        return p


# ---------------------------------------------------------------------- plant: lamps, roof, static occlusion
# light sources: BGR colour of the light (multiplies the camera's own tint), and odds
LIGHT_SOURCES = {
    "neutral": ((1.0, 1.0, 1.0), 0.55),  # 4000 K LED
    "cool": ((1.08, 1.0, 0.9), 0.2),  # 5000-6500 K LED or fluorescent
    "warm": ((0.86, 0.97, 1.1), 0.18),  # 3000 K, metal halide
    "sodium": ((0.5, 0.84, 1.3), 0.07),  # old high-pressure sodium
}
SKY_RADIANCE = 3.0  # linear radiance of a skylight panel at `sky` = 1 (HDR, blooms)


@dataclass
class PlantLook:
    """Lighting of one plant: the lamp fittings, their layout and colour, and daylight
    from skylights and through open dock doors. The defaults are the reference plant."""

    lamp: str = "linear"  # linear (LED battens along y) | round (high-bay bells)
    pitch: tuple[float, float] = LAMP_PITCH
    beam: float = LAMP_BEAM
    source: str = "neutral"  # key of LIGHT_SOURCES
    skylights: tuple[tuple[float, float, float, float], ...] = ()  # (x0, y0, x1, y1) panels
    sky: float = 0.0  # daylight through the skylights (0: night or none)
    sun: tuple[float, float, float] | None = None  # unit vector towards the sun
    sun_power: float = 0.0  # irradiance of the sun at normal incidence (floor below a lamp ~ 1)
    open_doors: tuple[str, ...] = ()  # ids of dock doors standing open

    @property
    def tint(self) -> np.ndarray:
        return np.array(LIGHT_SOURCES[self.source][0])

    @staticmethod
    def sample(rng: np.random.Generator, layout) -> PlantLook:
        names = list(LIGHT_SOURCES)
        odds = np.array([LIGHT_SOURCES[n][1] for n in names])
        source = names[int(rng.choice(len(names), p=odds / odds.sum()))]
        lamp = "linear" if rng.random() < 0.6 else "round"
        pitch = (float(rng.uniform(5.0, 7.0)), float(rng.uniform(4.5, 6.0)))
        beam = float(rng.uniform(8.0, 16.0)) if lamp == "linear" else float(rng.uniform(5.0, 10.0))
        out = PlantLook(lamp=lamp, pitch=pitch, beam=beam, source=source)
        width, height = float(layout.width), float(layout.height)
        if rng.random() < 0.5:  # rows of skylights along x, between the lamp rows
            ys = np.unique(lamp_positions(width, height, pitch)[:, 1])
            rows = (ys[:-1] + ys[1:]) / 2
            step = float(rng.uniform(4.0, 7.0))
            panels = []
            for y in rows[:: int(rng.integers(1, 3))]:
                for x in np.arange(step / 2, width - 1.0, step):
                    panels.append((float(x - 1.2), float(y - 0.6), float(x + 1.2), float(y + 0.6)))
            out.skylights = tuple(panels)
        if rng.random() < 0.65:  # daytime
            out.sky = float(rng.uniform(0.3, 1.0)) if out.skylights else 0.0
            doors = [b for b in layout.boxes if b.kind == "dock_door"]
            opened = [b.id for b in doors if rng.random() < 0.35]
            if opened:
                d = next(b for b in doors if b.id == opened[0])
                nx, ny = _outward(d, layout)
                az = math.atan2(ny, nx) + float(rng.uniform(-1.0, 1.0))
                el = float(rng.uniform(math.radians(12), math.radians(45)))
                out.sun = (math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el))
                out.sun_power = float(rng.uniform(2.5, 7.0))
                out.open_doors = tuple(opened)
        return out


def _outward(box, layout) -> tuple[float, float]:
    """Unit vector across a door box (its local y) that points out of the hall."""
    nx, ny = -math.sin(box.theta), math.cos(box.theta)
    if nx * (layout.width / 2 - box.x) + ny * (layout.height / 2 - box.y) > 0:
        nx, ny = -nx, -ny
    return nx, ny


def sunlight(look: PlantLook, layout, xx: np.ndarray, yy: np.ndarray, z: float) -> np.ndarray:
    """Sun irradiance (gh, gw, 5) on surfaces facing up, +x, -x, +y, -y at height z, where
    the ray towards the sun leaves the hall through an open dock door."""
    out = np.zeros((*xx.shape, 5))
    if look.sun is None or look.sun_power <= 0.0:
        return out
    sx, sy, sz = look.sun
    lit = np.zeros(xx.shape, bool)
    for b in layout.boxes:
        if b.id not in look.open_doors:
            continue
        nx, ny = _outward(b, layout)
        tx, ty = ny, -nx  # along the door
        s_out = sx * nx + sy * ny  # how fast the ray heads out through the door
        if s_out <= 0.05:
            continue
        plane = (b.x + nx * b.width / 2) * nx + (b.y + ny * b.width / 2) * ny
        t = (plane - (xx * nx + yy * ny)) / s_out  # distance to the door plane along the ray
        hx = (xx + t * sx - b.x) * tx + (yy + t * sy - b.y) * ty
        hz = z + t * sz
        lit |= (t > 0) & (np.abs(hx) < b.length / 2) & (hz > 0.0) & (hz < DOOR_OPEN)
    e = look.sun_power * lit
    out[..., 0] = e * sz
    out[..., 1], out[..., 2] = e * max(sx, 0.0), e * max(-sx, 0.0)
    out[..., 3], out[..., 4] = e * max(sy, 0.0), e * max(-sy, 0.0)
    return out


DOOR_OPEN = 3.6  # m: clear height of an open dock door (the shutter rolls up above it)


def lamp_positions(width: float, height: float, pitch: tuple[float, float] = LAMP_PITCH) -> np.ndarray:
    px, py = pitch
    nx, ny = max(1, int(width // px)), max(1, int(height // py))
    xs = (np.arange(nx) + 0.5) * width / nx
    ys = (np.arange(ny) + 0.5) * height / ny
    return np.array([(x, y) for x in xs for y in ys])


def lamp_power(n: int, rng: np.random.Generator) -> np.ndarray:
    """Relative output of each lamp: ageing fittings vary, a few are off."""
    power = rng.uniform(0.7, 1.1, n)
    power[rng.random(n) < LAMP_OFF] = 0.0
    return power


def lamp_grid(
    width: float,
    height: float,
    lamps: np.ndarray,
    roof: float,
    power: np.ndarray | None = None,
    look: PlantLook | None = None,
    layout=None,
) -> np.ndarray:
    """Irradiance (L, GH, GW, 6) on surfaces facing up, +x, -x, +y, -y, in height layers
    GRID_DZ apart from the floor up to the lamps, and in channel 5 the light bounced off
    the floor (the ambient light: about 1 on average with every lamp on).

    Each lamp is a downlight with a narrow beam, so walls and racks get grazing light high
    up and go dark towards the roof. Normalised so the floor right below a lamp receives
    about 1 when every lamp is at full output."""
    gw, gh = int(math.ceil(width / GRID_RES)) + 1, int(math.ceil(height / GRID_RES)) + 1
    zl = roof - LAMP_DROP
    nl = int(math.ceil(zl / GRID_DZ)) + 1
    xx, yy = np.meshgrid(np.arange(gw) * GRID_RES, np.arange(gh) * GRID_RES)
    ones = np.ones(len(lamps))
    power = ones if power is None else power

    look = PlantLook() if look is None else look
    sky = [((x0 + x1) / 2, (y0 + y1) / 2) for x0, y0, x1, y1 in look.skylights]
    sky_power = np.array([SKY_GAIN * look.sky * (x1 - x0) * (y1 - y0) for x0, y0, x1, y1 in look.skylights])

    def layer(dz: float, power: np.ndarray, src=lamps, beam: float = look.beam, area=LAMP_AREA) -> np.ndarray:
        out = np.zeros((gh, gw, 5))
        if dz <= 0.0:
            return out  # at or above the fittings: no direct light
        for (lx, ly), pw in zip(src, power, strict=True):
            if pw <= 0.0:
                continue
            dx, dy = lx - xx, ly - yy
            r2 = dx * dx + dy * dy + dz * dz
            r = np.sqrt(r2)
            e = pw * (dz / r) ** beam / (r2 + area)  # beam profile over r^2
            out[..., 0] += e * dz / r
            out[..., 1] += e * np.maximum(dx, 0) / r
            out[..., 2] += e * np.maximum(-dx, 0) / r
            out[..., 3] += e * np.maximum(dy, 0) / r
            out[..., 4] += e * np.maximum(-dy, 0) / r
        return out

    full = layer(zl, ones)[..., 0]
    out = np.stack([layer(zl - k * GRID_DZ, power) for k in range(nl)]) / full.max()
    if len(sky) and look.sky > 0.0:  # skylights: large diffuse panels in the roof plane
        out += np.stack([layer(roof - k * GRID_DZ, sky_power, sky, 1.0, 4.0) for k in range(nl)]) / full.max()
    if look.sun is not None and layout is not None:
        out += np.stack([sunlight(look, layout, xx, yy, k * GRID_DZ) for k in range(nl)])
    sigma = BOUNCE_SIGMA / GRID_RES
    bounce = cv2.GaussianBlur(out[0, ..., 0], (0, 0), sigma, borderType=cv2.BORDER_REFLECT)
    bounce /= cv2.GaussianBlur(full / full.max(), (0, 0), sigma, borderType=cv2.BORDER_REFLECT).mean()
    return np.concatenate([out, np.broadcast_to(bounce[None, ..., None], (nl, gh, gw, 1))], axis=3)


def roof_texture(
    width: float,
    height: float,
    lamps: np.ndarray,
    power: np.ndarray | None = None,
    look: PlantLook | None = None,
) -> np.ndarray:
    """Linear radiance (h, w, 3) of the roof seen from below: sheeting, purlins, girders, lamps."""
    w, h = int(width / CEIL_RES) + 1, int(height / CEIL_RES) + 1
    tex = np.full((h, w, 3), 0.055, np.float32)
    rng = np.random.default_rng(5)
    n = rng.normal(0, 0.006, (h // 20 + 2, w // 20 + 2)).astype(np.float32)
    tex += cv2.resize(n, (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
    for x in np.arange(0, width, 0.25):  # trapezoidal sheeting ribs, across the purlins
        cv2.line(tex, (int(x / CEIL_RES), 0), (int(x / CEIL_RES), h), (0.04, 0.04, 0.042), 1)
    look = PlantLook() if look is None else look
    for x0, y0, x1, y1 in look.skylights:  # translucent panels: daylight, or dark at night
        glow = SKY_RADIANCE * look.sky if look.sky > 0 else 0.03
        p0, p1 = (int(x0 / CEIL_RES), int(y0 / CEIL_RES)), (int(x1 / CEIL_RES), int(y1 / CEIL_RES))
        cv2.rectangle(tex, p0, p1, (glow * 1.05, glow, glow * 0.95), -1)
    power = np.ones(len(lamps)) if power is None else power
    for (lx, ly), pw in zip(lamps, power, strict=True):
        lit = LAMP_RADIANCE * pw if pw > 0 else 0.09  # an unlit diffuser
        if look.lamp == "round":  # high-bay bell: a dark housing round a bright disc
            c = (int(lx / CEIL_RES), int(ly / CEIL_RES))
            cv2.circle(tex, c, int(0.28 / CEIL_RES), (0.1, 0.1, 0.1), -1, cv2.LINE_AA)
            cv2.circle(tex, c, int(0.21 / CEIL_RES), (lit * 1.4,) * 3, -1, cv2.LINE_AA)
            continue
        p0 = (int((lx - 0.17) / CEIL_RES), int((ly - 0.75) / CEIL_RES))  # LED batten along y
        p1 = (int((lx + 0.17) / CEIL_RES), int((ly + 0.75) / CEIL_RES))
        cv2.rectangle(tex, (p0[0] - 2, p0[1] - 2), (p1[0] + 2, p1[1] + 2), (0.12, 0.12, 0.12), -1)
        cv2.rectangle(tex, p0, p1, (lit,) * 3, -1)
    return tex


def _height_layers(heights: np.ndarray, sigma_px: float, n: int) -> np.ndarray:
    """Soft occlusion layers (n, h, w): blurred `heights > OCC_LAYERS[k]`."""
    out = np.zeros((n, *heights.shape), np.float32)
    top = float(heights.max())
    for k in range(n):
        if top <= OCC_LAYERS[k] + 0.02:
            break  # this layer and all higher ones are empty
        mask = (heights > OCC_LAYERS[k] + 0.02).astype(np.float32)
        out[k] = cv2.GaussianBlur(mask, (0, 0), sigma_px)
    return out


class PlantLights:
    """Lamps, roof and baked static occlusion of a layout (built once per `WorldScene`)."""

    def __init__(self, layout, static_entities, seed: int = 0, look: PlantLook | None = None) -> None:
        self.look = PlantLook() if look is None else look
        self.width, self.height = float(layout.width), float(layout.height)
        self.roof = max([b.height for b in layout.boxes if b.kind == "wall"] or [8.0])
        self.lamps = lamp_positions(self.width, self.height, self.look.pitch)
        self.power = lamp_power(len(self.lamps), np.random.default_rng(seed))
        self.grid = lamp_grid(self.width, self.height, self.lamps, self.roof, self.power, self.look, layout)
        self.roof_tex = roof_texture(self.width, self.height, self.lamps, self.power, self.look)
        self.roof_blur = cv2.GaussianBlur(self.roof_tex, (0, 0), 3.0)
        margin = 1.0
        self.occ_origin = (-margin, -margin)
        w = int((self.width + 2 * margin) / OCC_RES)
        h = int((self.height + 2 * margin) / OCC_RES)
        heights = np.zeros((h, w), np.float32)
        quads = [e.verts if e.casts is None else e.verts[e.casts] for e in static_entities if len(e.verts)]
        if quads:
            verts = np.concatenate(quads)
            top = verts[..., 2].max(1)
            pts = np.round((verts[..., :2] - self.occ_origin) / OCC_RES * 16).astype(np.int32)
            for k in np.argsort(top, kind="stable").tolist():  # ascending: higher geometry wins
                cv2.fillConvexPoly(heights, pts[k], float(top[k]), cv2.LINE_8, 4)
        self.occ = _height_layers(heights, OCC_SIGMA / OCC_RES, len(OCC_LAYERS))
        self.occ_res = OCC_RES
        # wide occlusion: how much tall geometry stands around a point (ambient occlusion)
        f = int(round(WIDE_RES / OCC_RES))
        coarse = cv2.resize(heights, (w // f, h // f), interpolation=cv2.INTER_AREA)
        self.wide = np.stack(
            [
                cv2.GaussianBlur(np.clip((coarse - z) / WIDE_HEIGHT, 0, 1), (0, 0), WIDE_SIGMA / WIDE_RES)
                for z in OCC_LAYERS
            ]
        ).astype(np.float32)
        self.wide_res = WIDE_RES
        half = (f - 1) / 2 * OCC_RES  # a coarse cell averages f fine cells: its centre is offset
        self.wide_origin = (self.occ_origin[0] + half, self.occ_origin[1] + half)

    def vector(self, look: Shading) -> np.ndarray:
        """Kernel parameters of a camera look in this plant: its lamps colour the light."""
        p = look.vector()
        p[P_TINT : P_TINT + 3] *= self.look.tint
        p[P_HAZE_COL : P_HAZE_COL + 3] *= self.look.tint
        p[P_ROOF] = self.roof
        p[P_SIZE : P_SIZE + 2] = self.width, self.height
        return p

    def dynamic_occlusion(self, entities, cx: float, cy: float) -> tuple[np.ndarray, tuple[float, float]]:
        """Soft occlusion layers of moving actors (one convex footprint each) around (cx, cy)."""
        n = int(2 * DYN_HALF / DYN_RES)
        origin = (
            math.floor((cx - DYN_HALF) / DYN_RES) * DYN_RES,
            math.floor((cy - DYN_HALF) / DYN_RES) * DYN_RES,
        )
        heights = np.zeros((n, n), np.float32)
        for e in entities:
            if e.pose is None or not len(e.verts):
                continue
            if abs(e.pose.x - cx) > DYN_HALF + 3 or abs(e.pose.y - cy) > DYN_HALF + 3:
                continue
            xy = ((e.verts[..., :2].reshape(-1, 2) - origin) / DYN_RES).astype(np.float32)
            hull = cv2.convexHull(xy)
            cv2.fillConvexPoly(
                heights, np.round(hull * 16).astype(np.int32), float(e.verts[..., 2].max()), cv2.LINE_8, 4
            )
        layers = _height_layers(heights, DYN_SIGMA / DYN_RES, DYN_LAYERS)
        # many lamps: the shadow reaches a little beyond the footprint
        np.minimum(layers * np.float32(1.6), np.float32(1.0), out=layers)
        return layers, origin


# ---------------------------------------------------------------------- per-face data
def face_frames(
    verts: np.ndarray, normals: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Plane coordinates of each face: origin, in-plane axes u (longer extent) and v,
    and the extents (amin, amax, bmin, bmax) of its vertices along them."""
    p0 = verts[:, 0]
    e1 = verts[:, 1] - p0
    u = e1 / (np.linalg.norm(e1, axis=1, keepdims=True) + 1e-12)
    v = np.cross(normals, u)
    v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-12
    rel = verts - p0[:, None, :]
    a = np.einsum("fkc,fc->fk", rel, u)
    b = np.einsum("fkc,fc->fk", rel, v)
    ext = np.stack([a.min(1), a.max(1), b.min(1), b.max(1)], axis=1)
    swap = (ext[:, 1] - ext[:, 0]) < (ext[:, 3] - ext[:, 2])
    u2, v2 = np.where(swap[:, None], v, u), np.where(swap[:, None], u, v)
    ext2 = np.where(swap[:, None], ext[:, [2, 3, 0, 1]], ext)
    return p0, u2, v2, ext2


# ---------------------------------------------------------------------- kernel helpers
@jitable
def _hash(ix, iy, seed):
    """Integer hash of a lattice point -> [0, 1). Products stay below 2**63."""
    h = (ix * 374761393 + iy * 668265263 + seed * 1274126177) & 0xFFFFFFFF
    h = ((h ^ (h >> 13)) * 1103515245) & 0xFFFFFFFF
    h = h ^ (h >> 16)
    return h / 4294967296.0


@jitable
def _vnoise(x, y, seed):
    """Value noise in [0, 1) with smoothstep interpolation."""
    fx0 = math.floor(x)
    fy0 = math.floor(y)
    ix, iy = int(fx0), int(fy0)
    fx, fy = x - fx0, y - fy0
    sx = fx * fx * (3.0 - 2.0 * fx)
    sy = fy * fy * (3.0 - 2.0 * fy)
    a = _hash(ix, iy, seed)
    b = _hash(ix + 1, iy, seed)
    c = _hash(ix, iy + 1, seed)
    d = _hash(ix + 1, iy + 1, seed)
    return a + (b - a) * sx + (c - a) * sy + (a - b - c + d) * sx * sy


@jitable
def _tri(x):
    """Triangle wave in [0, 1] with period 1."""
    f = x - math.floor(x)
    return 2.0 * f if f < 0.5 else 2.0 - 2.0 * f


@jitable
def _cell(x, size, nominal):
    """Split [0, size] into cells of about `nominal` width -> (index, offset in the cell,
    cell width)."""
    n = int(math.floor(size / nominal + 0.5))
    if n < 1:
        n = 1
    w = size / n
    i = int(math.floor(x / w))
    if i > n - 1:
        i = n - 1
    if i < 0:
        i = 0
    return i, x - i * w, w


@jitable
def _carton(lh, wh, lv, wv, top, seed):
    """A stack of cartons on a face of wh x wv metres at (lh, lv) from its corner (lv from
    the bottom): seams between cartons, a tone per carton and tape over the flaps."""
    ih, oh, ch = _cell(lh, wh, 0.42)
    iv, ov, cv = _cell(lv, wv, 0.32 if top else 0.3)
    tone = 0.86 + 0.2 * _hash(ih, iv, seed)
    t = tone * (0.93 + 0.07 * _vnoise(lh * 30.0, lv * 30.0, seed))
    seam = min(min(oh, ch - oh), min(ov, cv - ov))
    if seam < 0.006:
        return t * 0.55
    if seam < 0.02:  # the fold of the flaps rounds the carton edges
        t *= 0.84 + 0.16 * (seam - 0.006) / 0.014
    tape = abs(oh - 0.5 * ch) < 0.025
    if top:
        if tape:
            return 1.08 + 0.06 * _hash(ih, iv, seed + 5)
    elif tape and (ov < 0.065 or cv - ov < 0.065):
        return 1.05
    return t


@jitable
def _crate(lh, wh, lv, wv, top, seed):
    """Stacked plastic crates: a gap between crates, ribs, a hand hole near the rim."""
    ih, oh, ch = _cell(lh, wh, 0.6)
    iv, ov, cv = _cell(lv, wv, 0.32)
    if top:
        rim = min(min(oh, ch - oh), lv, wv - lv)
        return 0.6 if rim > 0.04 else 1.0  # looking into the top crate
    if min(ov, cv - ov) < 0.008 or min(oh, ch - oh) < 0.006:
        return 0.5
    t = 0.97 + 0.05 * _hash(ih, iv, seed)
    if cv - ov < 0.035:  # top rim
        return t * 1.04
    if cv - ov < 0.085 and abs(oh - 0.5 * ch) < 0.06:  # hand hole
        return 0.25
    rib = _tri(ov / 0.04)
    return t * (0.9 + 0.1 * rib)


@jitable
def _block(lh, lv, seed):
    """Painted concrete block: 0.4 x 0.2 m units in running bond, recessed mortar joints."""
    row = int(math.floor(lv / 0.2))
    ov = lv - row * 0.2
    x = lh + (0.2 if row % 2 else 0.0)
    col = int(math.floor(x / 0.4))
    oh = x - col * 0.4
    pores = 0.95 + 0.07 * _vnoise(lh * 35.0, lv * 35.0, seed + 1)
    if ov < 0.012 or oh < 0.01:
        return (0.74 if ov > 0.006 else 0.82) * pores  # the joint, shadowed under the block above
    return (0.95 + 0.07 * _hash(col, row, seed)) * pores


@jitable
def _wear(mat, hh, z, seed):
    """Dirt and scuffs by height above the floor: grime splashed up the foot of the walls,
    tyre and boot scuffs on painted guards and bumpers."""
    if mat == 4 or mat == 5 or mat == 16 or mat == 17:
        f = 1.0 - z / 0.7
        if f > 0.0:
            n = _vnoise(hh * 1.7, z * 2.5, seed + 5)
            return 1.0 - (0.08 + 0.22 * n) * f * f
        return 1.0
    if mat == 3 and z < 0.5:  # long, low smears
        s = _vnoise(hh * 1.8, z * 30.0, seed + 6)
        if s > 0.84:
            return 0.5 + 2.5 * (1.0 - s)
    return 1.0


@jitable
def _texture(mat, a, b, h, vv, seed):
    """Procedural albedo multiplier of a material at plane coordinates (a along the long
    axis, b across; h horizontal and vv vertical coordinate for walls)."""
    if mat == 1:  # wood: grain along the board, per-board tone, knots
        tone = 0.86 + 0.28 * _hash(seed, 7, 3)
        knot = _vnoise(a * 4.0, b * 4.0, seed + 2)
        across = b + 0.035 * knot * knot
        grain = _vnoise(a * 1.3, across * 45.0, seed)
        fine = _vnoise(a * 9.0, across * 140.0, seed + 1)
        k = 1.0 - 1.4 * max(0.0, knot - 0.78)
        return tone * (0.74 + 0.32 * grain + 0.10 * fine) * k
    if mat == 2:  # cardboard: fibres, slight blotches
        return 0.9 + 0.08 * _vnoise(a * 3.0, b * 3.0, seed) + 0.05 * _vnoise(a * 40.0, b * 40.0, seed + 1)
    if mat == 3:  # painted steel: almost flat, a few scuffs
        s = _vnoise(a * 25.0, b * 6.0, seed)
        return (0.97 + 0.04 * _vnoise(a * 4.0, b * 4.0, seed + 1)) * (0.78 if s > 0.95 else 1.0)
    if mat == 4:  # concrete: blotches and vertical stains
        n = 0.6 * _vnoise(h * 0.8, vv * 0.8, seed) + 0.4 * _vnoise(h * 6.0, vv * 6.0, seed + 1)
        stain = _vnoise(h * 2.5, vv * 0.25, seed + 2)
        grime = max(0.0, 1.0 - abs(vv) * 1.6) * (0.30 - 0.22 * stain)
        return (0.84 + 0.24 * n) * (0.9 + 0.1 * stain - grime)
    if mat == 5:  # corrugated cladding: vertical ribs
        r = _tri(h * 5.0)
        return (0.8 + 0.22 * r) * (0.95 + 0.06 * _vnoise(h * 0.5, vv * 0.5, seed))
    if mat == 17:  # sandwich panel: shallow horizontal ribs, faint dirt
        r = _tri(vv * 10.0)
        return (0.93 + 0.08 * r * r) * (0.95 + 0.06 * _vnoise(h * 0.4, vv * 1.5, seed))
    if mat == 6:  # fabric
        return 0.88 + 0.14 * _vnoise(a * 55.0, b * 55.0, seed) + 0.05 * _vnoise(a * 4.0, b * 4.0, seed + 1)
    if mat == 9:  # rubber
        return 0.85 + 0.2 * _vnoise(a * 30.0, b * 30.0, seed)
    if mat == 10:  # stretch film: bands of different thickness
        return 0.88 + 0.2 * _vnoise(a * 1.5, vv * 18.0, seed)
    if mat == 11:  # retro-reflective tape
        return 1.3
    if mat == 13:  # brushed steel
        return 0.88 + 0.14 * _vnoise(a * 2.0, b * 90.0, seed)
    if mat == 14:  # rack upright: rows of slots
        slot = 0.5 if _tri(vv * 12.5) > 0.72 else 1.0
        return slot * (0.97 + 0.05 * _vnoise(a * 4.0, b * 4.0, seed))
    if mat == 8:  # plastic
        return 0.97 + 0.04 * _vnoise(a * 6.0, b * 6.0, seed)
    return 1.0


@jitable
def _sample2(img, x, y):
    """Bilinear sample of a 2D float array at fractional (x, y), clamped to the edges."""
    h, w = img.shape
    if x < 0.0:
        x = 0.0
    if y < 0.0:
        y = 0.0
    if x > w - 1.001:
        x = w - 1.001
    if y > h - 1.001:
        y = h - 1.001
    fx0 = math.floor(x)
    fy0 = math.floor(y)
    ix, iy = int(fx0), int(fy0)
    fx, fy = x - fx0, y - fy0
    # np.float64(): numba keeps float(float32) in single precision, Python does not
    a, b = np.float64(img[iy, ix]), np.float64(img[iy, ix + 1])
    c, d = np.float64(img[iy + 1, ix]), np.float64(img[iy + 1, ix + 1])
    top = a + (b - a) * fx
    bot = c + (d - c) * fx
    return top + (bot - top) * fy


@jitable
def _occlusion(occ, origin_x, origin_y, res, layer_z, x, y, z):
    """Soft occlusion in [0, 1] of point (x, y, z) from a stack of height layers."""
    nl = occ.shape[0]
    if z <= layer_z[0]:
        k, t = 0, 0.0
    elif z >= layer_z[nl - 1]:
        k, t = nl - 2, 1.0
    else:
        k = 0
        while layer_z[k + 1] < z:
            k += 1
        t = (z - layer_z[k]) / (layer_z[k + 1] - layer_z[k])
    gx = (x - origin_x) / res
    gy = (y - origin_y) / res
    a = _sample2(occ[k], gx, gy)
    b = _sample2(occ[k + 1], gx, gy)
    return a + (b - a) * t


@jitable
def _bil(grid, k, ix, iy, fx, fy, ch):
    top = grid[k, iy, ix, ch] + (grid[k, iy, ix + 1, ch] - grid[k, iy, ix, ch]) * fx
    bot = grid[k, iy + 1, ix, ch] + (grid[k, iy + 1, ix + 1, ch] - grid[k, iy + 1, ix, ch]) * fx
    return top + (bot - top) * fy


@jitable
def _tril(grid, k, t, ix, iy, fx, fy, ch):
    a = _bil(grid, k, ix, iy, fx, fy, ch)
    return a + (_bil(grid, k + 1, ix, iy, fx, fy, ch) - a) * t


@jitable
def _lamp(grid, x, y, z, nx, ny, nz):
    """Lamp irradiance on a surface with normal n at (x, y, z), and the summed light direction."""
    gx, gy = x / 0.25, y / 0.25
    gh, gw = grid.shape[1], grid.shape[2]
    gz = z / 1.25  # GRID_DZ
    if gz < 0.0:
        gz = 0.0
    if gz > grid.shape[0] - 1.001:
        gz = grid.shape[0] - 1.001
    fz0 = math.floor(gz)
    k = int(fz0)
    t = gz - fz0
    if gx < 0.0:
        gx = 0.0
    if gy < 0.0:
        gy = 0.0
    if gx > gw - 1.001:
        gx = gw - 1.001
    if gy > gh - 1.001:
        gy = gh - 1.001
    fx0 = math.floor(gx)
    fy0 = math.floor(gy)
    ix, iy = int(fx0), int(fy0)
    fx, fy = gx - fx0, gy - fy0
    up = _tril(grid, k, t, ix, iy, fx, fy, 0)
    xp = _tril(grid, k, t, ix, iy, fx, fy, 1)
    xm = _tril(grid, k, t, ix, iy, fx, fy, 2)
    yp = _tril(grid, k, t, ix, iy, fx, fy, 3)
    ym = _tril(grid, k, t, ix, iy, fx, fy, 4)
    e = up * max(nz, 0.0) + xp * max(nx, 0.0) + xm * max(-nx, 0.0) + yp * max(ny, 0.0) + ym * max(-ny, 0.0)
    return e, xp - xm, yp - ym, up, _bil(grid, 0, ix, iy, fx, fy, 5)


@jitable
def _haze(c, dist, haze, haze_col):
    f = dist / (dist + haze)
    return c * (1.0 - f) + haze_col * f


@jitable
def _smooth_normal(f_cn, f_cab, f_ext, k, a, b, nx, ny, nz):
    """Normal at plane coordinates (a, b) of rounded face k: its corner normals blended
    bilinearly over the face's extent (exact on rectangles, close on the trapezoids and
    triangles of tapered tubes and pole fans). Falls back to the face normal (nx, ny, nz)."""
    wa = f_ext[k, 1] - f_ext[k, 0] + 1e-12
    wb = f_ext[k, 3] - f_ext[k, 2] + 1e-12
    sa = (a - f_ext[k, 0]) / wa
    sb = (b - f_ext[k, 2]) / wb
    mx = 0.0
    my = 0.0
    mz = 0.0
    for i in range(4):
        ta = 1.0 - abs(sa - (f_cab[k, i, 0] - f_ext[k, 0]) / wa)
        tb = 1.0 - abs(sb - (f_cab[k, i, 1] - f_ext[k, 2]) / wb)
        if ta > 0.0 and tb > 0.0:
            wgt = ta * tb
            mx += wgt * f_cn[k, i, 0]
            my += wgt * f_cn[k, i, 1]
            mz += wgt * f_cn[k, i, 2]
    ln = math.sqrt(mx * mx + my * my + mz * mz)
    if ln < 1e-9:
        return nx, ny, nz
    return mx / ln, my / ln, mz / ln


def _shade(
    out, face_buf, zinv, xn, yn, centre, rot,
    f_normal, f_albedo, f_mat, f_origin, f_u, f_v, f_ext, f_seed, mat_spec,
    f_smooth, f_cn, f_cab,
    floor_bgr, floor_fin, srgb_lin, sky_rgb, refl_rgb, refl_sharp,
    occ, occ_ox, occ_oy, occ_res, wide, wide_ox, wide_oy, wide_res, dyn, dyn_ox, dyn_oy, dyn_res, layer_z, grid, p,
):  # fmt: skip
    """Linear HDR colour of every pixel (see the module docstring). Rows are independent."""
    h, w = face_buf.shape
    for y in prange(h):
        for x in range(w):
            dx = xn[x] * rot[0, 0] + yn[y] * rot[1, 0] + rot[2, 0]
            dy = xn[x] * rot[0, 1] + yn[y] * rot[1, 1] + rot[2, 1]
            dz = xn[x] * rot[0, 2] + yn[y] * rot[1, 2] + rot[2, 2]
            dlen = math.sqrt(dx * dx + dy * dy + dz * dz)
            f = face_buf[y, x]
            for ch in range(3):
                out[y, x, ch] = 0.0
            if f == 0:
                if dz < -1e-3:  # floor, with the roof mirrored in it
                    t = -centre[2] / dz
                    px = centre[0] + t * dx
                    py = centre[1] + t * dy
                    o = _occlusion(occ, occ_ox, occ_oy, occ_res, layer_z, px, py, 0.05)
                    od = _occlusion(dyn, dyn_ox, dyn_oy, dyn_res, layer_z, px, py, 0.05)
                    if od > o:
                        o = od
                    ow = p[17] * _occlusion(wide, wide_ox, wide_oy, wide_res, layer_z, px, py, 0.05)
                    e, _lx, _ly, _lz, bounce = _lamp(grid, px, py, 0.0, 0.0, 0.0, 1.0)
                    # the floor sees the dark roof: only a little of the bounced light
                    light = 0.6 * p[0] * bounce * (1.0 - ow) * (1.0 - 0.6 * p[2] * o) + p[1] * e * (
                        1.0 - p[2] * max(o, 0.7 * ow)
                    )
                    # finish: gloss, roughness of the reflection, grain (see render.FINISHES)
                    gloss = np.float64(floor_fin[y, x, 0]) * (2.0 / 255.0)
                    rough = np.float64(floor_fin[y, x, 1]) * (1.0 / 255.0)
                    grain = np.float64(floor_fin[y, x, 2]) * (2.0 / 255.0)
                    g = 1.0 + dz / dlen
                    k = p[3] * gloss * (0.004 + 0.996 * g * g * g * g * g) * (1.0 - 0.7 * o)
                    if k > 0.9:
                        k = 0.9
                    dist = t * dlen
                    # concrete: faint trowel clouds and an aggregate speckle finer than the
                    # floor texture, faded out where a pixel covers many grains
                    fade = 1.0 - dist / 3.0
                    if fade < 0.0:
                        fade = 0.0
                    fine = 1.0 + grain * (
                        0.03 * (_vnoise(px * 1.7, py * 1.7, 12) - 0.5)
                        + 0.08 * fade * (_vnoise(px * 320.0, py * 320.0, 13) - 0.5)
                    )
                    light *= fine
                    for ch in range(3):
                        r = (
                            np.float64(refl_sharp[y >> 1, x >> 1, ch]) * (1.0 - rough)
                            + np.float64(refl_rgb[y >> 1, x >> 1, ch]) * rough
                        )
                        c = np.float64(srgb_lin[floor_bgr[y, x, ch]]) * light * (1.0 - k) + r * k
                        out[y, x, ch] = _haze(c * p[8 + ch], dist, p[4], p[11 + ch])
                elif dz > 1e-3:  # roof
                    t = (p[14] - centre[2]) / dz
                    px = centre[0] + t * dx
                    py = centre[1] + t * dy
                    if px < 0.0 or py < 0.0 or px > p[15] or py > p[16]:  # through a crack: outside
                        for ch in range(3):
                            out[y, x, ch] = p[11 + ch] * 0.5
                    else:
                        dist = t * dlen
                        for ch in range(3):
                            out[y, x, ch] = _haze(
                                np.float64(sky_rgb[y, x, ch]) * p[8 + ch], dist, p[4], p[11 + ch]
                            )
                else:
                    for ch in range(3):
                        out[y, x, ch] = p[11 + ch]
                continue
            k = f - 1
            zc = 1.0 / zinv[y, x]
            dist = zc * dlen
            px = centre[0] + zc * dx
            py = centre[1] + zc * dy
            pz = centre[2] + zc * dz
            nx, ny, nz = f_normal[k, 0], f_normal[k, 1], f_normal[k, 2]
            mat = f_mat[k]
            if mat == 12:  # emissive
                for ch in range(3):
                    out[y, x, ch] = _haze(np.float64(f_albedo[k, ch]) * 1.8, dist, p[4], p[11 + ch])
                continue
            rx, ry, rz = px - f_origin[k, 0], py - f_origin[k, 1], pz - f_origin[k, 2]
            a = rx * f_u[k, 0] + ry * f_u[k, 1] + rz * f_u[k, 2]
            b = rx * f_v[k, 0] + ry * f_v[k, 1] + rz * f_v[k, 2]
            if abs(f_u[k, 2]) < abs(f_v[k, 2]):
                hh, vv = a, b
            else:
                hh, vv = b, a
            if mat == 2 or mat == 15 or mat == 16:  # goods or blocks laid out on the face
                if abs(f_u[k, 2]) < abs(f_v[k, 2]):
                    lh, wh = a - f_ext[k, 0], f_ext[k, 1] - f_ext[k, 0]
                    lv, wv, up = b - f_ext[k, 2], f_ext[k, 3] - f_ext[k, 2], f_v[k, 2]
                else:
                    lh, wh = b - f_ext[k, 2], f_ext[k, 3] - f_ext[k, 2]
                    lv, wv, up = a - f_ext[k, 0], f_ext[k, 1] - f_ext[k, 0], f_u[k, 2]
                if up < 0.0:
                    lv = wv - lv
                top = abs(nz) > 0.7
                if mat == 2:
                    tex = _carton(lh, wh, lv, wv, top, f_seed[k])
                elif mat == 16:
                    tex = _block(lh, lv, f_seed[k])
                else:
                    tex = _crate(lh, wh, lv, wv, top, f_seed[k])
            else:
                tex = _texture(mat, a, b, hh, vv, f_seed[k])
            tex *= _wear(mat, hh, pz, f_seed[k])
            # darker edges: distance to the face outline, relative to the face size
            ea = min(a - f_ext[k, 0], f_ext[k, 1] - a)
            eb = min(b - f_ext[k, 2], f_ext[k, 3] - b)
            ew = min(0.02, 0.18 * min(f_ext[k, 1] - f_ext[k, 0], f_ext[k, 3] - f_ext[k, 2]) + 1e-6)
            em = min(ea, eb) / ew  # < 0 on outline pixels just outside the polygon
            if em < 0.0:
                em = 0.0
            if em < 1.0 and mat != 6 and mat != 7 and f_smooth[k] == 0:  # rounded parts show no edges
                tex *= 1.0 - p[6] * (1.0 - em) * (1.0 - em)
            if f_smooth[k] != 0:
                nx, ny, nz = _smooth_normal(f_cn, f_cab, f_ext, k, a, b, nx, ny, nz)
            # shadows: occlusion just outside the surface
            # vertical faces get light from the side too: look further out for an overhang
            reach = 0.06 + 0.24 * (1.0 - abs(nz))
            ox, oy, oz = px + reach * nx, py + reach * ny, pz + 0.06 * nz
            o = _occlusion(occ, occ_ox, occ_oy, occ_res, layer_z, ox, oy, oz)
            od = _occlusion(dyn, dyn_ox, dyn_oy, dyn_res, layer_z, ox, oy, oz)
            if od > o:
                o = od
            ow = p[17] * _occlusion(wide, wide_ox, wide_oy, wide_res, layer_z, ox, oy, oz)
            e, lx, ly, lz, bounce = _lamp(grid, px, py, pz, nx, ny, nz)
            # ambient light is bounced off the lit floor (the roof is dark): it comes from
            # below and fades with height
            hemi = (0.75 - 0.25 * nz) * bounce / (1.0 + pz / BOUNCE_HEIGHT)
            # contact darkening near the floor; outline pixels of a face seen edge-on can
            # extrapolate below the floor (pz < 0), where it must not go past full strength
            near = 1.0 - pz / 0.35
            if near > 1.0:
                near = 1.0
            ao = 1.0 - p[7] * near * near if near > 0.0 else 1.0
            o = max(o, 0.7 * ow)
            light = (p[0] * hemi * (1.0 - ow) * (1.0 - 0.6 * p[2] * o) + p[1] * e * (1.0 - p[2] * o)) * ao
            spec = 0.0
            ks = mat_spec[mat, 0]
            if ks > 0.0:
                ll = math.sqrt(lx * lx + ly * ly + lz * lz) + 1e-9
                hx, hy, hz = lx / ll - dx / dlen, ly / ll - dy / dlen, lz / ll - dz / dlen
                hl = math.sqrt(hx * hx + hy * hy + hz * hz) + 1e-9
                nh = (nx * hx + ny * hy + nz * hz) / hl
                nl = (nx * lx + ny * ly + nz * lz) / ll
                if nh > 0.0 and nl > 0.0:
                    s = nh
                    for _i in range(int(mat_spec[mat, 1])):
                        s = s * s
                    spec = p[5] * ks * ll * p[1] * s * nl * 3.0 * (1.0 - p[2] * o)
            for ch in range(3):
                c = (np.float64(f_albedo[k, ch]) * tex * light + spec) * p[8 + ch]
                out[y, x, ch] = _haze(c, dist, p[4], p[11 + ch])


_shade_compiled = kernel(_shade, parallel=True)


def shade(*args) -> None:
    (_shade_compiled or _shade)(*args)


# ---------------------------------------------------------------------- finishing
@jitable
def _gauss(ix, iy, seed):
    """Approximately standard normal noise of a pixel: sum of four uniform hashes."""
    u = _hash(ix, iy, seed) + _hash(ix, iy, seed + 1) + _hash(ix, iy, seed + 2) + _hash(ix, iy, seed + 3)
    return (u - 2.0) * 1.7320508075688772


# the camera: lens, exposure, sensor noise and colour processing
LUMA = np.array([0.0722, 0.7152, 0.2126])  # BGR weights of the luminance
READ_NOISE = 0.01  # display-linear level at which shot noise equals the read noise
NOISE_REF = 305.0  # output levels per display-linear unit at mid grey: `noise_sigma` holds there
AE_KEY = 0.065  # geometric-mean luminance (before `exposure`) the auto exposure aims at: a typical frame
AE_RANGE = (0.6, 2.5)  # gain the auto exposure may apply


def _sensor(out, img, exposure, gain, curve, vignette, noise, saturation, seed):
    """Optical vignetting, tone curve, sensor noise, saturation and the camera response:
    HDR float -> uint8. Rows are independent.

    Noise is shot plus read noise in the display-linear signal (before the sRGB curve), so
    it is stronger in the shadows and grows with the auto exposure's `gain`."""
    h, w = img.shape[0], img.shape[1]
    cx, cy = w / 2.0, h / 2.0
    steps = curve.shape[0] - 1
    k = noise / NOISE_REF
    ref = 0.18 + READ_NOISE
    for y in prange(h):
        for x in range(w):
            dx = (x - cx) / cx
            dy = (y - cy) / cy
            vg = 1.0 - vignette * (dx * dx + dy * dy) / 2.0
            shared = _gauss(x, y, seed) if noise > 0.0 else 0.0
            a0 = 0.0
            a1 = 0.0
            a2 = 0.0
            for ch in range(3):
                v = np.float64(img[y, x, ch]) * exposure * vg
                if v < 0.0:
                    v = 0.0
                a = (v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14)  # ACES fit (Narkowicz)
                if noise > 0.0:
                    s = k * math.sqrt((a * gain + READ_NOISE * gain * gain) / ref)
                    a += s * (shared + 0.4 * _gauss(3 * x + ch, y, seed + 17))
                if ch == 0:
                    a0 = a
                elif ch == 1:
                    a1 = a
                else:
                    a2 = a
            lum = 0.0722 * a0 + 0.7152 * a1 + 0.2126 * a2
            for ch in range(3):
                a = a0 if ch == 0 else (a1 if ch == 1 else a2)
                a = lum + saturation * (a - lum)
                i = int(a * steps + 0.5)
                if i < 0:
                    i = 0
                if i > steps:
                    i = steps
                out[y, x, ch] = int(curve[i])


_sensor_compiled = kernel(_sensor, parallel=True)


def sensor_curve(gain: float = 1.0, gamma: float = 1.0) -> np.ndarray:
    """Tone-mapped linear value (0..1, `_LIN_STEPS` steps) -> output level 0..255: the sRGB
    transfer function followed by the sensor's gain and gamma."""
    x = np.arange(_LIN_STEPS + 1) / _LIN_STEPS
    srgb = np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)
    return np.clip(np.clip(srgb, 0, 1) ** gamma * 255.0 * gain, 0, 255)


def auto_exposure(log_mean: float, strength: float) -> float:
    """Gain of the auto exposure for a frame whose mean log luminance is `log_mean`:
    1 at `AE_KEY`, `strength` 0 = fixed exposure, 1 = full correction."""
    if strength <= 0.0:
        return 1.0
    g = (AE_KEY / math.exp(log_mean)) ** strength
    return float(min(max(g, AE_RANGE[0]), AE_RANGE[1]))


def log_luminance(img: np.ndarray) -> float:
    """Mean log luminance of a linear BGR frame (what the auto exposure meters), from every
    other pixel of every other row."""
    img = img[::2, ::2]
    lum = (
        img[..., 0] * np.float32(LUMA[0])
        + img[..., 1] * np.float32(LUMA[1])
        + img[..., 2] * np.float32(LUMA[2])
    )
    return float(np.log(lum + np.float32(1e-3)).mean())


def lateral_aberration(img: np.ndarray, amount: float) -> np.ndarray:
    """Lateral chromatic aberration: red is sampled at 1 + `amount` times its distance from
    the image centre (drawn smaller), blue at 1 - `amount` (drawn larger); BGR."""
    h, w = img.shape[:2]
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    out = img.copy()
    for ch, s in ((0, 1.0 - amount), (2, 1.0 + amount)):
        m = np.array([[s, 0.0, cx * (1 - s)], [0.0, s, cy * (1 - s)]])
        out[..., ch] = cv2.warpAffine(
            np.ascontiguousarray(img[..., ch]), m, (w, h),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE,
        )  # fmt: skip
    return out


def sensor(hdr: np.ndarray, look: Shading, effects, rng: np.random.Generator) -> np.ndarray:
    """The camera: lateral chromatic aberration, bloom and veiling glare, optical and motion
    blur, auto exposure, tone curve, sensor noise, saturation and response, vignetting.
    HDR float (h, w, 3) -> uint8 BGR of the same size. `effects` is a `render.Effects` at
    this resolution."""
    img = hdr.astype(np.float32)
    h, w = img.shape[:2]
    log_mean = log_luminance(img) if look.auto_exposure > 0 else 0.0
    aberration = float(getattr(effects, "aberration", 0.0))
    if look.bloom > 0 or look.glare > 0:
        bright = np.maximum(img - np.float32(1.2), np.float32(0.0))
        small = cv2.resize(bright, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    if abs(aberration) > 1e-6:
        img = lateral_aberration(img, aberration)
    if look.bloom > 0:
        glow = cv2.GaussianBlur(small, (0, 0), 0.8) + cv2.GaussianBlur(small, (0, 0), 2.5)
        img += cv2.resize(glow, (w, h), interpolation=cv2.INTER_LINEAR) * np.float32(look.bloom * 0.5)
    if look.glare > 0:  # light scattered in the lens: lifts the blacks when lamps are in view
        img += small.mean(axis=(0, 1)).astype(np.float32) * np.float32(look.glare)
    if effects.blur_sigma > 0.05:
        img = cv2.GaussianBlur(img, (0, 0), effects.blur_sigma)
    if effects.motion_blur > 1:
        img = cv2.blur(img, (effects.motion_blur, 1))
    out = np.empty((h, w, 3), np.uint8)
    curve = sensor_curve(effects.gain, effects.gamma)
    seed = int(rng.integers(1 << 30))
    gain = auto_exposure(log_mean, look.auto_exposure)
    (_sensor_compiled or _sensor)(
        out, img, float(look.exposure * gain), gain, curve, float(effects.vignette),
        float(effects.noise_sigma), float(getattr(effects, "saturation", 1.0)), seed,
    )  # fmt: skip
    return out


def finish(hdr: np.ndarray, look: Shading, size: tuple[int, int] | None = None) -> np.ndarray:
    """Noise-free camera image of `hdr` (optionally downsampled first): uint8 BGR."""
    img = hdr.astype(np.float32)
    if size is not None and (img.shape[1], img.shape[0]) != size:
        img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    from types import SimpleNamespace

    clean = SimpleNamespace(gain=1.0, gamma=1.0, blur_sigma=0.0, motion_blur=0, vignette=0.0, noise_sigma=0.0)
    look = replace(look, glare=0.0)
    return sensor(img, look, clean, np.random.default_rng(0))
