"""Procedural geometry for the software renderer: everything is a list of flat quads.

Entity builders produce geometry in a local frame (origin on the floor, +x forward);
`Mesh.transformed` places it in the world. Appearance is drawn from the RNG handed to
the builder, so a seeded RNG gives the same object the same look in every frame.
"""

from __future__ import annotations

import math

import numpy as np

from openfleet.world.layout import CART_HEIGHT, CART_LENGTH, CART_WIDTH, PALLET_LENGTH, PALLET_WIDTH

Color = tuple[float, float, float]  # BGR 0..255


class Mesh:
    def __init__(self) -> None:
        self.quads: list[np.ndarray] = []
        self.colors: list[np.ndarray] = []

    # ---------------------------------------------------------------- primitives
    def quad(self, p0, p1, p2, p3, color: Color) -> None:
        """Planar quad, counter-clockwise when seen from its visible side."""
        self.quads.append(np.array([p0, p1, p2, p3], float))
        self.colors.append(np.array(color, float))

    def hexahedron(self, c: np.ndarray, color: Color, skip_bottom: bool = True) -> None:
        """c = (8,3): bottom ring CCW seen from above (0..3), then top ring (4..7)."""
        faces = [(4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
        if not skip_bottom:
            faces.append((3, 2, 1, 0))
        col = np.array(color, float)
        for f in faces:
            self.quads.append(c[list(f)])
            self.colors.append(col)

    def box(
        self, cx, cy, z0, lx, ly, lz, color: Color, yaw: float = 0.0, skip_bottom: bool | None = None
    ) -> None:
        """Box with footprint centre (cx, cy), bottom at z0, size (lx, ly, lz)."""
        ca, sa = math.cos(yaw), math.sin(yaw)
        hx, hy = lx / 2, ly / 2
        ring = [
            (cx + ca * x - sa * y, cy + sa * x + ca * y)
            for x, y in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))
        ]
        c = np.array([(x, y, z0) for x, y in ring] + [(x, y, z0 + lz) for x, y in ring])
        self.hexahedron(c, color, z0 <= 0.01 if skip_bottom is None else skip_bottom)

    def beam(self, p0, p1, width: float, color: Color) -> None:
        """Square-section bar between two points (legs, rails, arms)."""
        p0, p1 = np.array(p0, float), np.array(p1, float)
        d = p1 - p0
        d /= np.linalg.norm(d) + 1e-9
        ref = np.array([1.0, 0, 0]) if abs(d[2]) > 0.7 else np.array([0, 0, 1.0])
        a = np.cross(ref, d)
        a /= np.linalg.norm(a)
        b = np.cross(d, a)
        a, b = a * width / 2, b * width / 2
        ring = [-a - b, a - b, a + b, -a + b]
        self.hexahedron(np.array([p0 + r for r in ring] + [p1 + r for r in ring]), color, skip_bottom=False)

    def prism(self, cx, cy, z0, radius, height, color: Color, sides: int = 8) -> None:
        """Vertical regular prism (drums, heads, bollards)."""
        a = np.arange(sides + 1) * 2 * math.pi / sides
        xs, ys = cx + radius * np.cos(a), cy + radius * np.sin(a)
        z1 = z0 + height
        for i in range(sides):
            self.quad(
                (xs[i], ys[i], z0),
                (xs[i + 1], ys[i + 1], z0),
                (xs[i + 1], ys[i + 1], z1),
                (xs[i], ys[i], z1),
                color,
            )
        for i in range(0, sides, 2):
            j, k = (i + 1) % sides, (i + 2) % sides
            self.quad((cx, cy, z1), (xs[i], ys[i], z1), (xs[j], ys[j], z1), (xs[k], ys[k], z1), color)

    def wheel(self, cx, cy, radius, width, color: Color, sides: int = 8) -> None:
        """Wheel with its axle along local y."""
        a = np.arange(sides + 1) * 2 * math.pi / sides
        xs, zs = cx + radius * np.cos(a), radius + radius * np.sin(a)
        y0, y1 = cy - width / 2, cy + width / 2
        for i in range(sides):
            self.quad(
                (xs[i], y0, zs[i]),
                (xs[i + 1], y0, zs[i + 1]),
                (xs[i + 1], y1, zs[i + 1]),
                (xs[i], y1, zs[i]),
                color,
            )
        for i in range(0, sides, 2):
            j, k = (i + 1) % sides, (i + 2) % sides
            self.quad((cx, y0, radius), (xs[i], y0, zs[i]), (xs[j], y0, zs[j]), (xs[k], y0, zs[k]), color)
            self.quad((cx, y1, radius), (xs[k], y1, zs[k]), (xs[j], y1, zs[j]), (xs[i], y1, zs[i]), color)

    # ---------------------------------------------------------------- assembly
    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        if not self.quads:
            return np.zeros((0, 4, 3)), np.zeros((0, 3))
        return np.stack(self.quads), np.stack(self.colors)

    def transformed(self, x: float, y: float, theta: float) -> tuple[np.ndarray, np.ndarray]:
        verts, cols = self.arrays()
        return transform(verts, x, y, theta), cols


def transform(verts: np.ndarray, x: float, y: float, theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    out = verts.copy()
    out[..., 0] = x + c * verts[..., 0] - s * verts[..., 1]
    out[..., 1] = y + s * verts[..., 0] + c * verts[..., 1]
    return out


# ------------------------------------------------------------------ colour helpers
def jitter(rng: np.random.Generator, color: Color, amount: float = 18.0) -> Color:
    c = np.clip(np.array(color) + rng.normal(0, amount / 2) + rng.normal(0, amount / 3, 3), 8, 250)
    return tuple(c.tolist())


def scale(color: Color, k: float) -> Color:
    return tuple(min(255.0, v * k) for v in color)


def any_color(rng: np.random.Generator) -> Color:
    return tuple(rng.uniform(20, 235, 3).tolist())


def pick(rng: np.random.Generator, options: list[Color], wild: float = 0.0) -> Color:
    if rng.random() < wild:
        return any_color(rng)
    return jitter(rng, options[int(rng.integers(len(options)))])


WOOD = [(105, 160, 195), (85, 135, 170), (130, 175, 205), (70, 105, 135), (125, 140, 150)]
CARDBOARD = [(80, 135, 175), (100, 155, 190), (60, 110, 150), (170, 190, 205), (200, 205, 205)]
GOODS = CARDBOARD + [(150, 90, 40), (60, 60, 170), (70, 140, 60), (60, 60, 60), (215, 215, 215)]
METAL = [(150, 148, 145), (95, 95, 95), (190, 188, 185), (140, 90, 40), (60, 140, 220)]
SKIN = [(130, 170, 220), (90, 130, 185), (55, 85, 135), (160, 190, 230)]
VEST = [(20, 140, 245), (30, 230, 235), (40, 215, 170)]
CLOTH = [
    (60, 45, 35),
    (90, 90, 90),
    (35, 35, 35),
    (140, 80, 40),
    (60, 70, 120),
    (200, 200, 200),
    (50, 100, 60),
]
FORKLIFT_PAINT = [(20, 185, 240), (30, 140, 235), (40, 40, 190), (60, 160, 70), (200, 200, 200)]


# ------------------------------------------------------------------ loads
def pallet(rng: np.random.Generator, wild: float = 0.05) -> Mesh:
    """EUR pallet, 1.2 x 0.8 x 0.144 m: top boards, cross boards, 9 blocks, bottom boards."""
    m = Mesh()
    base = pick(rng, WOOD, wild)

    def board(cx, cy, z0, lx, ly, lz):
        m.box(cx, cy, z0, lx, ly, lz, scale(base, float(rng.uniform(0.85, 1.12))))

    for y in (-0.350, 0.0, 0.350):  # bottom boards
        board(0.0, y, 0.0, PALLET_LENGTH, 0.145 if y == 0 else 0.100, 0.022)
    dark = scale(base, 0.8)
    for x in (-0.5275, 0.0, 0.5275):  # 9 blocks
        for y in (-0.350, 0.0, 0.350):
            m.box(x, y, 0.022, 0.145, 0.145 if y == 0 else 0.100, 0.078, dark)
    for x in (-0.5275, 0.0, 0.5275):  # cross boards
        board(x, 0.0, 0.100, 0.145, PALLET_WIDTH, 0.022)
    for y, w in ((-0.3275, 0.145), (-0.165, 0.100), (0.0, 0.145), (0.165, 0.100), (0.3275, 0.145)):
        board(0.0, y, 0.122, PALLET_LENGTH, w, 0.022)
    return m


def pallet_goods(rng: np.random.Generator) -> Mesh:
    """Random goods standing on a pallet (possibly nothing)."""
    m = Mesh()
    style = rng.random()
    z = 0.144
    if style < 0.2:
        return m
    lx = float(rng.uniform(0.7, 1.2))
    ly = float(rng.uniform(0.55, 0.8))
    col = pick(rng, GOODS, 0.15)
    h = float(rng.uniform(0.2, 1.2))
    if style < 0.5:  # single box with a tape strip and labels
        m.box(0, 0, z, lx, ly, h, col)
        tape = scale(col, 0.7)
        m.box(0, 0, z + h, lx, 0.07, 0.004, tape)
        for sx in (-1, 1):
            x = sx * (lx / 2 + 0.002)
            y = float(rng.uniform(-0.2, 0.2))
            zl = z + h * float(rng.uniform(0.2, 0.6))
            pts = [
                (x, y - 0.09 * sx, zl),
                (x, y + 0.09 * sx, zl),
                (x, y + 0.09 * sx, zl + 0.12),
                (x, y - 0.09 * sx, zl + 0.12),
            ]
            m.quad(*pts, (225, 228, 230))
    elif style < 0.75:  # stacked cartons
        nx, ny, nz = int(rng.integers(1, 4)), int(rng.integers(1, 3)), int(rng.integers(1, 4))
        bx, by, bz = lx / nx, ly / ny, h / nz
        for k in range(nz):
            for i in range(nx):
                for j in range(ny):
                    if k == nz - 1 and nz > 1 and rng.random() < 0.25:
                        continue
                    m.box(
                        -lx / 2 + (i + 0.5) * bx,
                        -ly / 2 + (j + 0.5) * by,
                        z + k * bz,
                        bx * 0.97,
                        by * 0.97,
                        bz * 0.98,
                        scale(col, float(rng.uniform(0.85, 1.12))),
                        skip_bottom=True,
                    )
    else:  # stretch-wrapped load: pale tint with glossy bands
        wrap = tuple(0.45 * np.array(col) + 0.55 * np.array((220, 215, 205)))
        m.box(0, 0, z, lx, ly, h, wrap)
        for _ in range(int(rng.integers(2, 7))):
            zb = z + float(rng.uniform(0.02, h - 0.03))
            m.box(
                0,
                0,
                zb,
                lx + 0.006,
                ly + 0.006,
                float(rng.uniform(0.008, 0.025)),
                scale(wrap, float(rng.uniform(0.9, 1.18))),
                skip_bottom=True,
            )
    return m


def cart(rng: np.random.Generator, wild: float = 0.08) -> Mesh:
    """Kitting cart 1.0 x 0.8 x 0.9 m: four legs at the lidar leg positions, frame and shelves."""
    m = Mesh()
    frame = pick(rng, METAL, wild)
    lx, ly = CART_LENGTH / 2 - 0.05, CART_WIDTH / 2 - 0.05
    leg_w = float(rng.uniform(0.04, 0.06))
    for x in (-lx, lx):
        for y in (-ly, ly):
            m.box(x, y, 0.0, leg_w, leg_w, CART_HEIGHT, frame)
            m.box(x, y, 0.0, leg_w * 1.6, leg_w * 1.1, 0.07, (35, 35, 35))  # castor
    shelf_zs = [0.45, 0.70] if rng.random() < 0.7 else [0.55]
    for z in [*shelf_zs, CART_HEIGHT - 0.04]:
        for y in (-ly, ly):
            m.box(0, y, z, 2 * lx - leg_w, 0.03, 0.04, frame, skip_bottom=False)
        for x in (-lx, lx):
            m.box(x, 0, z, 0.03, 2 * ly - leg_w, 0.04, frame, skip_bottom=False)
    shelf_col = pick(rng, [(120, 120, 120), (180, 180, 175), (90, 150, 180)], wild)
    bin_col = pick(rng, [(170, 90, 30), (40, 40, 190), (40, 190, 230), (70, 150, 60), (110, 110, 110)], 0.2)
    for z in shelf_zs:
        m.box(0, 0, z, 2 * lx, 2 * ly, 0.015, shelf_col, skip_bottom=False)
        n = int(rng.integers(0, 4))
        for i in range(n):
            bw = (2 * ly - 0.1) / max(n, 1)
            m.box(
                float(rng.uniform(-0.08, 0.08)),
                -ly + 0.05 + (i + 0.5) * bw,
                z + 0.015,
                float(rng.uniform(0.35, 0.7)),
                bw * 0.9,
                float(rng.uniform(0.07, 0.17)),
                bin_col if rng.random() < 0.8 else any_color(rng),
                skip_bottom=True,
            )
    return m


# ------------------------------------------------------------------ dynamic actors
def person(rng: np.random.Generator, phase: float) -> Mesh:
    m = Mesh()
    k = float(rng.uniform(0.9, 1.08))
    pants, shirt = pick(rng, CLOTH, 0.1), pick(rng, CLOTH, 0.2)
    skin, shoes = pick(rng, SKIN), (30, 30, 30)
    vest = pick(rng, VEST) if rng.random() < 0.7 else None
    swing = 0.28 * math.sin(phase)
    hip_z, sh_z = 0.88 * k, 1.45 * k
    for side, s in ((1, swing), (-1, -swing)):
        y = side * 0.11
        m.beam((0.0, y, hip_z), (s * k, y, 0.08), 0.14, pants)
        m.box(s * k + 0.04, y, 0.0, 0.24, 0.11, 0.09, shoes)
        m.beam((0.0, side * 0.27, sh_z - 0.03), (-s * 0.7, side * 0.31, 0.85 * k), 0.085, shirt)
        m.box(-s * 0.7, side * 0.31, 0.76 * k, 0.06, 0.06, 0.09, skin, skip_bottom=False)
    torso = vest or shirt
    m.box(0.0, 0.0, hip_z - 0.03, 0.23, 0.44, sh_z - hip_z + 0.05, torso, skip_bottom=False)
    if vest is not None:  # reflective bands
        for z in (1.02 * k, 1.17 * k):
            m.box(0.0, 0.0, z, 0.236, 0.446, 0.04, (215, 220, 220), skip_bottom=True)
        m.box(0.0, 0.0, sh_z, 0.2, 0.46, 0.06, shirt)
    m.box(0.0, 0.0, sh_z + 0.05, 0.09, 0.1, 0.07, skin)
    m.prism(0.0, 0.0, sh_z + 0.11, 0.105, 0.2, skin)
    if rng.random() < 0.6:  # hard hat
        m.prism(
            0.0, 0.0, sh_z + 0.27, 0.13, 0.08, pick(rng, [(40, 210, 245), (230, 230, 230), (40, 40, 200)])
        )
    else:
        m.prism(0.0, 0.0, sh_z + 0.27, 0.11, 0.06, pick(rng, CLOTH))
    return m


def forklift(rng: np.random.Generator, length: float = 2.4, width: float = 1.15) -> Mesh:
    """Manual counterbalance forklift, forks towards +x."""
    m = Mesh()
    paint = pick(rng, FORKLIFT_PAINT, 0.06)
    black, steel = (30, 30, 30), pick(rng, [(70, 70, 70), (45, 45, 45), (120, 120, 120)])
    back, front = -length / 2, length / 2
    mast_x = front - 0.95
    m.box((back + 0.35 + mast_x) / 2, 0, 0.18, mast_x - back - 0.35, width, 0.55, paint, skip_bottom=False)
    m.box(
        back + 0.19, 0, 0.18, 0.38, width * 0.96, 0.95, scale(paint, 0.85), skip_bottom=False
    )  # counterweight
    for x, r in ((back + 0.45, 0.2), (mast_x - 0.2, 0.28)):
        for y in (-width / 2 + 0.08, width / 2 - 0.08):
            m.wheel(x, y, r, 0.2, black)
    for y in (-width / 2 + 0.12, width / 2 - 0.12):  # overhead guard
        m.box(back + 0.5, y, 0.72, 0.07, 0.07, 1.4, black)
        m.box(mast_x - 0.15, y, 0.72, 0.07, 0.07, 1.4, black)
    m.box(
        (back + mast_x) / 2 + 0.15, 0, 2.1, mast_x - back - 0.5, width - 0.15, 0.07, black, skip_bottom=False
    )
    m.box(back + 0.65, 0, 0.73, 0.4, 0.45, 0.12, black)  # seat
    m.box(back + 0.5, 0, 0.85, 0.12, 0.45, 0.45, black)
    if rng.random() < 0.7:  # driver
        vest = pick(rng, VEST)
        m.box(back + 0.65, 0, 0.88, 0.24, 0.42, 0.6, vest)
        m.prism(back + 0.65, 0, 1.52, 0.11, 0.22, pick(rng, SKIN))
        m.prism(back + 0.65, 0, 1.72, 0.13, 0.07, pick(rng, VEST))
    for y in (-0.38, 0.38):  # mast rails
        m.box(mast_x + 0.08, y, 0.08, 0.1, 0.09, 2.2, steel, skip_bottom=False)
    lift = float(rng.uniform(0.03, 0.35)) if rng.random() < 0.8 else float(rng.uniform(0.35, 1.2))
    for z in (1.2, 2.2):
        m.box(mast_x + 0.08, 0, z, 0.08, 0.76, 0.1, steel, skip_bottom=False)
    m.box(mast_x + 0.17, 0, lift, 0.06, 0.95, 0.55, steel, skip_bottom=False)  # carriage
    for y in (-0.25, 0.25):
        m.box(
            (mast_x + 0.2 + front) / 2,
            y,
            lift,
            front - mast_x - 0.2,
            0.11,
            0.05,
            (55, 55, 60),
            skip_bottom=False,
        )
    m.prism(back + 0.7, 0, 2.17, 0.06, 0.1, (20, 150, 250))  # beacon
    return m


def robot(rng: np.random.Generator, kind: str, length: float, width: float, height: float) -> Mesh:
    """Another fleet robot (pallet: forks + tall rear body; cart: low flat under-ride)."""
    m = Mesh()
    body = pick(rng, [(225, 225, 225), (185, 120, 30), (60, 60, 60), (20, 160, 240)], 0.05)
    accent = pick(rng, [(30, 140, 245), (190, 110, 20), (40, 200, 240)])
    dark, light = (35, 35, 35), pick(rng, [(255, 200, 40), (60, 220, 60), (40, 180, 255)])
    if kind == "pallet":
        back = -length / 2
        blen = 0.65
        cx = back + blen / 2
        m.box(cx, 0, 0.05, blen, width, 0.85, body, skip_bottom=False)
        m.box(cx, 0, 0.5, blen + 0.006, width + 0.006, 0.09, accent, skip_bottom=True)
        m.box(cx, 0, 0.9, blen * 0.55, width * 0.7, height - 1.1, scale(body, 0.8))
        m.prism(cx, 0, height - 0.2, 0.09, 0.12, dark)
        m.prism(cx, 0, height - 0.08, 0.05, 0.08, light)
        fork_x0 = back + blen
        for y in (-0.22, 0.22):
            m.box(
                (fork_x0 + length / 2) / 2, y, 0.03, length / 2 - fork_x0, 0.16, 0.07, dark, skip_bottom=False
            )
        m.box(fork_x0 + 0.04, 0, 0.1, 0.08, width * 0.85, 0.5, dark)
        m.box(cx, 0, 0.0, blen * 0.8, width * 0.9, 0.05, dark)
    else:
        m.box(0, 0, 0.04, length, width, height - 0.1, body, skip_bottom=False)
        m.box(0, 0, 0.12, length + 0.006, width + 0.006, 0.05, light, skip_bottom=True)
        m.box(0, 0, height - 0.06, length * 0.92, width * 0.92, 0.03, dark)
        m.prism(0, 0, height - 0.03, 0.18, 0.03, scale(dark, 2.0))
        for x in (-length * 0.35, length * 0.35):
            m.box(x, 0, 0.0, 0.18, width * 0.9, 0.04, dark)
        m.box(length / 2 + 0.005, 0, 0.18, 0.01, width * 0.5, 0.07, dark, skip_bottom=False)
    return m


# ------------------------------------------------------------------ static plant
def wall(
    rng: np.random.Generator, length: float, width: float, height: float, color: Color, band: Color
) -> Mesh:
    m = Mesh()
    along_x = length >= width
    long, short = (length, width) if along_x else (width, length)
    n = max(1, int(round(long / 2.5)))
    step = long / n
    for i in range(n):
        c = -long / 2 + (i + 0.5) * step
        col = scale(color, float(rng.uniform(0.94, 1.05)))
        for z0, z1, cc in ((0.0, 1.1, scale(col, 0.92)), (1.1, 1.3, band), (1.3, min(height, 4.5), col)):
            if along_x:
                m.box(c, 0, z0, step, short, z1 - z0, cc, skip_bottom=True)
            else:
                m.box(0, c, z0, short, step, z1 - z0, cc, skip_bottom=True)
    return m


def rack(rng: np.random.Generator, length: float, width: float, height: float) -> Mesh:
    """Pallet racking along local x: uprights, beams and stored goods."""
    m = Mesh()
    upright = pick(rng, [(150, 80, 25), (120, 60, 20), (90, 90, 90)])
    beam_c = pick(rng, [(30, 130, 240), (40, 180, 235), (140, 80, 30)])
    n = max(1, int(round(length / 2.9)))
    bay = length / n
    hy = width / 2 - 0.05
    levels = [1.5, 3.0, 4.5]
    for i in range(n + 1):
        x = -length / 2 + i * bay
        x = min(max(x, -length / 2 + 0.05), length / 2 - 0.05)
        for y in (-hy, hy):
            m.box(x, y, 0.0, 0.09, 0.09, height, upright)
    for i in range(n):
        xc = -length / 2 + (i + 0.5) * bay
        for z in levels:
            for y in (-hy, hy):
                m.box(xc, y, z - 0.1, bay - 0.09, 0.06, 0.1, beam_c, skip_bottom=False)
        for base in [0.0, *levels[:2]]:
            for slot in (-0.25, 0.25):
                if rng.random() < 0.18:
                    continue
                x = xc + slot * bay
                z = base
                if base > 0:
                    m.box(x, 0, z, bay * 0.43, width * 0.9, 0.1, pick(rng, WOOD))
                    z += 0.1
                m.box(
                    x,
                    float(rng.uniform(-0.05, 0.05)),
                    z,
                    bay * float(rng.uniform(0.3, 0.46)),
                    width * float(rng.uniform(0.65, 0.9)),
                    float(rng.uniform(0.4, 1.15)),
                    pick(rng, GOODS, 0.1),
                    skip_bottom=True,
                )
    return m


def column(rng: np.random.Generator, length: float, width: float, height: float) -> Mesh:
    m = Mesh()
    concrete = pick(rng, [(165, 165, 160), (130, 135, 140), (200, 200, 195)])
    m.box(0, 0, 1.0, length, width, min(height, 4.5) - 1.0, concrete, skip_bottom=True)
    for i in range(5):
        m.box(
            0,
            0,
            i * 0.2,
            length + 0.01,
            width + 0.01,
            0.2,
            (20, 200, 240) if i % 2 == 0 else (30, 30, 30),
            skip_bottom=True,
        )
    return m


def conveyor(rng: np.random.Generator, length: float, width: float, height: float) -> Mesh:
    m = Mesh()
    frame = pick(rng, [(110, 110, 105), (140, 90, 40), (60, 140, 220)])
    roller = (170, 170, 170)
    for y in (-width / 2 + 0.05, width / 2 - 0.05):
        m.box(0, y, height - 0.28, length, 0.09, 0.18, frame, skip_bottom=False)
        for x in np.arange(-length / 2 + 0.1, length / 2, 1.1):
            m.box(float(x), y, 0.0, 0.09, 0.09, height - 0.28, frame)
    for x in np.arange(-length / 2 + 0.12, length / 2 - 0.05, 0.28):
        m.box(float(x), 0, height - 0.18, 0.11, width - 0.18, 0.07, roller, skip_bottom=False)
    for _ in range(int(rng.integers(1, 5))):
        x = float(rng.uniform(-length / 2 + 0.4, length / 2 - 0.4))
        m.box(
            x,
            0,
            height - 0.11,
            float(rng.uniform(0.3, 0.7)),
            float(rng.uniform(0.4, 0.8)),
            float(rng.uniform(0.2, 0.55)),
            pick(rng, GOODS),
        )
    return m


def charger(rng: np.random.Generator, length: float, width: float, height: float) -> Mesh:
    m = Mesh()
    m.box(0, 0, 0.0, length, width, height, pick(rng, [(80, 80, 80), (200, 200, 200), (150, 90, 30)]))
    for sy in (-1, 1):
        y = sy * (width / 2 + 0.003)
        pts = [
            (-0.15 * sy * -1, y, 0.8),
            (0.15 * sy * -1, y, 0.8),
            (0.15 * sy * -1, y, 0.95),
            (-0.15 * sy * -1, y, 0.95),
        ]
        m.quad(*pts, (60, 230, 90))
    m.box(0, 0, 0.2, length * 0.5, width + 0.08, 0.1, (40, 170, 230), skip_bottom=False)
    return m


def kitting(rng: np.random.Generator, length: float, width: float, height: float) -> Mesh:
    m = Mesh()
    frame = pick(rng, METAL)
    for x in (-length / 2 + 0.05, length / 2 - 0.05):
        for y in (-width / 2 + 0.05, width / 2 - 0.05):
            m.box(x, y, 0.0, 0.06, 0.06, height - 0.05, frame)
    m.box(0, 0, height - 0.05, length, width, 0.05, pick(rng, WOOD), skip_bottom=False)
    m.box(0, 0, 0.25, length * 0.95, width * 0.9, 0.03, frame, skip_bottom=False)
    for x in np.arange(-length / 2 + 0.25, length / 2 - 0.2, 0.45):
        m.box(
            float(x),
            0,
            height,
            0.35,
            0.45,
            float(rng.uniform(0.1, 0.25)),
            pick(rng, [(170, 90, 30), (40, 40, 190), (40, 190, 230)]),
        )
        m.box(float(x), 0, 0.28, 0.35, 0.5, 0.2, pick(rng, GOODS))
    return m


def dock_door(rng: np.random.Generator, length: float, width: float, height: float) -> Mesh:
    m = Mesh()
    col = pick(rng, [(170, 170, 165), (110, 110, 110), (150, 100, 60), (210, 210, 210)])
    n = 12
    h = min(height, 4.0) / n
    for i in range(n):
        m.box(
            0,
            0,
            i * h,
            length,
            width + 0.004 * (i % 2),
            h,
            scale(col, 1.0 if i % 2 else 0.85),
            skip_bottom=True,
        )
    for x in (-length / 2 - 0.08, length / 2 + 0.08):
        m.box(x, 0.05, 0.0, 0.16, width + 0.1, 1.1, (25, 195, 240))
    return m


STATIC_BUILDERS = {
    "rack": rack,
    "column": column,
    "conveyor": conveyor,
    "charger": charger,
    "kitting": kitting,
    "dock_door": dock_door,
}


# ------------------------------------------------------------------ distractors
def distractor(rng: np.random.Generator) -> Mesh:
    """Unlabelled clutter that must not be mistaken for any class."""
    m = Mesh()
    kind = int(rng.integers(8))
    if kind == 0:  # loose cartons
        for _ in range(int(rng.integers(1, 5))):
            lx, ly, lz = rng.uniform(0.2, 0.8, 3)
            m.box(
                *rng.uniform(-0.4, 0.4, 2),
                0.0,
                lx,
                ly,
                lz,
                pick(rng, GOODS, 0.3),
                yaw=float(rng.uniform(0, 6.3)),
            )
    elif kind == 1:  # drums
        for _ in range(int(rng.integers(1, 4))):
            m.prism(
                *rng.uniform(-0.5, 0.5, 2),
                0.0,
                float(rng.uniform(0.2, 0.32)),
                float(rng.uniform(0.6, 0.95)),
                any_color(rng),
            )
    elif kind == 2:  # safety barrier
        col = pick(rng, [(25, 195, 240), (40, 40, 200)])
        for y in (-0.7, 0.0, 0.7):
            m.box(0, y, 0.0, 0.1, 0.1, 1.0, col)
        for z in (0.4, 0.85):
            m.box(0, 0, z, 0.07, 1.5, 0.12, col, skip_bottom=False)
    elif kind == 3:  # open shelving
        col = pick(rng, METAL, 0.2)
        for x in (-0.4, 0.4):
            for y in (-0.25, 0.25):
                m.box(x, y, 0.0, 0.05, 0.05, 1.6, col)
        for z in (0.3, 0.8, 1.3):
            m.box(0, 0, z, 0.85, 0.55, 0.03, col, skip_bottom=False)
            m.box(float(rng.uniform(-0.2, 0.2)), 0, z + 0.03, 0.35, 0.4, 0.25, pick(rng, GOODS, 0.3))
    elif kind == 4:  # long planks / profiles on the floor
        for _ in range(int(rng.integers(1, 5))):
            m.box(
                *rng.uniform(-0.5, 0.5, 2),
                0.0,
                float(rng.uniform(0.6, 1.8)),
                float(rng.uniform(0.05, 0.16)),
                float(rng.uniform(0.02, 0.1)),
                pick(rng, WOOD + METAL),
                yaw=float(rng.uniform(0, 6.3)),
            )
    elif kind == 5:  # cabinet or machine
        lx, ly, lz = rng.uniform(0.4, 1.5), rng.uniform(0.4, 1.0), rng.uniform(0.6, 2.0)
        m.box(0, 0, 0.0, lx, ly, lz, any_color(rng))
        m.box(lx / 2 + 0.003, 0, lz * 0.4, 0.006, ly * 0.5, lz * 0.3, any_color(rng), skip_bottom=False)
    elif kind == 6:  # traffic cones / bollards
        for _ in range(int(rng.integers(1, 5))):
            x, y = rng.uniform(-0.8, 0.8, 2)
            col = pick(rng, [(20, 110, 240), (25, 195, 240)])
            m.box(x, y, 0.0, 0.3, 0.3, 0.04, col)
            m.prism(x, y, 0.04, 0.08, 0.3, col, 6)
            m.prism(x, y, 0.34, 0.05, 0.15, (225, 225, 225), 6)
    else:  # trestle table
        col = any_color(rng)
        for x in (-0.5, 0.5):
            for y in (-0.3, 0.3):
                m.box(x, y, 0.0, 0.05, 0.05, 0.7, col)
        m.box(0, 0, 0.7, 1.15, 0.7, 0.04, any_color(rng), skip_bottom=False)
    return m
