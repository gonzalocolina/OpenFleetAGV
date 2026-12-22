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

# Surface materials, used by the shaded renderer (`shading.py`) for procedural texture,
# gloss and emission. The flat renderer ignores them.
M_PLAIN = 0
M_WOOD = 1
M_CARDBOARD = 2
M_PAINT = 3  # painted steel: racks, frames, forklift body
M_CONCRETE = 4
M_CLADDING = 5  # corrugated wall cladding
M_FABRIC = 6
M_SKIN = 7
M_PLASTIC = 8
M_RUBBER = 9
M_WRAP = 10  # stretch film
M_REFLECTIVE = 11  # retro-reflective tape on vests
M_EMISSIVE = 12  # lamps, beacons, LEDs: not lit
M_STEEL = 13  # bare steel: forks, rollers, mast
M_PERFORATED = 14  # rack uprights: painted steel with rows of slots
M_CRATE = 15  # stacked plastic crates (stored goods)
M_BLOCK = 16  # painted concrete block wall: courses in running bond
M_PANEL = 17  # insulated sandwich panel: fine horizontal ribs
N_MATERIALS = 18


class Mesh:
    def __init__(self, mat: int = M_PLAIN) -> None:
        self.quads: list[np.ndarray] = []
        self.colors: list[np.ndarray] = []
        self.mats: list[int] = []
        self.smooth: list[bool] = []  # quad is part of a rounded surface (GPU smooths its normals)
        self.mat = mat  # material of the primitives added next, unless they name one
        self.casts: list[bool] = []  # quad goes into the baked static shadows
        self.shadow = True  # whether the primitives added next cast baked shadows

    # ---------------------------------------------------------------- primitives
    def quad(self, p0, p1, p2, p3, color: Color, mat: int | None = None, smooth: bool = False) -> None:
        """Planar quad, counter-clockwise when seen from its visible side."""
        self.quads.append(np.array([p0, p1, p2, p3], float))
        self.colors.append(np.array(color, float))
        self.mats.append(self.mat if mat is None else mat)
        self.smooth.append(smooth)
        self.casts.append(self.shadow)

    def hexahedron(
        self, c: np.ndarray, color: Color, skip_bottom: bool = True, mat: int | None = None
    ) -> None:
        """c = (8,3): bottom ring CCW seen from above (0..3), then top ring (4..7)."""
        faces = [(4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
        if not skip_bottom:
            faces.append((3, 2, 1, 0))
        col = np.array(color, float)
        mat = self.mat if mat is None else mat
        for f in faces:
            self.quads.append(c[list(f)])
            self.colors.append(col)
            self.mats.append(mat)
            self.smooth.append(False)
            self.casts.append(self.shadow)

    def box(
        self,
        cx,
        cy,
        z0,
        lx,
        ly,
        lz,
        color: Color,
        yaw: float = 0.0,
        skip_bottom: bool | None = None,
        mat: int | None = None,
    ) -> None:
        """Box with footprint centre (cx, cy), bottom at z0, size (lx, ly, lz)."""
        ca, sa = math.cos(yaw), math.sin(yaw)
        hx, hy = lx / 2, ly / 2
        ring = [
            (cx + ca * x - sa * y, cy + sa * x + ca * y)
            for x, y in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy))
        ]
        c = np.array([(x, y, z0) for x, y in ring] + [(x, y, z0 + lz) for x, y in ring])
        self.hexahedron(c, color, z0 <= 0.01 if skip_bottom is None else skip_bottom, mat)

    def beam(self, p0, p1, width: float, color: Color, mat: int | None = None) -> None:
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
        self.hexahedron(
            np.array([p0 + r for r in ring] + [p1 + r for r in ring]), color, skip_bottom=False, mat=mat
        )

    def prism(self, cx, cy, z0, radius, height, color: Color, sides: int = 8, mat: int | None = None) -> None:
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
                mat,
                smooth=True,
            )
        for i in range(0, sides, 2):
            j, k = (i + 1) % sides, (i + 2) % sides
            self.quad((cx, cy, z1), (xs[i], ys[i], z1), (xs[j], ys[j], z1), (xs[k], ys[k], z1), color, mat)

    def tube(
        self,
        p0,
        p1,
        r0: float,
        r1: float | None,
        color: Color,
        sides: int = 8,
        squash: float = 1.0,
        caps: tuple[bool, bool] = (True, True),
        mat: int | None = None,
    ) -> None:
        """Tapered tube from p0 (radius r0) to p1 (radius r1): limbs, torsos, heads, pucks.

        The cross-section is an ellipse whose second axis is `squash` times the first; for a
        vertical tube the first axis is local x and the second local y."""
        r1 = r0 if r1 is None else r1
        p0, p1 = np.array(p0, float), np.array(p1, float)
        d = p1 - p0
        d /= np.linalg.norm(d) + 1e-12
        ref = np.array([1.0, 0, 0]) if abs(d[2]) > 0.7 else np.array([0, 0, 1.0])
        a = ref - ref.dot(d) * d
        a /= np.linalg.norm(a)
        b = np.cross(d, a)
        ang = np.arange(sides) * 2 * math.pi / sides
        ring = np.cos(ang)[:, None] * a + squash * np.sin(ang)[:, None] * b
        lo, hi = p0 + r0 * ring, p1 + r1 * ring
        for i in range(sides):
            j = (i + 1) % sides
            self.quad(lo[i], lo[j], hi[j], hi[i], color, mat, smooth=True)
        for i in range(0, sides - 1, 2):
            j, k = (i + 1) % sides, (i + 2) % sides
            if caps[1]:
                self.quad(p1, hi[i], hi[j], hi[k], color, mat)
            if caps[0]:
                self.quad(p0, lo[k], lo[j], lo[i], color, mat)

    def ellipsoid(
        self,
        c,
        rx: float,
        ry: float,
        rz: float,
        color: Color,
        sides: int = 12,
        rings: int = 6,
        lo: float = -1.0,
        hi: float = 1.0,
        mat: int | None = None,
    ) -> None:
        """Axis-aligned ellipsoid around c (heads, hands, joints), or only the band between
        the heights lo * rz and hi * rz around it (hat domes, hair). `sides` must be even."""
        c = np.array(c, float)
        lats = np.linspace(math.asin(lo), math.asin(hi), rings + 1)
        ang = np.arange(sides) * 2 * math.pi / sides
        ca, sa = np.cos(ang), np.sin(ang)

        def ring(phi: float) -> np.ndarray:
            cp = math.cos(phi)
            return c + np.stack([rx * cp * ca, ry * cp * sa, np.full(sides, rz * math.sin(phi))], axis=1)

        pole = 1e-6
        for k in range(rings):
            a0, a1 = lats[k], lats[k + 1]
            if math.cos(a1) < pole:  # top pole: a fan of quads like the cap of a tube
                r = ring(a0)
                top = c + (0.0, 0.0, rz)
                for i in range(0, sides - 1, 2):
                    self.quad(top, r[i], r[i + 1], r[(i + 2) % sides], color, mat, smooth=True)
            elif math.cos(a0) < pole:  # bottom pole
                r = ring(a1)
                bot = c - (0.0, 0.0, rz)
                for i in range(0, sides - 1, 2):
                    self.quad(bot, r[(i + 2) % sides], r[i + 1], r[i], color, mat, smooth=True)
            else:
                r0, r1 = ring(a0), ring(a1)
                for i in range(sides):
                    j = (i + 1) % sides
                    self.quad(r0[i], r0[j], r1[j], r1[i], color, mat, smooth=True)

    def cap(self, ring, color: Color, mat: int | None = None) -> None:
        """Convex planar polygon (N,3), counter-clockwise from its visible side, as a quad fan
        (a leftover triangle repeats its last vertex)."""
        n = len(ring)
        for i in range(1, n - 1, 2):
            self.quad(ring[0], ring[i], ring[i + 1], ring[min(i + 2, n - 1)], color, mat)

    def loft(
        self,
        ring0,
        ring1,
        color: Color,
        cap0: bool = True,
        cap1: bool = True,
        mat: int | None = None,
        smooth: bool = False,
    ) -> None:
        """Solid between two parallel convex rings with matching vertices (prism, frustum,
        or a cone when ring1 collapses to a point: pass cap1=False). Either winding works;
        `smooth` marks the side walls as one rounded surface."""
        r0, r1 = np.asarray(ring0, float), np.asarray(ring1, float)
        if _newell(r0) @ (r1.mean(0) - r0.mean(0)) < 0:
            r0, r1 = r0[::-1], r1[::-1]
        n = len(r0)
        for i in range(n):
            j = (i + 1) % n
            self.quad(r0[i], r0[j], r1[j], r1[i], color, mat, smooth)
        if cap0:
            self.cap(r0[::-1], color, mat)
        if cap1:
            self.cap(r1, color, mat)

    def extrude(
        self, footprint, z0, z1, color: Color, skip_bottom: bool | None = None, mat: int | None = None
    ) -> None:
        """Vertical prism over a convex footprint [(x, y), ...]."""
        bottom = not (z0 <= 0.01 if skip_bottom is None else skip_bottom)
        lo, hi = [(x, y, z0) for x, y in footprint], [(x, y, z1) for x, y in footprint]
        self.loft(lo, hi, color, bottom, mat=mat)

    def extrude_y(self, profile, y0, y1, color: Color, mat: int | None = None) -> None:
        """Convex side profile [(x, z), ...] extruded across y0..y1 (hoods, forks, fenders)."""
        self.loft([(x, y0, z) for x, z in profile], [(x, y1, z) for x, z in profile], color, mat=mat)

    def cylinder_y(
        self, cx, cy, cz, radius, width, color: Color, sides: int = 12, mat: int | None = None
    ) -> None:
        """Cylinder with its axis along local y (tyres, hubs, tanks)."""
        a = np.arange(sides) * 2 * math.pi / sides
        xs, zs = cx + radius * np.cos(a), cz + radius * np.sin(a)
        y0, y1 = np.full(sides, cy - width / 2), np.full(sides, cy + width / 2)
        self.loft(np.stack([xs, y0, zs], 1), np.stack([xs, y1, zs], 1), color, mat=mat, smooth=True)

    def wheel(self, cx, cy, radius, width, tyre: Color, hub: Color, sides: int = 16) -> None:
        """Tyre on the floor with its axle along local y, recessed rim and central hub cap."""
        self.cylinder_y(cx, cy, radius, radius, width, tyre, sides, M_RUBBER)
        self.cylinder_y(cx, cy, radius, radius * 0.58, width + 0.01, hub, 12, M_STEEL)
        self.cylinder_y(cx, cy, radius, radius * 0.24, width + 0.024, scale(hub, 0.55), 8, M_STEEL)
        if radius >= 0.18:
            for a in np.arange(sides) * (2 * math.pi / sides):
                dx, dz = math.sin(a), math.cos(a)
                if dz < -0.94:
                    continue
                x, z = cx + radius * dx, radius * (1 + dz)
                self.beam(
                    (x, cy - width * 0.43, z),
                    (x + dz * 0.034, cy + width * 0.43, z - dx * 0.034),
                    0.014,
                    scale(tyre, 1.4),
                    M_RUBBER,
                )

    def disc(
        self, centre, normal, radius, thickness, color: Color, sides: int = 8, mat: int | None = None
    ) -> None:
        """Flat cylinder of any orientation (steering wheels, lenses)."""
        c, n = np.asarray(centre, float), np.asarray(normal, float)
        n = n / np.linalg.norm(n)
        u = np.cross(n, (0.0, 0.0, 1.0) if abs(n[2]) < 0.9 else (1.0, 0.0, 0.0))
        u /= np.linalg.norm(u)
        v = np.cross(n, u)
        a = np.arange(sides) * 2 * math.pi / sides
        ring = c + radius * (np.cos(a)[:, None] * u + np.sin(a)[:, None] * v)
        self.loft(ring, ring + n * thickness, color, mat=mat, smooth=True)

    # ---------------------------------------------------------------- assembly
    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        if not self.quads:
            return np.zeros((0, 4, 3)), np.zeros((0, 3))
        return np.stack(self.quads), np.stack(self.colors)

    def materials(self) -> np.ndarray:
        return np.array(self.mats, np.int64)

    def smooth_flags(self) -> np.ndarray:
        return np.array(self.smooth, bool)

    def shadow_flags(self) -> np.ndarray:
        return np.array(self.casts, bool)

    def transformed(self, x: float, y: float, theta: float) -> tuple[np.ndarray, np.ndarray]:
        verts, cols = self.arrays()
        return transform(verts, x, y, theta), cols


def _newell(ring: np.ndarray) -> np.ndarray:
    """Area-weighted normal of a planar polygon (right-hand rule over its vertex order)."""
    return np.cross(ring, np.roll(ring, -1, 0)).sum(0)


def chamfered(x0, x1, hy, back: float, front: float | None = None) -> list[tuple[float, float]]:
    """Footprint x0..x1 by -hy..hy with its rear (and front) corners cut at 45 degrees."""
    f = back if front is None else front
    return [
        (x0 + back, -hy), (x1 - f, -hy), (x1, -hy + f), (x1, hy - f),
        (x1 - f, hy), (x0 + back, hy), (x0, hy - back), (x0, -hy + back),
    ]  # fmt: skip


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


WOOD = [
    (105, 160, 195),
    (85, 135, 170),
    (130, 175, 205),
    (70, 105, 135),
    (125, 140, 150),
    (95, 108, 120),  # weathered grey-brown EUR wood
    (75, 88, 100),  # dark aged timber
    (155, 185, 208),  # pale fresh pine
    (175, 200, 220),  # bright bleached wood under fluorescent light
]
CARDBOARD = [(80, 135, 175), (100, 155, 190), (60, 110, 150), (170, 190, 205), (200, 205, 205)]
GOODS = CARDBOARD + [(150, 90, 40), (60, 60, 170), (70, 140, 60), (60, 60, 60), (215, 215, 215)]
METAL = [(150, 148, 145), (95, 95, 95), (190, 188, 185), (140, 90, 40), (60, 140, 220)]
SKIN = [(130, 170, 220), (90, 130, 185), (55, 85, 135), (160, 190, 230)]
VEST = [(20, 140, 245), (30, 230, 235), (40, 215, 170)]
HAIR = [(20, 20, 25), (25, 40, 60), (45, 75, 110), (60, 110, 150), (150, 155, 160)]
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


def pick_goods(rng: np.random.Generator, wild: float = 0.0) -> tuple[Color, int]:
    """`pick(rng, GOODS, wild)` (same draws) and the material: cartons or plastic crates."""
    if rng.random() < wild:
        return any_color(rng), M_CRATE
    i = int(rng.integers(len(GOODS)))
    return jitter(rng, GOODS[i]), M_CARDBOARD if i < len(CARDBOARD) else M_CRATE


# ------------------------------------------------------------------ loads
def pallet(rng: np.random.Generator, wild: float = 0.05, *, damaged: bool = False) -> Mesh:
    """EUR pallet, 1.2 x 0.8 x 0.144 m: top boards, cross boards, 9 blocks, bottom boards."""
    m = Mesh(M_WOOD)
    base = pick(rng, WOOD, wild)
    # Keep unusual finishes muted enough for the timber to show through.
    mean = sum(base) / 3
    if max(base) - min(base) > 100:
        base = tuple(int(0.4 * c + 0.6 * mean) for c in base)
    # Exchange pools include weathered timber and painted rental pallets (BGR).
    finish = rng.random()
    if finish < 0.12:
        base = pick(rng, [(145, 80, 26), (42, 43, 155)])
    elif finish < 0.45:
        base = scale(base, float(rng.uniform(0.52, 0.82)))
    wear = float(rng.uniform(0.002, 0.018))

    def board(cx, cy, z0, lx, ly, lz):
        m.box(cx, cy, z0, lx, ly, lz, scale(base, float(rng.uniform(0.85, 1.12))))

    for y in (-0.350, 0.0, 0.350):  # bottom boards
        board(0.0, y, 0.0, PALLET_LENGTH, 0.145 if y == 0 else 0.100, 0.022)
    dark = scale(base, float(rng.uniform(0.60, 0.95)))
    for x in (-0.5275, 0.0, 0.5275):  # 9 blocks
        for y in (-0.350, 0.0, 0.350):
            # Recess worn blocks slightly under the deck, keeping fork openings clear.
            inset = float(rng.uniform(0, wear))
            m.box(
                x, y, 0.022, 0.145 - inset, (0.145 if y == 0 else 0.100) - inset, 0.078, jitter(rng, dark, 12)
            )
    for x in (-0.5275, 0.0, 0.5275):  # cross boards
        board(x, 0.0, 0.100, 0.145, PALLET_WIDTH, 0.022)
    # Narrow replacement boards change the visible gaps without moving the load plane.
    inner = float(rng.uniform(0.080, 0.112))
    for y, w in ((-0.3275, 0.145), (-0.165, inner), (0.0, 0.145), (0.165, inner), (0.3275, 0.145)):
        loss = 0.37 if damaged and y == 0.165 else 0.0
        board(-loss / 2, y, 0.122, PALLET_LENGTH - loss, w, 0.022)
    return m


def mixed_pallet(rng: np.random.Generator, wild: float = 0.05) -> tuple[Mesh, bool]:
    """Mesh and whether the standard EUR docking points apply."""
    style = rng.random()
    if style > 0.45:
        return pallet(rng, wild), True
    if style < 0.16:
        m = Mesh(M_PLASTIC)
        col = pick(rng, [(98, 56, 22), (48, 50, 48), (68, 98, 42)])
        for y in (-0.34, 0, 0.34):
            m.box(0, y, 0, 1.2, 0.12, 0.02, col)
            for x in (-0.52, 0, 0.52):
                m.box(x, y, 0.02, 0.14, 0.11, 0.09, col)
        for x in np.linspace(-0.57, 0.57, 11):
            m.box(x, 0, 0.11, 0.06, 0.8, 0.034, col)
        for y in np.linspace(-0.38, 0.38, 8):
            m.box(0, y, 0.11, 1.2, 0.04, 0.033, col)
        return m, False
    if style < 0.32:  # 48 x 40 inch stringer pallet
        m = Mesh(M_WOOD)
        col = pick(rng, WOOD)
        for y in (-0.48, 0, 0.48):
            m.box(0, y, 0.02, 1.2192, 0.055, 0.104, scale(col, 0.78))
        for z, count in ((0, 5), (0.124, 7)):
            for x in np.linspace(-0.54, 0.54, count):
                m.box(x, 0, z, 0.1392, 1.016, 0.02, jitter(rng, col))
        return m, False
    return pallet(rng, wild, damaged=True), True


def pallet_goods(rng: np.random.Generator) -> Mesh:
    """Random goods standing on a pallet (possibly nothing)."""
    m = Mesh()
    style = rng.random()
    z = 0.144
    if style < 0.2:
        return m
    lx = float(rng.uniform(0.7, 1.2))
    ly = float(rng.uniform(0.55, 0.8))
    col, m.mat = pick_goods(rng, 0.15)
    h = float(rng.uniform(0.2, 1.2))
    if style < 0.5:  # single box with a tape strip and labels
        m.box(0, 0, z, lx, ly, h, col)
        tape = scale(col, 0.7)
        m.box(0, 0, z + h, lx, 0.07, 0.004, tape, mat=M_PLASTIC)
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
            m.quad(*pts, (225, 228, 230), M_PLAIN)
            for i in (0, 1, 3, 6, 7, 10, 13, 14):
                m.box(
                    x + sx * 0.001,
                    y + (i - 7) * 0.009,
                    zl + 0.025,
                    0.001,
                    0.004 + 0.002 * (i % 2),
                    0.055,
                    (32, 32, 32),
                    mat=M_PLAIN,
                )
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
        m.mat = M_WRAP
        # Preblend the film over individual carton layers for the opaque renderer.
        layers = max(1, round(h / 0.32))
        for i in range(layers):
            m.box(0, 0, z + i * h / layers, lx, ly, h / layers - 0.003, scale(wrap, 0.94 + 0.09 * (i % 2)))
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
    """Kitting cart 1.0 x 0.8 x 0.9 m: four legs at the lidar leg positions, swivel castors,
    tubular frame, shelves and rimmed tote bins."""
    m = Mesh(M_PAINT)
    frame = pick(rng, METAL, wild)
    lx, ly = CART_LENGTH / 2 - 0.05, CART_WIDTH / 2 - 0.05
    leg_w = float(rng.uniform(0.04, 0.06))
    for x in (-lx, lx):
        for y in (-ly, ly):
            m.box(x, y, 0.085, leg_w, leg_w, CART_HEIGHT - 0.085, frame, skip_bottom=False)
            # swivel castor: steel mounting plate, fork and round rubber wheel on the floor
            m.box(
                x,
                y,
                0.072,
                leg_w * 1.45,
                leg_w * 1.45,
                0.014,
                (150, 152, 155),
                skip_bottom=False,
                mat=M_STEEL,
            )
            for sy in (-1, 1):
                m.box(
                    x,
                    y + sy * 0.021,
                    0.036,
                    0.024,
                    0.008,
                    0.038,
                    (130, 132, 135),
                    skip_bottom=False,
                    mat=M_STEEL,
                )
            m.cylinder_y(x, y, 0.036, 0.036, 0.030, (32, 32, 35), 12, M_RUBBER)
            m.cylinder_y(x, y, 0.036, 0.017, 0.034, (165, 168, 170), 8, M_STEEL)
    shelf_zs = [0.45, 0.70] if rng.random() < 0.7 else [0.55]
    for z in [*shelf_zs, CART_HEIGHT - 0.04]:
        for y in (-ly, ly):
            m.box(0, y, z, 2 * lx - leg_w, 0.03, 0.04, frame, skip_bottom=False)
        for x in (-lx, lx):
            m.box(x, 0, z, 0.03, 2 * ly - leg_w, 0.04, frame, skip_bottom=False)
    # push handle bar on the rear (-x) end
    for y in (-ly, ly):
        m.tube(
            (-lx, y, CART_HEIGHT),
            (-lx - 0.04, y, CART_HEIGHT + 0.08),
            0.014,
            0.014,
            (35, 35, 38),
            sides=8,
            mat=M_RUBBER,
        )
    m.tube(
        (-lx - 0.04, -ly, CART_HEIGHT + 0.08),
        (-lx - 0.04, ly, CART_HEIGHT + 0.08),
        0.016,
        0.016,
        (35, 35, 38),
        sides=8,
        mat=M_RUBBER,
    )
    shelf_col = pick(rng, [(120, 120, 120), (180, 180, 175), (90, 150, 180)], wild)
    bin_col = pick(rng, [(170, 90, 30), (40, 40, 190), (40, 190, 230), (70, 150, 60), (110, 110, 110)], 0.2)
    for z in shelf_zs:
        m.box(0, 0, z, 2 * lx, 2 * ly, 0.015, shelf_col, skip_bottom=False)
        n = int(rng.integers(0, 4))
        for i in range(n):
            bw = (2 * ly - 0.1) / max(n, 1)
            bx = float(rng.uniform(-0.08, 0.08))
            by = -ly + 0.05 + (i + 0.5) * bw
            blx = float(rng.uniform(0.35, 0.7))
            bly = bw * 0.88
            bh = float(rng.uniform(0.07, 0.17))
            bc = bin_col if rng.random() < 0.8 else any_color(rng)
            m.box(bx, by, z + 0.015, blx, bly, bh, bc, skip_bottom=True, mat=M_PLASTIC)
            # Euro-tote top rim lip
            m.box(
                bx,
                by,
                z + 0.015 + bh - 0.018,
                blx + 0.014,
                bly + 0.014,
                0.018,
                scale(bc, 0.88),
                skip_bottom=False,
                mat=M_PLASTIC,
            )
            # small white label card on the front face
            m.box(
                bx + blx / 2 + 0.002,
                by,
                z + 0.015 + bh * 0.35,
                0.003,
                min(0.09, bly * 0.5),
                min(0.045, bh * 0.4),
                (228, 230, 232),
                skip_bottom=False,
                mat=M_PLAIN,
            )
    return m


# ------------------------------------------------------------------ dynamic actors
def _leg(
    hip: np.ndarray, angle: float, bend: float, thigh: float, shin: float
) -> tuple[np.ndarray, np.ndarray]:
    """Knee and ankle of a leg swung `angle` forward with the knee bent by `bend` (rad)."""
    knee = hip + thigh * np.array([math.sin(angle), 0.0, -math.cos(angle)])
    a2 = angle - bend
    return knee, knee + shin * np.array([math.sin(a2), 0.0, -math.cos(a2)])


HAT = [(40, 210, 245), (230, 230, 230), (40, 40, 200), (40, 140, 245), (180, 120, 30), (60, 170, 60)]
WORKWEAR = [(90, 50, 25), (60, 60, 60), (35, 35, 35), (110, 80, 40), (40, 60, 90), (30, 90, 160)]


def worker_look(rng: np.random.Generator) -> dict:
    """Body, clothes and headwear of one plant worker. Every draw happens here, so all the
    gait phases of a person (cached separately) get the same look."""
    jacket = rng.random() < 0.35
    vest = pick(rng, VEST) if rng.random() < 0.7 else None
    headwear = rng.random()
    return {
        "k": float(rng.uniform(0.9, 1.08)),  # height
        "bw": float(rng.uniform(0.92, 1.12)),  # build
        "pants": pick(rng, CLOTH + WORKWEAR, 0.1),
        "top": pick(rng, WORKWEAR, 0.15) if jacket else pick(rng, CLOTH, 0.2),
        "jacket": jacket,
        "short_sleeves": not jacket and rng.random() < 0.35,
        "vest": vest,
        "skin": pick(rng, SKIN),
        "hair": pick(rng, HAIR),
        "shoes": pick(rng, [(28, 28, 30), (40, 55, 75), (25, 25, 25), (20, 60, 110)]),
        "gloves": pick(rng, [(35, 35, 40), (60, 140, 200), (200, 200, 200)]) if rng.random() < 0.4 else None,
        "headwear": "hard_hat" if headwear < 0.6 else "cap" if headwear < 0.8 else "none",
        "hat": pick(rng, HAT),
        "cap": pick(rng, CLOTH, 0.3),
        "ear_defenders": pick(rng, [(30, 120, 240), (40, 200, 230), (40, 40, 190)])
        if rng.random() < 0.2
        else None,
        "ponytail": rng.random() < 0.25,
        "trouser_bands": vest is not None and rng.random() < 0.35,
        "scanner": rng.random() < 0.15,
    }


def _ring(cx: float, z: float, rx: float, ry: float, cy: float = 0.0, sides: int = 12) -> np.ndarray:
    a = np.arange(sides) * 2 * math.pi / sides
    return np.stack([cx + rx * np.cos(a), cy + ry * np.sin(a), np.full(sides, z)], 1)


def _stack(m: Mesh, sections, color: Color, mat: int, cap0: bool = False, cap1: bool = False) -> None:
    """Smooth body made of horizontal elliptical sections [(x, z, rx, ry[, y]), ...], bottom up."""
    rings = [_ring(*s) for s in sections]
    for i in range(len(rings) - 1):
        last = i == len(rings) - 2
        m.loft(rings[i], rings[i + 1], color, cap0 and i == 0, cap1 and last, mat, smooth=True)


def _torso(m: Mesh, look: dict, x0: float, hip_z: float, sh_z: float, lean: float) -> None:
    """Pelvis, belt, chest and shoulders (widest at the shoulders, not a bottle), and the
    hi-vis vest with two hoops and continuous over-the-shoulder braces, or a jacket's zip."""
    bw = look["bw"]
    span = sh_z - hip_z

    def x(z: float) -> float:
        t = (z - hip_z) / span
        # subtle natural posture: slight chest fullness, slight lumbar tuck
        posture = 0.007 * math.sin(math.pi * max(0.0, min(1.0, (t - 0.25) / 0.75)))
        return x0 + lean * t + posture

    def sec(dz: float, rx: float, ry: float, base: float = hip_z) -> tuple[float, float, float, float]:
        return x(base + dz), base + dz, rx, ry * bw

    # pelvis: rounded crotch, widest at the hip joints (flush with the thigh balls of
    # `_leg_mesh`), a flat seat
    pelvis = [(-0.105, 0.05, 0.07, 0.0), (-0.075, 0.088, 0.15, 0.002), (-0.03, 0.098, 0.176, 0.002),
              (0.01, 0.1, 0.181, 0.002), (0.045, 0.1, 0.168, 0.001), (0.075, 0.1, 0.158, 0.0)]  # fmt: skip
    _stack(m, [(x(hip_z + dz) + dx, hip_z + dz, rx, ry * bw) for dz, rx, ry, dx in pelvis], look["pants"],
           M_FABRIC, cap0=True)  # fmt: skip
    _stack(m, [sec(0.06, 0.103, 0.161), sec(0.095, 0.103, 0.161)], (30, 30, 32), M_PLASTIC)  # belt
    m.box(
        x(hip_z + 0.078) + 0.104,
        0.0,
        hip_z + 0.063,
        0.008,
        0.042,
        0.03,
        (165, 168, 170),
        skip_bottom=False,
        mat=M_STEEL,
    )  # buckle
    top = [sec(0.07, 0.098, 0.155), sec(0.2, 0.096, 0.15), sec(-0.2, 0.112, 0.178, sh_z),
           sec(-0.08, 0.108, 0.188, sh_z), sec(-0.025, 0.101, 0.184, sh_z), sec(0.005, 0.084, 0.156, sh_z),
           sec(0.028, 0.064, 0.108, sh_z), sec(0.048, 0.052, 0.064, sh_z)]  # fmt: skip
    _stack(m, top, look["top"], M_FABRIC, cap1=True)
    # collar band at base of neck
    _stack(
        m,
        [sec(0.034, 0.058, 0.078, sh_z), sec(0.058, 0.054, 0.064, sh_z)],
        scale(look["top"], 0.85),
        M_FABRIC,
        cap1=True,
    )
    vest = look["vest"]
    if vest is not None:
        shell = [sec(0.09, 0.107, 0.163), sec(0.2, 0.104, 0.158), sec(-0.2, 0.121, 0.187, sh_z),
                 sec(-0.08, 0.116, 0.196, sh_z), sec(-0.025, 0.109, 0.192, sh_z), sec(0.008, 0.092, 0.164, sh_z),
                 sec(0.03, 0.072, 0.114, sh_z)]  # fmt: skip
        _stack(m, shell, vest, M_FABRIC)
        zs = [s[1] for s in shell]

        def radii(z: float) -> tuple[float, float]:
            return float(np.interp(z, zs, [s[2] for s in shell])), float(
                np.interp(z, zs, [s[3] for s in shell])
            )

        tape = (215, 220, 220)
        for z in (hip_z + 0.15, hip_z + 0.29):  # hoops
            rx, ry = radii(z + 0.022)
            _stack(m, [(x(z), z, rx + 0.004, ry + 0.004), (x(z + 0.045), z + 0.045, rx + 0.004, ry + 0.004)],
                   tape, M_REFLECTIVE)  # fmt: skip
        # front centre zip line on the vest
        zip_zs = [hip_z + 0.095, hip_z + 0.22, sh_z - 0.2, sh_z - 0.06, sh_z + 0.01]
        for za, zb in zip(zip_zs[:-1], zip_zs[1:], strict=False):
            rxa, _ = radii(za)
            rxb, _ = radii(zb)
            p = np.array(
                [
                    (x(za) + rxa + 0.002, -0.007, za),
                    (x(za) + rxa + 0.002, 0.007, za),
                    (x(zb) + rxb + 0.002, 0.007, zb),
                    (x(zb) + rxb + 0.002, -0.007, zb),
                ]
            )
            m.loft(p, p + (0.004, 0.0, 0.0), scale(vest, 0.45), mat=M_PLASTIC)
        # continuous over-the-shoulder reflective braces (front -> shoulder top -> back)
        hw_b = 0.020
        for side in (-1, 1):
            yc = side * 0.078 * bw
            # profile points (cx, z, nx, nz) along the brace from front hoop over shoulder to back hoop
            prof = []
            for z in (hip_z + 0.335, sh_z - 0.14, sh_z - 0.04, sh_z + 0.006):
                rx, ry = radii(z)
                d = rx * math.sqrt(max(0.0, 1.0 - (yc / ry) ** 2)) + 0.002
                prof.append((x(z) + d, z, 1.0, 0.0))
            # over the shoulder crest
            rx_top, ry_top = radii(sh_z + 0.024)
            d_top = rx_top * math.sqrt(max(0.0, 1.0 - min(0.95, (yc / ry_top) ** 2)))
            prof.append((x(sh_z + 0.024) + d_top * 0.45, sh_z + 0.026, 0.35, 0.94))
            prof.append((x(sh_z + 0.024) - d_top * 0.45, sh_z + 0.026, -0.35, 0.94))
            for z in (sh_z + 0.006, sh_z - 0.04, sh_z - 0.14, hip_z + 0.335):
                rx, ry = radii(z)
                d = rx * math.sqrt(max(0.0, 1.0 - (yc / ry) ** 2)) + 0.002
                prof.append((x(z) - d, z, -1.0, 0.0))
            for (xa, za, nxa, nza), (xb, zb, nxb, nzb) in zip(prof[:-1], prof[1:], strict=False):
                base_q = np.array(
                    [
                        (xa, yc - hw_b, za),
                        (xa, yc + hw_b, za),
                        (xb, yc + hw_b, zb),
                        (xb, yc - hw_b, zb),
                    ]
                )
                off_q = np.array(
                    [
                        (xa + nxa * 0.004, yc - hw_b, za + nza * 0.004),
                        (xa + nxa * 0.004, yc + hw_b, za + nza * 0.004),
                        (xb + nxb * 0.004, yc + hw_b, zb + nzb * 0.004),
                        (xb + nxb * 0.004, yc - hw_b, zb + nzb * 0.004),
                    ]
                )
                m.loft(base_q, off_q, tape, mat=M_REFLECTIVE)
    elif look["jacket"]:  # zip and a chest pocket conforming to the curved torso
        tzs = [s[1] for s in top]

        def tradii(z: float) -> tuple[float, float]:
            return float(np.interp(z, tzs, [s[2] for s in top])), float(
                np.interp(z, tzs, [s[3] for s in top])
            )

        def surf_x(z: float, y: float) -> float:
            rx, ry = tradii(z)
            return x(z) + rx * math.sqrt(max(0.0, 1.0 - min(0.98, (y / ry) ** 2))) + 0.002

        trim = scale(look["top"], 0.7)
        zip_zs = [hip_z + 0.08, hip_z + 0.22, sh_z - 0.18, sh_z - 0.02]
        for za, zb in zip(zip_zs[:-1], zip_zs[1:], strict=False):
            p = np.array(
                [
                    (surf_x(za, 0.0), -0.007, za),
                    (surf_x(za, 0.0), 0.007, za),
                    (surf_x(zb, 0.0), 0.007, zb),
                    (surf_x(zb, 0.0), -0.007, zb),
                ]
            )
            m.loft(p, p + (0.004, 0.0, 0.0), trim)
        z0, z1, y0, y1 = sh_z - 0.2, sh_z - 0.12, 0.045 * bw, 0.105 * bw
        p = np.array(
            [
                (surf_x(z0, y0), y0, z0),
                (surf_x(z0, y1), y1, z0),
                (surf_x(z1, y1), y1, z1),
                (surf_x(z1, y0), y0, z1),
            ]
        )
        m.loft(p, p + (0.004, 0.0, 0.0), trim)


def _arm(m: Mesh, look: dict, shoulder, elbow, wrist, hold: bool = False) -> None:
    """Shoulder cap, sleeve (long, or short with a bare forearm), oriented hand or glove,
    and a handheld scanner when `hold`."""
    top, skin = look["top"], look["skin"]
    shoulder, elbow, wrist = (np.asarray(p, float) for p in (shoulder, elbow, wrist))
    tuck_y = -math.copysign(0.008, shoulder[1])
    m.ellipsoid(shoulder + (0.0, tuck_y, 0.008), 0.058, 0.054, 0.056, top, sides=10, rings=4)  # deltoid
    if look["short_sleeves"]:
        mid = shoulder + 0.55 * (elbow - shoulder)
        m.tube(shoulder, mid, 0.056, 0.051, top, sides=8)
        m.tube(mid, elbow, 0.044, 0.039, skin, sides=8, caps=(True, False), mat=M_SKIN)
        m.ellipsoid(elbow, 0.039, 0.039, 0.039, skin, sides=8, rings=4, mat=M_SKIN)
        m.tube(elbow, wrist, 0.039, 0.029, skin, sides=8, caps=(False, True), mat=M_SKIN)
    else:
        m.tube(shoulder, elbow, 0.052, 0.042, top, sides=8, caps=(True, False))
        m.ellipsoid(elbow, 0.042, 0.042, 0.042, top, sides=8, rings=4)
        m.tube(elbow, wrist, 0.042, 0.035, top, sides=8, caps=(False, True))
    d = wrist - elbow
    d /= np.linalg.norm(d) + 1e-12
    glove = look["gloves"]
    h_col = glove or skin
    h_mat = M_FABRIC if glove else M_SKIN
    # hand aligned with forearm axis (palm + tapered fingers)
    palm_end = wrist + 0.065 * d
    m.tube(wrist + 0.025 * d, palm_end + (0.028, 0, 0), 0.014, 0.010, h_col, sides=6, mat=h_mat)
    tip_end = wrist + 0.115 * d
    m.tube(
        wrist - 0.005 * d, palm_end, 0.031, 0.036, h_col, sides=8, squash=0.62, caps=(True, False), mat=h_mat
    )
    m.tube(palm_end, tip_end, 0.036, 0.020, h_col, sides=8, squash=0.58, caps=(False, True), mat=h_mat)
    if hold:
        hand = wrist + 0.055 * d
        m.tube(hand, hand + (0.13, 0.0, 0.02), 0.032, 0.030, (40, 40, 42), sides=4,
               squash=0.45, mat=M_PLASTIC)  # fmt: skip
        m.box(
            hand[0] + 0.13,
            hand[1],
            hand[2] + 0.01,
            0.008,
            0.024,
            0.018,
            (40, 210, 80),
            skip_bottom=False,
            mat=M_EMISSIVE,
        )


def _rot_xz(pts: np.ndarray, origin: np.ndarray, pitch: float) -> np.ndarray:
    """Rotate (N, 3) points around `origin` in the XZ plane by `pitch` (+pitch = toe down)."""
    if abs(pitch) < 1e-6:
        return pts
    c, s = math.cos(pitch), math.sin(pitch)
    rel = pts - origin
    out = pts.copy()
    out[..., 0] = origin[0] + c * rel[..., 0] + s * rel[..., 2]
    out[..., 2] = origin[2] - s * rel[..., 0] + c * rel[..., 2]
    return out


def _leg_mesh(m: Mesh, look: dict, hip, knee, ankle, foot_pitch: float = 0.0) -> None:
    """Leg as capsules: each joint is a ball of the radius of the parts it joins (hip,
    knee, ankle), so the outline runs on without a crease at any angle. Trousers end in
    a hem over the shaft of the boot."""
    pants, boot = look["pants"], look["shoes"]
    hip, knee, ankle = (np.asarray(p, float) for p in (hip, knee, ankle))
    r_hip, r_knee, r_calf, r_hem, r_ankle = 0.085 * look["bw"], 0.056, 0.062, 0.054, 0.046
    up = (knee - ankle) / (np.linalg.norm(knee - ankle) + 1e-12)
    calf = knee + 0.35 * (ankle - knee)
    hem = ankle + 0.075 * up
    m.ellipsoid(hip, r_hip, r_hip, r_hip, pants, sides=10, rings=4)
    m.tube(hip, knee, r_hip, r_knee, pants, sides=10, caps=(False, False))
    m.ellipsoid(knee, r_knee, r_knee, r_knee, pants, sides=10, rings=4)
    m.tube(knee, calf, r_knee, r_calf, pants, sides=10, caps=(False, False))
    m.tube(calf, hem, r_calf, r_hem, pants, sides=10, caps=(False, True))
    if look["trouser_bands"]:
        a, b = calf + 0.3 * (hem - calf), calf + 0.5 * (hem - calf)
        ra, rb = (r_calf + t * (r_hem - r_calf) + 0.003 for t in (0.3, 0.5))
        m.tube(a, b, ra, rb, (215, 220, 220), sides=10, caps=(False, False), mat=M_REFLECTIVE)
    # boot: shaft up into the hem, ankle ball, a domed upper (rounded heel and toe) on a
    # sole that follows its outline and pitches naturally with the gait
    m.tube(
        ankle, hem + 0.02 * up, r_ankle, r_ankle + 0.002, boot, sides=10, caps=(False, False), mat=M_RUBBER
    )
    m.ellipsoid(ankle, r_ankle, r_ankle, r_ankle, boot, sides=10, rings=4, mat=M_RUBBER)
    sole_z, fx, fy = ankle[2] - 0.075, ankle[0] + 0.045, ankle[1]
    start = len(m.quads)
    _stack(m, [(fx, sole_z, 0.132, 0.05, fy), (fx, sole_z + 0.024, 0.134, 0.052, fy)], (25, 25, 25), M_RUBBER,
           cap0=True, cap1=True)  # fmt: skip
    m.ellipsoid(
        (fx - 0.005, fy, sole_z + 0.024), 0.124, 0.048, 0.062, boot, sides=12, rings=4, lo=0.0, mat=M_RUBBER
    )
    for dx in (0.0, 0.022, 0.044):
        m.box(fx + dx, fy, sole_z + 0.079 - dx * 0.13, 0.008, 0.053, 0.006, scale(boot, 1.7), mat=M_FABRIC)
    if abs(foot_pitch) > 1e-6:
        for i in range(start, len(m.quads)):
            m.quads[i] = _rot_xz(m.quads[i], ankle, foot_pitch)


def _head(m: Mesh, look: dict, neck) -> None:
    """Neck, head with eyes, nose, mouth and ears, hair, and a hard hat (dome, curved ridge,
    brim with a peak, maybe ear defenders), a cap or nothing."""
    skin, hair = look["skin"], look["hair"]
    neck = np.asarray(neck, float)
    m.tube(neck, neck + (0.005, 0.0, 0.11), 0.05, 0.047, skin, sides=8, mat=M_SKIN)
    head = neck + (0.017, 0.0, 0.2)
    m.ellipsoid(head, 0.1, 0.082, 0.112, skin, sides=12, rings=6, mat=M_SKIN)
    kind = look["headwear"]
    if kind == "hard_hat" and look["gloves"]:
        for side in (-1, 1):
            m.ellipsoid(
                head + (0.093, side * 0.034, 0.016),
                0.012,
                0.035,
                0.021,
                (72, 66, 52),
                sides=8,
                rings=4,
                mat=M_PLASTIC,
            )
            m.beam(
                head + (0.09, side * 0.061, 0.02),
                head + (0, side * 0.085, 0.014),
                0.008,
                (43, 43, 43),
                M_PLASTIC,
            )
    if kind == "hard_hat":
        # neatly tucked back-of-head hair under the hard hat (no chunky sideburn cutout)
        m.ellipsoid(
            head + (-0.016, 0, 0.012),
            0.100,
            0.083,
            0.106,
            hair,
            sides=12,
            rings=5,
            lo=-0.16,
            hi=0.65,
            mat=M_PLAIN,
        )
    else:
        # natural full hair covering back and crown (no receding forehead gap)
        m.ellipsoid(
            head + (-0.014, 0, 0.006),
            0.102,
            0.085,
            0.110,
            hair,
            sides=12,
            rings=5,
            lo=-0.18,
            hi=0.55,
            mat=M_PLAIN,
        )
        m.ellipsoid(
            head + (-0.006, 0.0, 0.008),
            0.104,
            0.087,
            0.112,
            hair,
            sides=12,
            rings=5,
            lo=0.22,
            hi=1.0,
            mat=M_PLAIN,
        )
    for s in (-1, 1):
        m.ellipsoid(head + (0.085, s * 0.030, 0.016), 0.011, 0.013, 0.007, (40, 32, 28), sides=6, rings=2)
        m.ellipsoid(head + (0.084, s * 0.032, 0.036), 0.009, 0.020, 0.004, hair, sides=6, rings=2)  # brow
        m.ellipsoid(
            head + (-0.006, s * 0.083, -0.004), 0.018, 0.012, 0.030, skin, sides=6, rings=3, mat=M_SKIN
        )
    # subtle natural nose & mouth
    m.tube(head + (0.094, 0, 0.004), head + (0.109, 0, -0.024), 0.014, 0.009, skin, sides=6, mat=M_SKIN)
    m.ellipsoid(
        head + (0.092, 0, -0.052), 0.006, 0.020, 0.004, scale(skin, 0.72), sides=6, rings=2, mat=M_SKIN
    )
    if kind == "hard_hat":
        hat = look["hat"]
        base = head + (0.005, 0.0, 0.035)
        m.ellipsoid(base, 0.13, 0.112, 0.11, hat, sides=14, rings=5, lo=0.0, mat=M_PLASTIC)
        a = np.arange(16) * 2 * math.pi / 16
        reach = np.where(np.cos(a) > 0, 0.172, 0.145)  # brim, with a peak at the front
        ring = np.stack(
            [base[0] + reach * np.cos(a), base[1] + 0.13 * np.sin(a), np.full(16, base[2] - 0.004)], 1
        )
        m.loft(ring, ring + (0.0, 0.0, 0.012), hat, mat=M_PLASTIC)
        # curved stiffening ridge hugging the dome arc (no protruding straight horns)
        arc = np.linspace(-1.05, 1.05, 7)
        pts = [base + (0.126 * math.sin(t), 0.0, 0.108 * math.cos(t) + 0.004) for t in arc]
        for p0, p1 in zip(pts[:-1], pts[1:], strict=False):
            m.tube(p0, p1, 0.016, 0.016, hat, sides=6, squash=0.7, caps=(False, False), mat=M_PLASTIC)
        cups = look["ear_defenders"]
        if cups is not None:
            for s in (-1, 1):
                cup = head + (-0.005, s * 0.104, -0.005)
                m.ellipsoid(cup, 0.04, 0.026, 0.05, cups, sides=8, rings=4, mat=M_PLASTIC)
                m.ellipsoid(
                    cup + (0.0, -s * 0.014, 0.0),
                    0.036,
                    0.012,
                    0.046,
                    (30, 30, 32),
                    sides=8,
                    rings=3,
                    mat=M_RUBBER,
                )
                m.tube(cup + (0, 0, 0.04), base + (-0.005, s * 0.118, 0.0), 0.008, 0.008, (30, 30, 30), sides=4,
                       mat=M_PLASTIC)  # fmt: skip
    else:
        if kind == "cap":
            cap = look["cap"]
            cbase = head + (-0.004, 0.0, 0.024)
            m.ellipsoid(cbase, 0.109, 0.091, 0.102, cap, sides=12, rings=4, lo=0.08)
            # curved rounded visor sloping slightly down
            ang = np.linspace(-math.pi / 2, math.pi / 2, 9)
            vx = cbase[0] + 0.078 + 0.095 * np.cos(ang)
            vy = 0.082 * np.sin(ang)
            vz = cbase[2] + 0.014 - 0.016 * np.cos(ang)
            vring = np.stack([vx, vy, vz], 1)
            m.loft(vring, vring + (0.0, 0.0, 0.009), cap, mat=M_FABRIC)
        if look["ponytail"]:
            p0 = head + (-0.096, 0, -0.005)
            p1 = head + (-0.128, 0, -0.075)
            p2 = head + (-0.132, 0, -0.175)
            m.tube(p0, p0 + (-0.014, 0, -0.012), 0.026, 0.026, (35, 35, 38), sides=6, mat=M_RUBBER)
            m.tube(p0, p1, 0.030, 0.025, hair, sides=6, caps=(False, False), mat=M_PLAIN)
            m.tube(p1, p2, 0.025, 0.014, hair, sides=6, caps=(False, True), mat=M_PLAIN)


def person(rng: np.random.Generator, phase: float) -> Mesh:
    """Walking person: shaped legs and a torso widest at the shoulders with a gait (knees
    bend in the swing, arms swing against the legs, the pelvis bobs), a face, hair, a
    hi-vis vest with hoops and braces or a work jacket, and a hard hat, cap or nothing."""
    m = Mesh(M_FABRIC)
    look = worker_look(rng)
    k, bw = look["k"], look["bw"]
    amp = float(rng.uniform(0.14, 0.41))
    thigh, shin, ankle_h = 0.42 * k, 0.4 * k, 0.075
    hip_z = thigh + shin + ankle_h
    legs = []
    for side, ph in ((1, phase), (-1, phase + math.pi)):
        angle = amp * math.sin(ph)
        bend = 0.1 + 0.6 * max(0.0, math.cos(ph))  # the knee bends while the leg swings forward
        legs.append((side, angle, *_leg(np.array([0.0, side * 0.095 * bw, hip_z]), angle, bend, thigh, shin)))
    drop = min(leg[3][2] for leg in legs) - ankle_h  # the stance foot stays on the floor
    hip_z -= drop
    sh_z = hip_z + 0.53 * k
    lean = float(rng.uniform(0.01, 0.085))
    for side, _angle, knee, ankle in legs:
        kn = knee - (0, 0, drop)
        an = ankle - (0, 0, drop)
        lift = max(0.0, an[2] - ankle_h)
        # stance foot stays flat on the floor; lifted foot pitches smoothly with the shin
        if lift > 0.015:
            shin_ang = math.atan2(kn[0] - an[0], max(0.05, kn[2] - an[2]))
            blend = min(1.0, (lift - 0.015) / 0.06)
            pitch = max(-0.22, min(0.36, shin_ang * 0.65)) * blend
        else:
            pitch = 0.0
        _leg_mesh(m, look, (0.0, side * 0.095 * bw, hip_z), kn, an, foot_pitch=pitch)
    _torso(m, look, 0.0, hip_z, sh_z, lean)
    for side, angle, _knee, _ankle in legs:  # arms swing against the legs
        y = -side * 0.165 * bw  # the arm opposite this leg
        shoulder = np.array([lean, y, sh_z - 0.05])
        fwd = -0.7 * angle
        bend = 0.25 + 0.35 * max(0.0, fwd / amp)
        out = math.copysign(0.048, y)
        elbow = shoulder + 0.29 * k * np.array([math.sin(fwd), 0.0, -math.cos(fwd)]) + (0, out, 0)
        a2 = 1.75 if look["scanner"] and y < 0 else fwd + bend
        wrist = elbow + 0.25 * k * np.array([math.sin(a2), 0.0, -math.cos(a2)]) + (0, out * 0.25, 0)
        _arm(m, look, shoulder, elbow, wrist, hold=look["scanner"] and y < 0)
    _head(m, look, (lean, 0.0, sh_z - 0.01))
    return m


def _seated_driver(m: Mesh, rng: np.random.Generator, hip_x: float, seat_z: float, hands) -> None:
    """Operator sitting with the forks ahead (+x), hands on `hands` (x, y, z) each."""
    look = worker_look(rng)
    look["scanner"] = False
    bw = look["bw"]
    hip_z, sh_z = seat_z + 0.09, seat_z + 0.62
    for side in (-1, 1):
        y = side * 0.095 * bw
        knee = np.array((hip_x + 0.41, y, hip_z - 0.08))
        _leg_mesh(m, look, (hip_x, y, hip_z), knee, knee + (0.1, 0.0, -0.46))  # feet on the deck
    _torso(m, look, hip_x - 0.03, hip_z, sh_z, -0.02)
    for side, hand in zip((-1, 1), hands, strict=True):
        shoulder = np.array((hip_x - 0.05, side * 0.165 * bw, sh_z - 0.05))
        elbow = np.array((hip_x + 0.14, side * 0.23, seat_z + 0.33))
        hand = np.asarray(hand, float)
        _arm(m, look, shoulder, elbow, elbow + 0.85 * (hand - elbow))
    _head(m, look, (hip_x - 0.05, 0.0, sh_z - 0.01))


def _reach_forklift(rng: np.random.Generator, length: float = 2.2, width: float = 1.15) -> Mesh:
    """Compact warehouse reach truck (STILL/Linde/Jungheinrich style), forks towards +x."""
    m = Mesh(M_PAINT)
    width = float(rng.uniform(0.95, min(width, 1.14)))
    # Typical European reach-truck liveries: bright orange/red/yellow upper + silver/grey lower skirt
    paint = pick(
        rng,
        [(20, 115, 240), (25, 95, 235), (30, 45, 210), (20, 185, 240), (60, 160, 70), (175, 178, 182)],
        0.05,
    )
    skirt = pick(rng, [(150, 152, 156), (178, 180, 184), (70, 72, 75), scale(paint, 0.78)])
    black, dark = (24, 24, 24), (36, 36, 40)
    steel, fork_col = (68, 68, 72), (48, 48, 52)
    back, front, hw = -length / 2, length / 2, width / 2
    mast_x = front - 0.92
    cab_x0 = back + 0.04
    cab_x1 = mast_x - 0.05
    cab_len = cab_x1 - cab_x0

    # Straddle / outrigger legs extending forward along the floor with small load wheels
    for s in (-1, 1):
        ly = s * (hw - 0.085)
        m.box((mast_x + front - 0.14) / 2, ly, 0.035, front - mast_x - 0.14, 0.11, 0.12, skirt)
        m.wheel(front - 0.15, ly, 0.07, 0.085, black, steel)
    # Rear drive/caster wheels under the compact power unit
    for s in (-1, 1):
        m.wheel(cab_x0 + 0.22, s * (hw - 0.11), 0.145, 0.11, black, steel)

    # Rounded/chamfered two-tone lower skirt + tall narrow upper body
    lo_ring = chamfered(cab_x0, cab_x1, hw - 0.02, 0.12, 0.06)
    hi_ring = chamfered(cab_x0 + 0.02, cab_x1 - 0.02, hw - 0.03, 0.13, 0.06)
    m.loft([(x, y, 0.07) for x, y in lo_ring], [(x, y, 0.42) for x, y in lo_ring], skirt, True, True)
    # Upper colored wrap on rear/side battery & motor housing
    up_ring = chamfered(cab_x0 + 0.02, cab_x0 + cab_len * 0.68, hw - 0.035, 0.12, 0.05)
    m.loft([(x, y, 0.42) for x, y in up_ring], [(x, y, 1.18) for x, y in up_ring], paint, False, True)
    m.loft([(x, y, 0.42) for x, y in hi_ring], [(x, y, 0.88) for x, y in hi_ring], paint, False, True)
    # Dark bumper strip at rear base
    m.box(cab_x0 - 0.01, 0.0, 0.10, 0.05, width - 0.12, 0.18, dark, mat=M_RUBBER)

    # Slim overhead guard pillars and roof grid
    roof_z = float(rng.uniform(2.05, 2.25))
    for px in (cab_x0 + 0.08, cab_x1 - 0.05):
        for s in (-1, 1):
            m.box(px, s * (hw - 0.075), 0.95, 0.055, 0.055, roof_z - 0.95, dark, mat=M_STEEL)
    m.box((cab_x0 + cab_x1) / 2, 0.0, roof_z, cab_len - 0.04, width - 0.08, 0.05, dark, mat=M_STEEL)
    m.prism(cab_x0 + 0.22, 0.0, roof_z + 0.05, 0.05, 0.10, (20, 150, 250), 8, M_EMISSIVE)

    # Tall high-reach multi-stage mast (2.6-3.4 m, often clipped at top of camera frame)
    mast_h = float(rng.uniform(2.6, 3.4))
    fork_z = float(rng.uniform(0.05, 0.45))
    for s in (-1, 1):
        m.box(mast_x, s * 0.25, 0.10, 0.11, 0.075, mast_h - 0.10, dark, mat=M_STEEL)
        m.box(mast_x + 0.05, s * 0.19, 0.16, 0.065, 0.055, mast_h - 0.16, steel, mat=M_STEEL)
    for z in (0.35, mast_h * 0.40, mast_h * 0.72, mast_h - 0.08):
        m.box(mast_x, 0.0, z, 0.08, 0.52, 0.06, dark, skip_bottom=False, mat=M_STEEL)
    m.prism(mast_x + 0.04, 0.0, 0.15, 0.032, mast_h * 0.85, (185, 188, 190), 8, M_STEEL)
    # Carriage and forks
    m.box(mast_x + 0.10, 0.0, fork_z + 0.08, 0.05, 0.76, 0.36, dark, skip_bottom=False, mat=M_STEEL)
    for s in (-1, 1):
        m.box(mast_x + 0.14, s * 0.20, fork_z, 0.045, 0.10, 0.38, fork_col, skip_bottom=False, mat=M_STEEL)
        m.box(mast_x + 0.62, s * 0.20, fork_z, 0.96, 0.10, 0.04, fork_col, skip_bottom=False, mat=M_STEEL)

    # Optional operator inside the compartment
    if rng.random() < 0.7:
        _seated_driver(
            m,
            rng,
            cab_x0 + cab_len * 0.48,
            0.96,
            [(cab_x1 - 0.16, 0.16, 1.24), (cab_x1 - 0.16, -0.16, 1.24)],
        )
    return m


def electric_jack(rng: np.random.Generator) -> Mesh:
    """Walk-behind electric pallet truck, forks towards +x."""
    m = Mesh(M_PAINT)
    paint = pick(rng, FORKLIFT_PAINT)
    black = (35, 35, 38)
    m.box(-0.59, 0, 0.07, 0.52, 0.72, 0.46, paint)
    m.box(-0.59, 0, 0.53, 0.49, 0.68, 0.09, black, mat=M_PLASTIC)
    m.wheel(-0.72, 0, 0.11, 0.13, black, paint)
    for s in (-1, 1):
        m.box(0.23, s * 0.21, 0.05, 1.15, 0.16, 0.055, paint)
        m.wheel(0.69, s * 0.21, 0.045, 0.11, black, paint)
    m.beam((-0.71, 0, 0.58), (-0.97, 0, 1.21), 0.07, black)
    m.box(-0.97, 0, 1.19, 0.1, 0.42, 0.06, black, mat=M_RUBBER)
    m.box(-0.97, 0, 1.25, 0.08, 0.12, 0.04, (30, 38, 190))
    return m


def forklift(rng: np.random.Generator, length: float = 2.4, width: float = 1.15) -> Mesh:
    """Manual warehouse forklift (counterbalance or compact reach truck), forks towards +x."""
    if rng.random() < 0.50:
        return _reach_forklift(rng, min(length, 2.25), width)
    m = Mesh(M_PAINT)
    paint = pick(rng, FORKLIFT_PAINT, 0.06)
    cw_paint = paint if rng.random() < 0.7 else pick(rng, [(55, 55, 58), (35, 35, 35)])
    black, dark = (24, 24, 24), (40, 40, 42)
    guard = pick(rng, [(32, 32, 32), (55, 55, 55)]) if rng.random() < 0.8 else scale(paint, 0.8)
    steel = pick(rng, [(70, 70, 70), (45, 45, 45), (120, 120, 120)])
    chrome, fork_col = (185, 188, 190), (50, 50, 55)
    lamp, red, amber = (235, 245, 250), (40, 40, 210), (20, 150, 250)
    hub = pick(rng, [(200, 200, 200), (60, 60, 60), paint])
    back, front, hw = -length / 2, length / 2, width / 2
    mast_x = front - 0.95
    rear_x, front_x = back + 0.36, mast_x - 0.22

    # running gear and chassis
    for x, r, tw in ((rear_x, 0.2, 0.17), (front_x, 0.28, 0.22)):
        for s in (-1, 1):
            m.wheel(x, s * (hw - 0.01 - tw / 2), r, tw, black, hub)
    m.box((back + 0.15 + mast_x) / 2, 0, 0.1, mast_x - back - 0.15, width - 0.5, 0.42, dark)

    # counterweight: wrap-around chamfered rear block overhanging the rear wheels
    cw_lo = chamfered(back + 0.04, back + 0.58, hw - 0.01, 0.09, 0.02)
    cw_mid = chamfered(back, back + 0.58, hw - 0.01, 0.12, 0.02)
    cw_hi = chamfered(back + 0.08, back + 0.58, hw - 0.02, 0.11, 0.02)
    m.loft([(x, y, 0.42) for x, y in cw_lo], [(x, y, 0.54) for x, y in cw_mid], cw_paint, True, False)
    m.loft([(x, y, 0.54) for x, y in cw_mid], [(x, y, 0.91) for x, y in cw_mid], cw_paint, False, False)
    m.loft([(x, y, 0.91) for x, y in cw_mid], [(x, y, 1.00) for x, y in cw_hi], cw_paint, False, True)
    m.box(back + 0.31, 0, 0.12, 0.54, width - 0.4, 0.3, scale(cw_paint, 0.85))
    # Scuffed paint along the lower edge, exposing oxidised steel.
    if cw_paint == paint:
        for i, x in enumerate((0.17, 0.23, 0.36, 0.41)):
            m.box(
                back + x,
                hw - 0.01,
                0.56 + 0.018 * (i % 3),
                0.056 + i * 0.012,
                0.003,
                0.009 + 0.005 * (i % 2),
                (48, 72, 113),
                mat=M_STEEL,
            )
    # recessed radiator grille on upper rear face
    if rng.random() < 0.45:
        # Contrasting rubber impact strip wrapping around the counterweight.
        bumper = chamfered(back - 0.015, back + 0.50, hw, 0.13, 0.025)
        m.loft(
            [(x, y, 0.55) for x, y in bumper],
            [(x, y, 0.63) for x, y in bumper],
            black,
            True,
            True,
            mat=M_RUBBER,
        )
    grille_w = width * 0.36
    m.box(back + 0.005, 0, 0.72, 0.02, grille_w, 0.16, dark, skip_bottom=False, mat=M_STEEL)
    for z_slat in (0.75, 0.79, 0.83):
        m.box(
            back - 0.003, 0, z_slat, 0.008, grille_w - 0.02, 0.014, scale(cw_paint, 0.55), skip_bottom=False
        )
    for s in (-1, 1):  # tail lights and reversing lights in dark bezels (flush on flat rear face)
        m.box(back - 0.002, s * (hw - 0.23), 0.73, 0.012, 0.17, 0.09, black, skip_bottom=False, mat=M_PLASTIC)
        m.box(
            back - 0.008, s * (hw - 0.19), 0.742, 0.01, 0.075, 0.064, red, skip_bottom=False, mat=M_EMISSIVE
        )
        m.box(
            back - 0.008, s * (hw - 0.27), 0.745, 0.01, 0.06, 0.056, lamp, skip_bottom=False, mat=M_EMISSIVE
        )
    if rng.random() < 0.6:  # black/yellow chevrons on the rear face
        m.box(back - 0.003, 0, 0.56, 0.006, 0.7, 0.12, (20, 200, 240), skip_bottom=False)
        for k in range(-3, 4):
            y = k * 0.1
            ring = [(back - 0.007, y - 0.025, 0.562), (back - 0.007, y + 0.025, 0.562),
                    (back - 0.007, y + 0.065, 0.678), (back - 0.007, y + 0.015, 0.678)]  # fmt: skip
            m.loft(ring, [(x - 0.003, y_, z) for x, y_, z in ring], black)
    m.box(back + 0.02, 0, 0.46, 0.06, 0.16, 0.08, black, mat=M_STEEL)  # tow pin pocket

    # hood under the seat, side sills, fenders and cowl
    hood = [(back + 0.58, 0.42), (back + 0.98, 0.42), (back + 0.98, 0.88),
            (back + 0.92, 0.95), (back + 0.58, 0.95)]  # fmt: skip
    m.extrude_y(hood, -hw + 0.06, hw - 0.06, paint)
    sill_x0, sill_x1 = back + 0.58, front_x - 0.34
    for s in (-1, 1):
        y0, y1 = sorted((s * (hw - 0.26), s * hw))
        m.box(
            (sill_x0 + sill_x1) / 2, s * (hw - 0.13), 0.18, sill_x1 - sill_x0, 0.26, 0.26, scale(paint, 0.9)
        )
        m.box(front_x - 0.42, s * (hw - 0.13), 0.44, 0.16, 0.24, 0.012, black, mat=M_RUBBER)  # step tread
        fender = [(front_x - 0.34, 0.44), (front_x + 0.3, 0.44), (front_x + 0.3, 0.56),
                  (front_x + 0.22, 0.64), (front_x - 0.26, 0.64), (front_x - 0.34, 0.56)]  # fmt: skip
        m.extrude_y(fender, y0, y1, paint)
    cx0, cx1 = mast_x - 0.27, mast_x - 0.04
    m.extrude_y(
        [(cx0, 0.5), (cx1, 0.5), (cx1, 0.98), (cx1 - 0.08, 1.05), (cx0, 0.92)], -hw + 0.27, hw - 0.27, paint
    )
    panel = np.array([(cx0 + 0.02, -0.18, 0.93), (cx1 - 0.1, -0.18, 1.035),
                      (cx1 - 0.1, 0.18, 1.035), (cx0 + 0.02, 0.18, 0.93)])  # fmt: skip
    m.loft(panel, panel + (-0.004, 0.0, 0.005), black, mat=M_PLASTIC)  # instrument panel
    # hydraulic control levers (lift, tilt, sideshift) on the right side of the cowl
    for i, ly in enumerate((-0.22, -0.27, -0.32)):
        base_l = np.array((cx0 + 0.02, ly, 0.92))
        tip_l = base_l + (-0.07 - 0.01 * i, 0.0, 0.17)
        m.tube(base_l, tip_l, 0.007, 0.007, chrome, sides=6, mat=M_STEEL)
        m.ellipsoid(tip_l, 0.015, 0.015, 0.022, black, sides=6, rings=3, mat=M_PLASTIC)
    # steering column and spoked wheel rim (instead of a solid disc)
    wheel_c = np.array((cx0 - 0.13, 0.0, 1.14))
    m.tube((cx0 + 0.04, 0, 0.96), tuple(wheel_c), 0.028, 0.024, dark, sides=8, mat=M_STEEL)
    wn = np.array((-0.55, 0.0, 0.83))
    wn /= np.linalg.norm(wn)
    wu = np.cross(wn, (0.0, 1.0, 0.0))
    wu /= np.linalg.norm(wu)
    wv = np.cross(wn, wu)
    m.disc(wheel_c - wn * 0.012, wn, 0.045, 0.028, dark, sides=8, mat=M_PLASTIC)  # hub
    n_rim = 12
    rim_pts = [
        wheel_c + 0.165 * (math.cos(2 * math.pi * i / n_rim) * wu + math.sin(2 * math.pi * i / n_rim) * wv)
        for i in range(n_rim)
    ]
    for i in range(n_rim):
        m.tube(
            rim_pts[i],
            rim_pts[(i + 1) % n_rim],
            0.016,
            0.016,
            black,
            sides=6,
            caps=(False, False),
            mat=M_RUBBER,
        )
    for k in (0, 4, 8):  # 3 spokes
        m.tube(wheel_c, rim_pts[k], 0.011, 0.011, dark, sides=6, mat=M_STEEL)

    # seat and operator
    m.box(back + 0.75, 0, 0.95, 0.42, 0.5, 0.1, black, mat=M_FABRIC)
    backrest = [(back + 0.54, 1.02), (back + 0.65, 1.02), (back + 0.6, 1.55), (back + 0.49, 1.55)]
    m.extrude_y(backrest, -0.24, 0.24, black, mat=M_FABRIC)
    if rng.random() < 0.7:
        hands = [tuple(wheel_c + (0.02, s * 0.13, 0.01)) for s in (-1, 1)]
        _seated_driver(m, rng, back + 0.72, 1.05, hands)

    # overhead guard: vertical rear posts, raked front posts, grab handle, slatted roof
    roof_z, gx0, gx1 = 2.1, back + 0.52, mast_x - 0.2
    enclosed = rng.random() < 0.32
    for s in (-1, 1):
        m.beam((gx1, s * (hw - 0.08), 1.93), (gx1, s * (hw + 0.08), 1.83), 0.023, black)
        m.box(gx1, s * (hw + 0.08), 1.70, 0.04, 0.10, 0.15, black)
        m.box(gx1 - 0.022, s * (hw + 0.08), 1.71, 0.006, 0.085, 0.13, chrome, mat=M_STEEL)
        if enclosed:
            y = s * (hw - 0.045)
            m.box((gx0 + gx1) / 2, y, 0.66, gx1 - gx0, 0.04, 0.58, paint)
            m.beam((gx0, y, 1.24), (gx1, y, 1.24), 0.045, guard)
            m.beam((gx0, y, 1.24), (gx0, y, roof_z), 0.05, guard)
            m.box(gx0 + 0.14, y + s * 0.03, 1.12, 0.15, 0.03, 0.035, black)
    gy = hw - 0.1
    for s in (-1, 1):
        y = s * gy
        m.beam((gx0, y, 0.99), (gx0 + 0.03, y, roof_z + 0.03), 0.07, guard)
        m.beam((mast_x - 0.06, y, 0.63), (gx1, y, roof_z + 0.03), 0.07, guard)
        m.box((gx0 + gx1) / 2 + 0.01, y, roof_z, gx1 - gx0 + 0.08, 0.07, 0.07, guard, skip_bottom=False)
        # headlight with mounting bracket
        m.box(gx1 + 0.005, y, 1.89, 0.05, 0.03, 0.03, guard, skip_bottom=False)
        m.box(gx1 + 0.04, y, 1.86, 0.09, 0.12, 0.095, black, skip_bottom=False, mat=M_PLASTIC)
        m.box(gx1 + 0.088, y, 1.872, 0.008, 0.092, 0.07, lamp, skip_bottom=False, mat=M_EMISSIVE)
    # entry grab handle on left front post
    m.tube(
        (mast_x - 0.16, gy + 0.055, 1.08),
        (mast_x - 0.19, gy + 0.055, 1.48),
        0.014,
        0.014,
        black,
        sides=6,
        mat=M_RUBBER,
    )
    for x in (gx0 + 0.03, gx1):
        m.box(x, 0, roof_z, 0.07, 2 * gy, 0.07, guard, skip_bottom=False)
    for y in np.linspace(-gy + 0.17, gy - 0.17, 5):
        m.box((gx0 + gx1) / 2, float(y), roof_z + 0.01, gx1 - gx0, 0.05, 0.045, guard, skip_bottom=False)
    m.box(
        gx0 + 0.03, 0, roof_z - 0.12, 0.08, 0.18, 0.1, black, skip_bottom=False, mat=M_PLASTIC
    )  # work light
    m.box(gx0 - 0.015, 0, roof_z - 0.11, 0.008, 0.14, 0.07, lamp, skip_bottom=False, mat=M_EMISSIVE)
    m.prism(gx0 + 0.15, 0, roof_z + 0.07, 0.05, 0.03, black, mat=M_PLASTIC)  # beacon
    ring = [(gx0 + 0.15 + 0.045 * math.cos(a), 0.045 * math.sin(a)) for a in np.arange(8) * math.pi / 4]
    m.loft([(x, y, roof_z + 0.1) for x, y in ring],
           [(gx0 + 0.15 + 0.6 * (x - gx0 - 0.15), 0.6 * y, roof_z + 0.17) for x, y in ring],
           amber, mat=M_EMISSIVE, smooth=True)  # fmt: skip
    if rng.random() < 0.4:  # LPG cylinder on the counterweight with curved retaining straps & collar
        tank = pick(rng, [(205, 205, 205), (40, 150, 230), (60, 60, 170), (120, 120, 120)])
        tx, tz = back + 0.28, 1.155
        m.cylinder_y(tx, 0, tz, 0.15, 0.74, tank, 14)
        m.cylinder_y(tx, 0.40, tz, 0.085, 0.07, scale(tank, 0.8), 10, M_STEEL)  # valve collar
        m.cylinder_y(tx, 0.44, tz, 0.025, 0.04, (60, 150, 185), 8, M_STEEL)  # brass valve
        for y in (-0.24, 0.24):  # cradle brackets and thin wrap-around straps
            m.box(tx, y, 0.99, 0.24, 0.045, 0.04, black, mat=M_STEEL)
            m.cylinder_y(tx, y, tz, 0.156, 0.032, black, 14, M_STEEL)

    # mast, carriage and forks (forks at `lift`, inner rails rise once it runs out of free lift)
    m.mat = M_STEEL
    lift = float(rng.uniform(0.03, 0.35)) if rng.random() < 0.8 else float(rng.uniform(0.35, 1.2))
    top_outer, top_inner = 2.2, max(2.12, lift + 1.4)
    inner = scale(steel, 1.15)
    for s in (-1, 1):
        m.box(mast_x + 0.085, s * 0.3, 0.08, 0.09, 0.1, top_outer - 0.08, steel, skip_bottom=False)
        m.box(mast_x + 0.155, s * 0.235, 0.12, 0.07, 0.07, top_inner - 0.12, inner, skip_bottom=False)
        m.beam((mast_x - 0.3, s * 0.37, 0.72), (mast_x + 0.04, s * 0.37, 0.92), 0.06, chrome)  # tilt cylinder
        chain_lo, chain_hi = (
            (mast_x + 0.205, s * 0.15, lift + 0.42),
            (mast_x + 0.205, s * 0.15, top_inner - 0.04),
        )
        m.beam(chain_lo, chain_hi, 0.025, black)
        hose = [
            (mast_x + 0.09, s * 0.105, 0.72),
            (mast_x + 0.09, s * 0.105, top_inner - 0.16),
            (mast_x + 0.15, s * 0.105, top_inner - 0.10),
            (mast_x + 0.21, s * 0.105, top_inner - 0.16),
            (mast_x + 0.21, s * 0.105, lift + 0.45),
        ]
        for p, q in zip(hose[:-1], hose[1:], strict=True):
            m.tube(p, q, 0.013, None, black, sides=6, mat=M_RUBBER)
    for z in (0.7, top_outer - 0.09):
        m.box(mast_x + 0.06, 0, z, 0.06, 0.6, 0.09, steel, skip_bottom=False)
    m.box(mast_x + 0.155, 0, top_inner - 0.08, 0.06, 0.46, 0.08, inner, skip_bottom=False)
    m.prism(mast_x + 0.12, 0, 0.15, 0.045, min(top_inner, 1.7) - 0.15, chrome)  # lift cylinder
    for z0 in (lift + 0.04, lift + 0.4):
        m.box(mast_x + 0.245, 0, z0, 0.05, 0.95, 0.1, steel, skip_bottom=False)
    for y in (-0.3, 0.3):
        m.box(mast_x + 0.245, y, lift + 0.14, 0.04, 0.06, 0.26, steel, skip_bottom=False)
    if rng.random() < 0.55:  # load backrest
        for y in np.linspace(-0.43, 0.43, 6):
            m.box(mast_x + 0.25, float(y), lift + 0.5, 0.035, 0.035, 0.72, steel, skip_bottom=False)
        for z0 in (lift + 0.85, lift + 1.18):
            m.box(mast_x + 0.25, 0, z0, 0.04, 0.92, 0.05, steel, skip_bottom=False)
    fy = float(rng.uniform(0.2, 0.3))
    fx0 = mast_x + 0.27
    blade = [
        (fx0, lift),
        (front, lift),
        (front, lift + 0.012),
        (front - 0.3, lift + 0.045),
        (fx0, lift + 0.045),
    ]
    for s in (-1, 1):
        m.box(fx0 + 0.025, s * fy, lift, 0.05, 0.11, 0.5, fork_col, skip_bottom=False)
        m.extrude_y(blade, s * fy - 0.055, s * fy + 0.055, fork_col)
    return m


def _pallet_amr(m: Mesh, rng, length, width, height, body, accent, light) -> None:
    """Autonomous pallet stacker: drive body with HMI at the rear, corner safety scanners,
    service louvers, mast with perception camera and forks ahead."""
    black, dark = (22, 22, 22), (38, 38, 40)
    steel = pick(rng, [(70, 72, 75), (45, 45, 48), (130, 130, 130)])
    back, hw = -length / 2, width / 2
    bx1 = back + 0.65
    m.box((back + bx1) / 2, 0, 0.0, 0.5, width * 0.8, 0.03, black, mat=M_RUBBER)  # drive and castor wheels
    m.extrude(chamfered(back, bx1, hw, 0.1, 0.02), 0.03, 0.14, dark, mat=M_RUBBER)  # bumper
    m.extrude(chamfered(back + 0.008, bx1 - 0.004, hw - 0.008, 0.09, 0.015), 0.14, 1.02, body)
    band = chamfered(back + 0.004, bx1 - 0.002, hw - 0.004, 0.093, 0.016)
    m.extrude(band, 0.16, 0.185, light, True, M_EMISSIVE)
    m.extrude(band, 0.48, 0.56, accent, True)
    m.extrude(chamfered(back + 0.03, bx1 - 0.02, hw - 0.03, 0.07, 0.01), 1.02, 1.05, scale(body, 0.82))
    # rear service vent louvers and charging contacts
    m.box(back + 0.003, 0, 0.68, 0.014, width * 0.52, 0.22, scale(body, 0.78), skip_bottom=False)
    for zv in (0.71, 0.75, 0.79, 0.83, 0.87):
        m.box(back - 0.002, 0, zv, 0.008, width * 0.44, 0.014, dark, skip_bottom=False, mat=M_STEEL)
    for s in (-1, 1):
        m.box(
            back - 0.002, s * 0.09, 0.25, 0.012, 0.055, 0.045, (185, 188, 190), skip_bottom=False, mat=M_STEEL
        )  # charging pads
    # side inspection panel trim
    for s in (-1, 1):
        m.box(
            (back + bx1) / 2 + 0.02,
            s * (hw - 0.004),
            0.64,
            0.36,
            0.008,
            0.30,
            scale(body, 0.88),
            skip_bottom=False,
        )
    for s in (-1, 1):  # safety laser scanners visibly mounted at the rear corners, e-stops on top
        x, y = back + 0.048, s * (hw - 0.048)
        m.prism(x, y, 0.14, 0.062, 0.14, dark, 12, mat=M_RUBBER)
        m.prism(x, y, 0.18, 0.066, 0.055, black, 12, mat=M_PLASTIC)  # optical window
        m.prism(x, y, 0.28, 0.060, 0.018, (20, 195, 240), 12, mat=M_PLASTIC)  # safety yellow cap
        m.prism(back + 0.09, s * (hw - 0.12), 1.05, 0.045, 0.025, (20, 200, 240))
        m.prism(back + 0.09, s * (hw - 0.12), 1.075, 0.033, 0.035, (35, 35, 200))
    # HMI console sloping towards the rear with dark bezel around the screen
    console = [(back + 0.16, 1.05), (back + 0.42, 1.05), (back + 0.42, 1.25), (back + 0.16, 1.15)]
    m.extrude_y(console, -0.19, 0.19, scale(body, 0.9))
    n = np.array((-0.36, 0.0, 0.93))
    n /= np.linalg.norm(n)
    bezel = np.array([(back + 0.175, -0.16, 1.156), (back + 0.405, -0.16, 1.245),
                      (back + 0.405, 0.16, 1.245), (back + 0.175, 0.16, 1.156)]) + n * 0.002  # fmt: skip
    m.loft(bezel, bezel + n * 0.005, black, mat=M_PLASTIC)
    scr = np.array([(back + 0.195, -0.135, 1.164), (back + 0.385, -0.135, 1.237),
                    (back + 0.385, 0.135, 1.237), (back + 0.195, 0.135, 1.164)]) + n * 0.007  # fmt: skip
    m.loft(scr, scr + n * 0.004, (135, 85, 30), mat=M_EMISSIVE)
    # mast with lift cylinder, pulley sheave, chains, perception camera pod, nav lidar & status ring
    for s in (-1, 1):
        m.box(
            bx1 + 0.04, s * (hw - 0.12), 0.05, 0.08, 0.07, height - 0.2, steel, skip_bottom=False, mat=M_STEEL
        )
        m.beam((bx1 + 0.085, s * 0.12, 0.3), (bx1 + 0.085, s * 0.12, height - 0.2), 0.02, black, mat=M_STEEL)
    m.box(bx1 + 0.03, 0, 1.0, 0.05, width - 0.3, 0.06, steel, skip_bottom=False, mat=M_STEEL)
    m.prism(bx1 + 0.03, 0, 0.1, 0.04, 1.4, (185, 188, 190), 12, mat=M_STEEL)
    m.cylinder_y(bx1 + 0.05, 0, 1.50, 0.055, 0.07, dark, 12, M_STEEL)  # chain pulley sheave
    # onboard perception camera pod facing forward on the mast crossbeam
    m.box(bx1 + 0.085, 0, 1.005, 0.06, 0.14, 0.05, black, skip_bottom=False, mat=M_PLASTIC)
    m.disc((bx1 + 0.116, 0, 1.03), (1.0, 0.0, 0.0), 0.016, 0.005, (90, 75, 65), 10, M_PLASTIC)
    m.box(bx1 + 0.04, 0, height - 0.17, 0.12, width - 0.16, 0.08, scale(body, 0.85), skip_bottom=False)
    m.prism(bx1 + 0.04, 0, height - 0.09, 0.07, 0.02, light, 12, mat=M_EMISSIVE)
    m.prism(bx1 + 0.04, 0, height - 0.07, 0.065, 0.06, dark, 12)
    m.prism(bx1 + 0.04, 0, height - 0.055, 0.067, 0.025, black, 12, mat=M_RUBBER)
    # carriage with a backrest, then tapered forks over load rollers
    m.mat = M_STEEL
    m.box(bx1 + 0.11, 0, 0.03, 0.05, width - 0.1, 0.14, dark, skip_bottom=False)
    for y in (-0.3, -0.1, 0.1, 0.3):
        m.box(bx1 + 0.11, y, 0.17, 0.035, 0.035, 0.58, dark, skip_bottom=False)
    m.box(bx1 + 0.11, 0, 0.72, 0.04, width - 0.14, 0.05, dark, skip_bottom=False)
    tip = length / 2
    fork = [(bx1 + 0.13, 0.03), (tip, 0.03), (tip, 0.05), (tip - 0.15, 0.1), (bx1 + 0.13, 0.1)]
    for y in (-0.22, 0.22):
        m.extrude_y(fork, y - 0.08, y + 0.08, dark)
        m.cylinder_y(tip - 0.12, y, 0.035, 0.035, 0.1, black, 10, M_RUBBER)


def _cart_amr(m: Mesh, rng, length, width, height, body, accent, light) -> None:
    """Low under-ride robot: chamfered body, bumper, corner safety scanners, lift plate on top."""
    black, dark = (22, 22, 22), (38, 38, 40)
    hl, hw = length / 2, width / 2
    for x in (-length * 0.35, length * 0.35):  # castors
        m.box(x, 0, 0.0, 0.14, width * 0.8, 0.04, black, mat=M_RUBBER)
    for s in (-1, 1):  # drive wheels
        m.cylinder_y(0.0, s * (hw - 0.05), 0.055, 0.055, 0.05, black, 12, M_RUBBER)
    m.extrude(chamfered(-hl, hl, hw, 0.08), 0.03, 0.11, dark, mat=M_RUBBER)  # bumper
    m.extrude(chamfered(-hl + 0.005, hl - 0.005, hw - 0.005, 0.077), 0.11, height - 0.04, body)
    stripe = chamfered(-hl + 0.003, hl - 0.003, hw - 0.003, 0.078)
    m.extrude(stripe, height - 0.1, height - 0.075, accent, True)
    m.extrude(chamfered(-hl + 0.002, hl - 0.002, hw - 0.002, 0.079), 0.205, 0.225, light, True, M_EMISSIVE)
    for sx, sy in ((1, 1), (-1, -1)):  # visible diagonal safety laser scanners
        cx, cy = sx * (hl - 0.044), sy * (hw - 0.044)
        m.prism(cx, cy, 0.11, 0.046, 0.085, dark, 12, mat=M_RUBBER)
        m.prism(cx, cy, 0.13, 0.050, 0.042, black, 12, mat=M_PLASTIC)
    m.extrude(
        chamfered(-hl + 0.03, hl - 0.03, hw - 0.03, 0.055), height - 0.04, height - 0.02, dark, mat=M_RUBBER
    )
    m.prism(0, 0, height - 0.02, 0.19, 0.012, scale(dark, 1.8), 16, mat=M_STEEL)  # lift plate
    m.prism(0, 0, height - 0.008, 0.155, 0.008, scale(dark, 1.3), 16, mat=M_RUBBER)  # pad
    m.prism(0, 0, height - 0.002, 0.045, 0.008, (165, 168, 170), 10, mat=M_STEEL)  # centering pin
    # front camera window and status headlights
    m.box(hl + 0.003, 0, 0.225, 0.012, 0.13, 0.055, black, skip_bottom=False, mat=M_PLASTIC)
    m.disc((hl + 0.009, 0, 0.2525), (1.0, 0.0, 0.0), 0.017, 0.005, (90, 75, 65), 10, M_PLASTIC)
    for s in (-1, 1):
        m.box(hl + 0.002, s * 0.15, 0.25, 0.006, 0.06, 0.02, light, skip_bottom=False, mat=M_EMISSIVE)
        # rear status lights and charging contacts
        m.box(
            -hl - 0.002, s * 0.15, 0.25, 0.006, 0.055, 0.018, (40, 40, 210), skip_bottom=False, mat=M_EMISSIVE
        )
        m.box(
            -hl - 0.002, s * 0.07, 0.145, 0.008, 0.04, 0.032, (185, 188, 190), skip_bottom=False, mat=M_STEEL
        )
    m.prism(-hl + 0.09, hw - 0.08, height - 0.02, 0.03, 0.01, (20, 200, 240))  # e-stop
    m.prism(-hl + 0.09, hw - 0.08, height - 0.01, 0.022, 0.02, (35, 35, 200))


def robot(rng: np.random.Generator, kind: str, length: float, width: float, height: float) -> Mesh:
    """Another fleet robot (pallet: stacker with a mast and forks; cart: low flat under-ride)."""
    m = Mesh(M_PLASTIC)
    body = pick(rng, [(225, 225, 225), (185, 120, 30), (60, 60, 60), (20, 160, 240)], 0.05)
    accent = pick(rng, [(30, 140, 245), (190, 110, 20), (40, 200, 240)])
    light = pick(rng, [(255, 200, 40), (60, 220, 60), (40, 180, 255)])
    (_pallet_amr if kind == "pallet" else _cart_amr)(m, rng, length, width, height, body, accent, light)
    return m


# ------------------------------------------------------------------ static plant
WALL_STYLES = ("precast", "block", "sandwich")
RED = (40, 40, 190)
YELLOW = (20, 195, 235)
STEEL = (165, 165, 160)


def wall_look(rng: np.random.Generator, color: Color, band: Color) -> dict:
    """One finish for every wall of a hall: how the lower wall is built, its colours, and
    what runs along it (cable tray, sprinkler main, daylight band)."""
    style = WALL_STYLES[int(rng.integers(len(WALL_STYLES)))]
    look: dict = {"style": style, "band": band if rng.random() < 0.5 else None}
    if style == "precast":  # concrete panels up to a few metres, cladding above
        look.update(base=color, top=float(rng.uniform(3.0, 4.8)), panel=float(rng.uniform(2.4, 4.0)))
    elif style == "block":  # painted concrete block, often with a darker dado
        look.update(
            base=pick(
                rng, [(215, 220, 220), (200, 205, 205), (215, 205, 190), (185, 210, 220), (175, 178, 178)]
            ),
            top=float(rng.uniform(2.6, 4.8)),
            panel=float(rng.uniform(4.5, 7.0)),  # between pilasters
        )
        if rng.random() < 0.6:
            dado = [(110, 110, 105), (80, 115, 70), (140, 100, 45), (70, 70, 150), (60, 150, 190)]
            look.update(dado=pick(rng, dado), dado_top=float(rng.uniform(1.0, 1.5)), band=None)
    else:  # insulated sandwich panels laid horizontally, to the roof
        look.update(
            base=pick(
                rng, [(228, 230, 230), (205, 210, 212), (215, 200, 185), (222, 225, 215), (180, 185, 185)]
            ),
            top=1e9,
            panel=float(rng.uniform(6.0, 9.0)),
            course=float(rng.uniform(0.9, 1.2)),
            plinth=float(rng.uniform(0.4, 1.2)) if rng.random() < 0.7 else 0.0,
        )
    look["cladding"] = pick(rng, [(200, 205, 205), (180, 185, 185), (215, 220, 222), (165, 172, 180)])
    look["daylight"] = float(rng.uniform(5.4, 6.6)) if rng.random() < 0.6 else None
    look["tray"] = float(rng.uniform(4.3, 5.0)) if rng.random() < 0.7 else None
    look["main"] = float(rng.uniform(5.2, 6.4)) if rng.random() < 0.5 else None
    look["gap"] = float(rng.uniform(2.0, 5.0))  # mean free wall between fittings
    return look


def wall(
    rng: np.random.Generator,
    length: float,
    width: float,
    height: float,
    color: Color,
    band: Color,
    look: dict | None = None,
    inner: float = 1.0,
    keepout: list[tuple[float, float]] | tuple = (),
) -> Mesh:
    """A hall wall along its longer local axis, finished on the side `inner` (+1: local +y
    or +x) with panels, joints and fittings: doors, extinguishers, cabinets, pipes, signs.

    `keepout` lists (u0, u1) spans along the wall kept free of fittings (docks, chargers,
    benches standing against it). Without a `look` the wall draws its own."""
    if look is None:
        look = wall_look(rng, color, band)
    m = Mesh(M_CONCRETE)
    along_x = length >= width
    long, short = (length, width) if along_x else (width, length)

    def at(u: float, n: float) -> tuple[float, float]:
        """Local (x, y) of a point u along the wall and n out from the finished face."""
        off = inner * (short / 2 + n)
        return (u, off) if along_x else (off, u)

    def put(u, n0, z0, lu, ln, lz, col, mat=None, skip_bottom=None) -> None:
        """Box centred at u along the wall, spanning n0..n0+ln out from the face."""
        x, y = at(u, n0 + ln / 2)
        lx, ly = (lu, ln) if along_x else (ln, lu)
        m.box(x, y, z0, lx, ly, lz, col, skip_bottom=skip_bottom, mat=mat)

    style, base = look["style"], look["base"]
    top = min(height, look["top"])
    n = max(1, int(round(long / look["panel"])))
    step = long / n
    # ---- the wall itself: horizontal bands of one material, panel by panel
    bands: list[tuple[float, float, Color, int]] = []
    if style == "sandwich":
        z = look["plinth"]
        if z > 0:
            bands.append((0.0, z, scale(color, 0.9), M_CONCRETE))
        while z < height - 1e-6:
            z1 = min(height, z + look["course"])
            if look["daylight"] and z < look["daylight"] <= z1 and z1 < height:
                bands.append((z, z1, (215, 222, 228), M_EMISSIVE))  # a course of translucent panel
            else:
                bands.append((z, z1, base, M_PANEL))
            z = z1
    else:
        mat = M_CONCRETE if style == "precast" else M_BLOCK
        z = 0.0
        if look.get("dado") is not None:
            bands.append((0.0, look["dado_top"], look["dado"], M_BLOCK))
            z = look["dado_top"]
        elif look["band"] is not None and top > 1.3:
            bands += [(0.0, 1.1, scale(base, 0.93), mat), (1.1, 1.3, look["band"], M_PAINT)]
            z = 1.3
        bands.append((z, top, base, mat))
        day = look["daylight"]
        if day is not None and top < day < height - 0.7:
            bands += [(top, day, look["cladding"], M_CLADDING), (day, day + 0.7, (215, 222, 228), M_EMISSIVE)]
            bands.append((day + 0.7, height, look["cladding"], M_CLADDING))
        else:
            bands.append((top, height, look["cladding"], M_CLADDING))
    spread = {"precast": 0.05, "block": 0.015, "sandwich": 0.02}[style]
    for i in range(n):
        c = -long / 2 + (i + 0.5) * step
        tone = float(rng.uniform(1.0 - spread, 1.0 + spread))
        for z0, z1, cc, mat in bands:
            if z1 > z0 + 1e-6:
                k = 1.0 if mat in (M_EMISSIVE, M_PAINT) else tone
                put(c, -short, z0, step, short, z1 - z0, scale(cc, k), mat, skip_bottom=True)
    # ---- joints and pilasters
    seal = scale(base, 0.45)
    for i in range(1, n):
        u = -long / 2 + i * step
        if style == "precast":
            put(u, 0.0, 0.0, 0.025, 0.004, top, seal, M_RUBBER)  # sealant between panels
        elif style == "block":
            put(u, 0.0, 0.0, 0.3, 0.12, top, scale(base, 0.97), M_BLOCK)  # pilaster
        else:
            put(u, 0.0, look["plinth"], 0.08, 0.012, height - look["plinth"], scale(base, 0.92), M_PAINT)
    if style == "precast":
        put(0.0, 0.0, top - 0.012, long, 0.004, 0.024, seal, M_RUBBER)
    elif style == "sandwich":
        z = look["plinth"]
        while z + look["course"] < height - 1e-6:
            z += look["course"]
            put(0.0, 0.0, z - 0.006, long, 0.003, 0.012, scale(base, 0.6), M_RUBBER)
    # ---- services running along the wall: too thin to shade the wall under them
    m.shadow = False
    if look["tray"] is not None:
        put(0.0, 0.06, look["tray"], long - 1.6, 0.3, 0.07, STEEL, M_STEEL, skip_bottom=False)
    if look["main"] is not None:
        p0, p1 = at(-long / 2 + 0.8, 0.25), at(long / 2 - 0.8, 0.25)
        main = RED if rng.random() < 0.6 else (150, 150, 150)
        m.tube((*p0, look["main"]), (*p1, look["main"]), 0.07, None, main, mat=M_PAINT)
    m.shadow = True
    # ---- fittings, kept off the corners and the keep-out spans
    end = long / 2 - 0.9
    spans = [(a - 0.3, b + 0.3) for a, b in keepout]

    def free(u0: float, u1: float) -> bool:
        return u0 > -end and u1 < end and all(u1 < a or u0 > b for a, b in spans)

    kinds = (
        "door",
        "extinguisher",
        "hose",
        "cabinet",
        "pipe",
        "sign",
        "barrier",
        "bin",
        "ladder",
        "cones",
        "drums",
    )
    weights = np.array([0.12, 0.2, 0.08, 0.2, 0.14, 0.14, 0.12, 0.1, 0.06, 0.06, 0.06])
    u = -end + float(rng.exponential(look["gap"]))
    while u < end:
        kind = kinds[int(rng.choice(len(kinds), p=weights / weights.sum()))]
        w = {
            "door": 1.2 if rng.random() < 0.75 else 2.2,
            "extinguisher": 0.35,
            "hose": 0.75,
            "cabinet": float(rng.uniform(0.5, 1.2)),
            "pipe": 0.2,
            "sign": float(rng.uniform(0.4, 1.0)),
            "barrier": float(rng.uniform(2.0, 5.0)),
            "bin": 0.7,
            "ladder": 0.75,
            "cones": 0.9,
            "drums": 0.75,
        }[kind]
        if free(u, u + w):
            _fitting(rng, kind, u + w / 2, w, put, at, m, height, look)
            u += w
        u += 0.3 + float(rng.exponential(look["gap"]))
    return m


def _fitting(rng, kind, uc, w, put, at, m: Mesh, height: float, look: dict) -> None:
    """One wall fitting of width w centred at uc (see `wall`)."""
    if kind == "door":  # personnel door: steel frame, leaf, kick plate, handle, exit sign
        leaf = w - 0.2
        frame = pick(rng, [(150, 150, 150), (90, 90, 90), (200, 200, 200)])
        col = pick(rng, [(160, 160, 155), (130, 80, 40), (60, 60, 140), (70, 110, 60), (200, 200, 200)])
        for s in (-1, 1):
            put(uc + s * (leaf / 2 + 0.04), 0.0, 0.0, 0.08, 0.05, 2.16, frame, M_PAINT)
        put(uc, 0.0, 2.1, leaf + 0.16, 0.05, 0.08, frame, M_PAINT)
        put(uc, 0.0, 0.0, leaf, 0.025, 2.1, col, M_PAINT)
        if w > 2.0:
            put(uc, 0.025, 0.02, 0.012, 0.004, 2.06, scale(col, 0.5), M_RUBBER)  # meeting stiles
        put(uc, 0.025, 0.03, leaf - 0.06, 0.003, 0.25, STEEL, M_STEEL)
        hx = uc + (0.04 if w > 2.0 else leaf * 0.38)
        put(hx, 0.025, 1.0, 0.14, 0.05, 0.03, STEEL, M_STEEL)
        if rng.random() < 0.3:
            put(uc - leaf * 0.15, 0.025, 1.35, 0.2, 0.003, 0.5, (70, 62, 55), M_PLASTIC)  # vision panel
        if rng.random() < 0.75:
            put(uc, 0.0, 2.3, 0.36, 0.06, 0.15, (70, 190, 40), M_EMISSIVE)  # exit sign
    elif kind == "extinguisher":
        x, y = at(uc, 0.1)
        z0 = float(rng.uniform(0.15, 0.9))
        m.prism(x, y, z0, 0.08, 0.52, RED, sides=8, mat=M_PAINT)
        m.box(x, y, z0 + 0.52, 0.06, 0.06, 0.1, (30, 30, 30), mat=M_PLASTIC)
        put(uc, 0.0, z0 + 0.35, 0.06, 0.03, 0.04, STEEL, M_STEEL)  # bracket
        put(uc, 0.0, 1.75, 0.25, 0.006, 0.3, RED, M_PAINT)  # sign
        put(uc, 0.006, 1.8, 0.14, 0.003, 0.16, (225, 230, 230), M_PAINT)
    elif kind == "hose":  # fire hose reel cabinet with a glazed door
        put(uc, 0.0, 0.9, w, 0.22, 0.75, RED, M_PAINT, skip_bottom=False)
        put(uc, 0.22, 1.0, w - 0.15, 0.003, 0.55, (190, 200, 200), M_PLASTIC)
        put(uc, 0.0, 1.75, 0.3, 0.006, 0.3, RED, M_PAINT)
    elif kind == "cabinet":  # electrical cabinet, floor-standing or on the wall
        h = float(rng.uniform(0.5, 2.0))
        d = float(rng.uniform(0.18, 0.4))
        z0 = 0.0 if h > 1.4 else float(rng.uniform(0.8, 1.5))
        col = pick(rng, [(200, 200, 195), (172, 176, 176), (150, 190, 200), (95, 95, 95)])
        if z0 == 0.0:
            put(uc, 0.0, 0.0, w, d, 0.1, (40, 40, 40), M_PAINT)  # plinth
            put(uc, 0.0, 0.1, w, d, h, col, M_PAINT, skip_bottom=False)
            z0 = 0.1
        else:
            put(uc, 0.0, z0, w, d, h, col, M_PAINT, skip_bottom=False)
        if w > 0.8:
            put(uc, d, z0 + 0.05, 0.01, 0.003, h - 0.1, scale(col, 0.5), M_RUBBER)  # double door
        put(uc + w * 0.35, d, z0 + h * 0.5, 0.03, 0.03, 0.12, (40, 40, 40), M_PLASTIC)  # handle
        put(uc, d, z0 + h - 0.22, 0.12, 0.003, 0.1, YELLOW, M_PAINT)  # warning label
        tray = look["tray"]
        if tray is not None and rng.random() < 0.7:  # conduit up to the cable tray
            put(uc - w * 0.25, 0.03, z0 + h, 0.06, 0.06, tray - z0 - h, STEEL, M_STEEL)
    elif kind == "pipe":  # riser or downpipe, roof to floor, with brackets
        x, y = at(uc, 0.12)
        col = pick(rng, [RED, (150, 150, 150), (215, 215, 215), (60, 60, 60)])
        m.prism(x, y, 0.0, 0.06, height, col, sides=8, mat=M_PAINT)
        for z in np.arange(1.0, height, 2.0):
            put(uc, 0.0, float(z), 0.05, 0.1, 0.04, STEEL, M_STEEL)
    elif kind == "sign":  # notice board or safety sign
        col = pick(rng, [(230, 232, 232), YELLOW, (160, 90, 20), (60, 140, 40), (40, 40, 200)])
        h = float(rng.uniform(0.3, 0.7))
        put(uc, 0.0, float(rng.uniform(1.4, 2.4)), w, 0.015, h, col, M_PLASTIC)
    elif kind in ("bin", "ladder", "cones", "drums"):  # loose things standing by the wall
        x, y = at(uc, 0.45)
        sub = floor_item(rng, kind)
        yaw = math.atan2(y - at(uc, 0.0)[1], x - at(uc, 0.0)[0]) + float(rng.normal(0, 0.15))
        verts, cols = sub.transformed(x, y, yaw)
        m.quads += list(verts)
        m.colors += list(cols)
        m.mats += sub.mats
        m.smooth += sub.smooth
        m.casts += sub.casts
    else:  # steel guard rail along the foot of the wall
        posts = max(2, int(round(w / 1.2)) + 1)
        for u in np.linspace(uc - w / 2 + 0.05, uc + w / 2 - 0.05, posts):
            put(float(u), 0.12, 0.0, 0.08, 0.08, 0.5, YELLOW, M_PAINT)
        put(uc, 0.1, 0.25, w, 0.1, 0.16, YELLOW, M_PAINT, skip_bottom=False)


def floor_item(rng: np.random.Generator, kind: str) -> Mesh:
    """Loose things on the floor, local x facing out (towards a viewer): a wheelie bin,
    a step ladder, a few traffic cones or drums."""
    m = Mesh(M_PLASTIC)
    if kind == "bin":
        col = pick(rng, [(60, 120, 40), (150, 90, 30), (60, 60, 60), (30, 140, 230), (40, 40, 170)])
        m.box(0, 0, 0.05, 0.55, 0.58, 0.95, col)
        m.box(-0.02, 0, 1.0, 0.6, 0.62, 0.05, scale(col, 0.85), skip_bottom=False)  # lid
        for y in (-0.22, 0.22):
            m.tube(
                (-0.25, y - 0.03, 0.08),
                (-0.25, y + 0.03, 0.08),
                0.08,
                None,
                (30, 30, 30),
                sides=6,
                mat=M_RUBBER,
            )
    elif kind == "ladder":  # mobile safety steps
        col = pick(rng, [(40, 180, 235), (150, 150, 150), (60, 60, 160)])
        m.mat = M_PAINT
        for y in (-0.28, 0.28):
            m.beam((0.3, y, 0.0), (-0.15, y, 1.6), 0.04, col)
            m.beam((-0.35, y, 0.0), (-0.2, y, 1.6), 0.04, col)
        for k in range(1, 6):
            t = k / 6
            m.box(
                0.3 - 0.45 * t - 0.05,
                0,
                1.6 * t - 0.02,
                0.18,
                0.52,
                0.03,
                (150, 150, 150),
                mat=M_STEEL,
                skip_bottom=False,
            )
        m.box(-0.17, 0, 1.6, 0.3, 0.6, 0.04, (150, 150, 150), mat=M_STEEL, skip_bottom=False)
        m.beam((-0.15, -0.28, 2.3), (-0.15, 0.28, 2.3), 0.035, col)  # handrail
        for y in (-0.28, 0.28):
            m.beam((-0.15, y, 1.6), (-0.15, y, 2.3), 0.035, col)
    elif kind == "cones":
        for _ in range(int(rng.integers(1, 4))):
            x, y = float(rng.uniform(-0.15, 0.15)), float(rng.uniform(-0.3, 0.3))
            col = pick(rng, [(20, 110, 240), (25, 195, 240)])
            m.box(x, y, 0.0, 0.32, 0.32, 0.035, (30, 30, 30), mat=M_RUBBER)
            m.tube((x, y, 0.035), (x, y, 0.72), 0.13, 0.025, col, sides=8)
            m.tube((x, y, 0.3), (x, y, 0.42), 0.085, 0.07, (230, 230, 230), sides=8, mat=M_REFLECTIVE)
    else:  # drums
        for _ in range(int(rng.integers(1, 3))):
            x, y = float(rng.uniform(-0.1, 0.1)), float(rng.uniform(-0.2, 0.2))
            col = pick(rng, [(40, 40, 170), (150, 90, 30), (60, 60, 60), (40, 140, 40), (30, 170, 230)])
            m.mat = M_PAINT
            m.prism(x, y, 0.0, 0.29, 0.88, col, sides=12)
            for z in (0.29, 0.58):
                m.prism(x, y, z, 0.295, 0.025, scale(col, 0.8), sides=12)
    return m


def aisle_sign(rng: np.random.Generator, across: float, z0: float, top: float, look: tuple) -> Mesh:
    """Aisle number board hung from the roof over the entrance of an aisle: it spans local
    y (across the aisle), faces both ways along x, and hangs on two rods up to `top`."""
    board, ink = look
    m = Mesh(M_PLASTIC)
    m.shadow = False
    w, h = min(1.4, across * 0.6), 0.55
    m.box(0, 0, z0, 0.04, w, h, board, skip_bottom=False)
    n = int(rng.integers(2, 4))  # characters of the aisle number, as blocks
    cw = 0.16
    for side in (-1.0, 1.0):
        x = side * 0.021
        for k in range(n):
            yc = (k - (n - 1) / 2) * (cw + 0.06)
            stroke = (
                [(yc, 0.12, 0.31), (yc - cw / 2 + 0.025, 0.08, 0.05)]
                if rng.random() < 0.5
                else [(yc, 0.12, 0.31)]
            )
            for yy, zz, hh in stroke:
                m.box(x, yy, z0 + zz, 0.004, cw if hh < 0.1 else 0.045, hh, ink, skip_bottom=False)
            if rng.random() < 0.6:
                m.box(x, yc, z0 + 0.4, 0.004, cw, 0.035, ink, skip_bottom=False)
    for y in (-w / 3, w / 3):
        m.beam((0, y, z0 + h), (0, y, top), 0.015, STEEL, mat=M_STEEL)
    return m


def roof(
    rng: np.random.Generator,
    width: float,
    height: float,
    top: float,
    supports: list[float],
    lamp_x: np.ndarray,
    lamp_y: np.ndarray,
) -> Mesh:
    """Roof structure of a hall in world coordinates, under the roof sheeting at `top`:
    lattice trusses or I-beam rafters spanning y (on the columns at x = `supports` where
    there are some), purlins along x, and services kept clear of the lamps at
    (`lamp_x`, `lamp_y`): sprinkler branch lines, ventilation ducts, cable trays.

    None of it casts baked shadows: it is thin and above the lamps' beams."""
    m = Mesh(M_PAINT)
    m.shadow = False
    steel = pick(rng, [(150, 150, 148), (205, 208, 208), (60, 70, 150), (140, 90, 40), (95, 95, 95)])
    truss = rng.random() < 0.6
    depth = float(rng.uniform(1.0, 1.6)) if truss else float(rng.uniform(0.5, 0.8))
    spacing = float(rng.uniform(6.0, 10.0))
    # frame lines: on the columns, then filled in so that no bay is wider than `spacing`
    xs = []
    for x in sorted(supports):
        if 1.0 < x < width - 1.0 and all(abs(x - q) > 2.0 for q in xs):
            xs.append(x)
    edges = [0.0, *xs, width]
    for a, b in zip(edges[:-1], edges[1:], strict=False):
        k = int(math.ceil((b - a) / spacing))
        xs += [a + (b - a) * i / k for i in range(1, k)]
    xs = sorted(x for x in xs if np.abs(lamp_x - x).min() > 0.8)  # the lamps hang in the bays
    z1 = top - 0.25  # underside of the purlins
    for x in xs:
        if truss:  # Warren truss: chords and zig-zag diagonals
            z0 = z1 - depth
            m.box(x, height / 2, z1 - 0.12, 0.14, height, 0.12, steel, skip_bottom=False)
            m.box(x, height / 2, z0, 0.12, height, 0.1, steel, skip_bottom=False)
            n = max(2, int(round(height / 1.6)))
            for i in range(n):
                ya, yb = height * i / n, height * (i + 1) / n
                lo, hi = (z0 + 0.1, z1 - 0.12) if i % 2 == 0 else (z1 - 0.12, z0 + 0.1)
                m.beam((x, ya, lo), (x, yb, hi), 0.07, steel)
        else:  # I-beam rafter: web and two flanges
            m.box(x, height / 2, z1 - depth, 0.014, height, depth, steel, skip_bottom=False)
            for z in (z1 - depth, z1 - 0.02):
                m.box(x, height / 2, z, 0.2, height, 0.02, steel, skip_bottom=False)
    for y in np.arange(1.5, height, float(rng.uniform(1.5, 2.2))):  # purlins, clear of the lamps
        if np.abs(lamp_y - y).min() > 0.85:
            m.box(width / 2, float(y), z1, width, 0.07, 0.2, steel, skip_bottom=False)
    # services, between the lamp columns and rows
    gaps_x = (lamp_x[:-1] + lamp_x[1:]) / 2 if len(lamp_x) > 1 else np.array([width / 2])
    gaps_y = (lamp_y[:-1] + lamp_y[1:]) / 2 if len(lamp_y) > 1 else np.array([height / 2])
    sprinkler = RED if rng.random() < 0.6 else (150, 150, 150)
    zs = z1 - float(rng.uniform(0.3, 0.6))
    for x in gaps_x:  # sprinkler branch lines along y
        m.tube((float(x), 0.3, zs), (float(x), height - 0.3, zs), 0.03, None, sprinkler, sides=6, mat=M_PAINT)
    ymain = float(gaps_y[int(rng.integers(len(gaps_y)))])
    m.tube((0.3, ymain, zs - 0.12), (width - 0.3, ymain, zs - 0.12), 0.07, None, sprinkler, mat=M_PAINT)
    free_y = list(gaps_y)
    free_y.remove(ymain)
    rng.shuffle(free_y)
    for _ in range(int(rng.integers(0, 3))):  # round ventilation ducts along x
        if not free_y:
            break
        y = float(free_y.pop())
        r = float(rng.uniform(0.25, 0.45))
        zd = z1 - depth - r - float(rng.uniform(0.0, 0.5)) if truss else z1 - depth - r - 0.2
        duct = pick(rng, [(170, 172, 172), (200, 200, 200), (120, 160, 190)])
        m.tube((0.4, y, zd), (width - 0.4, y, zd), r, None, duct, sides=10, mat=M_STEEL)
        for x in np.arange(2.0, width - 1.0, 3.0):
            m.beam((float(x), y, zd + r), (float(x), y, z1), 0.02, STEEL, mat=M_STEEL)
    for _ in range(int(rng.integers(0, 3))):  # cable trays along x on drop rods
        if not free_y:
            break
        y = float(free_y.pop())
        zt = z1 - float(rng.uniform(0.6, 1.8))
        m.box(width / 2, y, zt, width - 0.8, 0.4, 0.08, STEEL, skip_bottom=False, mat=M_STEEL)
        for x in np.arange(1.5, width - 1.0, 2.5):
            for dy in (-0.21, 0.21):
                m.beam((float(x), y + dy, zt), (float(x), y + dy, z1), 0.015, STEEL, mat=M_STEEL)
    return m


def rack(rng: np.random.Generator, length: float, width: float, height: float) -> Mesh:
    """Pallet racking along local x: uprights, beams and stored goods."""
    m = Mesh(M_PAINT)
    upright = pick(rng, [(150, 80, 25), (120, 60, 20), (90, 90, 90), (38, 38, 42), (55, 58, 62)])
    m.mat = M_PERFORATED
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
            m.box(x, y, 0, 0.16, 0.14, 0.024, (68, 69, 70), mat=M_STEEL)
            m.box(x, y, 0.024, 0.125, 0.125, 0.32, YELLOW, mat=M_PAINT)
            m.box(x, y, 0.22, 0.128, 0.128, 0.055, (32, 33, 34), mat=M_RUBBER)
        # Zigzag bracing stays in the transverse frame, clear of pallet bays.
        spans = max(1, round(height / 1.2))
        for j in range(spans):
            side = hy if j % 2 else -hy
            step = (height - 0.24) / spans
            z = 0.16 + j * step
            m.beam((x, side, z), (x, -side, z + step), 0.045, upright, M_PAINT)
    m.mat = M_PAINT
    for x in (-length / 2 - 0.1, length / 2 + 0.1):  # end-of-aisle protectors
        m.box(x, 0, 0.0, 0.12, width + 0.12, 0.4, YELLOW)
    for i in range(n):
        xc = -length / 2 + (i + 0.5) * bay
        for z in levels:
            for y in (-hy, hy):
                m.box(xc, y, z - 0.1, bay - 0.09, 0.06, 0.1, beam_c, skip_bottom=False)
                sy = 1.0 if y > 0 else -1.0
                yy = y + sy * 0.031
                for slot in (-0.25, 0.25):  # location labels on the beam faces
                    lx0 = xc + slot * bay
                    pts = [(lx0 + 0.07 * sy, yy, z - 0.085), (lx0 - 0.07 * sy, yy, z - 0.085)]
                    pts += [(lx0 - 0.07 * sy, yy, z - 0.03), (lx0 + 0.07 * sy, yy, z - 0.03)]
                    m.quad(*pts, (230, 232, 232), M_PLAIN)
        for base in [0.0, *levels[:2]]:
            for slot in (-0.25, 0.25):
                if rng.random() < 0.18:
                    continue
                x = xc + slot * bay
                z = base
                if base > 0:
                    m.box(x, 0, z, bay * 0.43, width * 0.9, 0.1, pick(rng, WOOD), mat=M_WOOD)
                    z += 0.1
                gy = float(rng.uniform(-0.05, 0.05))
                glx = bay * float(rng.uniform(0.3, 0.46))
                gly = width * float(rng.uniform(0.65, 0.9))
                glz = float(rng.uniform(0.4, 1.15))
                col, mat = pick_goods(rng, 0.1)
                m.box(x, gy, z, glx, gly, glz, col, skip_bottom=True, mat=mat)
                if mat == M_CARDBOARD:  # shipping labels on the aisle faces
                    for sy in (-1, 1):
                        lx0 = x + float(rng.uniform(-0.3, 0.3)) * glx
                        lz0 = z + glz * float(rng.uniform(0.35, 0.7))
                        yy = gy + sy * (gly / 2 + 0.002)
                        pts = [(lx0 + 0.08 * sy, yy, lz0), (lx0 - 0.08 * sy, yy, lz0)]
                        pts += [(lx0 - 0.08 * sy, yy, lz0 + 0.1), (lx0 + 0.08 * sy, yy, lz0 + 0.1)]
                        m.quad(*pts, (225, 228, 230), M_PLAIN)
    return m


def column(rng: np.random.Generator, length: float, width: float, height: float) -> Mesh:
    m = Mesh(M_CONCRETE)
    concrete = pick(rng, [(165, 165, 160), (130, 135, 140), (200, 200, 195)])
    m.box(0, 0, 1.0, length, width, height - 1.0, concrete, skip_bottom=True)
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
            mat=M_PAINT,
        )
    return m


def conveyor(rng: np.random.Generator, length: float, width: float, height: float) -> Mesh:
    m = Mesh(M_PAINT)
    frame = pick(rng, [(110, 110, 105), (140, 90, 40), (60, 140, 220)])
    roller = (170, 170, 170)
    for y in (-width / 2 + 0.05, width / 2 - 0.05):
        m.box(0, y, height - 0.28, length, 0.09, 0.18, frame, skip_bottom=False)
        for x in np.arange(-length / 2 + 0.1, length / 2, 1.1):
            m.box(float(x), y, 0.0, 0.09, 0.09, height - 0.28, frame)
    for x in np.arange(-length / 2 + 0.12, length / 2 - 0.05, 0.28):
        m.box(float(x), 0, height - 0.18, 0.11, width - 0.18, 0.07, roller, skip_bottom=False, mat=M_STEEL)
    for _ in range(int(rng.integers(1, 5))):
        x = float(rng.uniform(-length / 2 + 0.4, length / 2 - 0.4))
        glx, gly, glz = (float(rng.uniform(a, b)) for a, b in ((0.3, 0.7), (0.4, 0.8), (0.2, 0.55)))
        col, mat = pick_goods(rng)
        m.box(x, 0, height - 0.11, glx, gly, glz, col, mat=mat)
    return m


def charger(rng: np.random.Generator, length: float, width: float, height: float) -> Mesh:
    m = Mesh(M_PAINT)
    m.box(0, 0, 0.0, length, width, height, pick(rng, [(80, 80, 80), (200, 200, 200), (150, 90, 30)]))
    for sy in (-1, 1):
        y = sy * (width / 2 + 0.003)
        pts = [
            (-0.15 * sy * -1, y, 0.8),
            (0.15 * sy * -1, y, 0.8),
            (0.15 * sy * -1, y, 0.95),
            (-0.15 * sy * -1, y, 0.95),
        ]
        m.quad(*pts, (60, 230, 90), M_EMISSIVE)
    m.box(0, 0, 0.2, length * 0.5, width + 0.08, 0.1, (40, 170, 230), skip_bottom=False, mat=M_PLASTIC)
    return m


def kitting(rng: np.random.Generator, length: float, width: float, height: float) -> Mesh:
    m = Mesh(M_PAINT)
    frame = pick(rng, METAL)
    for x in (-length / 2 + 0.05, length / 2 - 0.05):
        for y in (-width / 2 + 0.05, width / 2 - 0.05):
            m.box(x, y, 0.0, 0.06, 0.06, height - 0.05, frame)
    m.box(0, 0, height - 0.05, length, width, 0.05, pick(rng, WOOD), skip_bottom=False, mat=M_WOOD)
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
            mat=M_PLASTIC,
        )
        col, mat = pick_goods(rng)
        m.box(float(x), 0, 0.28, 0.35, 0.5, 0.2, col, mat=mat)
    return m


def dock_door(
    rng: np.random.Generator, length: float, width: float, height: float, open: bool = False
) -> Mesh:
    """Sectional dock door (local y across it; the hall is on either side), closed or
    rolled up on a bright, overexposed view of the yard."""
    m = Mesh(M_PAINT)
    col = pick(rng, [(170, 170, 165), (110, 110, 110), (150, 100, 60), (210, 210, 210)])
    if open:
        clear = 3.6  # shading.DOOR_OPEN
        for y in (-width / 2, width / 2):  # the opening, seen from either side
            m.box(0, y, 0.0, length, 0.002, 0.9, (175, 182, 188), mat=M_EMISSIVE)  # yard and trailer bed
            m.box(0, y, 0.9, length, 0.002, clear - 0.9, (250, 248, 242), mat=M_EMISSIVE)  # sky
            # Trailer side, sill, riveted posts and reflective conspicuity tape.
            side = math.copysign(1, y)
            m.box(0, y + side * 0.01, 0.72, length, 0.012, 0.18, (78, 81, 85), mat=M_STEEL)
            m.box(0, y + side * 0.01, 0.90, length, 0.012, 1.65, (182, 180, 177), mat=M_EMISSIVE)
            for i in range(8):
                x = length * ((i + 0.5) / 8 - 0.5)
                m.box(x, y + side * 0.02, 0.9, 0.032, 0.01, 1.65, (150, 150, 148), mat=M_STEEL)
                tape = (36, 42, 204) if i % 2 else (208, 212, 216)
                m.box(x, y + side * 0.02, 0.79, length / 8, 0.01, 0.055, tape)
        top = min(height, 4.0)
        m.box(0, 0, clear, length, width, top - clear, scale(col, 0.85), skip_bottom=False)  # rolled up
        for x in (-length / 2 - 0.08, length / 2 + 0.08):
            m.box(x, 0.05, 0.0, 0.16, width + 0.1, 1.1, (25, 195, 240), mat=M_PLASTIC)
        return m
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
        m.box(x, 0.05, 0.0, 0.16, width + 0.1, 1.1, (25, 195, 240), mat=M_PLASTIC)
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
    m = Mesh(M_PAINT)
    kind = int(rng.integers(15))
    if kind == 14:  # low wheeled metal dolly / roll-trolley — hard negative for pallet
        col = pick(rng, [(35, 55, 205), (30, 105, 225), (140, 80, 35), (95, 98, 102)])
        dark = (28, 28, 32)
        lx, ly = float(rng.uniform(0.95, 1.3)), float(rng.uniform(0.65, 0.85))
        hx, hy = lx / 2, ly / 2
        # 4 dark caster wheels raising the steel frame ~0.12 m off the floor
        for sx in (-1, 1):
            for sy in (-1, 1):
                m.wheel(sx * (hx - 0.11), sy * (hy - 0.10), 0.06, 0.04, dark, (140, 140, 145))
        # Low horizontal steel perimeter frame (looks pallet-like if not trained as negative)
        m.box(0.0, 0.0, 0.12, lx, ly, 0.065, col, skip_bottom=False, mat=M_STEEL)
        if rng.random() < 0.6:
            # Optional vertical mesh end-frames or stacked crates
            for sx in (-1, 1):
                for sy in (-1, 1):
                    m.box(sx * (hx - 0.03), sy * (hy - 0.03), 0.18, 0.03, 0.03, 1.25, col, mat=M_STEEL)
        elif rng.random() < 0.7:
            m.box(0.0, 0.0, 0.185, lx * 0.85, ly * 0.85, float(rng.uniform(0.3, 0.8)), pick(rng, GOODS, 0.2))
        return m
    if kind == 11:  # manual pallet truck (transpaleta) — hard negative for forklift
        col = pick(rng, [(20, 175, 240), (30, 120, 235), (40, 40, 200), (60, 155, 65)])
        dark = (35, 35, 38)
        for s in (-1, 1):  # twin low forks + load rollers
            m.box(0.45, s * 0.19, 0.04, 1.12, 0.15, 0.055, col, skip_bottom=False)
            m.wheel(0.88, s * 0.19, 0.04, 0.07, dark, (140, 140, 140))
        m.box(-0.14, 0.0, 0.08, 0.18, 0.52, 0.24, col)  # chassis yoke
        m.prism(-0.22, 0.0, 0.10, 0.065, 0.34, dark, 8, M_STEEL)  # hydraulic cylinder
        for s in (-1, 1):  # steer wheels
            m.wheel(-0.22, s * 0.09, 0.09, 0.05, dark, (160, 160, 160))
        # Tiller handle angled slightly back
        m.tube((-0.24, 0.0, 0.32), (-0.42, 0.0, 1.12), 0.018, 0.016, dark, sides=6, mat=M_STEEL)
        m.box(-0.43, 0.0, 1.12, 0.05, 0.24, 0.04, col, skip_bottom=False)
        return m
    if kind == 12:  # wire mesh stillage / Gitterbox — hard negative for cart/pallet
        col = pick(rng, [(115, 118, 122), (140, 110, 75), (85, 90, 95)])
        lx, ly, h = 1.2, 0.8, 0.95
        hx, hy = lx / 2, ly / 2
        for sx in (-1, 1):
            for sy in (-1, 1):
                m.box(sx * (hx - 0.04), sy * (hy - 0.04), 0.0, 0.07, 0.07, h, col, mat=M_STEEL)
        for z in (0.12, h - 0.04):
            for sy in (-1, 1):
                m.box(0.0, sy * (hy - 0.02), z, lx, 0.04, 0.04, col, skip_bottom=False, mat=M_STEEL)
            for sx in (-1, 1):
                m.box(sx * (hx - 0.02), 0.0, z, 0.04, ly, 0.04, col, skip_bottom=False, mat=M_STEEL)
        # Floor deck + wire grid bars
        m.box(0.0, 0.0, 0.12, lx - 0.04, ly - 0.04, 0.03, pick(rng, WOOD), skip_bottom=False, mat=M_WOOD)
        for x in np.linspace(-hx + 0.15, hx - 0.15, 6):
            for sy in (-1, 1):
                m.box(float(x), sy * (hy - 0.02), 0.15, 0.01, 0.01, h - 0.19, col, mat=M_STEEL)
        for y in np.linspace(-hy + 0.15, hy - 0.15, 4):
            for sx in (-1, 1):
                m.box(sx * (hx - 0.02), float(y), 0.15, 0.01, 0.01, h - 0.19, col, mat=M_STEEL)
        if rng.random() < 0.55:
            m.box(
                0.0, 0.0, 0.16, lx * 0.75, ly * 0.75, float(rng.uniform(0.25, 0.65)), pick(rng, GOODS, 0.25)
            )
        return m
    if kind == 13:  # low yellow/black rack-end guard — hard negative for pallet
        col = (20, 195, 240)
        dark = (30, 30, 32)
        length = float(rng.uniform(0.8, 1.5))
        h = float(rng.uniform(0.32, 0.50))
        for y in (-length / 2, length / 2):
            m.box(0.0, y, 0.0, 0.14, 0.14, 0.02, dark)
            m.box(0.0, y, 0.02, 0.09, 0.09, h, col)
        m.box(0.0, 0.0, h - 0.08, 0.08, length, 0.08, col, skip_bottom=False)
        m.box(0.0, 0.0, 0.12, 0.08, length, 0.08, dark, skip_bottom=False)
        return m
    if kind >= 8:  # wheelie bin, step ladder or a stretch of mesh fence
        if kind < 10:
            return floor_item(rng, "bin" if kind == 8 else "ladder")
        col = pick(rng, [(25, 195, 240), (60, 60, 60), (40, 140, 40)])
        length = float(rng.uniform(1.5, 3.0))
        for y in np.linspace(-length / 2, length / 2, 3):
            m.box(0, float(y), 0.0, 0.25, 0.08, 0.06, (60, 60, 60))  # foot
            m.box(0, float(y), 0.06, 0.05, 0.05, 1.9, col)
        for z in (0.12, 1.95):
            m.box(0, 0, z, 0.04, length, 0.04, col, skip_bottom=False)
        for y in np.arange(-length / 2 + 0.1, length / 2, 0.1):  # wires
            m.box(0, float(y), 0.12, 0.006, 0.006, 1.83, (150, 150, 150), mat=M_STEEL)
        for z in np.arange(0.3, 1.9, 0.2):
            m.box(0, 0, float(z), 0.006, length, 0.006, (150, 150, 150), mat=M_STEEL, skip_bottom=False)
        return m
    if kind == 0:  # loose cartons
        m.mat = M_CARDBOARD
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
        m.mat = M_WOOD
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
        m.mat = M_PLASTIC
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
