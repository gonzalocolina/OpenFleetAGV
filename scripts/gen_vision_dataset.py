#!/usr/bin/env python
"""Generate the synthetic vision dataset into data/vision/.

Two sources, each with its own held-out test set and seeds:
  * realistic  — views from the real `World`: docking approaches to loads at stations
                 (0.8-5 m, lateral/yaw offsets) and navigation views along the lanes
                 with people, forklifts and robots around;
  * clutter    — domain-randomised scenes: random floors, walls, objects and distractors.

    uv run python scripts/gen_vision_dataset.py            # full dataset
    uv run python scripts/gen_vision_dataset.py --scale 0.02 --out /tmp/x   # smoke test
"""

from __future__ import annotations

import argparse
import json
import math
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from openfleet.common.geometry import Pose2D
from openfleet.common.specs import DEFAULT_FLEET
from openfleet.sim.world import World
from openfleet.vision import meshes
from openfleet.vision.camera_model import CLASSES, DEFAULT_INTRINSICS, CameraMount
from openfleet.vision.render import (
    FLOOR_RES,
    DomainParams,
    Entity,
    Floor,
    Renderer,
    Scene,
    WorldScene,
    floor_texture,
    mount_for,
    render_scene,
)
from openfleet.world.layout import default_layout

ROOT = Path(__file__).resolve().parents[1]
EPISODE = 50  # frames sharing one world / appearance

# name: (source, number of images, seed). Seeds never overlap between splits.
SPLITS = {
    "train_realistic": ("realistic", 9000, 1000),
    "train_clutter": ("clutter", 6000, 2000),
    "val": ("realistic", 400, 3000),
    "test_realistic": ("realistic", 2000, 7000),
    "test_clutter": ("clutter", 1000, 8000),
}


# ---------------------------------------------------------------- realistic views
def _inside_box(layout, x: float, y: float, margin: float) -> bool:
    if not (margin < x < layout.width - margin and margin < y < layout.height - margin):
        return True
    for b in layout.boxes:
        dx, dy = x - b.x, y - b.y
        c, s = math.cos(b.theta), math.sin(b.theta)
        if abs(c * dx + s * dy) < b.length / 2 + margin and abs(-s * dx + c * dy) < b.width / 2 + margin:
            return True
    return False


class RealisticEpisode:
    def __init__(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)
        layout = default_layout()
        self.world = World(layout, DEFAULT_FLEET, seed=seed, n_humans=8, n_forklifts=2)
        rng = self.rng
        handling = [s for s, st in layout.stations.items() if st.load_pose and st.load_kind != "none"]
        for sid in handling:
            if rng.random() < 0.85:
                kind = layout.stations[sid].load_kind
                if kind == "pallet" and rng.random() < 0.28:
                    kind = "cart"
                self.world.spawn_load(sid, kind)
        # a few loads left on the floor away from stations
        from openfleet.sim.world import Load

        for i in range(int(rng.integers(2, 8))):
            for _ in range(20):
                x, y = rng.uniform(1.5, layout.width - 1.5), rng.uniform(1.5, layout.height - 1.5)
                if not _inside_box(layout, x, y, 0.9):
                    kind = "pallet" if rng.random() < 0.6 else "cart"
                    lid = f"X{i}"
                    self.world.loads[lid] = Load(
                        lid, kind, Pose2D(float(x), float(y), float(rng.uniform(-math.pi, math.pi)))
                    )
                    break
        self.scene = WorldScene(self.world, appearance_seed=seed)
        self.base = {
            "humans": [(h.x, h.y, h.theta) for h in self.world.humans],
            "forklifts": [f.pose for f in self.world.forklifts],
            "robots": {r.id: r.pose for r in self.world.robots.values()},
        }

    def _free_near(
        self, viewer: Pose2D, lo: float, hi: float, spread: float, margin: float
    ) -> tuple[float, float] | None:
        for _ in range(12):
            d = float(self.rng.uniform(lo, hi))
            a = viewer.theta + float(self.rng.uniform(-spread, spread))
            x, y = viewer.x + d * math.cos(a), viewer.y + d * math.sin(a)
            if not _inside_box(self.world.layout, x, y, margin):
                return x, y
        return None

    def _arrange_actors(self, viewer: Pose2D, viewer_id: str, busy: bool) -> None:
        w, rng = self.world, self.rng
        for h, (x, y, th) in zip(w.humans, self.base["humans"], strict=True):
            h.x, h.y, h.theta, h.v = x, y, th, 1.0
        for f, p in zip(w.forklifts, self.base["forklifts"], strict=True):
            f.pose = p
        for rid, p in self.base["robots"].items():
            w.robots[rid].pose = p
        p_h, p_f, p_r = (0.75, 0.55, 0.55) if busy else (0.15, 0.08, 0.06)
        lo = 1.1 if busy else 2.5
        for h in w.humans[:3]:
            if rng.random() < p_h and (pos := self._free_near(viewer, lo, 9.0, 0.65, 0.3)):
                h.x, h.y = pos
                h.theta, h.v = float(rng.uniform(-math.pi, math.pi)), float(rng.random() < 0.8)
        for f in w.forklifts:
            if rng.random() < p_f and (pos := self._free_near(viewer, lo + 0.8, 11.0, 0.6, 0.7)):
                f.pose = Pose2D(*pos, float(rng.uniform(-math.pi, math.pi)))
        others = [r for r in w.robots.values() if r.id != viewer_id]
        for r in others[: int(rng.integers(1, 4))]:
            if rng.random() < p_r and (pos := self._free_near(viewer, lo + 0.5, 9.0, 0.6, 0.6)):
                r.pose = Pose2D(*pos, float(rng.uniform(-math.pi, math.pi)))
        # nothing may sit on top of the camera
        for h in w.humans:
            if math.hypot(h.x - viewer.x, h.y - viewer.y) < 0.9:
                h.x = h.y = -50.0
        for f in w.forklifts:
            if f.pose.distance_to(viewer) < 1.8:
                f.pose = Pose2D(-50, -50, 0)
        for r in others:
            if r.pose.distance_to(viewer) < 1.4:
                r.pose = Pose2D(-50, -50, 0)

    def approach_view(self) -> tuple[Pose2D, str] | None:
        rng, w = self.rng, self.world
        want = "pallet" if rng.random() < 0.55 else "cart"
        at_station = [ld for ld in w.loads.values() if ld.station and ld.kind == want]
        pool = (
            at_station
            if at_station and rng.random() < 0.85
            else [ld for ld in w.loads.values() if ld.kind == want]
        )
        if not pool:
            return None
        load = pool[int(rng.integers(len(pool)))]
        viewer_id = "AMR-01" if want == "pallet" else "CRT-01"
        th = load.pose.theta  # approach direction = station fork direction
        if load.station is None and rng.random() < 0.5:
            th += math.pi
        half = 0.6 if want == "pallet" else 0.5
        cam_x = w.robots[viewer_id].spec.camera_x
        for _ in range(10):
            d = float(rng.uniform(0.8, 5.0))  # camera to entry face
            lateral = float(np.clip(rng.normal(0, 0.1 + 0.1 * d), -1.4, 1.4))
            along = half + d
            cx = load.pose.x - along * math.cos(th) - lateral * math.sin(th)
            cy = load.pose.y - along * math.sin(th) + lateral * math.cos(th)
            if _inside_box(w.layout, cx, cy, 0.25):
                continue
            bearing = math.atan2(load.pose.y - cy, load.pose.x - cx)
            if rng.random() < 0.5:  # aligned with the dock axis, as in the final approach
                heading = th + float(rng.normal(0, math.radians(6)))
                if abs(math.remainder(bearing - heading, 2 * math.pi)) > math.radians(30):
                    heading = bearing + float(rng.normal(0, math.radians(10)))
            else:
                heading = bearing + float(rng.normal(0, math.radians(11)))
            pose = Pose2D(
                cx - cam_x * math.cos(heading),
                cy - cam_x * math.sin(heading),
                math.remainder(heading, 2 * math.pi),
            )
            return pose, viewer_id
        return None

    def navigation_view(self) -> tuple[Pose2D, str]:
        rng, g = self.rng, self.world.layout.graph
        a, b = g.edges[int(rng.integers(len(g.edges)))]
        if rng.random() < 0.5:
            a, b = b, a
        (xa, ya), (xb, yb) = g.nodes[a], g.nodes[b]
        t = float(rng.random())
        x = xa + t * (xb - xa) + float(rng.normal(0, 0.15))
        y = ya + t * (yb - ya) + float(rng.normal(0, 0.15))
        heading = math.atan2(yb - ya, xb - xa) + float(rng.normal(0, 0.2))
        if rng.random() < 0.2:
            heading = float(rng.uniform(-math.pi, math.pi))
        viewer_id = "AMR-01" if rng.random() < 0.65 else "CRT-01"
        return Pose2D(x, y, math.remainder(heading, 2 * math.pi)), viewer_id

    def frame(self, renderer: Renderer):
        rng = self.rng
        view = "approach"
        res = self.approach_view() if rng.random() < 0.62 else None
        if res is None:
            view, res = "navigation", self.navigation_view()
        viewer, viewer_id = res
        self._arrange_actors(viewer, viewer_id, busy=view == "navigation")
        self.world.robots[viewer_id].pose = viewer
        params = DomainParams.sample(rng, 1.0)
        mount = mount_for(self.world.robots[viewer_id].spec.kind)
        img, gt = render_scene(renderer, self.scene.build(viewer_id), viewer, mount, params, rng)
        return img, gt, view


# ---------------------------------------------------------------- clutter views
def _random_floor(rng: np.random.Generator) -> Floor:
    size = 10.0
    if rng.random() < 0.6:
        base = tuple(float(v) for v in np.clip(rng.uniform(75, 180) + rng.normal(0, 7, 3), 45, 205))
    else:
        # Tinted epoxy over a neutral base, retaining some hue diversity.
        base = tuple(100 + 0.09 * c for c in meshes.any_color(rng))
    tex = floor_texture(size, size, rng, base)
    n = int(size / FLOOR_RES)
    for _ in range(int(rng.integers(0, 14))):
        p = (int(rng.integers(n)), int(rng.integers(n)))
        col = (
            meshes.any_color(rng)
            if rng.random() < 0.4
            else meshes.pick(rng, [(35, 185, 225), (230, 230, 230), (80, 140, 60), (40, 40, 40)])
        )
        kind = rng.random()
        if kind < 0.65:
            q = (int(rng.integers(n)), p[1]) if rng.random() < 0.5 else (p[0], int(rng.integers(n)))
            cv2.line(tex, p, q, col, int(rng.integers(2, 14)))
        else:
            q = (p[0] + int(rng.integers(20, 160)), p[1] + int(rng.integers(20, 160)))
            cv2.rectangle(tex, p, q, col, -1 if rng.random() < 0.5 else 5)
    return Floor(tex, wrap=True)


def _entity(
    mesh: meshes.Mesh, x: float, y: float, theta: float, cls: str | None, oid: str, z: float = 0.0
) -> Entity:
    verts, cols = mesh.transformed(x, y, theta)
    if z != 0.0:
        verts = verts.copy()
        verts[..., 2] += z
    return Entity(
        verts,
        cols,
        cls,
        oid,
        Pose2D(x, y, theta),
        mats=mesh.materials(),
        smooth=mesh.smooth_flags(),
        casts=mesh.shadow_flags(),
    )


class ClutterEpisode:
    def __init__(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)
        from types import SimpleNamespace

        from openfleet.vision import shading

        # The lighting cache binds a single floor per plant. Keep it fixed over
        # the episode and use a separate stream for the lighting and fixtures.
        floors = [_random_floor(self.rng).texture for _ in range(4)]
        self.floor = Floor(np.vstack([np.hstack([floors[(i + j) % 4] for i in range(3)]) for j in range(3)]))
        layout = SimpleNamespace(width=30, height=30, boxes=[])
        lights = np.random.default_rng(seed + 12345)
        self.plant = shading.PlantLights(layout, [], seed, shading.PlantLook.sample(lights, layout))
        lamps = self.plant.lamps
        roof = meshes.roof(
            lights, 30, 30, self.plant.roof, [], np.unique(lamps[:, 0]), np.unique(lamps[:, 1])
        )
        self.roof = _entity(roof, 0, 0, 0, None, "roof")
        self.roof.pose = None

    def frame(self, renderer: Renderer):
        rng = self.rng
        kind = "pallet" if rng.random() < 0.6 else "cart"
        mount = mount_for(kind)
        if rng.random() < 0.45:
            # Mix in elevated / handheld camera viewpoints alongside robot-height mounts
            mount = CameraMount(
                x=mount.x,
                height=float(rng.uniform(0.55, 1.65)),
                pitch=float(rng.uniform(0.03, 0.28)),
            )
        viewer = Pose2D(
            float(rng.uniform(12, 18)), float(rng.uniform(12, 18)), float(rng.uniform(-math.pi, math.pi))
        )
        cam = viewer.compose(Pose2D(mount.x, 0, 0))
        ents: list[Entity] = []
        placed: list[tuple[float, float, float]] = []

        def place(radius: float, lo: float, hi: float, spread: float) -> tuple[float, float, float] | None:
            for _ in range(15):
                d = lo + (hi - lo) * float(rng.random()) ** 1.3
                a = cam.theta + float(rng.uniform(-spread, spread))
                x, y = cam.x + d * math.cos(a), cam.y + d * math.sin(a)
                if d > radius * 0.8 + 0.35 and all(
                    math.hypot(x - px, y - py) > 0.75 * (radius + pr) for px, py, pr in placed
                ):
                    placed.append((x, y, radius))
                    return x, y, a
            return None

        names = ["pallet", "cart", "person", "forklift", "robot", "distractor", "rack"]
        probs = np.array([0.24, 0.16, 0.14, 0.11, 0.07, 0.20, 0.08])
        for i in range(int(rng.integers(2, 13))):
            what = str(rng.choice(names, p=probs / probs.sum()))
            seed_rng = np.random.default_rng(int(rng.integers(1 << 31)))
            radius = {
                "pallet": 0.7,
                "cart": 0.65,
                "person": 0.35,
                "forklift": 1.25,
                "robot": 0.9,
                "distractor": 0.8,
                "rack": 1.8,
            }[what]
            lo_dist = {"rack": 2.2, "forklift": 1.4}.get(what, 0.9)
            hi_dist = 6.5 if what in ("pallet", "cart") else (7.5 if what == "rack" else 9.0)
            pos = place(radius, lo_dist, hi_dist, 0.68)
            if pos is None:
                continue
            x, y, a = pos
            theta = float(rng.uniform(-math.pi, math.pi))
            oid = f"{what}{i}"
            if what in ("pallet", "cart"):
                if rng.random() < (0.45 if what == "pallet" else 0.7):
                    theta = (
                        a + float(rng.normal(0, math.radians(22))) + (math.pi if rng.random() < 0.5 else 0.0)
                    )
                if what == "pallet" and rng.random() < 0.22:
                    # Stack of 2-4 empty EUR pallets
                    n_stack = int(rng.integers(2, 5))
                    for k in range(n_stack):
                        jx = x + float(rng.normal(0, 0.015))
                        jy = y + float(rng.normal(0, 0.015))
                        jt = theta + float(rng.normal(0, 0.03))
                        ents.append(
                            _entity(
                                meshes.pallet(seed_rng, wild=0.2),
                                jx,
                                jy,
                                jt,
                                "pallet",
                                f"{oid}_{k}",
                                z=k * 0.144,
                            )
                        )
                elif what == "pallet" and rng.random() < 0.22:
                    # Row of 2-3 adjacent pallets on the floor (common in real warehouses)
                    n_row = int(rng.integers(2, 4))
                    step = 0.88 if rng.random() < 0.6 else 1.28
                    ux, uy = -math.sin(theta), math.cos(theta)
                    for k in range(n_row):
                        off = (k - (n_row - 1) / 2) * step
                        px, py = x + off * ux, y + off * uy
                        pt = theta + float(rng.normal(0, 0.04))
                        ents.append(
                            _entity(meshes.pallet(seed_rng, wild=0.2), px, py, pt, "pallet", f"{oid}_r{k}")
                        )
                        if rng.random() < 0.7:
                            ents.append(
                                _entity(meshes.pallet_goods(seed_rng), px, py, pt, None, f"{oid}_r{k}:g")
                            )
                else:
                    # Occasionally place a pallet at rack-beam height so detector learns elevated pallets
                    z_off = (
                        float(rng.uniform(1.1, 1.9)) if (what == "pallet" and rng.random() < 0.15) else 0.0
                    )
                    if z_off:
                        stand = meshes.Mesh(meshes.M_PAINT)
                        for side in (-1, 1):
                            stand.box(0, side * 0.32, z_off - 0.10, 1.35, 0.09, 0.10, (35, 126, 226))
                            for end in (-1, 1):
                                stand.box(end * 0.63, side * 0.32, 0, 0.08, 0.08, z_off, (112, 72, 30))
                        ents.append(_entity(stand, x, y, theta, None, oid + ":stand"))
                    if what == "pallet":
                        model, standard = meshes.mixed_pallet(seed_rng, wild=0.06)
                    else:
                        model, standard = meshes.cart(seed_rng, wild=0.06), True
                    load = _entity(model, x, y, theta, what, oid, z=z_off)
                    load.standard_load = standard
                    ents.append(load)
                    if what == "pallet" and rng.random() < 0.62:
                        ents.append(
                            _entity(meshes.pallet_goods(seed_rng), x, y, theta, None, oid + ":goods", z=z_off)
                        )
            elif what == "person":
                ents.append(
                    _entity(meshes.person(seed_rng, float(rng.uniform(0, 6.3))), x, y, theta, what, oid)
                )
            elif what == "forklift":
                if rng.random() < 0.40:
                    # Front/rear narrow viewpoints (w/h < 0.5) that dominate real aisle photos
                    theta = (
                        a + float(rng.normal(0, math.radians(18))) + (math.pi if rng.random() < 0.5 else 0.0)
                    )
                ents.append(_entity(meshes.forklift(seed_rng), x, y, theta, what, oid))
            elif what == "robot":
                from openfleet.common.specs import SPECS

                s = SPECS["pallet" if rng.random() < 0.55 else "cart"]
                ents.append(
                    _entity(
                        meshes.robot(seed_rng, s.kind, s.length, s.width, s.height), x, y, theta, what, oid
                    )
                )
            elif what == "distractor":
                # A walk-behind truck is not a ride-on forklift.
                prop = meshes.electric_jack if seed_rng.random() < 0.18 else meshes.distractor
                ents.append(_entity(prop(seed_rng), x, y, theta, None, oid))
            else:
                ents.append(
                    _entity(
                        meshes.rack(seed_rng, float(rng.uniform(2.8, 6)), 1.2, 6.0), x, y, theta, None, oid
                    )
                )
        if rng.random() < 0.8:  # surrounding walls
            col = (
                meshes.pick(rng, [(146, 135, 124), (175, 185, 192), (116, 122, 124)])
                if rng.random() < 0.5
                else meshes.pick(rng, [(180, 185, 185), (130, 130, 130)])
            )
            band = meshes.any_color(rng)
            for k in range(4):
                if rng.random() < 0.8:
                    dist = float(rng.uniform(6.5, 14))
                    ang = viewer.theta + k * math.pi / 2 + float(rng.normal(0, 0.15))
                    m = meshes.wall(rng, 22.0, 0.3, 6.0, col, band)
                    ents.append(
                        _entity(
                            m,
                            viewer.x + dist * math.cos(ang),
                            viewer.y + dist * math.sin(ang),
                            ang + math.pi / 2,
                            None,
                            f"wall{k}",
                        )
                    )
        bg = tuple(int(v) for v in rng.uniform(25, 190, 3))
        scene = Scene([self.roof, *ents], self.floor, bg, plant=self.plant)
        params = DomainParams.sample(rng, 1.15)
        params.effects.saturation *= 0.78
        img, gt = render_scene(renderer, scene, viewer, mount, params, rng)
        return img, gt, "clutter"


# ---------------------------------------------------------------- IO
def record(name: str, gt, view: str) -> dict:
    objs = []
    for a in gt.annotations:
        o = {
            "cls": CLASSES.index(a.cls),
            "bbox": [round(v, 1) for v in a.bbox],
            "vis": round(a.visibility, 3),
            "trunc": round(a.truncation, 3),
            "dist": round(a.distance, 4),
            "pos": [round(float(v), 4) for v in a.position],
        }
        if a.keypoints is not None:
            o["kp"] = np.round(a.keypoints, 2).tolist()
            o["kpv"] = a.kp_vis.tolist()
            o["pose"] = [round(float(v), 5) for v in a.pose]
            o["view_angle"] = round(a.view_angle, 4)
        objs.append(o)
    return {"file": name, "view": view, "mount": [gt.mount.x, gt.mount.height], "objects": objs}


def run_episode(job: tuple[str, str, int, int, int]) -> list[dict]:
    out_dir, source, seed, start, count = job
    cv2.setNumThreads(1)
    ep_seed = seed * 1000 + start // EPISODE
    episode = RealisticEpisode(ep_seed) if source == "realistic" else ClutterEpisode(ep_seed)
    renderer = Renderer(DEFAULT_INTRINSICS)
    records = []
    for i in range(start, start + count):
        img, gt, view = episode.frame(renderer)
        name = f"{i:06d}.jpg"
        cv2.imwrite(f"{out_dir}/{name}", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        records.append(record(name, gt, view))
    return records


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "vision")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--scale", type=float, default=1.0, help="multiply every split size")
    ap.add_argument("--splits", nargs="*", default=list(SPLITS))
    args = ap.parse_args()
    t0 = time.time()
    with Pool(args.workers) as pool:
        for split in args.splits:
            source, n, seed = SPLITS[split]
            n = max(1, int(n * args.scale))
            out = args.out / split
            out.mkdir(parents=True, exist_ok=True)
            jobs = [(str(out), source, seed, s, min(EPISODE, n - s)) for s in range(0, n, EPISODE)]
            records = [r for chunk in pool.map(run_episode, jobs, chunksize=1) for r in chunk]
            meta = {
                "source": source,
                "seed": seed,
                "classes": list(CLASSES),
                "intrinsics": DEFAULT_INTRINSICS.to_dict(),
            }
            (out / "labels.json").write_text(json.dumps({"meta": meta, "images": records}))
            counts = np.zeros(len(CLASSES), int)
            for r in records:
                for o in r["objects"]:
                    counts[o["cls"]] += o["vis"] >= 0.25
            print(
                f"{split:16s} {len(records):6d} images  {dict(zip(CLASSES, counts.tolist(), strict=True))}  {time.time() - t0:6.1f}s",
                flush=True,
            )


if __name__ == "__main__":
    main()
