#!/usr/bin/env python
"""Export the warehouse as a Gazebo (SDF) world that looks like the one the robots' cameras see.

    pixi run export-sdf          # writes worlds/hall_1.sdf and its meshes in worlds/hall_1/
    pixi run -e sdf check-sdf    # validates it with `gz sdf -k`

Every obstacle of `maps/hall_1.layout.json` becomes one static model. Its visual is the
mesh the onboard camera renderer draws (`openfleet.vision`): open racks with beams and
stored goods, wall cladding, dock doors, conveyors, chargers, kitting benches, plus the
aisle signs. The floor carries the same painted lanes, zones, walkways and load spots.
Collisions stay the solid boxes the simulator's 2D lidar sees, so racks are solid to
physics even though they look open.

`--props` also places robots, people, forklifts and loads where a fresh simulation puts
them, as static, visual-only models (used for the screenshot; they do not move).

The world frame is the simulator's layout frame: origin at the south-west inner corner,
x east, y north. Meshes are written as OBJ in world coordinates with a shared material
file, so every model's pose is the origin.
"""

from __future__ import annotations

import argparse
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from openfleet.common.specs import DEFAULT_FLEET  # noqa: E402
from openfleet.sim.world import World  # noqa: E402
from openfleet.vision.render import FLOOR_RES, WorldScene  # noqa: E402
from openfleet.world.layout import default_layout  # noqa: E402

FLOOR_TEXEL = 0.04  # m per texel of the exported floor image (the renderer paints at FLOOR_RES)
COLOUR_STEP = 6  # colours are quantised to this step (0..255) to keep the material count low
LOADS = {"DOCK_1": "pallet", "DOCK_3": "pallet", "STORE_1": "pallet", "STORE_3": "pallet", "KIT_1": "cart"}
PROP_ROBOTS = ["DOCK_2", "A1C", "SE", "DOCK_4", "LINE_2", "L3"]  # robots spread over the hall, not parked


def child(parent: ET.Element, tag: str, text: object = None, **attrib: str) -> ET.Element:
    element = ET.SubElement(parent, tag, attrib)
    if text is not None:
        element.text = " ".join(f"{v:g}" for v in text) if isinstance(text, tuple) else str(text)
    return element


class MeshWriter:
    """OBJ files sharing one MTL palette. Renderer colours are BGR 0..255."""

    def __init__(self, folder: Path, mtl_name: str = "plant.mtl") -> None:
        self.folder = folder
        self.mtl_name = mtl_name
        self.palette: dict[tuple[int, int, int], str] = {}
        folder.mkdir(parents=True, exist_ok=True)

    def material(self, bgr: np.ndarray) -> str:
        rgb = tuple(int(np.clip(round(c / COLOUR_STEP) * COLOUR_STEP, 0, 255)) for c in bgr[::-1])
        return self.palette.setdefault(rgb, "c{:02x}{:02x}{:02x}".format(*rgb))

    def write(self, name: str, quads: np.ndarray, colours: np.ndarray) -> str:
        """quads (N,4,3), counter-clockwise from the visible side. Returns the file name."""
        normals = np.cross(quads[:, 1] - quads[:, 0], quads[:, 2] - quads[:, 0])
        normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-12
        groups: dict[str, list[int]] = {}
        for i, c in enumerate(colours):
            groups.setdefault(self.material(c), []).append(i)
        lines = [f"mtllib {self.mtl_name}", f"o {name}"]
        lines += [f"v {x:.4f} {y:.4f} {z:.4f}" for x, y, z in quads.reshape(-1, 3)]
        lines += [f"vn {x:.4f} {y:.4f} {z:.4f}" for x, y, z in normals]
        for mat, faces in groups.items():
            lines.append(f"usemtl {mat}")
            for i in faces:
                v = 4 * i + 1
                lines.append(f"f {v}//{i + 1} {v + 1}//{i + 1} {v + 2}//{i + 1} {v + 3}//{i + 1}")
        path = self.folder / f"{name}.obj"
        path.write_text("\n".join(lines) + "\n")
        return path.name

    def write_mtl(self, extra: str = "") -> None:
        out = []
        for (r, g, b), name in sorted(self.palette.items(), key=lambda kv: kv[1]):
            out += [
                f"newmtl {name}",
                f"Kd {r / 255:.3f} {g / 255:.3f} {b / 255:.3f}",
                "Ka 0 0 0",
                "Ks 0 0 0",
                "",
            ]
        (self.folder / self.mtl_name).write_text("\n".join(out) + extra)


def write_floor(folder: Path, texture: np.ndarray, width: float, height: float) -> str:
    """Floor quad with the painted texture. Texture row index = y / FLOOR_RES, BGR."""
    k = FLOOR_RES / FLOOR_TEXEL
    small = cv2.resize(texture, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(folder / "floor.jpg"), np.flipud(small), [cv2.IMWRITE_JPEG_QUALITY, 88])
    (folder / "floor.mtl").write_text("newmtl floor\nKd 1 1 1\nKa 0 0 0\nKs 0 0 0\nmap_Kd floor.jpg\n")
    (folder / "floor.obj").write_text(
        "mtllib floor.mtl\no floor\n"
        f"v 0 0 0\nv {width:g} 0 0\nv {width:g} {height:g} 0\nv 0 {height:g} 0\n"
        "vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nvn 0 0 1\n"
        "usemtl floor\nf 1/1/1 2/2/1 3/3/1 4/4/1\n"
    )
    return "floor.obj"


def mesh_model(world_el: ET.Element, name: str, uri: str, box=None) -> None:
    model = child(world_el, "model", name=name)
    child(model, "static", "true")
    child(model, "pose", (0, 0, 0, 0, 0, 0))
    link = child(model, "link", name="link")
    if box is not None:  # what the simulator's lidar and collision checks see
        collision = child(link, "collision", name="collision")
        child(collision, "pose", (box.x, box.y, box.height / 2, 0, 0, box.theta))
        child(child(child(collision, "geometry"), "box"), "size", (box.length, box.width, box.height))
    visual = child(link, "visual", name="visual")
    child(child(child(visual, "geometry"), "mesh"), "uri", uri)


def build_world(props: bool, seed: int) -> World:
    world = World(
        default_layout(),
        DEFAULT_FLEET,
        seed=seed,
        n_humans=8 if props else 0,
        n_forklifts=2 if props else 0,
        start_nodes=PROP_ROBOTS if props else None,
    )
    if props:
        for station, kind in LOADS.items():
            world.spawn_load(station, kind, jitter=False)
    return world


def build_sdf(output: Path, props: bool = False, seed: int = 0) -> ET.ElementTree:
    world = build_world(props, seed)
    layout = world.layout
    scene = WorldScene(world, appearance_seed=seed)
    assets = output.with_suffix("")  # worlds/hall_1.sdf -> worlds/hall_1/
    meshes = MeshWriter(assets)
    rel = assets.name

    root = ET.Element("sdf", version="1.9")
    world_el = child(root, "world", name=layout.map_id)
    scene_el = child(world_el, "scene")
    child(scene_el, "ambient", (0.45, 0.45, 0.47, 1))
    child(scene_el, "background", (0.82, 0.86, 0.9, 1))
    light = child(world_el, "light", name="sun", type="directional")
    child(light, "cast_shadows", "true")
    child(light, "pose", (0, 0, 20, 0, 0, 0))
    child(light, "diffuse", (0.85, 0.85, 0.82, 1))
    child(light, "specular", (0.1, 0.1, 0.1, 1))
    child(light, "direction", (0.3, 0.45, -0.85))

    floor = child(world_el, "model", name="floor")
    child(floor, "static", "true")
    link = child(floor, "link", name="link")
    collision = child(link, "collision", name="collision")
    child(collision, "pose", (layout.width / 2, layout.height / 2, 0, 0, 0, 0))
    plane = child(child(collision, "geometry"), "plane")
    child(plane, "normal", (0, 0, 1))
    child(plane, "size", (layout.width + 2, layout.height + 2))
    uri = write_floor(assets, scene.floor.texture, layout.width, layout.height)
    child(child(child(child(link, "visual", name="visual"), "geometry"), "mesh"), "uri", f"{rel}/{uri}")

    boxes = {b.id: b for b in layout.boxes}
    for entity in scene.static:
        if entity.id == "roof":  # roof trusses would hide the hall from any view from above
            continue
        uri = meshes.write(entity.id, entity.verts, entity.colors)
        mesh_model(world_el, entity.id, f"{rel}/{uri}", boxes.get(entity.id))
    if props:
        static_ids = {e.id for e in scene.static}
        for entity in scene.build().entities:
            if entity.id in static_ids:
                continue
            name = "prop_" + entity.id.replace(":", "_").replace("-", "_")
            uri = meshes.write(name, entity.verts, entity.colors)
            mesh_model(world_el, name, f"{rel}/{uri}")
    meshes.write_mtl()
    ET.indent(root)
    return ET.ElementTree(root)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-o", "--output", type=Path, default=Path("worlds/hall_1.sdf"))
    parser.add_argument("--props", action="store_true", help="add robots, people, forklifts and loads")
    parser.add_argument("--seed", type=int, default=0, help="appearance and placement seed")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tree = build_sdf(args.output, args.props, args.seed)
    tree.write(args.output, encoding="utf-8", xml_declaration=True)
    models = ET.parse(args.output).getroot().findall("world/model")
    n_obstacles = len(default_layout().boxes)
    assert sum(m.find("link/collision") is not None for m in models) == n_obstacles + 1
    print(f"wrote {args.output} ({len(models)} static models, meshes in {args.output.with_suffix('')}/)")


if __name__ == "__main__":
    main()
