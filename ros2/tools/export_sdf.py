#!/usr/bin/env python
"""Export the warehouse layout as a Gazebo (SDF) world: one static model per obstacle.

    pixi run export-sdf          # writes worlds/hall_1.sdf
    pixi run -e sdf check-sdf    # validates it with `gz sdf -k`

Only the static geometry is exported (walls, racks, columns, conveyors, chargers,
benches, dock doors). Robots, people, forklifts and loads are not. The world frame is
the simulator's layout frame: origin at the south-west inner corner, x east, y north.
Obstacles are solid boxes from floor to full height, matching what the 2D lidar of
the simulator sees; racks are therefore not hollow.
"""

from __future__ import annotations

import argparse
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from openfleet.world.layout import Layout, default_layout

COLOURS = {
    "wall": (0.75, 0.75, 0.72),
    "rack": (0.15, 0.35, 0.65),
    "column": (0.45, 0.45, 0.45),
    "conveyor": (0.25, 0.25, 0.28),
    "charger": (0.15, 0.6, 0.3),
    "kitting": (0.65, 0.5, 0.3),
    "dock_door": (0.85, 0.6, 0.1),
}


def child(parent: ET.Element, tag: str, text: object = None, **attrib: str) -> ET.Element:
    element = ET.SubElement(parent, tag, attrib)
    if text is not None:
        element.text = " ".join(f"{v:g}" for v in text) if isinstance(text, tuple) else str(text)
    return element


def material(visual: ET.Element, rgb: tuple[float, float, float]) -> None:
    mat = child(visual, "material")
    child(mat, "ambient", (*rgb, 1.0))
    child(mat, "diffuse", (*rgb, 1.0))


def static_model(world: ET.Element, name: str, pose: tuple, geometry: str, size: tuple, rgb: tuple) -> None:
    model = child(world, "model", name=name)
    child(model, "static", "true")
    child(model, "pose", pose)
    link = child(model, "link", name="link")
    for tag in ("collision", "visual"):
        element = child(link, tag, name=tag)
        shape = child(child(element, "geometry"), geometry)
        if geometry == "plane":
            child(shape, "normal", (0, 0, 1))
        child(shape, "size", size)
        if tag == "visual":
            material(element, rgb)


def build_sdf(layout: Layout) -> ET.ElementTree:
    root = ET.Element("sdf", version="1.9")
    world = child(root, "world", name=layout.map_id)
    light = child(world, "light", name="sun", type="directional")
    child(light, "pose", (0, 0, 10, 0, 0, 0))
    child(light, "diffuse", (0.8, 0.8, 0.8, 1))
    child(light, "specular", (0.2, 0.2, 0.2, 1))
    child(light, "direction", (-0.4, 0.2, -0.9))
    static_model(
        world,
        "floor",
        (layout.width / 2, layout.height / 2, 0, 0, 0, 0),
        "plane",
        (layout.width + 2, layout.height + 2),
        (0.6, 0.6, 0.6),
    )
    for box in layout.boxes:
        static_model(
            world,
            box.id,
            (box.x, box.y, box.height / 2, 0, 0, box.theta),
            "box",
            (box.length, box.width, box.height),
            COLOURS.get(box.kind, (0.5, 0.5, 0.5)),
        )
    ET.indent(root)
    return ET.ElementTree(root)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("-o", "--output", type=Path, default=Path("worlds/hall_1.sdf"))
    args = parser.parse_args()
    layout = default_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    build_sdf(layout).write(args.output, encoding="utf-8", xml_declaration=True)
    # Parse it back: well-formed XML with one model per obstacle plus the floor.
    models = ET.parse(args.output).getroot().findall("world/model")
    assert len(models) == len(layout.boxes) + 1
    print(f"wrote {args.output} ({len(models)} static models)")


if __name__ == "__main__":
    main()
