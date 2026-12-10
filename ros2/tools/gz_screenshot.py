#!/usr/bin/env python
"""Load the exported world in Gazebo Sim and save one rendered frame of it.

    pixi run export-props        # the world with robots, people and loads as props
    pixi run -e gazebo gz-shot   # renders docs/img/gazebo_hall_1.png

Works without a display: a copy of the world gets a static camera above the hall and
the Sensors system, the server runs headless (ogre2, EGL) and the camera writes its
frames to disk. The last frame is kept. The exported world itself is not modified.
"""

from __future__ import annotations

import argparse
import math
import shutil
import signal
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path


def look_at(eye: tuple[float, float, float], target: tuple[float, float, float]) -> tuple[float, float]:
    """Pitch and yaw (SDF convention, x forward) that point a camera at `target`."""
    dx, dy, dz = (t - e for t, e in zip(target, eye, strict=True))
    yaw = math.atan2(dy, dx)
    pitch = math.atan2(-dz, math.hypot(dx, dy))
    return pitch, yaw


def add_plugin(world: ET.Element, filename: str, name: str, **children: str) -> None:
    plugin = ET.SubElement(world, "plugin", filename=filename, name=name)
    for tag, text in children.items():
        ET.SubElement(plugin, tag).text = text


def add_camera(world: ET.Element, eye, target, width: int, height: int, hfov: float, save_dir: Path) -> None:
    pitch, yaw = look_at(eye, target)
    model = ET.SubElement(world, "model", name="screenshot_camera")
    ET.SubElement(model, "static").text = "true"
    ET.SubElement(model, "pose").text = f"{eye[0]} {eye[1]} {eye[2]} 0 {pitch} {yaw}"
    link = ET.SubElement(model, "link", name="link")
    sensor = ET.SubElement(link, "sensor", name="camera", type="camera")
    ET.SubElement(sensor, "always_on").text = "true"
    ET.SubElement(sensor, "update_rate").text = "5"
    camera = ET.SubElement(sensor, "camera")
    ET.SubElement(camera, "horizontal_fov").text = str(hfov)
    image = ET.SubElement(camera, "image")
    ET.SubElement(image, "width").text = str(width)
    ET.SubElement(image, "height").text = str(height)
    ET.SubElement(image, "format").text = "R8G8B8"
    clip = ET.SubElement(camera, "clip")
    ET.SubElement(clip, "near").text = "0.1"
    ET.SubElement(clip, "far").text = "300"
    save = ET.SubElement(camera, "save", enabled="true")
    ET.SubElement(save, "path").text = str(save_dir)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--world", type=Path, default=Path("build/shot/hall_1.sdf"))
    parser.add_argument("--out", type=Path, default=Path("../docs/img/gazebo_hall_1.png"))
    parser.add_argument("--eye", type=float, nargs=3, default=(25.0, -4.0, 40.0))
    parser.add_argument("--target", type=float, nargs=3, default=(25.0, 14.0, 0.0))
    parser.add_argument("--size", type=int, nargs=2, default=(1600, 900))
    parser.add_argument("--hfov", type=float, default=1.2)
    parser.add_argument("--frames", type=int, default=3, help="frames to render; the last is kept")
    args = parser.parse_args()

    tree = ET.parse(args.world)
    world = tree.getroot().find("world")
    if world is None:
        raise SystemExit(f"{args.world}: no <world>")
    # A world with its own <plugin> elements no longer gets the default systems, so list them.
    add_plugin(world, "gz-sim-physics-system", "gz::sim::systems::Physics")
    add_plugin(world, "gz-sim-scene-broadcaster-system", "gz::sim::systems::SceneBroadcaster")
    add_plugin(world, "gz-sim-sensors-system", "gz::sim::systems::Sensors", render_engine="ogre2")
    # The copy lives in a temporary folder: point relative mesh URIs back at the world's folder.
    for uri in world.iter("uri"):
        if uri.text and "://" not in uri.text and not uri.text.startswith("/"):
            uri.text = str((args.world.parent / uri.text).resolve())

    with tempfile.TemporaryDirectory(prefix="gz_shot_") as tmp:
        frames = Path(tmp) / "frames"
        add_camera(world, tuple(args.eye), tuple(args.target), *args.size, args.hfov, frames)
        world_file = Path(tmp) / "world.sdf"
        tree.write(world_file, encoding="utf-8", xml_declaration=True)
        # The camera only renders while something subscribes to its image topic.
        topic = f"/world/{world.get('name')}/model/screenshot_camera/link/link/sensor/camera/image"
        server = subprocess.Popen(
            ["gz", "sim", "-s", "-r", "--headless-rendering", "-v", "2", str(world_file)]
        )
        try:
            subprocess.run(
                ["gz", "topic", "-e", "-t", topic, "-n", str(args.frames)],
                stdout=subprocess.DEVNULL,
                check=True,
                timeout=180,
            )
        finally:
            server.send_signal(signal.SIGINT)
            server.wait(timeout=30)
        shots = sorted(frames.glob("*.png"), key=lambda p: p.stat().st_mtime)
        if not shots:
            raise SystemExit("Gazebo ran but the camera saved no frame (is EGL rendering available?)")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(shots[-1], args.out)
        print(f"{len(shots)} frames rendered, last one saved to {args.out}")


if __name__ == "__main__":
    main()
