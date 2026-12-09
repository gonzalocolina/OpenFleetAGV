"""Shaded renderer: kernels equal their Python reference, materials, sensor frame, ground truth."""

import math
from dataclasses import replace

import cv2
import numpy as np
import pytest

from openfleet.common import jit
from openfleet.common.geometry import Pose2D
from openfleet.common.specs import DEFAULT_FLEET
from openfleet.sim.world import World
from openfleet.vision import meshes, shading
from openfleet.vision import render as render_module
from openfleet.vision.camera import RobotCamera, draw_detections
from openfleet.vision.camera_model import CameraIntrinsics, camera_rotation
from openfleet.vision.perception import Detection
from openfleet.vision.render import (
    FLOOR_KINDS,
    CameraPose,
    DomainParams,
    Effects,
    LensWarp,
    Renderer,
    WorldScene,
    camera_output,
    finish_value,
    render_scene,
    render_view,
)
from openfleet.world.layout import default_layout


def make_world() -> World:
    world = World(default_layout(), DEFAULT_FLEET, seed=0, n_humans=2, n_forklifts=1)
    world.spawn_load("DOCK_2", "pallet", jitter=False)
    world.spawn_load("KIT_1", "cart", jitter=False)
    load = world.load_at("KIT_1")
    cam = Pose2D(load.pose.x, load.pose.y, load.pose.theta).compose(Pose2D(-2.0, 0.2, 0.1))
    world.robots["CRT-01"].pose = cam.compose(Pose2D(-world.robots["CRT-01"].spec.camera_x, 0.0, 0.0))
    h = world.humans[0]
    p = cam.compose(Pose2D(3.0, -1.0, 0.0))
    h.x, h.y, h.theta = p.x, p.y, cam.theta + 2.0
    return world


@pytest.mark.skipif(not jit.ENABLED, reason="numba not installed")
def test_kernels_match_python_reference(monkeypatch):
    """The compiled shading and sensor kernels give exactly what their Python source gives."""
    world = make_world()
    scene = WorldScene(world).build("CRT-01")
    renderer = Renderer(CameraIntrinsics.from_hfov(40, 30, 70.0))
    pose = world.robots["CRT-01"].pose.compose(Pose2D(world.robots["CRT-01"].spec.camera_x, 0.0, 0.0))
    cam = CameraPose(pose.x, pose.y, 0.3, pose.theta, 0.01, -0.004)
    look = shading.Shading(gloss=0.4, bloom=0.3)
    fx = Effects(noise_sigma=3.0, vignette=0.15, gain=1.1, gamma=0.9)

    hdr = renderer.render_shaded(scene, cam, look)
    img = shading.sensor(hdr, look, fx, np.random.default_rng(3))
    assert np.isfinite(hdr).all() and hdr.min() >= 0 and hdr.std() > 0.01
    monkeypatch.setattr(shading, "_shade_compiled", None)
    monkeypatch.setattr(shading, "_sensor_compiled", None)
    assert np.array_equal(renderer.render_shaded(scene, cam, look), hdr)
    assert np.array_equal(shading.sensor(hdr, look, fx, np.random.default_rng(3)), img)


def test_every_quad_has_a_material():
    rng = np.random.default_rng(0)
    builders = [
        lambda r: meshes.pallet(r),
        meshes.pallet_goods,
        lambda r: meshes.cart(r),
        lambda r: meshes.person(r, 0.7),
        lambda r: meshes.forklift(r),
        lambda r: meshes.robot(r, "pallet", 1.8, 0.9, 1.9),
        lambda r: meshes.robot(r, "cart", 1.1, 0.7, 0.3),
        lambda r: meshes.wall(r, 10.0, 0.3, 8.0, (190, 190, 190), (30, 150, 235)),
        meshes.distractor,
        *[lambda r, b=b: b(r, 4.0, 1.1, 5.0) for b in meshes.STATIC_BUILDERS.values()],
    ]
    for build in builders:
        for _ in range(6):
            m = build(rng)
            mats = m.materials()
            assert len(mats) == len(m.quads)
            assert ((mats >= 0) & (mats < meshes.N_MATERIALS)).all()


def test_tube_faces_outwards():
    m = meshes.Mesh()
    m.tube((0, 0, 0), (0.3, 0.2, 1.0), 0.2, 0.1, (100, 100, 100))
    verts, _ = m.arrays()
    centre = verts.reshape(-1, 3).mean(0)
    normals = np.cross(verts[:, 2] - verts[:, 0], verts[:, 3] - verts[:, 1])
    assert (np.einsum("ij,ij->i", normals, verts.mean(1) - centre) > 0).all()


def test_sensor_frame_and_perception_image():
    world = make_world()
    camera = RobotCamera(world, "CRT-01")
    img, _ = camera.capture(ground_truth=False)
    full = camera.last_full
    assert img.shape == (240, 320, 3) and full.shape == (480, 640, 3)
    small = cv2.resize(full, (320, 240), interpolation=cv2.INTER_AREA)
    # the camera's processing (sharpening) runs at the output resolution
    assert np.array_equal(camera_output(small, camera.params.effects), img)
    det = Detection("cart", 0.9, (100.0, 80.0, 180.0, 160.0))
    drawn = draw_detections(full, [det])
    assert drawn.shape == full.shape and not np.array_equal(drawn, full)


def test_styles_share_the_ground_truth():
    world = make_world()
    scene = WorldScene(world).build("CRT-01")
    renderer = Renderer()
    mount = replace(RobotCamera(world, "CRT-01").mount)
    params = DomainParams.sample(np.random.default_rng(4))
    viewer = world.robots["CRT-01"].pose
    a, gt_a = render_scene(renderer, scene, viewer, mount, replace(params, style="shaded"))
    b, gt_b = render_scene(renderer, scene, viewer, mount, replace(params, style="flat"))
    assert not np.array_equal(a, b)
    assert [(g.id, g.bbox, g.visibility) for g in gt_a.annotations] == [
        (g.id, g.bbox, g.visibility) for g in gt_b.annotations
    ]
    assert {g.cls for g in gt_a.annotations} >= {"cart", "person"}


def test_overhead_shadows():
    """Static racks and moving actors darken what is below them, open floor stays lit."""
    world = make_world()
    scene = WorldScene(world).build("CRT-01")
    plant = scene.plant
    rack = next(b for b in world.layout.boxes if b.kind == "rack")
    ox, oy = plant.occ_origin

    def occ(x: float, y: float, layer: int = 0) -> float:
        return float(
            plant.occ[layer, int(round((y - oy) / plant.occ_res)), int(round((x - ox) / plant.occ_res))]
        )

    assert occ(rack.x, rack.y) > 0.5  # light still leaks between the goods
    away = Pose2D(rack.x, rack.y, rack.theta).compose(Pose2D(0.0, rack.width / 2 + 1.5, 0.0))
    assert occ(away.x, away.y) < 0.1
    cart = world.load_at("KIT_1")
    moving = [e for e in scene.entities if e.pose is not None]
    dyn, (dx, dy) = plant.dynamic_occlusion(moving, cart.pose.x, cart.pose.y)
    i, j = int(round((cart.pose.y - dy) / shading.DYN_RES)), int(round((cart.pose.x - dx) / shading.DYN_RES))
    assert dyn[0, i, j] > 0.9 and dyn[0, i + 40, j + 40] < 0.05


def test_lamps_light_the_floor_below_them_most():
    world = make_world()
    plant = WorldScene(world).plant
    lx, ly = plant.lamps[len(plant.lamps) // 2]
    under = plant.grid[0, int(round(ly / shading.GRID_RES)), int(round(lx / shading.GRID_RES)), 0]
    between = plant.grid[
        0,
        int(round((ly + plant.look.pitch[1] / 2) / shading.GRID_RES)),
        int(round((lx + plant.look.pitch[0] / 2) / shading.GRID_RES)),
        0,
    ]
    assert under > 1.3 * between


def test_roof_is_visible_and_bright_lamps_bloom():
    world = make_world()
    robot = world.robots["CRT-01"]
    params = DomainParams(pitch=-0.9)  # look up at the roof (the robot faces a wall)
    img, _ = render_view(world, "CRT-01", params=params, ground_truth=False)
    assert img[:60].max() > 240  # lamps saturate
    assert math.isfinite(float(img.mean()))
    flat, _ = render_view(world, "CRT-01", params=replace(params, style="flat"), ground_truth=False)
    assert not np.array_equal(img, flat)
    assert robot.pose is world.robots["CRT-01"].pose
    assert camera_rotation(0.0).shape == (3, 3)


def test_goods_faces_show_stacked_cartons_and_crates():
    # a 1.2 x 0.9 m face: 3 x 3 cartons, dark seams between them, tape over the flaps
    seam = shading._carton(0.4, 1.2, 0.45, 0.9, False, 7)
    inside = shading._carton(0.3, 1.2, 0.45, 0.9, False, 7)
    tape = shading._carton(0.2, 1.2, 0.02, 0.9, False, 7)
    assert seam < 0.6 < inside and tape > 1.0
    assert shading._crate(0.3, 1.2, 0.33 + 0.25, 0.96, False, 7) == 0.25  # hand hole
    assert shading._crate(0.3, 1.2, 0.32, 0.96, False, 7) == 0.5  # gap between crates


def test_shaded_style_has_its_own_floor():
    world = make_world()
    a, b = WorldScene(world), WorldScene(world)
    assert a.shaded_floor.texture.shape == a.floor.texture.shape
    assert np.array_equal(a.shaded_floor.texture, b.shaded_floor.texture)  # deterministic
    assert not np.array_equal(a.shaded_floor.texture, a.floor.texture)
    assert a.build("CRT-01").shaded_floor is a.shaded_floor


def test_lamp_light_fades_up_the_walls_and_some_lamps_are_off():
    plant = WorldScene(make_world()).plant
    grid = plant.grid
    assert grid.shape[0] > 3 and grid.shape[3] == 6
    side = grid[..., 1:5].max(axis=3).mean(axis=(1, 2))  # irradiance of vertical faces per height
    assert side[1] > 2 * side[-2]  # bright low on the walls, dark towards the roof
    assert (plant.power == 0).any() and (plant.power > 0).mean() > 0.7
    bounce = grid[0, ..., 5]
    assert 0.6 < bounce.mean() < 1.4 and bounce.min() < 0.8 * bounce.max()


def test_person_is_a_closed_walking_figure():
    for phase in (0.0, 1.3, 2.8):
        m = meshes.person(np.random.default_rng(3), phase)
        verts, _ = m.arrays()
        assert len(verts) > 300
        assert abs(verts[..., 2].min()) < 0.01  # the stance foot is on the floor
        assert 1.55 < verts[..., 2].max() < 2.0
        assert np.isfinite(verts).all()


def test_plants_get_different_floors_with_their_own_finish():
    world = make_world()
    kinds = set()
    for seed in range(6):
        floor = WorldScene(world, appearance_seed=seed).shaded_floor
        fin = floor.finish
        assert fin.shape == (*floor.texture.shape[:2], 4) and fin.dtype == np.uint8
        for name in FLOOR_KINDS:
            v = finish_value(name)
            if ((fin[..., 0] == v[0]) & (fin[..., 1] == v[1])).mean() > 0.05:
                kinds.add(name)
        # painted lines are not mirrors; puddles and fresh oil are
        assert (fin[..., 0] == finish_value("paint")[0]).any()
    assert len(kinds) >= 3  # concrete of several finishes and coated floors across plants
    a = WorldScene(world, appearance_seed=4).shaded_floor
    b = WorldScene(world, appearance_seed=4).shaded_floor
    assert np.array_equal(a.finish, b.finish) and np.array_equal(a.texture, b.texture)


def test_roof_structure_and_aisle_signs_hang_without_baked_shadows():
    world = make_world()
    scene = WorldScene(world, appearance_seed=2)
    by_id = {e.id: e for e in scene.static}
    roof = by_id["roof"]
    assert len(roof.verts) > 100 and not roof.casts.any()
    assert roof.verts[..., 2].min() > 4.0  # all of it well above the racks' lowest beams
    signs = [e for e in scene.static if e.id.startswith("sign_")]
    assert len(signs) == 12  # both ends of the three double-sided aisles
    assert all(not e.casts.any() and e.verts[..., 2].min() > 4.0 for e in signs)


def test_plant_daylight_sun_through_an_open_door_and_lamp_colour():
    world = make_world()
    layout = world.layout
    door = next(b for b in layout.boxes if b.kind == "dock_door")
    sun = (0.0, -math.cos(0.5), math.sin(0.5))  # low sun straight in from the south
    look = shading.PlantLook(source="warm", sun=sun, sun_power=4.0, open_doors=(door.id,))
    plant = shading.PlantLights(layout, [], 0, look)
    ref = shading.PlantLights(layout, [], 0)

    def floor(p, x, y):
        return p.grid[0, int(round(y / shading.GRID_RES)), int(round(x / shading.GRID_RES)), 0]

    reach = shading.DOOR_OPEN / math.tan(0.5)  # how far into the hall the sun reaches
    assert floor(plant, door.x, reach * 0.5) > floor(ref, door.x, reach * 0.5) + 1.0
    assert floor(plant, door.x, reach + 2.0) < floor(ref, door.x, reach + 2.0) + 0.3  # beyond the patch
    assert floor(plant, door.x + 6.0, 2.0) < floor(ref, door.x + 6.0, 2.0) + 0.3  # beside it
    p = plant.vector(shading.Shading())
    assert p[shading.P_TINT + 2] > p[shading.P_TINT]  # warm light: more red than blue (BGR)
    sky = shading.PlantLook(skylights=((20.0, 14.0, 22.4, 15.2),), sky=1.0)
    lit = shading.PlantLights(layout, [], 0, sky)
    assert floor(lit, 21.2, 14.6) > floor(ref, 21.2, 14.6) + 0.05
    assert lit.roof_tex.max() >= shading.SKY_RADIANCE * 0.9


def test_lens_warp_round_trips_and_the_labels_follow_it():
    intr = CameraIntrinsics.from_hfov()
    warp = LensWarp(intr, Effects(k1=-0.05, k2=0.01, rolling=4.0))
    mx, my = warp.maps()
    pts = np.array([[20.0, 30.0], [160.0, 120.0], [300.0, 200.0], [100.0, 220.0]])
    fwd = warp.forward(pts)
    back = np.stack(
        [
            cv2.remap(m, fwd[:, :1].astype(np.float32), fwd[:, 1:].astype(np.float32), cv2.INTER_LINEAR)[:, 0]
            for m in (mx, my)
        ],
        axis=1,
    )
    assert np.abs(back - pts).max() < 0.05
    assert abs(warp.forward(np.array([[intr.cx, intr.cy]]))[0, 0] - intr.cx) < 1e-6  # centre stays
    world = make_world()
    rid = "CRT-01"
    plain = DomainParams(effects=Effects(noise_sigma=0.0))
    warped = DomainParams(effects=Effects(noise_sigma=0.0, k1=-0.05, rolling=5.0))
    _, a = render_view(world, rid, params=plain)
    img, b = render_view(world, rid, params=warped)
    assert img.shape == (intr.height, intr.width, 3)
    assert a.annotations and b.annotations
    moved = 0
    for x in b.annotations:
        y = next((t for t in a.annotations if t.id == x.id), None)
        if y is None:
            continue
        moved += x.bbox != y.bbox
        if x.keypoints is not None:
            assert np.allclose(x.keypoints, LensWarp(intr, warped.effects).forward(y.keypoints), atol=1e-6)
    assert moved > 0


def test_wall_fittings_face_the_hall_and_keep_clear_of_docks():
    styles = set()
    for seed in range(12):
        rng = np.random.default_rng(seed)
        look = meshes.wall_look(rng, (190, 195, 195), (30, 150, 235))
        styles.add(look["style"])
        m = meshes.wall(
            rng, 20.0, 0.3, 8.0, (190, 195, 195), (30, 150, 235), look, inner=-1.0, keepout=[(-3, 3)]
        )
        verts, _ = m.arrays()
        assert len(m.materials()) == len(m.shadow_flags()) == len(verts)
        assert verts[..., 1].max() <= 0.15 + 1e-6  # nothing on the outside
        out = -verts[..., 1] - 0.15  # how far each vertex stands out into the hall
        quad_out, quad_z = out.max(1), verts[..., 2].min(1)
        in_span = np.abs(verts[..., 0]).max(1) < 3.0
        # only the joints and pilasters (<= 0.12 m) and the services up high stand in the docks' span
        assert not (in_span & (quad_out > 0.125) & (quad_z < 4.2)).any()
        if look["tray"] is not None or look["main"] is not None:
            assert not m.shadow_flags().all()  # thin services do not cast baked shadows
    assert styles == set(meshes.WALL_STYLES)
    world = make_world()
    layout = world.layout
    wall_s = next(b for b in layout.boxes if b.id == "wall_s")
    inner, spans = render_module._wall_side(wall_s, layout)
    assert inner == 1.0  # the south wall's hall side is +y
    docks = [b.x - wall_s.x for b in layout.boxes if b.kind == "dock_door"]
    assert all(any(a <= d <= b for a, b in spans) for d in docks)


def _sensor_frame(value: float, look: shading.Shading, fx: Effects) -> np.ndarray:
    hdr = np.full((120, 160, 3), value, np.float32)
    return shading.sensor(hdr, look, fx, np.random.default_rng(0)).astype(float)


def test_sensor_noise_is_stronger_in_the_shadows_and_auto_exposure_meters():
    fixed = shading.Shading(bloom=0.0, glare=0.0, auto_exposure=0.0)
    fx = Effects(noise_sigma=3.0, vignette=0.0)
    dark, mid = _sensor_frame(0.01, fixed, fx), _sensor_frame(0.15, fixed, fx)
    assert dark.std() > 1.5 * mid.std() > 0  # shot + read noise through the sRGB curve
    metered = replace(fixed, auto_exposure=1.0)
    clean = Effects(noise_sigma=0.0, vignette=0.0)
    lifted = _sensor_frame(0.02, metered, clean).mean()
    assert lifted > _sensor_frame(0.02, fixed, clean).mean() + 20  # a dark frame is brightened
    gray = shading.sensor(
        np.full((60, 80, 3), 0.1, np.float32), fixed, replace(clean, saturation=0.0), np.random.default_rng(0)
    )
    assert np.ptp(gray, axis=2).max() <= 1


def test_lateral_aberration_and_camera_output():
    img = np.zeros((101, 101, 3), np.float32)
    img[:, 90] = 1.0  # a vertical line near the right edge
    out = shading.lateral_aberration(img, 0.02)
    cols = [int(np.argmax(out[50, :, ch])) for ch in range(3)]
    assert cols[2] < cols[1] == 90 < cols[0]  # red drawn smaller, blue larger
    frame = (np.random.default_rng(0).random((60, 80, 3)) * 255).astype(np.uint8)
    assert np.array_equal(camera_output(frame, Effects()), frame)
    sharp = camera_output(frame, Effects(sharpen=0.8))
    assert sharp.astype(float).std() > frame.astype(float).std()
    jpeg = camera_output(frame, Effects(jpeg_quality=40))
    assert jpeg.shape == frame.shape and not np.array_equal(jpeg, frame)
