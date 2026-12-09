"""GPU backend of the shaded renderer (skipped where no hardware OpenGL context exists)."""

import math
from dataclasses import replace

import numpy as np
import pytest

from openfleet.common.specs import DEFAULT_FLEET
from openfleet.sim.world import World
from openfleet.vision import gpu, meshes, shading
from openfleet.vision.render import DomainParams, Renderer, WorldScene, mount_for, render_scene
from openfleet.world.layout import default_layout


def make_world() -> World:
    world = World(default_layout(), DEFAULT_FLEET, seed=0, n_humans=6, n_forklifts=1)
    world.spawn_load("DOCK_2", "pallet", jitter=False)
    world.spawn_load("KIT_1", "cart", jitter=False)
    return world


def test_cpu_can_be_forced(monkeypatch):
    monkeypatch.setenv("OPENFLEET_RENDER", "cpu")
    assert not gpu.available()


def test_vertex_normals_round_tubes_but_keep_box_edges():
    m = meshes.Mesh()
    m.tube((0, 0, 0), (0, 0, 1), 0.2, 0.2, (100, 100, 100), sides=8)
    m.box(1, 0, 0, 0.5, 0.5, 0.5, (100, 100, 100))
    verts, _ = m.arrays()
    fn = gpu.face_normals(verts)
    vn = gpu.vertex_normals(verts, fn, m.smooth_flags())
    side = np.flatnonzero(m.smooth_flags())
    # a corner of a tube side is shared with the neighbouring side: radial normal there
    p = verts[side[0], 0]
    radial = np.array([p[0], p[1], 0.0]) / math.hypot(p[0], p[1])
    assert np.allclose(vn[side[0], 0], radial, atol=1e-6)
    assert not np.allclose(vn[side[0], 0], fn[side[0]])
    boxes = np.flatnonzero(~m.smooth_flags())[-5:]
    assert np.allclose(vn[boxes], fn[boxes][:, None, :])  # flat faces stay flat


def test_camera_matrix_projects_like_the_cpu_camera():
    from openfleet.vision.render import CameraPose

    intr = Renderer().supersampled(2).intr
    cam = CameraPose(3.0, 4.0, 0.3, 0.4, 0.02, -0.01)
    _view, mvp = gpu.camera_matrices(cam, intr)
    from openfleet.vision.camera_model import camera_rotation

    rot = camera_rotation(cam.yaw, cam.pitch, cam.roll)
    pts = np.array([[8.0, 6.0, 1.0], [5.0, 4.5, 0.0], [6.0, 2.0, 2.5]])
    pc = (pts - (cam.x, cam.y, cam.z)) @ rot.T
    uv = np.stack([intr.fx * pc[:, 0] / pc[:, 2] + intr.cx, intr.fy * pc[:, 1] / pc[:, 2] + intr.cy], 1)
    clip = np.c_[pts, np.ones(3)] @ mvp.T
    ndc = clip[:, :2] / clip[:, 3:]
    # framebuffer row v holds image row v: window = pixel + 0.5
    win = (ndc + 1) / 2 * (intr.width, intr.height) - 0.5
    assert np.allclose(win, uv, atol=1e-6)


needs_gpu = pytest.mark.skipif(not gpu.available(), reason="no hardware OpenGL")


@needs_gpu
def test_gpu_frame_matches_the_cpu_frame_and_ground_truth(monkeypatch):
    world = make_world()
    scene = WorldScene(world).build("CRT-01")
    renderer = Renderer()
    viewer = world.robots["CRT-01"].pose
    mount = mount_for(world.robots["CRT-01"].spec.kind)
    params = DomainParams(shading=replace(shading.Shading(), bloom=0.2))
    monkeypatch.setenv("OPENFLEET_RENDER", "gpu")
    a, gt_a, full = render_scene(
        renderer, scene, viewer, mount, params, np.random.default_rng(1), sensor=True
    )
    a2, _ = render_scene(renderer, scene, viewer, mount, params, np.random.default_rng(1))
    monkeypatch.setenv("OPENFLEET_RENDER", "cpu")
    b, gt_b = render_scene(renderer, scene, viewer, mount, params, np.random.default_rng(1))
    assert a.shape == b.shape == (240, 320, 3) and a.dtype == np.uint8 and full.shape == (480, 640, 3)
    assert np.array_equal(a, a2)  # deterministic
    assert [(g.id, g.bbox) for g in gt_a.annotations] == [(g.id, g.bbox) for g in gt_b.annotations]
    # same scene, lighting and camera: close on average, not bit-exact
    diff = np.abs(a.astype(int) - b.astype(int))
    assert abs(float(a.mean()) - float(b.mean())) < 8
    assert np.median(diff) < 12


@needs_gpu
def test_gpu_effects_and_moving_shadows(monkeypatch):
    world = make_world()
    scene = WorldScene(world).build("CRT-01")
    renderer = Renderer()
    viewer = world.robots["CRT-01"].pose
    mount = mount_for(world.robots["CRT-01"].spec.kind)
    monkeypatch.setenv("OPENFLEET_RENDER", "gpu")
    base = DomainParams()
    clean = replace(base, effects=replace(base.effects, noise_sigma=0.0, vignette=0.0))
    blurred = replace(clean, effects=replace(clean.effects, blur_sigma=1.5, motion_blur=5))
    a, _ = render_scene(renderer, scene, viewer, mount, clean, ground_truth=False)
    b, _ = render_scene(renderer, scene, viewer, mount, blurred, ground_truth=False)
    lap = lambda img: float(np.abs(np.diff(img.astype(float), axis=1)).mean())  # noqa: E731
    assert lap(b) < 0.8 * lap(a)
    # the moving actors' overhead occlusion was rendered around the camera
    d = gpu._state["dynocc"]
    layer0 = np.frombuffer(d.out[0].read(), np.float16).reshape(d.n, d.n, 4)[..., 0]
    assert float(layer0.max()) > 0.9


@needs_gpu
def test_gpu_switching_cameras_draws_the_current_scene(monkeypatch):
    """Cached GPU state (programs, vertex arrays) never leaks one camera's view into the next."""
    world = make_world()
    ws = WorldScene(world)
    renderer = Renderer()
    monkeypatch.setenv("OPENFLEET_RENDER", "gpu")

    def frame(rid: str) -> np.ndarray:
        r = world.robots[rid]
        img, _ = render_scene(renderer, ws.build(rid), r.pose, mount_for(r.spec.kind), DomainParams(),
                              np.random.default_rng(0), ground_truth=False)  # fmt: skip
        return img

    ids = list(world.robots)
    frame(ids[0])
    after_switch = frame(ids[1])
    gpu._state["plants"].clear()
    gpu._state["progs"].clear()
    gpu._state["empty"].clear()
    assert np.array_equal(frame(ids[1]), after_switch)
