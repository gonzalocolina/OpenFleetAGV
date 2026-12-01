import numpy as np
import yaml

from openfleet.robot.slam.map_io import FREE, OCCUPIED, UNKNOWN, GridMap, load_map, map_to_png, save_map


def test_round_trip(tmp_path):
    rng = np.random.default_rng(0)
    data = rng.choice(np.array([FREE, OCCUPIED, UNKNOWN], np.int8), size=(37, 53))
    grid = GridMap(data, 0.05, (-1.25, 2.5))
    pgm, meta = save_map(grid, tmp_path / "hall.yaml")
    assert pgm.read_bytes().startswith(b"P5")
    info = yaml.safe_load(meta.read_text())
    assert info["image"] == "hall.pgm"
    assert info["origin"] == [-1.25, 2.5, 0.0]

    loaded = load_map(tmp_path / "hall")
    np.testing.assert_array_equal(loaded.data, data)
    assert loaded.resolution == 0.05
    assert loaded.origin == (-1.25, 2.5)


def test_image_is_stored_north_up(tmp_path):
    data = np.full((4, 3), FREE, np.int8)
    data[0, 0] = OCCUPIED  # south-west cell
    pgm, _ = save_map(GridMap(data, 1.0), tmp_path / "m")
    pixels = pgm.read_bytes()[-12:]
    assert pixels[9] == 0  # first pixel of the last image row
    assert GridMap(data, 1.0).cell_to_world(0, 0).tolist() == [0.5, 0.5]
    assert map_to_png(GridMap(data, 1.0), tmp_path / "m.png", [(np.array([[0, 0], [2, 2]]), (255, 0, 0))])
