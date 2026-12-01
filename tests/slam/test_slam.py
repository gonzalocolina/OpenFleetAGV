import numpy as np

from openfleet.robot.slam.mapping_run import run_mapping


def test_short_mapping_session():
    run = run_mapping(seed=3, n_humans=4, n_forklifts=1, max_time=25.0)
    estimate = run.slam.trajectory()
    error = np.hypot(*(estimate[:, :2] - run.truth[:, :2]).T)
    assert len(run.slam.keyframes) > 20
    assert error.max() < 0.08
    grid = run.slam.render_map(0.05)
    assert grid.occupied.sum() > 500 and grid.free.sum() > 20000
