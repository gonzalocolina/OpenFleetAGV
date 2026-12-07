"""The onboard software can run against the simulator through the hardware bus."""

from openfleet.robot.hwlink import PREFIX
from openfleet.robot.process import RobotFleet
from openfleet.sim.runner import SimRunner
from openfleet.vda5050.bus import InProcessBus


def _remote(fleet=(("AMR-01", "pallet"),)):
    bus = InProcessBus()
    runner = SimRunner(
        lambda name, will: bus.client(name, will),
        fleet=list(fleet),
        seed=1,
        n_humans=0,
        n_forklifts=0,
        use_vision=False,
        publish_camera=False,
        onboard="remote",
    )
    robots = RobotFleet.connect(
        lambda name, will: bus.client(name, will),
        layout=runner.layout,
        fleet=list(fleet),
        seed=1,
        use_vision=False,
        publish_camera=False,
    )
    return runner, robots


def test_remote_command_moves_the_robot_on_the_next_step():
    runner, robots = _remote()
    hw = robots.hardware["AMR-01"]
    hw.set_cmd(0.5, 0.0)
    runner.step(0.05)
    runner.step(0.05)
    assert runner.world.robot_velocity("AMR-01")[0] > 0.04


def test_remote_agent_ticks_on_simulator_time_and_lift_answers():
    runner, robots = _remote()
    for _ in range(8):
        runner.step(0.05)
        robots.spin()
    agent = robots.agents["AMR-01"]
    assert agent.t > 0.0
    ok, _detail = robots.hardware["AMR-01"].lift()
    assert ok is False  # nothing is on the forks at the charger
    assert any(topic.startswith(f"{PREFIX}/AMR-01/sample") for topic in _retained(runner))


def _retained(runner) -> dict:
    return runner.hardware.bus.bus._retained


def test_drive_stops_a_stale_remote_command():
    runner, robots = _remote()
    robots.hardware["AMR-01"].set_cmd(0.5, 0.0)
    for _ in range(4):
        runner.step(0.05)
    assert runner.world.robot_velocity("AMR-01")[0] > 0.05
    # the onboard software stops answering: once its command is older than the timeout the drive brakes
    for _ in range(30):
        runner.step(0.05)
    assert runner.world.robot_velocity("AMR-01")[0] == 0.0
    assert runner.world.watchdog_steps > 0


def test_in_process_commands_have_no_watchdog():
    runner, _robots = _remote()
    runner.world.set_cmd("AMR-01", 0.5, 0.0)
    for _ in range(30):
        runner.step(0.05)
    assert runner.world.robot_velocity("AMR-01")[0] > 0.1


def test_lagging_onboard_software_skips_to_the_newest_sample():
    runner, robots = _remote()
    for _ in range(5):
        runner.step(0.05)
    robots.spin()
    hw = robots.hardware["AMR-01"]
    assert hw.applied_t == runner.world.t
    assert hw.skipped >= 4
