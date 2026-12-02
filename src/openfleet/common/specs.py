"""Robot type specifications shared by the simulator, dispatch and predictive models.

Two robot types make the fleet heterogeneous (as in real plants, and as VDA 5050
factsheets are meant to describe):

  * `pallet` — autonomous pallet AMR with forks (EUR pallets, floor level). The
    robot frame origin is the drive-axle centre, which is also the footprint
    centre; the forks occupy the front half of the footprint.
  * `cart`   — compact under-ride AMR that drives under kitting carts and lifts them.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RobotSpec:
    kind: str
    series_name: str
    length: float  # m, footprint along x (centred on the robot origin)
    width: float  # m
    height: float  # m (body)
    max_speed: float  # m/s, unloaded
    max_speed_loaded: float  # m/s
    max_yaw_rate: float  # rad/s
    max_accel: float  # m/s^2
    mass: float  # kg
    max_payload: float  # kg
    battery_voltage: float  # V nominal
    battery_capacity_ah: float  # Ah
    idle_power: float  # W (computers, sensors, safety PLC)
    drive_power_coef: float  # W per (m/s) at nominal mass (rolling resistance + losses)
    charger_power: float  # W
    camera_height: float  # m
    camera_x: float  # m, forward offset of the camera from the robot origin
    lidar_height: float  # m
    load_offset: float  # m, load centre ahead of the robot origin when carried

    @property
    def battery_wh(self) -> float:
        return self.battery_voltage * self.battery_capacity_ah


PALLET_AMR = RobotSpec(
    kind="pallet",
    series_name="OF-P1000",
    length=1.8,
    width=0.8,
    height=1.9,
    max_speed=1.2,
    max_speed_loaded=1.0,
    max_yaw_rate=0.9,
    max_accel=0.5,
    mass=450.0,
    max_payload=1000.0,
    battery_voltage=48.0,
    battery_capacity_ah=105.0,
    idle_power=90.0,
    drive_power_coef=380.0,
    charger_power=3000.0,
    camera_height=0.35,
    camera_x=0.0,
    lidar_height=0.2,
    load_offset=0.6,
)

CART_AMR = RobotSpec(
    kind="cart",
    series_name="OF-C300",
    length=1.1,
    width=0.5,
    height=0.35,
    max_speed=1.2,
    max_speed_loaded=1.0,
    max_yaw_rate=1.2,
    max_accel=0.6,
    mass=140.0,
    max_payload=300.0,
    battery_voltage=24.0,
    battery_capacity_ah=60.0,
    idle_power=45.0,
    drive_power_coef=140.0,
    charger_power=1000.0,
    camera_height=0.25,
    camera_x=0.5,
    lidar_height=0.15,
    load_offset=0.0,
)

SPECS: dict[str, RobotSpec] = {"pallet": PALLET_AMR, "cart": CART_AMR}

# Default demo fleet: (robot id, kind)
DEFAULT_FLEET: list[tuple[str, str]] = [
    ("AMR-01", "pallet"),
    ("AMR-02", "pallet"),
    ("AMR-03", "pallet"),
    ("AMR-04", "pallet"),
    ("CRT-01", "cart"),
    ("CRT-02", "cart"),
]

# Stations the default fleet boots on, in fleet order. Shared by the simulator and the
# onboard process so a robot's configured node is the pose the hardware reports.
DEFAULT_START: list[str] = ["CHG_1", "CHG_2", "CHG_3", "PARK_1", "PARK_2", "PARK_3"]

# Nominal handling times used by planners/dispatch estimates (seconds)
PICK_TIME = 25.0
DROP_TIME = 20.0
