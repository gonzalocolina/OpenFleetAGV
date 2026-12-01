"""Predictive layer: synthetic robot health telemetry, battery and failure prediction."""

from openfleet.predict.health_sim import COMPONENTS, Fault, RobotHealthModel
from openfleet.predict.models import charge_recommended, energy_for_mission
from openfleet.predict.monitor import ALARM_RISK, HealthMonitor

__all__ = [
    "ALARM_RISK",
    "COMPONENTS",
    "Fault",
    "HealthMonitor",
    "RobotHealthModel",
    "charge_recommended",
    "energy_for_mission",
]
