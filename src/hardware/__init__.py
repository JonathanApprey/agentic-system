"""Hardware integration module."""

from .interface import (
    HardwareInterface,
    SensorReading,
    ActuatorCommand,
    HardwareStatus,
)

__all__ = [
    "HardwareInterface",
    "SensorReading",
    "ActuatorCommand",
    "HardwareStatus",
]
