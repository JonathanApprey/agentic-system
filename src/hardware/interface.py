"""
Hardware Interface Module.

Provides abstract base classes for sensor reading and actuator control,
with rate limiting and safety interlocks for hardware commands.
"""

from __future__ import annotations

import asyncio
import uuid
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable

import structlog

from src.config import get_settings

logger = structlog.get_logger(__name__)


class HardwareStatus(str, Enum):
    """Hardware component status."""
    UNKNOWN = "unknown"
    INITIALIZING = "initializing"
    READY = "ready"
    BUSY = "busy"
    ERROR = "error"
    OFFLINE = "offline"
    MAINTENANCE = "maintenance"


class SensorType(str, Enum):
    """Types of sensors."""
    TEMPERATURE = "temperature"
    PRESSURE = "pressure"
    HUMIDITY = "humidity"
    POSITION = "position"
    VELOCITY = "velocity"
    FORCE = "force"
    CURRENT = "current"
    VOLTAGE = "voltage"
    FLOW_RATE = "flow_rate"
    LEVEL = "level"
    PROXIMITY = "proximity"
    VISION = "vision"
    CUSTOM = "custom"


class ActuatorType(str, Enum):
    """Types of actuators."""
    MOTOR = "motor"
    VALVE = "valve"
    RELAY = "relay"
    SERVO = "servo"
    PUMP = "pump"
    HEATER = "heater"
    CONVEYOR = "conveyor"
    GRIPPER = "gripper"
    CUSTOM = "custom"


@dataclass
class SensorReading:
    """Data from a sensor reading."""
    sensor_id: str
    sensor_type: SensorType
    value: float | dict[str, Any]
    unit: str
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    quality: float = 1.0  # 0-1 quality indicator
    metadata: dict[str, Any] = field(default_factory=dict)
    
    def is_valid(self) -> bool:
        """Check if reading is valid."""
        return self.quality >= 0.5


@dataclass
class ActuatorCommand:
    """Command for an actuator."""
    actuator_id: str
    actuator_type: ActuatorType
    command: str
    parameters: dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    priority: int = 0  # Higher = more urgent
    requires_confirmation: bool = False
    timeout_seconds: float = 30.0


@dataclass
class ActuatorResponse:
    """Response from actuator command execution."""
    command_id: str
    actuator_id: str
    success: bool
    result: Any = None
    error: str | None = None
    execution_time_ms: float = 0.0
    confirmed: bool = False


class RateLimiter:
    """Rate limiter for hardware commands."""
    
    def __init__(
        self,
        max_calls: int = 10,
        window_seconds: float = 1.0,
    ) -> None:
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self._calls: list[datetime] = []
        self._lock = asyncio.Lock()
    
    async def acquire(self) -> bool:
        """Try to acquire a slot for a command."""
        async with self._lock:
            now = datetime.now(timezone.utc)
            cutoff = now.timestamp() - self.window_seconds
            
            # Remove old calls
            self._calls = [
                t for t in self._calls
                if t.timestamp() > cutoff
            ]
            
            if len(self._calls) >= self.max_calls:
                return False
            
            self._calls.append(now)
            return True
    
    async def wait_for_slot(self, timeout: float = 5.0) -> bool:
        """Wait for a rate limit slot to become available."""
        start = datetime.now(timezone.utc)
        while (datetime.now(timezone.utc) - start).total_seconds() < timeout:
            if await self.acquire():
                return True
            await asyncio.sleep(0.1)
        return False


class HardwareInterface(ABC):
    """
    Abstract base class for hardware interfaces.
    
    Provides a common interface for reading sensors and controlling
    actuators with built-in safety features and rate limiting.
    """
    
    def __init__(
        self,
        name: str,
        rate_limit_calls: int = 100,
        rate_limit_window: float = 1.0,
    ) -> None:
        self.name = name
        self.status = HardwareStatus.UNKNOWN
        self._rate_limiter = RateLimiter(rate_limit_calls, rate_limit_window)
        self._sensors: dict[str, dict[str, Any]] = {}
        self._actuators: dict[str, dict[str, Any]] = {}
        self._safety_interlocks: list[Callable[[], bool]] = []
        self._command_history: list[ActuatorCommand] = []
        self._initialized = False
        
        settings = get_settings()
        self._enabled = settings.enable_hardware_integration
    
    def register_sensor(
        self,
        sensor_id: str,
        sensor_type: SensorType,
        **metadata: Any
    ) -> None:
        """Register a sensor with this interface."""
        self._sensors[sensor_id] = {
            "type": sensor_type,
            "metadata": metadata,
            "last_reading": None,
        }
        logger.info("Sensor registered", sensor_id=sensor_id, type=sensor_type.value)
    
    def register_actuator(
        self,
        actuator_id: str,
        actuator_type: ActuatorType,
        requires_confirmation: bool = False,
        **metadata: Any
    ) -> None:
        """Register an actuator with this interface."""
        self._actuators[actuator_id] = {
            "type": actuator_type,
            "requires_confirmation": requires_confirmation,
            "metadata": metadata,
            "status": HardwareStatus.UNKNOWN,
        }
        logger.info("Actuator registered", actuator_id=actuator_id, type=actuator_type.value)
    
    def add_safety_interlock(self, check: Callable[[], bool]) -> None:
        """
        Add a safety interlock check.
        
        The check function should return True if it's safe to proceed,
        False if operations should be blocked.
        """
        self._safety_interlocks.append(check)
    
    def _check_safety_interlocks(self) -> tuple[bool, str | None]:
        """Run all safety interlock checks."""
        for i, check in enumerate(self._safety_interlocks):
            try:
                if not check():
                    return False, f"Safety interlock {i} triggered"
            except Exception as e:
                return False, f"Safety interlock {i} error: {e}"
        return True, None
    
    async def initialize(self) -> bool:
        """
        Initialize the hardware interface.
        
        Returns:
            True if initialization successful.
        """
        if not self._enabled:
            logger.warning("Hardware integration disabled")
            return False
        
        self.status = HardwareStatus.INITIALIZING
        
        try:
            success = await self._do_initialize()
            if success:
                self.status = HardwareStatus.READY
                self._initialized = True
                logger.info("Hardware interface initialized", name=self.name)
            else:
                self.status = HardwareStatus.ERROR
            return success
        except Exception as e:
            logger.error("Hardware initialization failed", name=self.name, error=str(e))
            self.status = HardwareStatus.ERROR
            return False
    
    async def read_sensor(self, sensor_id: str) -> SensorReading | None:
        """
        Read data from a sensor.
        
        Args:
            sensor_id: ID of the sensor to read.
            
        Returns:
            SensorReading or None if failed.
        """
        if not self._initialized:
            logger.warning("Hardware not initialized")
            return None
        
        if sensor_id not in self._sensors:
            logger.warning("Unknown sensor", sensor_id=sensor_id)
            return None
        
        # Check rate limit
        if not await self._rate_limiter.acquire():
            logger.warning("Sensor read rate limited", sensor_id=sensor_id)
            return None
        
        try:
            reading = await self._do_read_sensor(sensor_id)
            if reading:
                self._sensors[sensor_id]["last_reading"] = reading
            return reading
        except Exception as e:
            logger.error("Sensor read failed", sensor_id=sensor_id, error=str(e))
            return SensorReading(
                sensor_id=sensor_id,
                sensor_type=self._sensors[sensor_id]["type"],
                value=0,
                unit="",
                quality=0,
                metadata={"error": str(e)},
            )
    
    async def send_command(
        self,
        command: ActuatorCommand,
        wait_for_completion: bool = True,
    ) -> ActuatorResponse:
        """
        Send a command to an actuator.
        
        Args:
            command: The command to send.
            wait_for_completion: Whether to wait for command completion.
            
        Returns:
            ActuatorResponse with result.
        """
        command_id = str(uuid.uuid4())[:8]
        
        if not self._initialized:
            return ActuatorResponse(
                command_id=command_id,
                actuator_id=command.actuator_id,
                success=False,
                error="Hardware not initialized",
            )
        
        if command.actuator_id not in self._actuators:
            return ActuatorResponse(
                command_id=command_id,
                actuator_id=command.actuator_id,
                success=False,
                error=f"Unknown actuator: {command.actuator_id}",
            )
        
        # Check safety interlocks
        safe, interlock_error = self._check_safety_interlocks()
        if not safe:
            logger.warning("Command blocked by safety interlock", error=interlock_error)
            return ActuatorResponse(
                command_id=command_id,
                actuator_id=command.actuator_id,
                success=False,
                error=interlock_error,
            )
        
        # Check rate limit
        if not await self._rate_limiter.wait_for_slot(timeout=command.timeout_seconds / 2):
            return ActuatorResponse(
                command_id=command_id,
                actuator_id=command.actuator_id,
                success=False,
                error="Rate limit exceeded",
            )
        
        # Log command
        self._command_history.append(command)
        if len(self._command_history) > 1000:
            self._command_history = self._command_history[-500:]
        
        logger.info(
            "Sending actuator command",
            command_id=command_id,
            actuator_id=command.actuator_id,
            command=command.command,
        )
        
        try:
            start_time = datetime.now(timezone.utc)
            
            response = await asyncio.wait_for(
                self._do_send_command(command),
                timeout=command.timeout_seconds,
            )
            
            response.command_id = command_id
            response.execution_time_ms = (
                datetime.now(timezone.utc) - start_time
            ).total_seconds() * 1000
            
            return response
            
        except asyncio.TimeoutError:
            return ActuatorResponse(
                command_id=command_id,
                actuator_id=command.actuator_id,
                success=False,
                error=f"Command timed out after {command.timeout_seconds}s",
            )
        except Exception as e:
            logger.error(
                "Actuator command failed",
                actuator_id=command.actuator_id,
                error=str(e),
            )
            return ActuatorResponse(
                command_id=command_id,
                actuator_id=command.actuator_id,
                success=False,
                error=str(e),
            )
    
    async def emergency_stop(self) -> bool:
        """
        Execute emergency stop on all actuators.
        
        Returns:
            True if all actuators stopped successfully.
        """
        logger.critical("EMERGENCY STOP TRIGGERED", interface=self.name)
        
        self.status = HardwareStatus.ERROR
        success = await self._do_emergency_stop()
        
        return success
    
    def get_status(self) -> dict[str, Any]:
        """Get current status of the hardware interface."""
        return {
            "name": self.name,
            "status": self.status.value,
            "initialized": self._initialized,
            "sensors": {
                sid: {
                    "type": s["type"].value,
                    "last_reading": s["last_reading"].timestamp.isoformat() if s["last_reading"] else None,
                }
                for sid, s in self._sensors.items()
            },
            "actuators": {
                aid: {
                    "type": a["type"].value,
                    "status": a["status"].value,
                }
                for aid, a in self._actuators.items()
            },
            "command_count": len(self._command_history),
        }
    
    # ==========================================================================
    # Abstract methods to be implemented by subclasses
    # ==========================================================================
    
    @abstractmethod
    async def _do_initialize(self) -> bool:
        """Perform actual hardware initialization."""
        pass
    
    @abstractmethod
    async def _do_read_sensor(self, sensor_id: str) -> SensorReading | None:
        """Perform actual sensor reading."""
        pass
    
    @abstractmethod
    async def _do_send_command(self, command: ActuatorCommand) -> ActuatorResponse:
        """Perform actual command sending."""
        pass
    
    @abstractmethod
    async def _do_emergency_stop(self) -> bool:
        """Perform actual emergency stop."""
        pass


class MockHardwareInterface(HardwareInterface):
    """
    Mock hardware interface for testing and development.
    
    Simulates sensor readings and actuator responses.
    """
    
    def __init__(self, name: str = "mock_hardware") -> None:
        super().__init__(name)
        self._sensor_values: dict[str, float] = {}
    
    async def _do_initialize(self) -> bool:
        """Initialize mock hardware."""
        await asyncio.sleep(0.1)  # Simulate initialization delay
        return True
    
    async def _do_read_sensor(self, sensor_id: str) -> SensorReading | None:
        """Generate mock sensor reading."""
        import random
        
        sensor_info = self._sensors.get(sensor_id)
        if not sensor_info:
            return None
        
        sensor_type = sensor_info["type"]
        
        # Generate realistic values based on sensor type
        value_ranges = {
            SensorType.TEMPERATURE: (15.0, 35.0, "°C"),
            SensorType.PRESSURE: (950.0, 1050.0, "hPa"),
            SensorType.HUMIDITY: (30.0, 70.0, "%"),
            SensorType.POSITION: (0.0, 100.0, "mm"),
            SensorType.VELOCITY: (0.0, 10.0, "m/s"),
            SensorType.CURRENT: (0.0, 5.0, "A"),
            SensorType.VOLTAGE: (0.0, 24.0, "V"),
        }
        
        if sensor_type in value_ranges:
            min_val, max_val, unit = value_ranges[sensor_type]
            value = random.uniform(min_val, max_val)
        else:
            value = random.random() * 100
            unit = "units"
        
        return SensorReading(
            sensor_id=sensor_id,
            sensor_type=sensor_type,
            value=round(value, 2),
            unit=unit,
            quality=random.uniform(0.9, 1.0),
        )
    
    async def _do_send_command(self, command: ActuatorCommand) -> ActuatorResponse:
        """Execute mock actuator command."""
        await asyncio.sleep(0.1)  # Simulate execution time
        
        return ActuatorResponse(
            command_id="",  # Will be set by caller
            actuator_id=command.actuator_id,
            success=True,
            result={"executed": command.command, "params": command.parameters},
            confirmed=True,
        )
    
    async def _do_emergency_stop(self) -> bool:
        """Execute mock emergency stop."""
        logger.warning("Mock emergency stop executed")
        return True
