"""Public configuration API for the standalone DART image simulator."""

from .config import load_config
from .paths import ConfigSource
from .scene import prepare_config
from .simulator import Simulator
from .services import ServiceResult
from .models import (
    CameraConfig,
    DetectorConfig,
    ExposureConfig,
    ObservabilityConfig,
    OpticsConfig,
    PSFConfig,
    SimulationConfig,
    SpiceConfig,
    TaskCapabilities,
    TargetConfig,
    TimelineConfig,
)

__all__ = [
    "CameraConfig",
    "ConfigSource",
    "DetectorConfig",
    "ExposureConfig",
    "ObservabilityConfig",
    "OpticsConfig",
    "PSFConfig",
    "SimulationConfig",
    "SpiceConfig",
    "TaskCapabilities",
    "TargetConfig",
    "TimelineConfig",
    "load_config",
    "prepare_config",
    "Simulator",
    "ServiceResult",
]

__version__ = "0.1.0"
