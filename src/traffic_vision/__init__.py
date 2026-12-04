"""Traffic & Safety Object Detection package."""

from traffic_vision.classes import ClassMapping
from traffic_vision.config import AppConfig, ConfigError, load_config
from traffic_vision.serialization import (
    BatchInferenceResult,
    BoundingBox,
    Detection,
    ImageInferenceResult,
    VideoInferenceResult,
)

__all__ = [
    "AppConfig",
    "BatchInferenceResult",
    "BoundingBox",
    "ClassMapping",
    "ConfigError",
    "Detection",
    "ImageInferenceResult",
    "VideoInferenceResult",
    "load_config",
]
