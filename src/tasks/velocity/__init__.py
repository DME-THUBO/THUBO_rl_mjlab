"""THUBO walking velocity-tracking tasks."""

from .config import THUBO_FLAT_VELOCITY, THUBO_ROUGH_VELOCITY
from .hzw import (
    THUBO_HZW_VELOCITY,
    THUBO_HZW_VX_0P3_WOIMU,
)

__all__ = [
    "THUBO_FLAT_VELOCITY",
    "THUBO_ROUGH_VELOCITY",
    "THUBO_HZW_VELOCITY",
    "THUBO_HZW_VX_0P3_WOIMU",
]
