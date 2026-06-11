"""Typed contracts for real-observation RAW restoration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class RawInput:
    path: Path
    data: np.ndarray
    exposure_s: float
    gain_e_per_dn: float
    window: tuple[int, int, int, int]
    orientation: str
    instrument: str
    bit_depth: int
    valid_mask: np.ndarray
    metadata: dict[str, Any]


@dataclass(frozen=True)
class RawRestorationResult:
    calibrated_raw: np.ndarray
    denoised_estimate: np.ndarray
    residual: np.ndarray
    valid_mask: np.ndarray
    quality_report: dict[str, float | str]
    provenance: dict[str, Any]

