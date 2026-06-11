"""Typed scientific products emitted by the detector chain."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class DetectorProducts:
    scene_float: np.ndarray
    detector_float: np.ndarray
    raw_dn: np.ndarray

