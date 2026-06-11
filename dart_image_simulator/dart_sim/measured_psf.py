"""Measured PSF loading, resampling, interpolation, and rendering."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from collections.abc import Sequence

import numpy as np
from astropy.io import fits
from PIL import Image
from scipy.ndimage import shift, zoom


@dataclass(frozen=True)
class MeasuredPSF:
    kernel: np.ndarray
    origin_xy: tuple[float, float]
    source_path: Path | None = None
    source_pixel_scale: float = 1.0
    target_pixel_scale: float = 1.0
    interpolation: str = "linear"
    negative_policy: str = "clip"


def _read_kernel(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        data = np.load(path, allow_pickle=False)
    elif suffix in {".fits", ".fit", ".fts"}:
        data = fits.getdata(path)
    elif suffix in {".png", ".tif", ".tiff"}:
        data = np.asarray(Image.open(path))
    else:
        raise ValueError(f"unsupported measured PSF format: {suffix}")
    array = np.asarray(data, dtype=np.float64)
    if array.ndim != 2 or min(array.shape) < 1:
        raise ValueError("measured PSF kernel must be a non-empty 2-D array")
    if not np.isfinite(array).all():
        raise ValueError("measured PSF kernel must contain only finite values")
    return array


def _normalize(kernel: np.ndarray) -> np.ndarray:
    total = float(kernel.sum())
    if total <= 0:
        raise ValueError("measured PSF kernel must have positive total flux")
    return np.asarray(kernel / total, dtype=np.float64)


def load_measured_psf(
    path: str | Path,
    *,
    origin_xy: tuple[float, float] | None = None,
    source_pixel_scale: float = 1.0,
    target_pixel_scale: float = 1.0,
    interpolation: str = "linear",
    negative_policy: str = "clip",
) -> MeasuredPSF:
    """Load and normalize a measured kernel with an explicit reference origin."""

    source = Path(path)
    kernel = _read_kernel(source)
    if negative_policy not in {"clip", "error"}:
        raise ValueError("negative_policy must be 'clip' or 'error'")
    if np.any(kernel < 0):
        if negative_policy == "error":
            raise ValueError("measured PSF kernel contains negative values")
        kernel = np.clip(kernel, 0, None)
    if not math.isfinite(source_pixel_scale) or source_pixel_scale <= 0:
        raise ValueError("source_pixel_scale must be positive and finite")
    if not math.isfinite(target_pixel_scale) or target_pixel_scale <= 0:
        raise ValueError("target_pixel_scale must be positive and finite")
    if interpolation not in {"nearest", "linear", "cubic"}:
        raise ValueError("unsupported measured PSF interpolation")

    origin = (
        tuple(map(float, origin_xy))
        if origin_xy is not None
        else ((kernel.shape[1] - 1) / 2.0, (kernel.shape[0] - 1) / 2.0)
    )
    scale = source_pixel_scale / target_pixel_scale
    if not math.isclose(scale, 1.0):
        order = {"nearest": 0, "linear": 1, "cubic": 3}[interpolation]
        kernel = zoom(kernel, scale, order=order, mode="nearest", prefilter=order > 1)
        kernel = np.clip(kernel, 0, None)
        origin = (origin[0] * scale, origin[1] * scale)
    return MeasuredPSF(
        kernel=_normalize(kernel),
        origin_xy=origin,
        source_path=source.resolve(),
        source_pixel_scale=float(source_pixel_scale),
        target_pixel_scale=float(target_pixel_scale),
        interpolation=interpolation,
        negative_policy=negative_policy,
    )


def interpolate_measured_psfs(
    models: Sequence[MeasuredPSF],
    weights: Sequence[float],
) -> MeasuredPSF:
    """Linearly interpolate compatible measured PSFs."""

    if not models or len(models) != len(weights):
        raise ValueError("models and weights must have the same nonzero length")
    shape = models[0].kernel.shape
    if any(model.kernel.shape != shape for model in models):
        raise ValueError("measured PSF interpolation requires matching shapes")
    values = np.asarray(weights, dtype=float)
    if not np.isfinite(values).all() or np.any(values < 0) or values.sum() <= 0:
        raise ValueError("interpolation weights must be finite and non-negative")
    values /= values.sum()
    kernel = sum(
        weight * model.kernel for model, weight in zip(models, values)
    )
    origin = (
        float(sum(weight * model.origin_xy[0] for model, weight in zip(models, values))),
        float(sum(weight * model.origin_xy[1] for model, weight in zip(models, values))),
    )
    return MeasuredPSF(_normalize(np.clip(kernel, 0, None)), origin)


def render_measured_psf(
    shape: tuple[int, int],
    center_xy: tuple[float, float],
    total_flux: float,
    model: MeasuredPSF,
) -> np.ndarray:
    """Place a measured kernel so its declared origin maps to ``center_xy``."""

    if not math.isfinite(total_flux) or total_flux < 0:
        raise ValueError("total flux must be non-negative and finite")
    frame = np.zeros(shape, dtype=np.float64)
    top_left_x = math.floor(float(center_xy[0]) - model.origin_xy[0])
    top_left_y = math.floor(float(center_xy[1]) - model.origin_xy[1])
    source_x0 = max(0, -top_left_x)
    source_y0 = max(0, -top_left_y)
    source_x1 = min(model.kernel.shape[1], shape[1] - top_left_x)
    source_y1 = min(model.kernel.shape[0], shape[0] - top_left_y)
    if source_x1 > source_x0 and source_y1 > source_y0:
        frame[
            top_left_y + source_y0 : top_left_y + source_y1,
            top_left_x + source_x0 : top_left_x + source_x1,
        ] = model.kernel[source_y0:source_y1, source_x0:source_x1]
    fraction_x = float(center_xy[0]) - model.origin_xy[0] - top_left_x
    fraction_y = float(center_xy[1]) - model.origin_xy[1] - top_left_y
    if fraction_x or fraction_y:
        frame = shift(
            frame,
            (fraction_y, fraction_x),
            order=1,
            mode="constant",
            prefilter=False,
        )
    total = frame.sum()
    return (
        np.zeros(shape, dtype=np.float64)
        if total <= 0
        else frame * (float(total_flux) / total)
    )
