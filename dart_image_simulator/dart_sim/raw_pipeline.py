"""Capability-gated DART/DRACO RAW loading and conservative restoration."""

from __future__ import annotations

import math
from pathlib import Path
from collections.abc import Mapping
from typing import Any

import numpy as np
from astropy.io import fits
from PIL import Image
from scipy.ndimage import gaussian_filter, median_filter

from .errors import DartSimError
from .models import TaskCapabilities
from .raw_models import RawInput, RawRestorationResult


def _raw_error(message: str, *, context: dict[str, Any] | None = None) -> DartSimError:
    return DartSimError(
        code="RAW-E002",
        message_zh=message,
        context=context,
        suggestion_zh="请提供权威 RAW/FITS 或带完整 DN 映射侧车信息的无损 PNG。",
    )


def _require_real_raw(capabilities: TaskCapabilities) -> None:
    if not capabilities.real_raw:
        raise DartSimError(
            code="RAW-E001",
            message_zh="当前任务未声明真实 RAW 处理能力",
            suggestion_zh="选择 DART 任务配置，或在任务能力中显式启用 real_raw。",
        )


def _window_from_header(header, width: int, height: int) -> tuple[int, int, int, int]:
    keys = ("WINDOWX", "WINDOWY", "WINDOWW", "WINDOWH")
    if all(header.get(key) is not None for key in keys):
        window = tuple(int(header[key]) for key in keys)
    elif bool(header.get("FULLFRAM", False)):
        window = (0, 0, width, height)
    else:
        raise _raw_error("FITS 缺少窗口信息或全幅声明")
    x, y, w, h = window
    if min(x, y) < 0 or w <= 0 or h <= 0 or x + w > width or y + h > height:
        raise _raw_error("RAW 窗口超出图像边界", context={"window": window})
    return window


def resolve_authoritative_raw_path(path: str | Path) -> Path:
    """Prefer the sibling PDS FITS product when a browse PNG is supplied."""

    source = Path(path)
    if source.suffix.lower() == ".png":
        scientific_fits = source.with_suffix(".fits")
        if scientific_fits.is_file():
            return scientific_fits
    return source


def _validate_common(
    *,
    data: np.ndarray,
    exposure_s: Any,
    gain_e_per_dn: Any,
    window: Any,
    orientation: Any,
    instrument: Any,
    bit_depth: Any,
    path: Path,
    metadata: dict[str, Any],
) -> RawInput:
    array = np.asarray(data)
    if array.ndim != 2:
        raise _raw_error("RAW 输入必须是二维单通道图像")
    try:
        exposure = float(exposure_s)
        gain = float(gain_e_per_dn)
        depth = int(bit_depth)
        parsed_window = tuple(int(value) for value in window)
    except (TypeError, ValueError) as error:
        raise _raw_error("RAW 元数据中的数值字段无效") from error
    if not math.isfinite(exposure) or exposure <= 0:
        raise _raw_error("RAW 曝光时间必须为正数")
    if not math.isfinite(gain) or gain <= 0:
        raise _raw_error("RAW 增益必须为正数")
    if depth not in {8, 10, 12, 14, 16, 32}:
        raise _raw_error("RAW 位深不受支持", context={"bit_depth": depth})
    if len(parsed_window) != 4:
        raise _raw_error("RAW 窗口必须为 x, y, width, height")
    orientation_text = str(orientation or "").strip()
    if not orientation_text:
        raise _raw_error("RAW 缺少方向信息")
    instrument_text = str(instrument or "").strip()
    if "DRACO" not in instrument_text.upper():
        raise _raw_error("输入未识别为 DART/DRACO 数据")
    valid_mask = np.isfinite(array)
    return RawInput(
        path=path.resolve(),
        data=np.asarray(array, dtype=np.float32),
        exposure_s=exposure,
        gain_e_per_dn=gain,
        window=parsed_window,
        orientation=orientation_text,
        instrument=instrument_text,
        bit_depth=depth,
        valid_mask=valid_mask,
        metadata=metadata,
    )


def load_raw_input(
    path: str | Path,
    *,
    capabilities: TaskCapabilities,
    png_metadata: Mapping[str, Any] | None = None,
    fits_metadata: Mapping[str, Any] | None = None,
) -> RawInput:
    """Load an authoritative FITS or task-declared lossless PNG RAW product."""

    _require_real_raw(capabilities)
    source = Path(path)
    suffix = source.suffix.lower()
    if suffix in {".fits", ".fit", ".fts"}:
        with fits.open(source, memmap=False) as hdus:
            data = np.asarray(hdus[0].data)
            header = hdus[0].header.copy()
        metadata = {**dict(header), **dict(fits_metadata or {})}
        integer_dn = data.dtype.kind in {"u", "i"}
        mapped_float_dn = (
            data.dtype.kind == "f"
            and str(metadata.get("product_role", "")).lower() == "raw_dn"
            and str(header.get("CALIB", "")).strip().upper() == "OFF"
            and np.all(np.isfinite(data))
            and np.allclose(data, np.rint(data), atol=1e-6)
        )
        if not integer_dn and not mapped_float_dn:
            raise _raw_error(
                "FITS RAW 必须是整数 DN，或带有明确标定映射的未标定 DN 容器"
            )
        height, width = data.shape
        return _validate_common(
            data=data,
            exposure_s=metadata.get("exposure_s", header.get("EXPTIME")),
            gain_e_per_dn=metadata.get("gain_e_per_dn", header.get("GAIN")),
            window=_window_from_header(header, width, height),
            orientation=metadata.get("orientation", header.get("ORIENT")),
            instrument=metadata.get("instrument", header.get("INSTRUME")),
            bit_depth=metadata.get("bit_depth", data.dtype.itemsize * 8),
            path=source,
            metadata=metadata,
        )
    if suffix != ".png":
        raise _raw_error("仅支持 DART FITS 或带侧车信息的无损 PNG")
    metadata = dict(png_metadata or {})
    required = {
        "product_role",
        "bit_depth",
        "dn_scale",
        "exposure_s",
        "window",
        "orientation",
        "instrument",
        "gain_e_per_dn",
    }
    missing = sorted(required - metadata.keys())
    if missing:
        raise _raw_error("PNG 缺少 RAW 侧车元数据", context={"missing": missing})
    if metadata["product_role"] != "raw_dn":
        raise _raw_error("预览或拉伸图像不能作为 RAW 科学输入")
    if float(metadata["dn_scale"]) <= 0:
        raise _raw_error("PNG DN 映射比例必须为正数")
    data = np.asarray(Image.open(source), dtype=np.float64) * float(
        metadata["dn_scale"]
    )
    return _validate_common(
        data=data,
        exposure_s=metadata["exposure_s"],
        gain_e_per_dn=metadata["gain_e_per_dn"],
        window=metadata["window"],
        orientation=metadata["orientation"],
        instrument=metadata["instrument"],
        bit_depth=metadata["bit_depth"],
        path=source,
        metadata=metadata,
    )


_PRESETS = {
    "conservative": {"background_sigma": 0.8, "detail_threshold": 3.0},
    "standard": {"background_sigma": 1.3, "detail_threshold": 4.0},
    "strong": {"background_sigma": 2.0, "detail_threshold": 5.0},
}


def _robust_sigma(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return float("nan")
    median = np.median(finite)
    return float(1.4826 * np.median(np.abs(finite - median)))


def calibrate_raw(
    source: np.ndarray,
    *,
    exposure_s: float,
    bias: np.ndarray | float | None = None,
    dark_per_s: np.ndarray | float | None = None,
    flat: np.ndarray | float | None = None,
    bad_pixel_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply detector calibration without mutating the input array."""

    data = np.array(source, dtype=np.float64, copy=True)
    if data.ndim != 2:
        raise ValueError("RAW calibration input must be a two-dimensional image")
    if not math.isfinite(exposure_s) or exposure_s <= 0:
        raise ValueError("exposure_s must be a positive finite number")

    calibrated = data
    if bias is not None:
        calibrated = calibrated - np.asarray(bias, dtype=np.float64)
    if dark_per_s is not None:
        calibrated = (
            calibrated
            - np.asarray(dark_per_s, dtype=np.float64) * float(exposure_s)
        )

    valid = np.isfinite(calibrated)
    if flat is not None:
        flat_array = np.asarray(flat, dtype=np.float64)
        valid &= np.isfinite(flat_array) & (flat_array > 0)
        calibrated = np.divide(
            calibrated,
            flat_array,
            out=np.full_like(calibrated, np.nan),
            where=np.isfinite(flat_array) & (flat_array > 0),
        )
    if bad_pixel_mask is not None:
        bad = np.asarray(bad_pixel_mask, dtype=bool)
        if bad.shape != calibrated.shape:
            raise ValueError("bad_pixel_mask shape must match the RAW image")
        valid &= ~bad
    valid &= np.isfinite(calibrated)

    if not np.any(valid):
        raise ValueError("RAW calibration has no valid pixels")
    fill_value = float(np.median(calibrated[valid]))
    filled = np.where(valid, calibrated, fill_value)
    local_median = median_filter(filled, size=3, mode="nearest")
    filled[~valid] = local_median[~valid]
    return filled.astype(np.float32), valid


def process_real_raw(
    raw: RawInput,
    *,
    preset: str = "standard",
) -> RawRestorationResult:
    """Return a star-preserving estimate; no truth image is implied."""

    if preset not in _PRESETS:
        raise ValueError(f"unsupported RAW preset: {preset!r}")
    parameters = _PRESETS[preset]
    data = np.asarray(raw.data, dtype=np.float64)
    valid = np.asarray(raw.valid_mask, dtype=bool)

    calibrated = data.copy()
    column_offsets = np.zeros((2, data.shape[1]), dtype=np.float64)
    split = data.shape[0] // 2
    half_slices = (slice(0, split), slice(split, data.shape[0]))
    for index, rows in enumerate(half_slices):
        half = np.where(valid[rows], data[rows], np.nan)
        half_median = np.nanmedian(half)
        offsets = np.nanmedian(half, axis=0) - half_median
        offsets = np.where(np.isfinite(offsets), offsets, 0.0)
        column_offsets[index] = offsets
        calibrated[rows] -= offsets[np.newaxis, :]
    row_source = np.where(valid, calibrated, np.nan)
    row_offsets = np.nanmedian(row_source, axis=1) - np.nanmedian(row_source)
    row_offsets = np.where(np.isfinite(row_offsets), row_offsets, 0.0)
    calibrated = calibrated - row_offsets[:, np.newaxis]

    baseline = median_filter(calibrated, size=3, mode="nearest")
    noise = _robust_sigma(calibrated - baseline)
    smooth = gaussian_filter(
        calibrated,
        sigma=parameters["background_sigma"],
        mode="nearest",
    )
    detail = calibrated - smooth
    preserve = detail > parameters["detail_threshold"] * max(noise, 1e-6)
    denoised = np.where(preserve, calibrated, smooth)
    calibrated = calibrated.astype(np.float32)
    denoised = denoised.astype(np.float32)
    residual = (calibrated - denoised).astype(np.float32)
    quality = {
        "preset": preset,
        "input_robust_noise_dn": _robust_sigma(data[valid]),
        "calibrated_robust_noise_dn": _robust_sigma(calibrated[valid]),
        "estimate_robust_noise_dn": _robust_sigma(denoised[valid]),
        "column_offset_rms_dn": float(np.std(column_offsets)),
        "row_offset_rms_dn": float(np.std(row_offsets)),
        "preserved_pixel_fraction": float(np.mean(preserve[valid])),
    }
    provenance = {
        "product_role": "estimate",
        "truth_available": False,
        "source_role": "real_observation",
        "source_path": str(raw.path),
        "preset": preset,
        "parameters": parameters,
    }
    return RawRestorationResult(
        calibrated_raw=calibrated,
        denoised_estimate=denoised,
        residual=residual,
        valid_mask=valid,
        quality_report=quality,
        provenance=provenance,
    )
