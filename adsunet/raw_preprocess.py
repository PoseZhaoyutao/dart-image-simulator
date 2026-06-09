from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy import ndimage as ndi

from draco_calibrate_terminal import RAW_BAD_DN, RAW_SAT_DN
from calib.select_process_raw_cal_pairs import detect_target, fill_bad_pixels, simple_raw_to_detection


def finite_float(value: object, default: float = float("nan")) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if np.isfinite(out) else default


def cal_path_for_raw(raw_path: str | Path) -> Path:
    raw = Path(raw_path)
    return raw.parent.parent.parent.parent.parent / "data_dracocal" / "terminal" / "2022" / "269" / raw.name.replace("_raw.fits", "_iof.fits")


def terminal_cal_path_for_raw(raw_path: str | Path) -> Path:
    raw = Path(raw_path)
    return Path(str(raw).replace(r"data_dracoraw", r"data_dracocal")).with_name(
        raw.name.replace("_raw.fits", "_iof.fits")
    )


def crop_with_origin(
    image: np.ndarray,
    center_x: float,
    center_y: float,
    crop_size: int,
) -> tuple[np.ndarray, int, int]:
    height, width = image.shape
    half = crop_size // 2
    x0 = int(round(center_x)) - half
    y0 = int(round(center_y)) - half
    x1 = x0 + crop_size
    y1 = y0 + crop_size
    src_x0 = max(0, x0)
    src_y0 = max(0, y0)
    src_x1 = min(width, x1)
    src_y1 = min(height, y1)
    out = np.zeros((crop_size, crop_size), dtype=np.float32)
    dst_x0 = src_x0 - x0
    dst_y0 = src_y0 - y0
    out[
        dst_y0:dst_y0 + (src_y1 - src_y0),
        dst_x0:dst_x0 + (src_x1 - src_x0),
    ] = np.asarray(image[src_y0:src_y1, src_x0:src_x1], dtype=np.float32)
    return out, x0, y0


def raw_starfield_image(raw_path: str | Path, refs: dict, channel: str = "masked_dn") -> tuple[np.ndarray, fits.Header, dict]:
    with fits.open(raw_path, memmap=False) as hdul:
        raw = hdul[0].data
        header = hdul[0].header.copy()
    stages = simple_raw_to_detection(raw, header, refs)
    if channel not in stages:
        raise KeyError(f"Unknown raw channel {channel!r}; available={sorted(stages)}")
    return np.asarray(stages[channel], dtype=np.float32), header, stages


def raw_starfield_patch(
    raw_path: str | Path,
    refs: dict,
    center_x: float,
    center_y: float,
    crop_size: int,
    channel: str = "masked_dn",
) -> tuple[np.ndarray, fits.Header, int, int]:
    """Fast raw-derived star-field patch without expensive full-frame filtering."""
    with fits.open(raw_path, memmap=False) as hdul:
        raw = np.asarray(hdul[0].data, dtype=np.float64)
        header = hdul[0].header.copy()

    raw_crop, origin_x, origin_y = crop_with_origin(raw, center_x, center_y, crop_size)
    raw_crop = raw_crop.astype(np.float64)
    bias_crop, _, _ = crop_with_origin(refs["bias"], center_x, center_y, crop_size)
    dark_crop, _, _ = crop_with_origin(refs["dark"], center_x, center_y, crop_size)
    flat_crop, _, _ = crop_with_origin(refs["flat"], center_x, center_y, crop_size)
    badpx_crop, _, _ = crop_with_origin(refs["badpx"], center_x, center_y, crop_size)

    exptime = finite_float(header.get("EXPTIME"), 0.0)
    miss = finite_float(header.get("MISPXVAL"), -32768.0)
    pxout = finite_float(header.get("PXOUTWIN"), 32767.0)
    valid = np.isfinite(raw_crop) & (raw_crop != miss) & (raw_crop != pxout)
    raw_bad = ~valid | (raw_crop == RAW_BAD_DN) | (raw_crop >= RAW_SAT_DN)
    flat_safe = np.where(np.isfinite(flat_crop) & (np.abs(flat_crop) > 1.0e-8), flat_crop, 1.0)
    corrected = (raw_crop - bias_crop - dark_crop * exptime) / flat_safe
    ref_bad = np.isfinite(badpx_crop) & (badpx_crop != 0)
    masked = fill_bad_pixels(corrected, raw_bad | ref_bad)
    if channel == "masked_dn":
        return masked.astype(np.float32), header, origin_x, origin_y
    if channel == "denoised_dn":
        return ndi.median_filter(masked, size=3, mode="nearest").astype(np.float32), header, origin_x, origin_y
    raise KeyError(f"Unsupported fast raw patch channel {channel!r}")


def candidate_from_response(stages: dict, point_mode: bool = True) -> dict:
    return detect_target(stages["point_response"], point_mode=point_mode)


def local_background_response(patch: np.ndarray) -> np.ndarray:
    arr = np.asarray(patch, dtype=np.float64)
    valid = np.isfinite(arr)
    fill = float(np.median(arr[valid])) if valid.any() else 0.0
    work = np.where(valid, arr, fill)
    smooth = ndi.gaussian_filter(work, sigma=0.8, mode="nearest")
    bg = ndi.median_filter(smooth, size=min(31, max(5, patch.shape[0] // 4 * 2 + 1)), mode="nearest")
    return np.clip(smooth - bg, 0.0, None).astype(np.float32)
