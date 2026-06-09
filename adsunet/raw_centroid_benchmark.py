from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.optimize import least_squares

from .dataset import build_temporal_channels, read_image_2d, resolve_path
from .raw_preprocess import local_background_response


ARCSEC_TO_URAD = math.pi / (180.0 * 3600.0) * 1.0e6
RAW_SENTINEL_VALUES = (4095.0, 32767.0, -32768.0)

METHOD_LABELS = {
    "adsunet_local_iwc": "ADSUNet local IWC",
    "adsunet_weighted": "ADSUNet weighted",
    "adsunet_peak": "ADSUNet peak",
    "mask_center": "Mask center",
    "masked_iwc": "Masked IWC",
    "masked_threshold": "Masked threshold",
    "masked_quadratic": "Quadratic peak",
    "single_gaussian_psf": "Single-frame PSF",
    "constrained_iterative_psf": "Constrained iterative PSF",
    "multi_mean_iwc": "Multi-frame IWC",
    "multi_mean_gaussian_psf": "Multi-frame PSF",
    "multi_mean_constrained_iterative_psf": "Multi-frame constrained PSF",
}

TOKENS = {
    "surface": "#FCFCFD",
    "panel": "#FFFFFF",
    "ink": "#1F2430",
    "muted": "#6F768A",
    "grid": "#E6E8F0",
    "axis": "#D7DBE7",
    "blue_light": "#CEDFFE",
    "blue_mid": "#5477C4",
    "blue_dark": "#2E4780",
    "gold_light": "#FFEA8F",
    "gold_mid": "#B8A037",
    "orange_mid": "#CC6F47",
    "olive_mid": "#71B436",
    "pink_mid": "#BD569B",
}


def finite_image(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2-D image, got shape {arr.shape}")
    finite = np.isfinite(arr)
    if not finite.any():
        return np.zeros_like(arr, dtype=np.float64)
    fill = float(np.median(arr[finite]))
    return np.where(finite, arr, fill).astype(np.float64)


def valid_mask_for(image: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    arr = np.asarray(image)
    valid = np.isfinite(arr)
    for sentinel in RAW_SENTINEL_VALUES:
        valid &= ~np.isclose(arr, sentinel, rtol=0.0, atol=1.0e-6)
    if mask is None:
        return valid
    m = np.asarray(mask, dtype=bool)
    if m.shape != arr.shape:
        raise ValueError(f"Mask shape {m.shape} does not match image shape {arr.shape}")
    return valid & m


def robust_background(image: np.ndarray, mask: np.ndarray | None = None) -> tuple[float, float]:
    arr = finite_image(image)
    valid = valid_mask_for(arr, mask)
    vals = arr[valid]
    if vals.size == 0:
        vals = arr[np.isfinite(arr)]
    if vals.size == 0:
        return 0.0, 1.0
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    sigma = 1.4826 * mad
    if sigma <= 1.0e-9:
        lo, hi = np.percentile(vals, [16.0, 84.0])
        sigma = 0.5 * float(hi - lo)
    if sigma <= 1.0e-9:
        sigma = 1.0
    return med, sigma


def estimate_detection_snr(image: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Estimate image-level SNR of the detected target core inside a mask."""
    arr = finite_image(image)
    valid = valid_mask_for(arr, mask)
    vals = arr[valid]
    if vals.size == 0:
        return float("nan")
    bg, noise = robust_background(arr, valid)
    signal = float(np.max(vals) - bg)
    if signal <= 0.0:
        return 0.0
    if noise <= 1.0e-9:
        noise = math.sqrt(max(signal + abs(bg), 1.0))
    return float(signal / max(noise, 1.0e-9))


def build_candidate_mask(
    shape: tuple[int, int],
    center_xy: tuple[float, float],
    radius_px: float,
    mask_shape: str = "circle",
) -> np.ndarray:
    height, width = shape
    cx, cy = center_xy
    yy, xx = np.mgrid[:height, :width]
    radius = max(0.5, float(radius_px))
    if mask_shape == "square":
        return (np.abs(xx - cx) <= radius) & (np.abs(yy - cy) <= radius)
    if mask_shape != "circle":
        raise ValueError(f"Unsupported mask_shape={mask_shape!r}")
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= radius * radius


def weighted_centroid_from_weights(weights: np.ndarray) -> tuple[float, float]:
    arr = np.asarray(weights, dtype=np.float64)
    total = float(np.sum(arr))
    if total <= 1.0e-12:
        y, x = np.unravel_index(int(np.argmax(arr)), arr.shape)
        return float(x), float(y)
    yy, xx = np.mgrid[: arr.shape[0], : arr.shape[1]]
    return float(np.sum(arr * xx) / total), float(np.sum(arr * yy) / total)


def probability_centroid(
    probability: np.ndarray,
    mask: np.ndarray | None = None,
    mode: str = "local_iwc",
    window: int = 13,
    threshold_rel: float = 0.45,
) -> tuple[float, float]:
    arr = finite_image(probability)
    valid = valid_mask_for(arr, mask)
    work = np.where(valid, arr, -np.inf)
    if not np.isfinite(work).any():
        return 0.0, 0.0
    peak_y, peak_x = np.unravel_index(int(np.nanargmax(work)), arr.shape)
    if mode == "peak":
        return float(peak_x), float(peak_y)

    if mode == "local_iwc":
        half = max(1, int(window) // 2)
        x1 = max(0, int(peak_x) - half)
        y1 = max(0, int(peak_y) - half)
        x2 = min(arr.shape[1], int(peak_x) + half + 1)
        y2 = min(arr.shape[0], int(peak_y) + half + 1)
        local_valid = valid[y1:y2, x1:x2]
        local = np.where(local_valid, arr[y1:y2, x1:x2], 0.0)
        weights = np.clip(local - float(np.min(local[local_valid])) if local_valid.any() else local, 0.0, None)
        total = float(np.sum(weights))
        if total <= 1.0e-12:
            return float(peak_x), float(peak_y)
        yy, xx = np.mgrid[y1:y2, x1:x2]
        return float(np.sum(weights * xx) / total), float(np.sum(weights * yy) / total)

    if mode != "weighted":
        raise ValueError(f"Unsupported probability centroid mode={mode!r}")
    peak = float(arr[peak_y, peak_x])
    if peak <= 0.0:
        return float(peak_x), float(peak_y)
    weights = np.where(valid & (arr >= peak * float(threshold_rel)), arr, 0.0)
    return weighted_centroid_from_weights(weights)


def masked_weighted_centroid(
    image: np.ndarray,
    mask: np.ndarray | None = None,
    background: float | None = None,
) -> tuple[float, float]:
    arr = finite_image(image)
    valid = valid_mask_for(arr, mask)
    bg = robust_background(arr, valid)[0] if background is None else float(background)
    weights = np.where(valid, np.clip(arr - bg, 0.0, None), 0.0)
    return weighted_centroid_from_weights(weights)


def threshold_centroid(
    image: np.ndarray,
    mask: np.ndarray | None = None,
    threshold_sigma: float = 3.0,
) -> tuple[float, float]:
    arr = finite_image(image)
    valid = valid_mask_for(arr, mask)
    bg, noise = robust_background(arr, valid)
    vals = arr[valid]
    if vals.size == 0:
        return masked_weighted_centroid(arr, valid, background=bg)
    dynamic = max(0.12 * (float(np.max(vals)) - bg), 0.0)
    threshold = bg + max(float(threshold_sigma) * noise, dynamic)
    weights = np.where(valid & (arr >= threshold), np.clip(arr - bg, 0.0, None), 0.0)
    return weighted_centroid_from_weights(weights)


def _peak_from_response(image: np.ndarray, mask: np.ndarray | None = None) -> tuple[int, int]:
    arr = finite_image(image).astype(np.float32)
    response = local_background_response(arr)
    valid = valid_mask_for(arr, mask)
    masked_response = np.where(valid, response, -np.inf)
    if not np.isfinite(masked_response).any():
        y, x = np.unravel_index(int(np.argmax(response)), response.shape)
        return int(x), int(y)
    y, x = np.unravel_index(int(np.nanargmax(masked_response)), response.shape)
    return int(x), int(y)


def quadratic_peak_centroid(
    image: np.ndarray,
    mask: np.ndarray | None = None,
) -> tuple[float, float]:
    arr = finite_image(image).astype(np.float32)
    valid = valid_mask_for(arr, mask)
    response = local_background_response(arr)
    response = np.where(valid, response, -np.inf)
    if not np.isfinite(response).any():
        return masked_weighted_centroid(arr, valid)
    y0, x0 = np.unravel_index(int(np.nanargmax(response)), response.shape)
    if x0 <= 0 or y0 <= 0 or x0 >= response.shape[1] - 1 or y0 >= response.shape[0] - 1:
        return float(x0), float(y0)
    if not bool(valid[y0, x0]):
        return float(x0), float(y0)
    local = response[y0 - 1 : y0 + 2, x0 - 1 : x0 + 2]
    if not np.isfinite(local).all():
        return float(x0), float(y0)
    log_resp = np.log(np.maximum(local, 1.0e-12))

    def offset(a: float, b: float, c: float) -> float:
        denom = a - 2.0 * b + c
        if abs(float(denom)) <= 1.0e-12:
            return 0.0
        return float(np.clip(0.5 * (a - c) / denom, -1.0, 1.0))

    dx = offset(log_resp[1, 0], log_resp[1, 1], log_resp[1, 2])
    dy = offset(log_resp[0, 1], log_resp[1, 1], log_resp[2, 1])
    return float(x0 + dx), float(y0 + dy)


def gaussian_psf_centroid(
    image: np.ndarray,
    mask: np.ndarray | None = None,
    initial: tuple[float, float] | None = None,
    max_sigma_px: float = 5.0,
) -> tuple[float, float]:
    """Fit a robust elliptical Gaussian inside a detection mask."""
    arr = finite_image(image)
    valid = valid_mask_for(arr, mask)
    if int(np.count_nonzero(valid)) < 9:
        return masked_weighted_centroid(arr, valid)

    yy, xx = np.nonzero(valid)
    values = arr[valid]
    bg, noise = robust_background(arr, valid)
    if initial is None:
        px, py = _peak_from_response(arr, valid)
        initial = (float(px), float(py))

    amp0 = max(float(np.max(values) - bg), noise)
    x_min, x_max = float(np.min(xx)), float(np.max(xx))
    y_min, y_max = float(np.min(yy)), float(np.max(yy))
    x0 = float(np.clip(initial[0], x_min, x_max))
    y0 = float(np.clip(initial[1], y_min, y_max))
    sigma0 = float(np.clip(1.3, 0.45, max_sigma_px))

    def residual(params: np.ndarray) -> np.ndarray:
        base, amp, cx, cy, sx, sy = params
        model = base + amp * np.exp(
            -0.5 * (((xx - cx) / sx) ** 2 + ((yy - cy) / sy) ** 2)
        )
        return model - values

    lower = np.array([-np.inf, 0.0, x_min, y_min, 0.45, 0.45], dtype=np.float64)
    upper = np.array([np.inf, np.inf, x_max, y_max, max_sigma_px, max_sigma_px], dtype=np.float64)
    p0 = np.array([bg, amp0, x0, y0, sigma0, sigma0], dtype=np.float64)

    try:
        fit = least_squares(
            residual,
            p0,
            bounds=(lower, upper),
            loss="soft_l1",
            f_scale=max(noise, 1.0),
            max_nfev=250,
        )
    except Exception:
        return quadratic_peak_centroid(arr, valid)
    if not fit.success or not np.all(np.isfinite(fit.x)):
        return quadratic_peak_centroid(arr, valid)
    cx, cy = float(fit.x[2]), float(fit.x[3])
    if not (x_min <= cx <= x_max and y_min <= cy <= y_max):
        return quadratic_peak_centroid(arr, valid)
    return cx, cy


def _candidate_weighted_peak(
    image: np.ndarray,
    mask: np.ndarray | None,
    detected_center: tuple[float, float],
    search_radius_px: float,
) -> tuple[float, float]:
    arr = finite_image(image).astype(np.float32)
    valid = valid_mask_for(arr, mask)
    search_radius = max(1.5, float(search_radius_px))
    search_mask = build_candidate_mask(
        arr.shape,
        (float(detected_center[0]), float(detected_center[1])),
        radius_px=search_radius,
        mask_shape="circle",
    )
    search_mask &= valid
    if not bool(search_mask.any()):
        search_mask = valid
    bg, noise = robust_background(arr, search_mask)
    intensity_signal = np.where(search_mask, np.clip(arr - bg, 0.0, None), 0.0)
    if float(np.max(intensity_signal)) <= max(1.0e-9, noise):
        response = local_background_response(arr)
        response = np.where(search_mask, response, -np.inf)
        if not np.isfinite(response).any():
            return float(detected_center[0]), float(detected_center[1])
        finite_response = response[np.isfinite(response)]
        floor = float(np.percentile(finite_response, 20.0)) if finite_response.size else 0.0
        intensity_signal = np.where(search_mask, np.clip(response - floor, 0.0, None), 0.0)
    if float(np.max(intensity_signal)) <= 1.0e-12:
        return float(detected_center[0]), float(detected_center[1])

    yy, xx = np.mgrid[: arr.shape[0], : arr.shape[1]]
    dx = xx - float(detected_center[0])
    dy = yy - float(detected_center[1])
    prior_sigma = max(1.0, 0.55 * search_radius)
    candidate_prior = np.exp(-0.5 * (dx * dx + dy * dy) / (prior_sigma * prior_sigma))
    score = np.where(search_mask, intensity_signal * candidate_prior, -np.inf)
    y, x = np.unravel_index(int(np.nanargmax(score)), score.shape)
    return float(x), float(y)


def constrained_iterative_psf_centroid(
    image: np.ndarray,
    detected_center: tuple[float, float],
    large_mask: np.ndarray | None = None,
    search_radius_px: float = 5.0,
    fit_radius_px: float = 4.5,
    iterations: int = 3,
) -> tuple[float, float]:
    """Fit the detected primary target with a candidate-constrained compact PSF.

    This intentionally uses only the detected candidate center and its mask. The
    ground-truth centroid/header label is reserved for evaluation.
    """
    arr = finite_image(image)
    valid = valid_mask_for(arr, large_mask)
    if not bool(valid.any()):
        return float(detected_center[0]), float(detected_center[1])

    center = _candidate_weighted_peak(arr, valid, detected_center, search_radius_px)
    max_candidate_distance = max(float(search_radius_px) + float(fit_radius_px), float(fit_radius_px))
    for _ in range(max(1, int(iterations))):
        core_mask = build_candidate_mask(
            arr.shape,
            center,
            radius_px=max(1.5, float(fit_radius_px)),
            mask_shape="circle",
        )
        core_mask &= valid
        if int(np.count_nonzero(core_mask)) < 9:
            break
        fitted = gaussian_psf_centroid(
            arr,
            mask=core_mask,
            initial=center,
            max_sigma_px=max(2.0, float(fit_radius_px)),
        )
        if not np.all(np.isfinite(fitted)):
            break
        jump = math.hypot(float(fitted[0]) - float(center[0]), float(fitted[1]) - float(center[1]))
        candidate_distance = math.hypot(
            float(fitted[0]) - float(detected_center[0]),
            float(fitted[1]) - float(detected_center[1]),
        )
        if jump > float(fit_radius_px) or candidate_distance > max_candidate_distance:
            break
        center = (float(fitted[0]), float(fitted[1]))
    return float(center[0]), float(center[1])


def reference_psf_centroid(
    image: np.ndarray,
    large_mask: np.ndarray | None = None,
    header_like_center: tuple[float, float] | None = None,
    reference_radius_px: float = 5.0,
) -> tuple[float, float]:
    """Return a compact PSF reference for the already-detected target.

    The optional header_like_center documents that header/ephemeris coordinates
    may exist, but the reference is deliberately anchored to the detected raw
    target core inside the mask.
    """
    arr = finite_image(image)
    peak = _peak_from_response(arr, large_mask)
    core_mask = build_candidate_mask(
        arr.shape,
        (float(peak[0]), float(peak[1])),
        radius_px=float(reference_radius_px),
        mask_shape="circle",
    )
    if large_mask is not None:
        core_mask &= np.asarray(large_mask, dtype=bool)
    if not core_mask.any():
        core_mask = valid_mask_for(arr, large_mask)
    _ = header_like_center
    return gaussian_psf_centroid(
        arr,
        mask=core_mask,
        initial=(float(peak[0]), float(peak[1])),
        max_sigma_px=max(2.0, float(reference_radius_px)),
    )


def traditional_centroids_for_detection(
    image: np.ndarray,
    detected_center: tuple[float, float],
    mask_radius_px: float,
    mask_shape: str = "circle",
) -> dict[str, tuple[float, float]]:
    """Run non-learning centroid methods from a detected center and large mask only."""
    patch = finite_image(image)
    large_mask = build_candidate_mask(
        patch.shape,
        (float(detected_center[0]), float(detected_center[1])),
        radius_px=float(mask_radius_px),
        mask_shape=mask_shape,
    )
    return {
        "mask_center": (float(detected_center[0]), float(detected_center[1])),
        "masked_iwc": masked_weighted_centroid(patch, large_mask),
        "masked_threshold": threshold_centroid(patch, large_mask),
        "masked_quadratic": quadratic_peak_centroid(patch, large_mask),
        "single_gaussian_psf": gaussian_psf_centroid(patch, large_mask, initial=detected_center),
        "constrained_iterative_psf": constrained_iterative_psf_centroid(
            patch,
            detected_center=detected_center,
            large_mask=large_mask,
            search_radius_px=min(float(mask_radius_px), 5.0),
            fit_radius_px=4.5,
        ),
    }


def multiframe_gaussian_psf_centroid(
    frames: Iterable[np.ndarray],
    masks: Iterable[np.ndarray] | None = None,
    initial: tuple[float, float] | None = None,
) -> tuple[float, float]:
    frame_list = [finite_image(frame) for frame in frames]
    if not frame_list:
        return 0.0, 0.0
    if masks is None:
        mask_list = [np.ones_like(frame_list[0], dtype=bool) for _ in frame_list]
    else:
        mask_list = [np.asarray(mask, dtype=bool) for mask in masks]
    if len(mask_list) != len(frame_list):
        raise ValueError("masks length must match frames length")

    accum = np.zeros_like(frame_list[0], dtype=np.float64)
    support = np.zeros_like(frame_list[0], dtype=np.float64)
    union_mask = np.zeros_like(frame_list[0], dtype=bool)
    for frame, mask in zip(frame_list, mask_list):
        valid = valid_mask_for(frame, mask)
        bg, _ = robust_background(frame, valid)
        accum += np.where(valid, frame - bg, 0.0)
        support += valid.astype(np.float64)
        union_mask |= valid
    mean_frame = np.divide(accum, np.maximum(support, 1.0), out=np.zeros_like(accum), where=support > 0)
    return gaussian_psf_centroid(mean_frame, mask=union_mask, initial=initial)


def _aligned_mean_frames(
    frames: list[np.ndarray],
    centers: list[tuple[float, float]],
    masks: list[np.ndarray],
    target_center: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    accum = np.zeros_like(frames[0], dtype=np.float64)
    support = np.zeros_like(frames[0], dtype=np.float64)
    tx, ty = target_center
    for frame, center, mask in zip(frames, centers, masks):
        bg, _ = robust_background(frame, mask)
        dx = tx - float(center[0])
        dy = ty - float(center[1])
        shifted = ndi.shift(frame - bg, shift=(dy, dx), order=1, mode="constant", cval=0.0, prefilter=False)
        shifted_mask = ndi.shift(mask.astype(np.float32), shift=(dy, dx), order=0, mode="constant", cval=0.0, prefilter=False) > 0.5
        accum += np.where(shifted_mask, shifted, 0.0)
        support += shifted_mask.astype(np.float64)
    mean_frame = np.divide(accum, np.maximum(support, 1.0), out=np.zeros_like(accum), where=support > 0)
    return mean_frame, support > 0


def _float_from(row: pd.Series, key: str, default: float = float("nan")) -> float:
    if key not in row or pd.isna(row[key]):
        return float(default)
    try:
        return float(row[key])
    except (TypeError, ValueError):
        return float(default)


def _candidate_local(row: pd.Series) -> tuple[float, float]:
    origin_x = _float_from(row, "origin_x", 0.0)
    origin_y = _float_from(row, "origin_y", 0.0)
    cand_x = _float_from(row, "candidate_x", _float_from(row, "gt_x", origin_x))
    cand_y = _float_from(row, "candidate_y", _float_from(row, "gt_y", origin_y))
    return cand_x - origin_x, cand_y - origin_y


def _truth_global(row: pd.Series) -> tuple[float, float]:
    return _float_from(row, "gt_x"), _float_from(row, "gt_y")


def _truth_local(row: pd.Series) -> tuple[float, float]:
    origin_x = _float_from(row, "origin_x", 0.0)
    origin_y = _float_from(row, "origin_y", 0.0)
    gt_x, gt_y = _truth_global(row)
    return gt_x - origin_x, gt_y - origin_y


def _reference_local(
    patch: np.ndarray,
    row: pd.Series,
    large_mask: np.ndarray,
    truth_source: str,
    reference_radius_px: float,
) -> tuple[float, float]:
    if truth_source == "gt":
        return _truth_local(row)
    if truth_source == "detected_peak":
        peak_x, peak_y = _peak_from_response(patch, large_mask)
        return float(peak_x), float(peak_y)
    if truth_source == "reference_psf":
        return reference_psf_centroid(
            patch,
            large_mask=large_mask,
            header_like_center=_truth_local(row),
            reference_radius_px=reference_radius_px,
        )
    raise ValueError(f"Unsupported truth_source={truth_source!r}")


def _resolve_image_path(row: pd.Series, manifest: Path, workspace_root: Path) -> Path:
    text = str(row.get("image_fits") or row.get("detect_fits") or row.get("raw_path"))
    return resolve_path(text, manifest, workspace_root)


def _resolve_image_path_for_key(
    row: pd.Series,
    key: str,
    manifest: Path,
    workspace_root: Path,
) -> Path:
    text = row.get(key)
    if text in (None, "") or pd.isna(text):
        return _resolve_image_path(row, manifest, workspace_root)
    return resolve_path(str(text), manifest, workspace_root)


def _read_manifest(path: Path, max_samples: int | None) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "rank" in df.columns:
        df = df.sort_values("rank", kind="stable").reset_index(drop=True)
    if max_samples is not None:
        df = df.iloc[: max(0, int(max_samples))].copy()
    return df.reset_index(drop=True)


def _load_adsunet_bundle(checkpoint_path: str | Path) -> dict[str, Any]:
    import torch

    from .model import ADSUNetLite

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    saved_args = checkpoint.get("args", {})
    base_channels = int(saved_args.get("base_channels", 16))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ADSUNetLite(in_channels=3, base_channels=base_channels).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return {
        "torch": torch,
        "model": model,
        "device": device,
        "saved_args": saved_args,
        "checkpoint": str(checkpoint_path),
    }


def adsunet_centroids_for_detection(
    prev_image: np.ndarray,
    cur_image: np.ndarray,
    next_image: np.ndarray,
    mask: np.ndarray,
    bundle: dict[str, Any],
    centroid_window: int = 13,
    threshold_rel: float = 0.45,
) -> dict[str, tuple[float, float]]:
    torch = bundle["torch"]
    model = bundle["model"]
    device = bundle["device"]
    channels = build_temporal_channels(prev_image, cur_image, next_image)
    with torch.no_grad():
        tensor = torch.from_numpy(channels[None]).to(device=device, dtype=torch.float32)
        prob = torch.sigmoid(model(tensor))[0, 0].detach().cpu().numpy()
    return {
        "adsunet_local_iwc": probability_centroid(prob, mask=mask, mode="local_iwc", window=centroid_window),
        "adsunet_weighted": probability_centroid(prob, mask=mask, mode="weighted", threshold_rel=threshold_rel),
        "adsunet_peak": probability_centroid(prob, mask=mask, mode="peak"),
    }


def error_row(
    row: pd.Series,
    method: str,
    pred_local_x: float,
    pred_local_y: float,
    truth_local_xy: tuple[float, float] | None = None,
    truth_source: str = "gt",
    empirical_snr: float | None = None,
    snr_source: str = "empirical",
) -> dict[str, Any]:
    origin_x = _float_from(row, "origin_x", 0.0)
    origin_y = _float_from(row, "origin_y", 0.0)
    header_gt_x, header_gt_y = _truth_global(row)
    if truth_local_xy is None:
        truth_local_x, truth_local_y = header_gt_x - origin_x, header_gt_y - origin_y
    else:
        truth_local_x, truth_local_y = float(truth_local_xy[0]), float(truth_local_xy[1])
    gt_x = origin_x + truth_local_x
    gt_y = origin_y + truth_local_y
    pred_x = origin_x + float(pred_local_x)
    pred_y = origin_y + float(pred_local_y)
    dx = pred_x - gt_x
    dy = pred_y - gt_y
    err_px = float(math.hypot(dx, dy))
    header_dx = pred_x - header_gt_x
    header_dy = pred_y - header_gt_y
    pixscale = _float_from(row, "pixscale_arcsec", 1.02)
    err_arcsec = err_px * pixscale
    manifest_snr = _float_from(row, "snr", _float_from(row, "source_snr", float("nan")))
    empirical = float(empirical_snr) if empirical_snr is not None else float("nan")
    if snr_source == "manifest":
        eval_snr = manifest_snr
    elif snr_source == "auto":
        eval_snr = empirical if np.isfinite(empirical) else manifest_snr
    elif snr_source == "empirical":
        eval_snr = empirical
    else:
        raise ValueError(f"Unsupported snr_source={snr_source!r}")
    return {
        "rank": int(_float_from(row, "rank", 0)),
        "stem": str(row.get("stem", "")),
        "method": method,
        "method_label": METHOD_LABELS.get(method, method),
        "gt_x": gt_x,
        "gt_y": gt_y,
        "truth_source": truth_source,
        "truth_local_x": float(truth_local_x),
        "truth_local_y": float(truth_local_y),
        "header_gt_x": header_gt_x,
        "header_gt_y": header_gt_y,
        "pred_x": pred_x,
        "pred_y": pred_y,
        "pred_local_x": float(pred_local_x),
        "pred_local_y": float(pred_local_y),
        "dx_px": float(dx),
        "dy_px": float(dy),
        "err_px": err_px,
        "header_gt_err_px": float(math.hypot(header_dx, header_dy)),
        "pixscale_arcsec": pixscale,
        "err_arcsec": float(err_arcsec),
        "err_urad": float(err_arcsec * ARCSEC_TO_URAD),
        "snr": manifest_snr,
        "empirical_snr": empirical,
        "eval_snr": float(eval_snr),
        "eval_snr_source": snr_source,
        "range_km": _float_from(row, "range_km", float("nan")),
        "candidate_err_px": _float_from(row, "candidate_err_px", float("nan")),
    }


def _rows_for_multiframe(df: pd.DataFrame, index: int, radius: int) -> list[int]:
    lo = max(0, index - int(radius))
    hi = min(len(df), index + int(radius) + 1)
    return list(range(lo, hi))


def evaluate_manifest(
    manifest_path: str | Path,
    output_dir: str | Path,
    mask_radius_px: float = 18.0,
    mask_shape: str = "circle",
    multiframe_radius: int = 1,
    snr_quantiles: int = 6,
    max_samples: int | None = None,
    workspace_root: str | Path | None = None,
    truth_source: str = "reference_psf",
    reference_radius_px: float = 5.0,
    snr_source: str = "empirical",
    adsunet_checkpoint: str | Path | None = None,
    adsunet_centroid_window: int = 13,
    adsunet_threshold_rel: float = 0.45,
) -> dict[str, Path]:
    manifest = Path(manifest_path)
    root = Path(workspace_root) if workspace_root is not None else Path.cwd()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = _read_manifest(manifest, max_samples=max_samples)
    image_cache: dict[Path, np.ndarray] = {}
    adsunet_bundle = _load_adsunet_bundle(adsunet_checkpoint) if adsunet_checkpoint else None

    def load_patch(row: pd.Series) -> np.ndarray:
        path = _resolve_image_path(row, manifest, root)
        if path not in image_cache:
            image_cache[path] = read_image_2d(path).astype(np.float64)
        return image_cache[path]

    def load_patch_key(row: pd.Series, key: str) -> np.ndarray:
        path = _resolve_image_path_for_key(row, key, manifest, root)
        if path not in image_cache:
            image_cache[path] = read_image_2d(path).astype(np.float64)
        return image_cache[path]

    results: list[dict[str, Any]] = []
    for idx, row in df.iterrows():
        patch = load_patch(row)
        cand_local = _candidate_local(row)
        large_mask = build_candidate_mask(patch.shape, cand_local, mask_radius_px, mask_shape=mask_shape)
        empirical_snr = estimate_detection_snr(patch, large_mask)
        truth_local = _reference_local(
            patch,
            row,
            large_mask=large_mask,
            truth_source=truth_source,
            reference_radius_px=reference_radius_px,
        )

        method_centroids = traditional_centroids_for_detection(
            patch,
            detected_center=cand_local,
            mask_radius_px=mask_radius_px,
            mask_shape=mask_shape,
        )
        if adsunet_bundle is not None:
            prev_patch = load_patch_key(row, "prev_image_fits")
            next_patch = load_patch_key(row, "next_image_fits")
            method_centroids.update(
                adsunet_centroids_for_detection(
                    prev_patch,
                    patch,
                    next_patch,
                    mask=large_mask,
                    bundle=adsunet_bundle,
                    centroid_window=adsunet_centroid_window,
                    threshold_rel=adsunet_threshold_rel,
                )
            )

        frames: list[np.ndarray] = []
        masks: list[np.ndarray] = []
        centers: list[tuple[float, float]] = []
        for neighbor_idx in _rows_for_multiframe(df, int(idx), multiframe_radius):
            nrow = df.iloc[neighbor_idx]
            nframe = load_patch(nrow)
            ncenter = _candidate_local(nrow)
            frames.append(nframe)
            centers.append(ncenter)
            masks.append(build_candidate_mask(nframe.shape, ncenter, mask_radius_px, mask_shape=mask_shape))
        if frames:
            mean_frame, mean_mask = _aligned_mean_frames(frames, centers, masks, cand_local)
            current_mask = build_candidate_mask(mean_frame.shape, cand_local, mask_radius_px, mask_shape=mask_shape)
            mean_mask &= current_mask
            method_centroids["multi_mean_iwc"] = masked_weighted_centroid(mean_frame, mean_mask)
            method_centroids["multi_mean_gaussian_psf"] = gaussian_psf_centroid(mean_frame, mean_mask, initial=cand_local)
            method_centroids["multi_mean_constrained_iterative_psf"] = constrained_iterative_psf_centroid(
                mean_frame,
                detected_center=cand_local,
                large_mask=mean_mask,
                search_radius_px=min(float(mask_radius_px), 5.0),
                fit_radius_px=4.5,
            )

        for method, (x, y) in method_centroids.items():
            out = error_row(
                row,
                method,
                x,
                y,
                truth_local_xy=truth_local,
                truth_source=truth_source,
                empirical_snr=empirical_snr,
                snr_source=snr_source,
            )
            out["mask_center_local_x"] = float(cand_local[0])
            out["mask_center_local_y"] = float(cand_local[1])
            out["mask_radius_px"] = float(mask_radius_px)
            out["mask_shape"] = mask_shape
            results.append(out)

    per_frame = pd.DataFrame(results)
    per_frame = add_snr_bins(per_frame, snr_quantiles=snr_quantiles)

    per_frame_path = out_dir / "raw_mask_centroid_per_frame.csv"
    summary_path = out_dir / "raw_mask_centroid_summary.csv"
    snr_summary_path = out_dir / "raw_mask_centroid_snr_summary.csv"
    config_path = out_dir / "raw_mask_centroid_config.json"

    per_frame.to_csv(per_frame_path, index=False)
    summarize_by_method(per_frame).to_csv(summary_path, index=False)
    summarize_by_method_and_snr(per_frame).to_csv(snr_summary_path, index=False)
    config_path.write_text(
        json.dumps(
            {
                "manifest": str(manifest),
                "n_frames": int(len(df)),
                "mask_radius_px": float(mask_radius_px),
                "mask_shape": mask_shape,
                "multiframe_radius": int(multiframe_radius),
                "snr_quantiles": int(snr_quantiles),
                "max_samples": None if max_samples is None else int(max_samples),
                "truth_source": truth_source,
                "reference_radius_px": float(reference_radius_px),
                "snr_source": snr_source,
                "adsunet_checkpoint": None if adsunet_checkpoint is None else str(adsunet_checkpoint),
                "adsunet_centroid_window": int(adsunet_centroid_window),
                "adsunet_threshold_rel": float(adsunet_threshold_rel),
                "methods": list(METHOD_LABELS),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    figure_paths = plot_benchmark_outputs(per_frame, out_dir)
    return {
        "per_frame": per_frame_path,
        "summary": summary_path,
        "snr_summary": snr_summary_path,
        "config": config_path,
        **figure_paths,
    }


def add_snr_bins(df: pd.DataFrame, snr_quantiles: int = 6) -> pd.DataFrame:
    out = df.copy()
    snr_column = "eval_snr" if "eval_snr" in out.columns else "snr"
    snr = pd.to_numeric(out[snr_column], errors="coerce")
    valid = snr.replace([np.inf, -np.inf], np.nan)
    if valid.notna().sum() == 0:
        out["snr_bin"] = "unknown"
        out["snr_bin_order"] = 0
        return out
    frame_snr = out[["stem", snr_column]].drop_duplicates("stem").copy()
    frame_snr["snr_clean"] = pd.to_numeric(frame_snr[snr_column], errors="coerce")
    q = min(max(1, int(snr_quantiles)), int(frame_snr["snr_clean"].nunique()))
    if q <= 1:
        frame_snr["snr_bin_order"] = 1
    else:
        frame_snr["snr_bin_order"] = pd.qcut(
            frame_snr["snr_clean"],
            q=q,
            labels=False,
            duplicates="drop",
        ).astype(int) + 1
    ranges = {}
    for order, group in frame_snr.groupby("snr_bin_order"):
        lo = float(group["snr_clean"].min())
        hi = float(group["snr_clean"].max())
        ranges[int(order)] = f"Q{int(order)}\n{_format_snr_value(lo)}-{_format_snr_value(hi)}"
    frame_snr["snr_bin"] = frame_snr["snr_bin_order"].map(ranges)
    out = out.merge(frame_snr[["stem", "snr_bin", "snr_bin_order"]], on="stem", how="left")
    out["snr_bin"] = out["snr_bin"].fillna("unknown")
    out["snr_bin_order"] = out["snr_bin_order"].fillna(0).astype(int)
    return out


def _format_snr_value(value: float) -> str:
    if not np.isfinite(value):
        return "na"
    abs_value = abs(float(value))
    if 10.0 <= abs_value < 10000.0:
        return f"{value:.0f}"
    if 1.0 <= abs_value < 10.0:
        return f"{value:.1f}"
    if 0.01 <= abs_value < 1.0:
        return f"{value:.2f}"
    return f"{value:.1e}"


def _rmse(values: pd.Series) -> float:
    arr = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=np.float64)
    if arr.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean(arr * arr)))


def summarize_by_method(df: pd.DataFrame) -> pd.DataFrame:
    grouped = df.groupby(["method", "method_label"], sort=False)
    out = grouped.agg(
        n=("err_px", "size"),
        err_px_mean=("err_px", "mean"),
        err_px_median=("err_px", "median"),
        err_px_rmse=("err_px", _rmse),
        err_px_p95=("err_px", lambda s: float(np.quantile(s, 0.95))),
        err_arcsec_median=("err_arcsec", "median"),
        err_arcsec_rmse=("err_arcsec", _rmse),
        err_urad_median=("err_urad", "median"),
        err_urad_rmse=("err_urad", _rmse),
        header_gt_err_px_median=("header_gt_err_px", "median"),
        header_gt_err_px_rmse=("header_gt_err_px", _rmse),
        header_gt_err_px_p95=("header_gt_err_px", lambda s: float(np.quantile(s, 0.95))),
    ).reset_index()
    return out.sort_values("err_px_median", kind="stable").reset_index(drop=True)


def summarize_by_method_and_snr(df: pd.DataFrame) -> pd.DataFrame:
    grouped = df.groupby(["method", "method_label", "snr_bin_order", "snr_bin"], sort=False)
    out = grouped.agg(
        n=("err_px", "size"),
        snr_min=("eval_snr", "min"),
        snr_max=("eval_snr", "max"),
        err_px_median=("err_px", "median"),
        err_px_rmse=("err_px", _rmse),
        err_px_p95=("err_px", lambda s: float(np.quantile(s, 0.95))),
        err_urad_median=("err_urad", "median"),
        err_urad_rmse=("err_urad", _rmse),
        header_gt_err_px_median=("header_gt_err_px", "median"),
    ).reset_index()
    return out.sort_values(["snr_bin_order", "method"], kind="stable").reset_index(drop=True)


def _prepare_matplotlib() -> None:
    cache_dir = Path(os.environ.get("MPLCONFIGDIR", Path.cwd() / "output" / ".matplotlib"))
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache_dir))


def _apply_plot_style() -> None:
    import matplotlib as mpl

    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Aptos", "Inter", "Segoe UI", "DejaVu Sans", "Arial", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "figure.titlesize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": TOKENS["axis"],
        "axes.labelcolor": TOKENS["ink"],
        "xtick.color": TOKENS["muted"],
        "ytick.color": TOKENS["muted"],
        "axes.linewidth": 0.7,
        "grid.color": TOKENS["grid"],
        "grid.linewidth": 0.6,
        "grid.alpha": 0.75,
        "legend.frameon": False,
        "figure.facecolor": TOKENS["surface"],
        "axes.facecolor": TOKENS["panel"],
        "savefig.facecolor": TOKENS["surface"],
    })


def _add_header(fig: Any, title: str, subtitle: str) -> None:
    fig.text(0.02, 0.985, title, ha="left", va="top", fontsize=11, color=TOKENS["ink"], weight="bold")
    fig.text(0.02, 0.94, subtitle, ha="left", va="top", fontsize=8, color=TOKENS["muted"])


def _save_figure(fig: Any, stem: Path) -> tuple[Path, Path]:
    png = stem.with_suffix(".png")
    svg = stem.with_suffix(".svg")
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(svg, bbox_inches="tight")
    return png, svg


def plot_benchmark_outputs(df: pd.DataFrame, output_dir: Path) -> dict[str, Path]:
    _prepare_matplotlib()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    _apply_plot_style()
    snr_summary = summarize_by_method_and_snr(df)
    method_order = summarize_by_method(df)["method"].tolist()
    method_labels = [METHOD_LABELS.get(method, method) for method in method_order]
    bin_order = sorted(snr_summary["snr_bin_order"].dropna().unique())
    bin_labels = [
        snr_summary.loc[snr_summary["snr_bin_order"] == order, "snr_bin"].iloc[0]
        for order in bin_order
    ]

    paths: dict[str, Path] = {}
    for metric, title, key in [
        ("err_px_median", "Median centroid error by SNR bin", "median_heatmap"),
        ("err_px_rmse", "RMSE centroid error by SNR bin", "rmse_heatmap"),
    ]:
        pivot = snr_summary.pivot_table(
            index="method",
            columns="snr_bin_order",
            values=metric,
            aggfunc="median",
        ).reindex(index=method_order, columns=bin_order)
        fig, ax = plt.subplots(figsize=(8.4, 3.8))
        cmap = LinearSegmentedColormap.from_list(
            "centroid_blue",
            ["#F4F5F7", "#CEDFFE", "#5477C4"],
        )
        values = pivot.to_numpy(dtype=np.float64)
        image = ax.imshow(values, cmap=cmap, aspect="auto")
        finite_values = values[np.isfinite(values)]
        value_min = float(np.min(finite_values)) if finite_values.size else 0.0
        value_max = float(np.max(finite_values)) if finite_values.size else 1.0
        value_span = max(value_max - value_min, 1.0e-12)
        for y_idx in range(values.shape[0]):
            for x_idx in range(values.shape[1]):
                value = values[y_idx, x_idx]
                if not np.isfinite(value):
                    continue
                normalized = (float(value) - value_min) / value_span
                text_color = "white" if normalized > 0.55 else "#333333"
                ax.text(x_idx, y_idx, f"{value:.2f}", ha="center", va="center", color=text_color, fontsize=8)
        ax.set_xticks(np.arange(len(bin_labels)))
        ax.set_yticks(np.arange(len(method_labels)))
        ax.set_xticks(np.arange(-0.5, len(bin_labels), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(method_labels), 1), minor=True)
        ax.grid(which="minor", color=TOKENS["grid"], linewidth=0.8)
        ax.tick_params(which="minor", bottom=False, left=False)
        cbar = fig.colorbar(image, ax=ax, shrink=0.92)
        cbar.set_label("Error (px)")
        ax.set_xlabel("SNR quantile bin")
        ax.set_ylabel("Centroid method")
        ax.set_xticklabels(bin_labels, rotation=0, ha="center")
        ax.set_yticklabels(method_labels, rotation=0)
        _add_header(
            fig,
            title,
            "Rows are post-detection centroid methods; columns are frame-level SNR quantiles; cell values are pixels.",
        )
        fig.subplots_adjust(top=0.82, left=0.22, right=0.95, bottom=0.2)
        png, svg = _save_figure(fig, output_dir / f"raw_mask_centroid_{key}")
        paths[key] = png
        paths[f"{key}_svg"] = svg
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.4, 4.0))
    plot_df = df.copy()
    plot_df["snr_log10"] = np.log10(pd.to_numeric(plot_df["eval_snr"], errors="coerce").clip(lower=1.0))
    palette = {
        "mask_center": "#C5CAD3",
        "masked_iwc": TOKENS["gold_mid"],
        "masked_threshold": TOKENS["orange_mid"],
        "masked_quadratic": TOKENS["pink_mid"],
        "single_gaussian_psf": TOKENS["blue_mid"],
        "constrained_iterative_psf": "#1B8A8F",
        "multi_mean_iwc": TOKENS["olive_mid"],
        "multi_mean_gaussian_psf": TOKENS["blue_dark"],
        "multi_mean_constrained_iterative_psf": "#0B5D60",
        "adsunet_local_iwc": "#2E4780",
        "adsunet_weighted": "#5477C4",
        "adsunet_peak": "#A3BEFA",
    }
    for method in method_order:
        sub = plot_df[plot_df["method"] == method]
        if sub.empty:
            continue
        ax.scatter(
            sub["snr_log10"],
            sub["err_px"],
            s=9,
            alpha=0.20,
            color=palette.get(method, TOKENS["muted"]),
            linewidths=0,
        )
        trend = sub.groupby("snr_bin_order", sort=True).agg(
            snr_log10=("snr_log10", "median"),
            err_px=("err_px", "median"),
        )
        ax.plot(
            trend["snr_log10"],
            trend["err_px"],
            marker="o",
            markersize=3.5,
            color=palette.get(method, TOKENS["muted"]),
            label=METHOD_LABELS.get(method, method),
            linewidth=1.1,
        )
    ax.set_xlabel("log10(SNR)")
    ax.set_ylabel("Centroid error (px)")
    ax.set_yscale("log")
    ax.grid(True, which="major")
    ax.legend(ncol=2, loc="upper right")
    _add_header(
        fig,
        "Centroid precision versus SNR",
        "Dots are per-frame errors; lines connect method medians across SNR quantile bins after detection.",
    )
    fig.subplots_adjust(top=0.82, left=0.1, right=0.97, bottom=0.15)
    png, svg = _save_figure(fig, output_dir / "raw_mask_centroid_snr_error_trend")
    paths["snr_error_trend"] = png
    paths["snr_error_trend_svg"] = svg
    plt.close(fig)
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark post-detection centroid extraction inside a large raw-patch mask."
    )
    parser.add_argument("--manifest", default="output/adsunet_raw_patch_full/test_manifest.csv")
    parser.add_argument("--output-dir", default="output/raw_mask_centroid_benchmark")
    parser.add_argument("--mask-radius-px", type=float, default=18.0)
    parser.add_argument("--mask-shape", choices=["circle", "square"], default="circle")
    parser.add_argument("--multiframe-radius", type=int, default=1)
    parser.add_argument("--snr-quantiles", type=int, default=6)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--workspace-root", default=None)
    parser.add_argument(
        "--truth-source",
        choices=["reference_psf", "detected_peak", "gt"],
        default="reference_psf",
        help="Error reference. Use reference_psf for post-detection centroid precision; gt for header/ephemeris scoring.",
    )
    parser.add_argument("--reference-radius-px", type=float, default=5.0)
    parser.add_argument(
        "--snr-source",
        choices=["empirical", "manifest", "auto"],
        default="empirical",
        help="SNR column used for binning/plots. empirical estimates SNR from the raw patch mask.",
    )
    parser.add_argument("--adsunet-checkpoint", default=None)
    parser.add_argument("--adsunet-centroid-window", type=int, default=13)
    parser.add_argument("--adsunet-threshold-rel", type=float, default=0.45)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    paths = evaluate_manifest(
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        mask_radius_px=args.mask_radius_px,
        mask_shape=args.mask_shape,
        multiframe_radius=args.multiframe_radius,
        snr_quantiles=args.snr_quantiles,
        max_samples=args.max_samples,
        workspace_root=args.workspace_root,
        truth_source=args.truth_source,
        reference_radius_px=args.reference_radius_px,
        snr_source=args.snr_source,
        adsunet_checkpoint=args.adsunet_checkpoint,
        adsunet_centroid_window=args.adsunet_centroid_window,
        adsunet_threshold_rel=args.adsunet_threshold_rel,
    )
    with Path(paths["summary"]).open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    if rows:
        best = min(rows, key=lambda row: float(row["err_px_median"]))
        print(
            "best_method="
            f"{best['method']} median_px={float(best['err_px_median']):.4f} "
            f"rmse_px={float(best['err_px_rmse']):.4f}"
        )
    for key, path in paths.items():
        print(f"{key}={path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
