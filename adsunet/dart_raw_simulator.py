from __future__ import annotations

import argparse
import csv
import json
import math
import os
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits
from scipy.special import erf


AU_KM = 149_597_870.7
DEFAULT_RAW_DIR = Path(r"E:\Datasets\DART\data_dracoraw\terminal\2022\269")
DEFAULT_OUTPUT_DIR = Path("output/dart_sim_did_dim")
PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class SimulationConfig:
    seed: int = 20260609
    visible_targets: tuple[str, ...] = ("DID", "DIM")
    aperture_m: float = 0.20828
    optical_throughput: float = 0.5
    quantum_efficiency: float = 0.5
    gain_electrons_per_dn: float = 15.0
    zero_mag_photon_flux_m2_s: float = 8.8e9
    sun_mag: float = -26.74
    phase_slope_mag_per_deg: float = 0.03
    did_radius_km: float = 0.39
    dim_radius_km: float = 0.08
    did_geometric_albedo: float = 0.15
    dim_geometric_albedo: float = 0.15
    dim_separation_km: float = 1.18
    psf_sigma_px: float = 1.15
    read_noise_e: float = 5.0
    dark_current_e_per_pix_s: float = 0.02
    sky_background_e_per_pix_s: float = 0.0
    aperture_pixels: float = 25.0
    background_star_mode: str = "random"
    background_star_count: int = 180
    background_star_median_electrons: float = 35.0
    background_star_log_sigma: float = 1.15
    tycho2_dir: str = r"E:\Datasets\Tycho2\I_259"
    tycho2_cache_path: str = "output/tycho2_cache/tycho2_main_catalog.npz"
    tycho2_mag_limit: float = 12.5
    tycho2_min_snr: float = 0.0
    tycho2_roll_deg: float = 0.0
    target_integer_fraction: float = 0.5
    background_integer_fraction: float = 0.35
    subpixel_sigma_px: float = 0.28
    candidate_error_sigma_px: float = 2.0
    mask_radius_px: float = 12.0
    max_target_electrons: float = 50_000.0
    template_background_weight: float = 0.35
    random_bad_pixel_fraction: float = 2.5e-4


@dataclass(frozen=True)
class TargetTruth:
    name: str
    x: float
    y: float
    integer_center: bool
    range_km: float
    apparent_mag: float
    signal_electrons: float
    snr: float
    candidate_x: float
    candidate_y: float


@dataclass(frozen=True)
class BackgroundStarTruth:
    source_id: str
    x: float
    y: float
    ra_deg: float
    dec_deg: float
    bt_mag: float
    vt_mag: float
    v_mag: float
    signal_electrons: float
    snr: float


@dataclass(frozen=True)
class SimulatedFrame:
    image: np.ndarray
    header: fits.Header
    truths: tuple[TargetTruth, ...]
    background_stars: tuple[BackgroundStarTruth, ...]
    label_rows: list[dict[str, Any]]
    star_rows: list[dict[str, Any]]


def finite_float(value: object, default: float = float("nan")) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float(default)
    return float(out) if np.isfinite(out) else float(default)


def render_integrated_gaussian(
    shape: tuple[int, int],
    x: float,
    y: float,
    total_electrons: float,
    sigma_px: float,
) -> np.ndarray:
    """Render a pixel-integrated circular Gaussian with an exact total flux."""
    height, width = shape
    sigma = max(float(sigma_px), 1.0e-6)
    inv = 1.0 / (math.sqrt(2.0) * sigma)
    x_edges = np.arange(width + 1, dtype=np.float64) - 0.5
    y_edges = np.arange(height + 1, dtype=np.float64) - 0.5
    x_prob = 0.5 * (erf((x_edges[1:] - float(x)) * inv) - erf((x_edges[:-1] - float(x)) * inv))
    y_prob = 0.5 * (erf((y_edges[1:] - float(y)) * inv) - erf((y_edges[:-1] - float(y)) * inv))
    kernel = np.outer(y_prob, x_prob)
    norm = float(kernel.sum())
    if norm <= 0.0:
        return np.zeros(shape, dtype=np.float64)
    return (kernel / norm * float(total_electrons)).astype(np.float64)


def add_integrated_gaussian_inplace(
    image: np.ndarray,
    x: float,
    y: float,
    total_electrons: float,
    sigma_px: float,
    radius_sigma: float = 6.0,
) -> None:
    """Add a pixel-integrated Gaussian over a small local support window."""
    if float(total_electrons) <= 0.0:
        return
    height, width = image.shape
    radius = max(2, int(math.ceil(float(radius_sigma) * float(sigma_px))))
    x0 = max(0, int(math.floor(float(x))) - radius)
    x1 = min(width, int(math.floor(float(x))) + radius + 2)
    y0 = max(0, int(math.floor(float(y))) - radius)
    y1 = min(height, int(math.floor(float(y))) + radius + 2)
    if x1 <= x0 or y1 <= y0:
        return
    local = render_integrated_gaussian(
        (y1 - y0, x1 - x0),
        float(x) - x0,
        float(y) - y0,
        float(total_electrons),
        sigma_px,
    )
    image[y0:y1, x0:x1] += local


def apparent_magnitude(
    range_km: float,
    *,
    sun_mag: float,
    geometric_albedo: float,
    radius_km: float,
    heliocentric_au: float,
    phase_deg: float,
    phase_slope_mag_per_deg: float,
) -> float:
    range_au = max(float(range_km), 1.0e-9) / AU_KM
    radius_au = max(float(radius_km), 1.0e-12) / AU_KM
    reflected_ratio = (
        max(float(geometric_albedo), 1.0e-12)
        * radius_au * radius_au
        / (max(float(heliocentric_au), 1.0e-9) ** 2 * range_au * range_au)
    )
    return float(
        sun_mag
        - 2.5 * math.log10(max(reflected_ratio, 1.0e-300))
        + float(phase_slope_mag_per_deg) * float(phase_deg)
    )


def signal_electrons_from_magnitude(magnitude: float, exposure_s: float, cfg: SimulationConfig) -> float:
    area_m2 = math.pi * (float(cfg.aperture_m) / 2.0) ** 2
    photon_flux = float(cfg.zero_mag_photon_flux_m2_s) * 10.0 ** (-0.4 * float(magnitude))
    return float(
        photon_flux
        * area_m2
        * float(cfg.optical_throughput)
        * float(cfg.quantum_efficiency)
        * max(float(exposure_s), 0.0)
    )


def target_snr(signal_electrons: float, exposure_s: float, cfg: SimulationConfig) -> float:
    sky_dark = (
        float(cfg.sky_background_e_per_pix_s) + float(cfg.dark_current_e_per_pix_s)
    ) * max(float(exposure_s), 0.0)
    variance = (
        max(float(signal_electrons), 0.0)
        + float(cfg.aperture_pixels) * sky_dark
        + float(cfg.aperture_pixels) * float(cfg.read_noise_e) ** 2
    )
    return float(max(float(signal_electrons), 0.0) / math.sqrt(max(variance, 1.0e-12)))


def image_shape_from_header(header: fits.Header, template: np.ndarray | None = None) -> tuple[int, int]:
    if template is not None:
        arr = np.asarray(template)
        if arr.ndim == 2:
            return int(arr.shape[0]), int(arr.shape[1])
    width = int(finite_float(header.get("NAXIS1"), 1024.0))
    height = int(finite_float(header.get("NAXIS2"), 1024.0))
    return height, width


def window_bounds(header: fits.Header, shape: tuple[int, int]) -> tuple[int, int, int, int]:
    height, width = shape
    x0 = int(round(finite_float(header.get("WINDOWX"), 0.0)))
    y0 = int(round(finite_float(header.get("WINDOWY"), 0.0)))
    win_w = int(round(finite_float(header.get("WINDOWW"), float(width))))
    win_h = int(round(finite_float(header.get("WINDOWH"), float(height))))
    x0 = int(np.clip(x0, 0, width - 1))
    y0 = int(np.clip(y0, 0, height - 1))
    x1 = int(np.clip(x0 + max(win_w, 1), x0 + 1, width))
    y1 = int(np.clip(y0 + max(win_h, 1), y0 + 1, height))
    return x0, y0, x1, y1


def _inside_window(x: float, y: float, bounds: tuple[int, int, int, int], margin: float = 2.0) -> bool:
    x0, y0, x1, y1 = bounds
    return (x0 + margin) <= float(x) < (x1 - margin) and (y0 + margin) <= float(y) < (y1 - margin)


def _header_xy(header: fits.Header, prefix: str, bounds: tuple[int, int, int, int]) -> tuple[float, float] | None:
    x = finite_float(header.get(f"{prefix}_X"))
    y = finite_float(header.get(f"{prefix}_Y"))
    if not np.isfinite(x) or not np.isfinite(y):
        return None
    if x <= 0.0 and y <= 0.0:
        return None
    if not _inside_window(x, y, bounds, margin=0.0):
        return None
    return x, y


def _pixel_scale_rad(header: fits.Header) -> float:
    px_microrad = finite_float(header.get("PXMRAD"), 4.95)
    if np.isfinite(px_microrad) and px_microrad > 0.0:
        return float(px_microrad) * 1.0e-6
    pixscale_arcsec = finite_float(header.get("PIXSCALE"), 1.02)
    return float(pixscale_arcsec) * math.pi / (180.0 * 3600.0)


def _clip_xy_to_window(x: float, y: float, bounds: tuple[int, int, int, int], margin: float) -> tuple[float, float]:
    x0, y0, x1, y1 = bounds
    return (
        float(np.clip(float(x), x0 + margin, x1 - 1 - margin)),
        float(np.clip(float(y), y0 + margin, y1 - 1 - margin)),
    )


def _synthetic_dim_vector(header: fits.Header, frame_index: int, range_km: float, cfg: SimulationConfig) -> tuple[float, float]:
    px_sep = float(cfg.dim_separation_km) / max(float(range_km), 1.0e-6) / max(_pixel_scale_rad(header), 1.0e-12)
    bore_ra = finite_float(header.get("BORERA"), 0.0)
    bore_dec = finite_float(header.get("BOREDEC"), 0.0)
    angle = math.radians((bore_ra + 0.37 * frame_index + 11.0 * math.sin(math.radians(bore_dec))) % 360.0)
    return float(px_sep * math.cos(angle)), float(px_sep * math.sin(angle))


def base_target_positions(
    header: fits.Header,
    shape: tuple[int, int],
    cfg: SimulationConfig,
    frame_index: int,
) -> dict[str, tuple[float, float, float]]:
    bounds = window_bounds(header, shape)
    margin = max(4.0, 4.0 * float(cfg.psf_sigma_px))
    did = _header_xy(header, "DID", bounds)
    dim = _header_xy(header, "DIM", bounds)
    x0, y0, x1, y1 = bounds
    did_range = finite_float(header.get("PSCRNG"), finite_float(header.get("SSCRNG"), 1.0))
    dim_range = finite_float(header.get("SSCRNG"), did_range)
    if not np.isfinite(dim_range) or dim_range <= 0.0:
        dim_range = did_range
    if did is None and dim is None:
        did = ((x0 + x1 - 1) / 2.0, (y0 + y1 - 1) / 2.0)
    if did is None and dim is not None:
        dx, dy = _synthetic_dim_vector(header, frame_index, did_range, cfg)
        did = (dim[0] - dx, dim[1] - dy)
    if dim is None and did is not None:
        dx, dy = _synthetic_dim_vector(header, frame_index, dim_range, cfg)
        dim = (did[0] + dx, did[1] + dy)
    assert did is not None and dim is not None
    did_x, did_y = _clip_xy_to_window(did[0], did[1], bounds, margin)
    dim_x, dim_y = _clip_xy_to_window(dim[0], dim[1], bounds, margin)
    return {
        "DID": (did_x, did_y, float(did_range)),
        "DIM": (dim_x, dim_y, float(dim_range)),
    }


def _draw_center(
    base_x: float,
    base_y: float,
    rng: np.random.Generator,
    integer_fraction: float,
    subpixel_sigma_px: float,
    bounds: tuple[int, int, int, int],
    margin: float,
) -> tuple[float, float, bool]:
    integer_center = bool(rng.random() < float(integer_fraction))
    ix = float(round(float(base_x)))
    iy = float(round(float(base_y)))
    if integer_center:
        x, y = ix, iy
    else:
        dx = float(np.clip(rng.normal(0.0, float(subpixel_sigma_px)), -0.49, 0.49))
        dy = float(np.clip(rng.normal(0.0, float(subpixel_sigma_px)), -0.49, 0.49))
        if abs(dx) < 1.0e-3:
            dx = 0.125
        if abs(dy) < 1.0e-3:
            dy = -0.125
        x, y = ix + dx, iy + dy
    x, y = _clip_xy_to_window(x, y, bounds, margin)
    if integer_center:
        x, y = float(round(x)), float(round(y))
    return float(x), float(y), integer_center


def _template_background_electrons(
    template: np.ndarray,
    header: fits.Header,
    cfg: SimulationConfig,
    bounds: tuple[int, int, int, int],
) -> np.ndarray:
    arr = np.asarray(template, dtype=np.float64)
    out = np.zeros_like(arr, dtype=np.float64)
    x0, y0, x1, y1 = bounds
    win = arr[y0:y1, x0:x1]
    pxout = finite_float(header.get("PXOUTWIN"), 32767.0)
    miss = finite_float(header.get("MISPXVAL"), -32768.0)
    valid = np.isfinite(win) & (win != pxout) & (win != miss) & (win >= 0.0)
    if not bool(valid.any()) or float(cfg.template_background_weight) <= 0.0:
        return out
    vals = win[valid]
    positive = vals[vals > 0.0]
    cap = float(np.percentile(positive, 98.0)) if positive.size else float(np.percentile(vals, 99.5))
    cap = max(cap, 1.0)
    clipped = np.clip(np.where(valid, win, 0.0), 0.0, cap)
    out[y0:y1, x0:x1] = clipped * float(cfg.gain_electrons_per_dn) * float(cfg.template_background_weight)
    return out


def _add_background_stars(
    electrons: np.ndarray,
    header: fits.Header,
    cfg: SimulationConfig,
    rng: np.random.Generator,
    bounds: tuple[int, int, int, int],
) -> None:
    count = max(0, int(cfg.background_star_count))
    if count == 0:
        return
    x0, y0, x1, y1 = bounds
    margin = max(3.0, 4.0 * float(cfg.psf_sigma_px))
    for _ in range(count):
        bx = rng.uniform(x0 + margin, max(x0 + margin + 1.0, x1 - margin))
        by = rng.uniform(y0 + margin, max(y0 + margin + 1.0, y1 - margin))
        x, y, _ = _draw_center(
            bx,
            by,
            rng,
            cfg.background_integer_fraction,
            cfg.subpixel_sigma_px,
            bounds,
            margin,
        )
        flux = float(rng.lognormal(
            mean=math.log(max(float(cfg.background_star_median_electrons), 1.0e-6)),
            sigma=max(float(cfg.background_star_log_sigma), 1.0e-6),
        ))
        add_integrated_gaussian_inplace(electrons, x, y, flux, cfg.psf_sigma_px)


_TYCHO2_CACHE: dict[tuple[str, str, float | None], Any] = {}


def _load_tycho2_for_config(cfg: SimulationConfig):
    from .tycho2_catalog import load_tycho2_catalog

    mag_limit = None if not np.isfinite(float(cfg.tycho2_mag_limit)) else float(cfg.tycho2_mag_limit)
    key = (str(cfg.tycho2_dir), str(cfg.tycho2_cache_path), mag_limit)
    if key not in _TYCHO2_CACHE:
        _TYCHO2_CACHE[key] = load_tycho2_catalog(
            cfg.tycho2_dir,
            cache_path=cfg.tycho2_cache_path,
            mag_limit=mag_limit,
        )
    return _TYCHO2_CACHE[key]


def _add_tycho2_background_stars(
    electrons: np.ndarray,
    header: fits.Header,
    template: np.ndarray,
    cfg: SimulationConfig,
    exposure_s: float,
) -> tuple[BackgroundStarTruth, ...]:
    from .tycho2_catalog import query_tycho2_in_dart_fov

    catalog = _load_tycho2_for_config(cfg)
    projected = query_tycho2_in_dart_fov(
        catalog,
        header,
        template=template,
        mag_limit=float(cfg.tycho2_mag_limit),
        margin_px=max(3.0, 4.0 * float(cfg.psf_sigma_px)),
        roll_deg=float(cfg.tycho2_roll_deg),
    )
    out: list[BackgroundStarTruth] = []
    for star in projected:
        signal = signal_electrons_from_magnitude(star.v_mag, exposure_s, cfg)
        snr = target_snr(signal, exposure_s, cfg)
        if snr < float(cfg.tycho2_min_snr):
            continue
        add_integrated_gaussian_inplace(electrons, star.x, star.y, signal, cfg.psf_sigma_px)
        out.append(BackgroundStarTruth(
            source_id=star.tyc_id,
            x=float(star.x),
            y=float(star.y),
            ra_deg=float(star.ra_deg),
            dec_deg=float(star.dec_deg),
            bt_mag=float(star.bt_mag),
            vt_mag=float(star.vt_mag),
            v_mag=float(star.v_mag),
            signal_electrons=float(signal),
            snr=float(snr),
        ))
    return tuple(out)


def _target_truths(
    header: fits.Header,
    shape: tuple[int, int],
    cfg: SimulationConfig,
    rng: np.random.Generator,
    frame_index: int,
) -> tuple[TargetTruth, ...]:
    bases = base_target_positions(header, shape, cfg, frame_index)
    bounds = window_bounds(header, shape)
    margin = max(4.0, 4.0 * float(cfg.psf_sigma_px))
    exposure_s = finite_float(header.get("EXPTIME"), 0.0)
    heliocentric_au = finite_float(header.get("PHDIST"), 1.0)
    phase_deg = finite_float(header.get("PSPHASE"), 0.0)
    out = []
    for name in cfg.visible_targets:
        base_x, base_y, range_km = bases[name]
        x, y, integer_center = _draw_center(
            base_x,
            base_y,
            rng,
            cfg.target_integer_fraction,
            cfg.subpixel_sigma_px,
            bounds,
            margin,
        )
        radius = cfg.did_radius_km if name == "DID" else cfg.dim_radius_km
        albedo = cfg.did_geometric_albedo if name == "DID" else cfg.dim_geometric_albedo
        mag = apparent_magnitude(
            range_km,
            sun_mag=cfg.sun_mag,
            geometric_albedo=albedo,
            radius_km=radius,
            heliocentric_au=heliocentric_au,
            phase_deg=phase_deg,
            phase_slope_mag_per_deg=cfg.phase_slope_mag_per_deg,
        )
        raw_signal = signal_electrons_from_magnitude(mag, exposure_s, cfg)
        signal = min(raw_signal, float(cfg.max_target_electrons))
        cand_x = float(x + rng.normal(0.0, cfg.candidate_error_sigma_px))
        cand_y = float(y + rng.normal(0.0, cfg.candidate_error_sigma_px))
        cand_x, cand_y = _clip_xy_to_window(cand_x, cand_y, bounds, margin=1.0)
        out.append(TargetTruth(
            name=name,
            x=float(x),
            y=float(y),
            integer_center=integer_center,
            range_km=float(range_km),
            apparent_mag=float(mag),
            signal_electrons=float(signal),
            snr=target_snr(signal, exposure_s, cfg),
            candidate_x=float(cand_x),
            candidate_y=float(cand_y),
        ))
    return tuple(out)


def build_simulated_header(
    template_header: fits.Header,
    truths: list[TargetTruth] | tuple[TargetTruth, ...],
    cfg: SimulationConfig,
    frame_index: int,
    background_stars: list[BackgroundStarTruth] | tuple[BackgroundStarTruth, ...] = (),
) -> fits.Header:
    h = template_header.copy()
    h["SIMULATE"] = (True, "synthetic DART/DRACO raw-like image")
    h["SIMMODEL"] = ("DARTPTV1", "DID/DIM point-target simulation model")
    h["SIMTARGS"] = (",".join(cfg.visible_targets), "visible simulated targets")
    h["BKGSMODE"] = (str(cfg.background_star_mode), "background star mode")
    h["TYCNUM"] = (int(len(background_stars)), "number of simulated Tycho-2 stars")
    h["SIMSEED"] = (int(cfg.seed), "simulation base random seed")
    h["SIMIDX"] = (int(frame_index), "simulation frame index")
    h["GAINEDN"] = (float(cfg.gain_electrons_per_dn), "simulation gain, electrons per DN")
    h["APTDIA"] = (float(cfg.aperture_m), "DRACO aperture diameter, m")
    h["OPTTHR"] = (float(cfg.optical_throughput), "optical throughput")
    h["QEFF"] = (float(cfg.quantum_efficiency), "quantum efficiency")
    h["PSFSIG"] = (float(cfg.psf_sigma_px), "Gaussian PSF sigma, pixels")
    h["RONOISE"] = (float(cfg.read_noise_e), "read noise, electrons")
    h["BKGSTAR"] = (
        int(cfg.background_star_count) if str(cfg.background_star_mode).strip().lower() == "random" else 0,
        "random simulated background star count",
    )
    h["MSKRAD"] = (float(cfg.mask_radius_px), "suggested post-detection mask radius, pixels")
    for truth in truths:
        prefix = truth.name.upper()
        h[f"{prefix}_X"] = (int(round(truth.x)), f"{prefix} rounded x, DART-compatible pixel")
        h[f"{prefix}_Y"] = (int(round(truth.y)), f"{prefix} rounded y, DART-compatible pixel")
        h[f"{prefix}_XF"] = (float(truth.x), f"{prefix} exact centroid x, pixel")
        h[f"{prefix}_YF"] = (float(truth.y), f"{prefix} exact centroid y, pixel")
        h[f"{prefix}_INT"] = (bool(truth.integer_center), f"{prefix} exact center is integer pixel")
        h[f"{prefix}_SNR"] = (float(truth.snr), f"{prefix} analytical aperture SNR")
        h[f"{prefix}_MAG"] = (float(truth.apparent_mag), f"{prefix} apparent magnitude")
        h[f"{prefix}_ELE"] = (float(truth.signal_electrons), f"{prefix} total signal electrons")
        h[f"{prefix}_CX"] = (float(truth.candidate_x), f"{prefix} simulated detected candidate x")
        h[f"{prefix}_CY"] = (float(truth.candidate_y), f"{prefix} simulated detected candidate y")
    for idx, star in enumerate(sorted(background_stars, key=lambda item: item.v_mag)[:8], start=1):
        prefix = f"TYC{idx}"
        h[f"{prefix}ID"] = (str(star.source_id), f"{prefix} Tycho-2 source id")
        h[f"{prefix}X"] = (float(star.x), f"{prefix} exact simulated x")
        h[f"{prefix}Y"] = (float(star.y), f"{prefix} exact simulated y")
        h[f"{prefix}V"] = (float(star.v_mag), f"{prefix} approximate Johnson V")
        h[f"{prefix}SNR"] = (float(star.snr), f"{prefix} simulated SNR")
    return h


def _label_rows(
    stem: str,
    fits_path: Path | None,
    template_path: Path | None,
    header: fits.Header,
    truths: tuple[TargetTruth, ...],
    cfg: SimulationConfig,
    frame_index: int,
) -> list[dict[str, Any]]:
    rows = []
    for truth in truths:
        rows.append({
            "rank": frame_index,
            "source_index": frame_index,
            "stem": stem,
            "target": truth.name,
            "image_fits": "" if fits_path is None else str(fits_path),
            "prev_image_fits": "",
            "next_image_fits": "",
            "template_raw_path": "" if template_path is None else str(template_path),
            "gt_x": f"{truth.x:.8f}",
            "gt_y": f"{truth.y:.8f}",
            "label_x": f"{truth.x:.8f}",
            "label_y": f"{truth.y:.8f}",
            "candidate_x": f"{truth.candidate_x:.8f}",
            "candidate_y": f"{truth.candidate_y:.8f}",
            "mask_radius_px": f"{cfg.mask_radius_px:.3f}",
            "integer_center": str(bool(truth.integer_center)),
            "range_km": f"{truth.range_km:.8f}",
            "apparent_mag": f"{truth.apparent_mag:.8f}",
            "signal_electrons": f"{truth.signal_electrons:.8f}",
            "snr": f"{truth.snr:.8f}",
            "exptime_s": f"{finite_float(header.get('EXPTIME'), 0.0):.10f}",
            "pdhist_au": f"{finite_float(header.get('PHDIST'), 1.0):.8f}",
            "phase_deg": f"{finite_float(header.get('PSPHASE'), 0.0):.8f}",
            "pixscale_urad": f"{finite_float(header.get('PXMRAD'), 4.95):.8f}",
        })
    return rows


def _star_rows(
    stem: str,
    fits_path: Path | None,
    template_path: Path | None,
    header: fits.Header,
    stars: tuple[BackgroundStarTruth, ...],
    cfg: SimulationConfig,
    frame_index: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for star_index, star in enumerate(stars):
        rows.append({
            "source_index": frame_index,
            "star_index": star_index,
            "stem": stem,
            "source_id": star.source_id,
            "image_fits": "" if fits_path is None else str(fits_path),
            "template_raw_path": "" if template_path is None else str(template_path),
            "ra_deg": f"{star.ra_deg:.10f}",
            "dec_deg": f"{star.dec_deg:.10f}",
            "gt_x": f"{star.x:.8f}",
            "gt_y": f"{star.y:.8f}",
            "bt_mag": f"{star.bt_mag:.5f}",
            "vt_mag": f"{star.vt_mag:.5f}",
            "v_mag": f"{star.v_mag:.5f}",
            "snr": f"{star.snr:.8f}",
            "signal_electrons": f"{star.signal_electrons:.8f}",
            "exptime_s": f"{finite_float(header.get('EXPTIME'), 0.0):.9f}",
            "pixscale_arcsec": f"{_pixel_scale_rad(header) * 180.0 * 3600.0 / math.pi:.8f}",
            "psf_sigma_px": f"{float(cfg.psf_sigma_px):.5f}",
            "background_star_mode": str(cfg.background_star_mode),
        })
    return rows


def simulate_frame(
    template_image: np.ndarray,
    template_header: fits.Header,
    cfg: SimulationConfig,
    frame_index: int,
    stem: str = "simulated",
    fits_path: Path | None = None,
    template_path: Path | None = None,
) -> SimulatedFrame:
    shape = image_shape_from_header(template_header, template_image)
    bounds = window_bounds(template_header, shape)
    rng = np.random.default_rng(int(cfg.seed) + int(frame_index) * 1009)
    pxout = finite_float(template_header.get("PXOUTWIN"), 32767.0)
    raw_bad_dn = 4095.0

    electrons = _template_background_electrons(template_image, template_header, cfg, bounds)
    x0, y0, x1, y1 = bounds
    exposure_s = finite_float(template_header.get("EXPTIME"), 0.0)
    sky_dark = (
        float(cfg.sky_background_e_per_pix_s) + float(cfg.dark_current_e_per_pix_s)
    ) * max(exposure_s, 0.0)
    if sky_dark > 0.0:
        electrons[y0:y1, x0:x1] += rng.poisson(sky_dark, size=(y1 - y0, x1 - x0))
    background_stars: tuple[BackgroundStarTruth, ...] = ()
    background_mode = str(cfg.background_star_mode).strip().lower()
    if background_mode == "random":
        _add_background_stars(electrons, template_header, cfg, rng, bounds)
    elif background_mode == "tycho2":
        background_stars = _add_tycho2_background_stars(
            electrons,
            template_header,
            template_image,
            cfg,
            exposure_s,
        )
    elif background_mode in {"none", "off", "disabled"}:
        background_stars = ()
    else:
        raise ValueError(f"Unsupported background_star_mode={cfg.background_star_mode!r}")

    truths = _target_truths(template_header, shape, cfg, rng, frame_index)
    for truth in truths:
        add_integrated_gaussian_inplace(electrons, truth.x, truth.y, truth.signal_electrons, cfg.psf_sigma_px)

    if float(cfg.read_noise_e) > 0.0:
        noise = rng.normal(0.0, float(cfg.read_noise_e), size=(y1 - y0, x1 - x0))
        electrons[y0:y1, x0:x1] += noise

    dn = np.full(shape, pxout, dtype=np.float64)
    window_dn = np.rint(np.clip(electrons[y0:y1, x0:x1] / float(cfg.gain_electrons_per_dn), 0.0, 4094.0))
    dn[y0:y1, x0:x1] = window_dn
    bad_fraction = max(float(cfg.random_bad_pixel_fraction), 0.0)
    if bad_fraction > 0.0:
        bad = rng.random(size=(y1 - y0, x1 - x0)) < bad_fraction
        dn[y0:y1, x0:x1][bad] = raw_bad_dn

    header = build_simulated_header(template_header, truths, cfg, frame_index, background_stars=background_stars)
    rows = _label_rows(stem, fits_path, template_path, header, truths, cfg, frame_index)
    star_rows = _star_rows(stem, fits_path, template_path, header, background_stars, cfg, frame_index)
    return SimulatedFrame(dn.astype(np.float32), header, truths, background_stars, rows, star_rows)


def _display_image(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image, dtype=np.float64)
    valid = np.isfinite(arr) & (arr >= 0.0) & (arr < 4095.0)
    out = np.zeros_like(arr, dtype=np.float32)
    if valid.any():
        lo, hi = np.percentile(arr[valid], [1.0, 99.8])
        if hi <= lo:
            hi = lo + 1.0
        out = np.clip((arr - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)
        out[~valid] = 0.0
    return np.flipud(out)


def write_preview_png(
    path: Path,
    image: np.ndarray,
    truths: tuple[TargetTruth, ...],
    background_stars: tuple[BackgroundStarTruth, ...] = (),
) -> None:
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(4.0, 4.0), constrained_layout=True)
    ax.imshow(_display_image(image), cmap="magma", origin="upper", interpolation="nearest")
    height = image.shape[0]
    colors = {"DID": "#2BD6FF", "DIM": "#FFE15B"}
    for truth in truths:
        ax.scatter([truth.x], [height - 1 - truth.y], marker="+", s=54, c=colors.get(truth.name, "#FFFFFF"), linewidths=1.4)
        ax.text(
            truth.x + 5,
            height - 1 - truth.y + 5,
            truth.name,
            color=colors.get(truth.name, "#FFFFFF"),
            fontsize=7,
            weight="bold",
        )
    for star in background_stars:
        ax.scatter(
            [star.x],
            [height - 1 - star.y],
            marker="o",
            s=22,
            facecolors="none",
            edgecolors="#F5F7FF",
            linewidths=0.7,
            alpha=0.9,
        )
        ax.text(
            star.x + 3,
            height - 1 - star.y + 4,
            f"TYC {star.v_mag:.1f}",
            color="#F5F7FF",
            fontsize=5.5,
            alpha=0.85,
        )
    ax.set_xticks([])
    ax.set_yticks([])
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_label_xml(
    path: Path,
    fits_name: str,
    header: fits.Header,
    truths: tuple[TargetTruth, ...],
    background_stars: tuple[BackgroundStarTruth, ...] = (),
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    root = ET.Element("Product_Observational")
    ET.SubElement(root, "file_name").text = fits_name
    ET.SubElement(root, "simulation_model").text = str(header.get("SIMMODEL", "DARTPTV1"))
    obs = ET.SubElement(root, "Observation_Area")
    target_names = [truth.name for truth in truths]
    ET.SubElement(obs, "target_name").text = ",".join(target_names)
    ET.SubElement(obs, "exposure_time").text = str(header.get("EXPTIME", ""))
    ET.SubElement(obs, "gain").text = str(header.get("GAIN", ""))
    geom = ET.SubElement(obs, "Geometry")
    for key in ("PHDIST", "PSCRNG", "SSCRNG", "PSPHASE", "BORERA", "BOREDEC"):
        if key in header:
            ET.SubElement(geom, key.lower()).text = str(header[key])
    labels = ET.SubElement(root, "Centroid_Label")
    for truth in truths:
        node = ET.SubElement(labels, "target", name=truth.name)
        for key, value in asdict(truth).items():
            ET.SubElement(node, key).text = str(value)
    stars = ET.SubElement(root, "Background_Star_Label")
    for star in background_stars:
        node = ET.SubElement(stars, "star", source_id=star.source_id)
        for key, value in asdict(star).items():
            ET.SubElement(node, key).text = str(value)
    tree = ET.ElementTree(root)
    tree.write(path, encoding="utf-8", xml_declaration=True)


def _selected_raw_paths(raw_dir: Path, glob: str, max_frames: int, start_index: int) -> list[Path]:
    files = sorted(raw_dir.glob(glob))
    files = [p for p in files if p.is_file()]
    if start_index > 0:
        files = files[start_index:]
    if max_frames <= 0 or max_frames >= len(files):
        return files
    indices = np.linspace(0, len(files) - 1, int(max_frames), dtype=int)
    return [files[int(i)] for i in indices]


def _write_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        raise ValueError("No rows to write")
    by_target: dict[str, list[int]] = {}
    for idx, row in enumerate(rows):
        by_target.setdefault(str(row["target"]), []).append(idx)
    for indices in by_target.values():
        for pos, idx in enumerate(indices):
            rows[idx]["prev_image_fits"] = rows[indices[max(0, pos - 1)]]["image_fits"]
            rows[idx]["next_image_fits"] = rows[indices[min(len(indices) - 1, pos + 1)]]["image_fits"]
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _write_optional_manifest(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _header_to_text(header: fits.Header) -> str:
    return header.tostring(sep="\n", endcard=True, padding=False)


def normalize_visible_targets(value: str | tuple[str, ...] | list[str]) -> tuple[str, ...]:
    if isinstance(value, str):
        raw_targets = [part.strip().upper() for part in value.replace(";", ",").split(",")]
    else:
        raw_targets = [str(part).strip().upper() for part in value]
    targets = tuple(dict.fromkeys(part for part in raw_targets if part))
    allowed = {"DID", "DIM"}
    if not targets:
        raise ValueError("At least one visible target is required")
    invalid = [target for target in targets if target not in allowed]
    if invalid:
        raise ValueError(f"Unsupported visible target(s): {', '.join(invalid)}")
    return targets


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Simulate DART/DRACO raw-like DID/DIM point-target frames.")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--glob", default="*_raw.fits")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--max-frames", type=int, default=100, help="0 means all matching frames.")
    parser.add_argument("--start-index", type=int, default=1)
    parser.add_argument("--seed", type=int, default=SimulationConfig.seed)
    parser.add_argument(
        "--targets",
        default=",".join(SimulationConfig.visible_targets),
        help="Comma-separated visible simulated targets: DID, DIM, or DID,DIM.",
    )
    parser.add_argument("--target-integer-fraction", type=float, default=SimulationConfig.target_integer_fraction)
    parser.add_argument("--subpixel-sigma-px", type=float, default=SimulationConfig.subpixel_sigma_px)
    parser.add_argument(
        "--background-star-mode",
        choices=["random", "tycho2", "none"],
        default=SimulationConfig.background_star_mode,
    )
    parser.add_argument("--background-star-count", type=int, default=SimulationConfig.background_star_count)
    parser.add_argument("--template-background-weight", type=float, default=SimulationConfig.template_background_weight)
    parser.add_argument("--tycho2-dir", default=SimulationConfig.tycho2_dir)
    parser.add_argument("--tycho2-cache-path", default=SimulationConfig.tycho2_cache_path)
    parser.add_argument("--tycho2-mag-limit", type=float, default=SimulationConfig.tycho2_mag_limit)
    parser.add_argument("--tycho2-min-snr", type=float, default=SimulationConfig.tycho2_min_snr)
    parser.add_argument("--tycho2-roll-deg", type=float, default=SimulationConfig.tycho2_roll_deg)
    parser.add_argument("--read-noise-e", type=float, default=SimulationConfig.read_noise_e)
    parser.add_argument("--sky-background-e-per-pix-s", type=float, default=SimulationConfig.sky_background_e_per_pix_s)
    parser.add_argument("--gain-electrons-per-dn", type=float, default=SimulationConfig.gain_electrons_per_dn)
    parser.add_argument("--psf-sigma-px", type=float, default=SimulationConfig.psf_sigma_px)
    parser.add_argument("--preview-limit", type=int, default=24)
    return parser.parse_args()


def config_from_args(args: argparse.Namespace) -> SimulationConfig:
    return SimulationConfig(
        seed=int(args.seed),
        visible_targets=normalize_visible_targets(args.targets),
        target_integer_fraction=float(args.target_integer_fraction),
        subpixel_sigma_px=float(args.subpixel_sigma_px),
        background_star_mode=str(args.background_star_mode),
        background_star_count=int(args.background_star_count),
        template_background_weight=float(args.template_background_weight),
        tycho2_dir=str(args.tycho2_dir),
        tycho2_cache_path=str(args.tycho2_cache_path),
        tycho2_mag_limit=float(args.tycho2_mag_limit),
        tycho2_min_snr=float(args.tycho2_min_snr),
        tycho2_roll_deg=float(args.tycho2_roll_deg),
        read_noise_e=float(args.read_noise_e),
        sky_background_e_per_pix_s=float(args.sky_background_e_per_pix_s),
        gain_electrons_per_dn=float(args.gain_electrons_per_dn),
        psf_sigma_px=float(args.psf_sigma_px),
    )


def run_simulation(args: argparse.Namespace) -> dict[str, Any]:
    cfg = config_from_args(args)
    out_dir = args.output_dir
    fits_dir = out_dir / "fits"
    xml_dir = out_dir / "xml"
    header_dir = out_dir / "headers"
    preview_dir = out_dir / "preview"
    for path in (fits_dir, xml_dir, header_dir, preview_dir):
        path.mkdir(parents=True, exist_ok=True)
    paths = _selected_raw_paths(args.raw_dir, args.glob, int(args.max_frames), int(args.start_index))
    if not paths:
        raise FileNotFoundError(f"No raw FITS matched {args.raw_dir / args.glob}")

    rows: list[dict[str, Any]] = []
    star_rows: list[dict[str, Any]] = []
    written = []
    for frame_index, raw_path in enumerate(paths):
        with fits.open(raw_path, memmap=False) as hdul:
            template_image = np.asarray(hdul[0].data, dtype=np.float32)
            template_header = hdul[0].header.copy()
        stem = raw_path.name.replace("_raw.fits", "_sim_raw")
        fits_path = fits_dir / f"{stem}.fits"
        frame = simulate_frame(
            template_image,
            template_header,
            cfg,
            frame_index,
            stem=stem,
            fits_path=fits_path,
            template_path=raw_path,
        )
        fits.PrimaryHDU(frame.image.astype(np.float32), header=frame.header).writeto(fits_path, overwrite=True)
        (header_dir / f"{stem}.hdr").write_text(_header_to_text(frame.header), encoding="utf-8")
        write_label_xml(xml_dir / f"{stem}.xml", fits_path.name, frame.header, frame.truths, frame.background_stars)
        if frame_index < int(args.preview_limit):
            write_preview_png(preview_dir / f"{stem}.png", frame.image, frame.truths, frame.background_stars)
        rows.extend(frame.label_rows)
        star_rows.extend(frame.star_rows)
        written.append(str(fits_path))

    manifest_path = out_dir / "simulated_manifest.csv"
    _write_manifest(manifest_path, rows)
    star_manifest_path = out_dir / "simulated_star_manifest.csv"
    _write_optional_manifest(
        star_manifest_path,
        star_rows,
        [
            "source_index",
            "star_index",
            "stem",
            "source_id",
            "image_fits",
            "template_raw_path",
            "ra_deg",
            "dec_deg",
            "gt_x",
            "gt_y",
            "bt_mag",
            "vt_mag",
            "v_mag",
            "snr",
            "signal_electrons",
            "exptime_s",
            "pixscale_arcsec",
            "psf_sigma_px",
            "background_star_mode",
        ],
    )
    config_path = out_dir / "simulation_config.json"
    config_path.write_text(json.dumps(asdict(cfg), indent=2, ensure_ascii=False), encoding="utf-8")
    summary = {
        "frame_count": len(written),
        "label_count": len(rows),
        "background_star_count": len(star_rows),
        "output_dir": str(out_dir),
        "manifest": str(manifest_path),
        "star_manifest": str(star_manifest_path),
        "config": str(config_path),
        "fits_dir": str(fits_dir),
        "xml_dir": str(xml_dir),
        "header_dir": str(header_dir),
        "preview_dir": str(preview_dir),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / "output" / ".matplotlib"))
    summary = run_simulation(parse_args())
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
