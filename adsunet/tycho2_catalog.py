from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from astropy.io import fits
from scipy.spatial import cKDTree

from .dart_raw_simulator import finite_float, image_shape_from_header, window_bounds


DEFAULT_TYCHO2_DIR = Path(r"E:\Datasets\Tycho2\I_259")
DEFAULT_TYCHO2_CACHE = Path("output/tycho2_cache/tycho2_main_catalog.npz")


@dataclass(frozen=True)
class Tycho2Catalog:
    tyc1: np.ndarray
    tyc2: np.ndarray
    tyc3: np.ndarray
    ra_deg: np.ndarray
    dec_deg: np.ndarray
    pm_ra_masyr: np.ndarray
    pm_dec_masyr: np.ndarray
    bt_mag: np.ndarray
    vt_mag: np.ndarray
    v_mag: np.ndarray

    def __len__(self) -> int:
        return int(self.ra_deg.size)


@dataclass(frozen=True)
class ProjectedTychoStar:
    tyc_id: str
    ra_deg: float
    dec_deg: float
    x: float
    y: float
    bt_mag: float
    vt_mag: float
    v_mag: float
    signal_electrons: float = 0.0
    snr: float = 0.0


_TREE_CACHE: dict[int, cKDTree] = {}


def _parse_float(text: str) -> float:
    stripped = text.strip()
    if not stripped:
        return float("nan")
    try:
        return float(stripped)
    except ValueError:
        return float("nan")


def _parse_int(text: str, default: int = -1) -> int:
    stripped = text.strip()
    if not stripped:
        return int(default)
    try:
        return int(stripped)
    except ValueError:
        return int(default)


def johnson_v_from_tycho(bt_mag: float, vt_mag: float) -> float:
    bt = float(bt_mag)
    vt = float(vt_mag)
    if np.isfinite(bt) and np.isfinite(vt):
        return float(vt - 0.090 * (bt - vt))
    if np.isfinite(vt):
        return vt
    if np.isfinite(bt):
        return bt
    return float("nan")


def parse_tycho2_line(line: str) -> dict[str, float | int]:
    """Parse one fixed-width Tycho-2 main-catalogue row."""
    return {
        "tyc1": _parse_int(line[0:4]),
        "tyc2": _parse_int(line[5:10]),
        "tyc3": _parse_int(line[11:12]),
        "ra_deg": _parse_float(line[15:27]),
        "dec_deg": _parse_float(line[28:40]),
        "pm_ra_masyr": _parse_float(line[41:48]),
        "pm_dec_masyr": _parse_float(line[49:56]),
        "bt_mag": _parse_float(line[110:116]),
        "vt_mag": _parse_float(line[123:129]),
    }


def tycho2_data_files(tycho_dir: str | Path) -> list[Path]:
    root = Path(tycho_dir)
    files = sorted(root.glob("tyc2.dat.*"))
    return [path for path in files if path.is_file() and not path.name.endswith(".gz")]


def load_tycho2_catalog(
    tycho_dir: str | Path = DEFAULT_TYCHO2_DIR,
    *,
    cache_path: str | Path | None = DEFAULT_TYCHO2_CACHE,
    mag_limit: float | None = None,
) -> Tycho2Catalog:
    cache = None if cache_path is None else Path(cache_path)
    if cache is not None and cache.exists():
        data = np.load(cache)
        catalog = Tycho2Catalog(
            tyc1=data["tyc1"],
            tyc2=data["tyc2"],
            tyc3=data["tyc3"],
            ra_deg=data["ra_deg"],
            dec_deg=data["dec_deg"],
            pm_ra_masyr=data["pm_ra_masyr"],
            pm_dec_masyr=data["pm_dec_masyr"],
            bt_mag=data["bt_mag"],
            vt_mag=data["vt_mag"],
            v_mag=data["v_mag"],
        )
        return _filter_catalog_by_mag(catalog, mag_limit)

    files = tycho2_data_files(tycho_dir)
    if not files:
        raise FileNotFoundError(f"No Tycho-2 tyc2.dat.* files found under {tycho_dir}")

    tyc1: list[int] = []
    tyc2: list[int] = []
    tyc3: list[int] = []
    ra: list[float] = []
    dec: list[float] = []
    pm_ra: list[float] = []
    pm_dec: list[float] = []
    bt: list[float] = []
    vt: list[float] = []
    v: list[float] = []
    for path in files:
        with path.open("r", encoding="ascii", errors="replace") as handle:
            for line in handle:
                row = parse_tycho2_line(line)
                ra_deg = float(row["ra_deg"])
                dec_deg = float(row["dec_deg"])
                if not (np.isfinite(ra_deg) and np.isfinite(dec_deg)):
                    continue
                bt_mag = float(row["bt_mag"])
                vt_mag = float(row["vt_mag"])
                v_mag = johnson_v_from_tycho(bt_mag, vt_mag)
                if not np.isfinite(v_mag):
                    continue
                tyc1.append(int(row["tyc1"]))
                tyc2.append(int(row["tyc2"]))
                tyc3.append(int(row["tyc3"]))
                ra.append(ra_deg)
                dec.append(dec_deg)
                pm_ra.append(float(row["pm_ra_masyr"]))
                pm_dec.append(float(row["pm_dec_masyr"]))
                bt.append(bt_mag)
                vt.append(vt_mag)
                v.append(v_mag)

    catalog = Tycho2Catalog(
        tyc1=np.asarray(tyc1, dtype=np.int32),
        tyc2=np.asarray(tyc2, dtype=np.int32),
        tyc3=np.asarray(tyc3, dtype=np.int16),
        ra_deg=np.asarray(ra, dtype=np.float64),
        dec_deg=np.asarray(dec, dtype=np.float64),
        pm_ra_masyr=np.asarray(pm_ra, dtype=np.float32),
        pm_dec_masyr=np.asarray(pm_dec, dtype=np.float32),
        bt_mag=np.asarray(bt, dtype=np.float32),
        vt_mag=np.asarray(vt, dtype=np.float32),
        v_mag=np.asarray(v, dtype=np.float32),
    )
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            cache,
            tyc1=catalog.tyc1,
            tyc2=catalog.tyc2,
            tyc3=catalog.tyc3,
            ra_deg=catalog.ra_deg,
            dec_deg=catalog.dec_deg,
            pm_ra_masyr=catalog.pm_ra_masyr,
            pm_dec_masyr=catalog.pm_dec_masyr,
            bt_mag=catalog.bt_mag,
            vt_mag=catalog.vt_mag,
            v_mag=catalog.v_mag,
        )
    return _filter_catalog_by_mag(catalog, mag_limit)


def _filter_catalog_by_mag(catalog: Tycho2Catalog, mag_limit: float | None) -> Tycho2Catalog:
    if mag_limit is None:
        return catalog
    valid = catalog.v_mag <= float(mag_limit)
    return Tycho2Catalog(
        tyc1=catalog.tyc1[valid],
        tyc2=catalog.tyc2[valid],
        tyc3=catalog.tyc3[valid],
        ra_deg=catalog.ra_deg[valid],
        dec_deg=catalog.dec_deg[valid],
        pm_ra_masyr=catalog.pm_ra_masyr[valid],
        pm_dec_masyr=catalog.pm_dec_masyr[valid],
        bt_mag=catalog.bt_mag[valid],
        vt_mag=catalog.vt_mag[valid],
        v_mag=catalog.v_mag[valid],
    )


def decimal_year_from_header(header: fits.Header) -> float:
    text = str(header.get("DATE", "")).strip()
    if len(text) >= 10:
        try:
            year = int(text[0:4])
            month = int(text[5:7])
            day = int(text[8:10])
            days_in_month = [31, 29 if _is_leap_year(year) else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
            doy = day + sum(days_in_month[: month - 1])
            return float(year + (doy - 0.5) / (366 if _is_leap_year(year) else 365))
        except ValueError:
            pass
    return 2000.0


def _is_leap_year(year: int) -> bool:
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


def propagate_tycho_positions(
    catalog: Tycho2Catalog,
    epoch_year: float,
) -> tuple[np.ndarray, np.ndarray]:
    dt = float(epoch_year) - 2000.0
    dec_rad = np.deg2rad(catalog.dec_deg)
    cos_dec = np.clip(np.cos(dec_rad), 1.0e-6, None)
    dra_deg = (np.nan_to_num(catalog.pm_ra_masyr, nan=0.0) * dt) / (1000.0 * 3600.0 * cos_dec)
    ddec_deg = (np.nan_to_num(catalog.pm_dec_masyr, nan=0.0) * dt) / (1000.0 * 3600.0)
    return (catalog.ra_deg + dra_deg) % 360.0, np.clip(catalog.dec_deg + ddec_deg, -90.0, 90.0)


def _unit_vectors(ra_deg: np.ndarray, dec_deg: np.ndarray) -> np.ndarray:
    ra = np.deg2rad(np.asarray(ra_deg, dtype=np.float64))
    dec = np.deg2rad(np.asarray(dec_deg, dtype=np.float64))
    cos_dec = np.cos(dec)
    return np.column_stack((cos_dec * np.cos(ra), cos_dec * np.sin(ra), np.sin(dec)))


def _catalog_tree(catalog: Tycho2Catalog) -> cKDTree:
    key = id(catalog)
    if key not in _TREE_CACHE:
        _TREE_CACHE[key] = cKDTree(_unit_vectors(catalog.ra_deg, catalog.dec_deg))
    return _TREE_CACHE[key]


def project_icrs_to_detector(
    ra_deg: np.ndarray,
    dec_deg: np.ndarray,
    header: fits.Header,
    shape: tuple[int, int],
    *,
    roll_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    bore_ra = finite_float(header.get("BORERA"), float("nan"))
    bore_dec = finite_float(header.get("BOREDEC"), float("nan"))
    if not (np.isfinite(bore_ra) and np.isfinite(bore_dec)):
        raise ValueError("Header needs finite BORERA/BOREDEC for star-catalog projection")
    px_rad = _pixel_scale_rad_from_header(header)
    width = int(shape[1])
    height = int(shape[0])
    cx = (width - 1.0) / 2.0
    cy = (height - 1.0) / 2.0

    dra = ((np.asarray(ra_deg, dtype=np.float64) - bore_ra + 180.0) % 360.0) - 180.0
    ddec = np.asarray(dec_deg, dtype=np.float64) - bore_dec
    xi = np.deg2rad(dra) * math.cos(math.radians(bore_dec))
    eta = np.deg2rad(ddec)
    roll = math.radians(float(roll_deg))
    xi_r = xi * math.cos(roll) - eta * math.sin(roll)
    eta_r = xi * math.sin(roll) + eta * math.cos(roll)
    x = cx - xi_r / px_rad
    y = cy - eta_r / px_rad
    return x, y


def _pixel_scale_rad_from_header(header: fits.Header) -> float:
    px_microrad = finite_float(header.get("PXMRAD"), 4.95)
    if np.isfinite(px_microrad) and px_microrad > 0.0:
        return float(px_microrad) * 1.0e-6
    pixscale_arcsec = finite_float(header.get("PIXSCALE"), 1.02)
    return float(pixscale_arcsec) * math.pi / (180.0 * 3600.0)


def query_tycho2_in_dart_fov(
    catalog: Tycho2Catalog,
    header: fits.Header,
    *,
    template: np.ndarray | None = None,
    mag_limit: float | None = None,
    margin_px: float = 6.0,
    roll_deg: float = 0.0,
    epoch_year: float | None = None,
) -> list[ProjectedTychoStar]:
    shape = image_shape_from_header(header, template)
    bounds = window_bounds(header, shape)
    epoch = decimal_year_from_header(header) if epoch_year is None else float(epoch_year)
    bore_ra = finite_float(header.get("BORERA"), 0.0)
    bore_dec = finite_float(header.get("BOREDEC"), 0.0)
    half_diag_rad = _fov_half_diagonal_rad(header, shape) + 2.0 * _pixel_scale_rad_from_header(header) * max(float(margin_px), 0.0)
    query_radius = 2.0 * math.sin(0.5 * max(half_diag_rad * 1.05, half_diag_rad + math.radians(0.01)))
    center_vec = _unit_vectors(np.asarray([bore_ra]), np.asarray([bore_dec]))[0]
    candidate_idx = np.asarray(_catalog_tree(catalog).query_ball_point(center_vec, query_radius), dtype=np.int64)
    if candidate_idx.size == 0:
        return []

    if mag_limit is not None:
        candidate_idx = candidate_idx[catalog.v_mag[candidate_idx] <= float(mag_limit)]
    if candidate_idx.size == 0:
        return []

    sub_catalog = Tycho2Catalog(
        tyc1=catalog.tyc1[candidate_idx],
        tyc2=catalog.tyc2[candidate_idx],
        tyc3=catalog.tyc3[candidate_idx],
        ra_deg=catalog.ra_deg[candidate_idx],
        dec_deg=catalog.dec_deg[candidate_idx],
        pm_ra_masyr=catalog.pm_ra_masyr[candidate_idx],
        pm_dec_masyr=catalog.pm_dec_masyr[candidate_idx],
        bt_mag=catalog.bt_mag[candidate_idx],
        vt_mag=catalog.vt_mag[candidate_idx],
        v_mag=catalog.v_mag[candidate_idx],
    )
    ra, dec = propagate_tycho_positions(sub_catalog, epoch)
    dra = np.abs(((ra - bore_ra + 180.0) % 360.0) - 180.0)
    dec_margin_deg = math.degrees(half_diag_rad)
    ra_margin_deg = dec_margin_deg / max(math.cos(math.radians(bore_dec)), 0.05)
    rough = (dra <= ra_margin_deg) & (np.abs(dec - bore_dec) <= dec_margin_deg)
    if mag_limit is not None:
        rough &= sub_catalog.v_mag <= float(mag_limit)
    if not bool(rough.any()):
        return []

    idx = np.nonzero(rough)[0]
    x, y = project_icrs_to_detector(ra[idx], dec[idx], header, shape, roll_deg=roll_deg)
    x0, y0, x1, y1 = bounds
    inside = (
        (x >= x0 + float(margin_px))
        & (x < x1 - float(margin_px))
        & (y >= y0 + float(margin_px))
        & (y < y1 - float(margin_px))
    )
    out: list[ProjectedTychoStar] = []
    for i, px, py in zip(idx[inside], x[inside], y[inside]):
        out.append(ProjectedTychoStar(
            tyc_id=f"TYC {int(sub_catalog.tyc1[i])}-{int(sub_catalog.tyc2[i])}-{int(sub_catalog.tyc3[i])}",
            ra_deg=float(ra[i]),
            dec_deg=float(dec[i]),
            x=float(px),
            y=float(py),
            bt_mag=float(sub_catalog.bt_mag[i]),
            vt_mag=float(sub_catalog.vt_mag[i]),
            v_mag=float(sub_catalog.v_mag[i]),
        ))
    return sorted(out, key=lambda star: star.v_mag)


def _fov_half_diagonal_rad(header: fits.Header, shape: tuple[int, int]) -> float:
    x0, y0, x1, y1 = window_bounds(header, shape)
    diag_px = math.hypot(x1 - x0, y1 - y0)
    return 0.5 * diag_px * _pixel_scale_rad_from_header(header)


def iter_projected_star_rows(stars: Iterable[ProjectedTychoStar]) -> list[dict[str, float | str]]:
    return [
        {
            "source_id": star.tyc_id,
            "ra_deg": star.ra_deg,
            "dec_deg": star.dec_deg,
            "x": star.x,
            "y": star.y,
            "bt_mag": star.bt_mag,
            "vt_mag": star.vt_mag,
            "v_mag": star.v_mag,
            "signal_electrons": star.signal_electrons,
            "snr": star.snr,
        }
        for star in stars
    ]
