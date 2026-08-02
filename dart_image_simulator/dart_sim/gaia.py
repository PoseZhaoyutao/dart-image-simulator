"""Import a real Gaia star catalog and project it into detector pixels.

The user supplies a field centre (RA/Dec), a cone radius, a magnitude limit and
a roll; this module queries Gaia (via ``astroquery.gaia``), projects the returned
stars onto the detector with a gnomonic (tangent-plane) projection at the field
centre, and writes a ``csv_pixel`` catalog (``name,x,y,apparent_magnitude``).
The simulator then renders only the stars that meet the imaging SNR criterion.

The network query is injected via ``fetch`` so the projection and catalog logic
are fully unit-testable without touching the network.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

# (ra_deg, dec_deg, magnitude)
GaiaStar = tuple[float, float, float]
GaiaFetch = Callable[[float, float, float, float, int], list[GaiaStar]]


@dataclass(frozen=True)
class GaiaQueryRecord:
    """Provenance record for a Gaia cone-search query.

    Captures every parameter needed to determine whether two runs used
    the exact same query result, plus hashes of the raw and filtered
    star lists.
    """

    center_ra_deg: float
    center_dec_deg: float
    radius_deg: float
    mag_limit: float
    row_limit: int
    raw_row_count: int
    filtered_row_count: int
    result_hash: str
    cache_key: tuple | None = None
    cache_hit: bool = False


def _default_fetch(
    ra_deg: float, dec_deg: float, radius_deg: float, mag_limit: float, row_limit: int
) -> list[GaiaStar]:
    try:
        from astroquery.gaia import Gaia  # imported lazily; optional dependency
    except ModuleNotFoundError as exc:  # pragma: no cover - environment-specific
        raise ModuleNotFoundError(
            "Gaia import needs the 'astroquery' package, which is not installed "
            "in the Python running this app. Install it into the SAME interpreter "
            "that launches Streamlit, e.g. `pip install astroquery` (or "
            "`pip install -e \".[gui]\"`), or launch the workbench from an "
            "environment that has it (e.g. conda env 'dart-adsunet')."
        ) from exc

    adql = (
        f"SELECT TOP {int(row_limit)} ra, dec, phot_g_mean_mag "
        "FROM gaiadr3.gaia_source "
        "WHERE phot_g_mean_mag IS NOT NULL "
        f"AND phot_g_mean_mag < {float(mag_limit)} "
        "AND 1 = CONTAINS(POINT('ICRS', ra, dec), "
        f"CIRCLE('ICRS', {float(ra_deg)}, {float(dec_deg)}, {float(radius_deg)}))"
    )
    # Use the synchronous TAP endpoint: the async endpoint (launch_job_async) is
    # currently unstable for these cone searches and frequently returns HTTP 500
    # during the Gaia DR4 archive transition. Synchronous queries (row-capped by
    # TOP) are reliable for the small fields this tool projects onto one detector.
    try:
        job = Gaia.launch_job(adql)
    except Exception:
        job = Gaia.launch_job_async(adql)
    table = job.get_results()
    out: list[GaiaStar] = []
    for row in table:
        out.append(
            (float(row["ra"]), float(row["dec"]), float(row["phot_g_mean_mag"]))
        )
    return out


def query_gaia_cone(
    ra_deg: float,
    dec_deg: float,
    radius_deg: float,
    mag_limit: float,
    *,
    row_limit: int = 3000,
    fetch: GaiaFetch | None = None,
) -> list[GaiaStar]:
    """Cone-search Gaia and return ``(ra, dec, G-mag)`` tuples."""

    if radius_deg <= 0:
        raise ValueError("radius_deg must be positive")
    return (fetch or _default_fetch)(
        float(ra_deg), float(dec_deg), float(radius_deg), float(mag_limit), int(row_limit)
    )


def project_to_pixels(
    stars: Sequence[GaiaStar],
    center_ra_deg: float,
    center_dec_deg: float,
    width: int,
    height: int,
    pixel_scale_rad: float,
    *,
    roll_deg: float = 0.0,
    margin_px: float = 0.0,
) -> list[dict]:
    """Gnomonic (tangent-plane) projection of sky stars onto detector pixels.

    The tangent point is the field centre, which maps to the principal point
    (image centre), matching the simulator's camera convention.
    """

    if pixel_scale_rad <= 0:
        raise ValueError("pixel_scale_rad must be positive")
    ra0 = math.radians(center_ra_deg)
    dec0 = math.radians(center_dec_deg)
    roll = math.radians(roll_deg)
    cx = (width - 1) / 2.0
    cy = (height - 1) / 2.0
    rows: list[dict] = []
    for index, (ra, dec, mag) in enumerate(stars):
        a = math.radians(ra)
        d = math.radians(dec)
        cosc = math.sin(dec0) * math.sin(d) + math.cos(dec0) * math.cos(d) * math.cos(a - ra0)
        if cosc <= 0:  # more than 90 deg away / behind the tangent plane
            continue
        xi = math.cos(d) * math.sin(a - ra0) / cosc
        eta = (
            math.cos(dec0) * math.sin(d)
            - math.sin(dec0) * math.cos(d) * math.cos(a - ra0)
        ) / cosc
        xi_r = xi * math.cos(roll) - eta * math.sin(roll)
        eta_r = xi * math.sin(roll) + eta * math.cos(roll)
        x = cx - xi_r / pixel_scale_rad
        y = cy - eta_r / pixel_scale_rad
        if -margin_px <= x < width + margin_px and -margin_px <= y < height + margin_px:
            rows.append(
                {
                    "name": f"GAIA_{index:05d}",
                    "x": round(float(x), 4),
                    "y": round(float(y), 4),
                    "apparent_magnitude": round(float(mag), 4),
                }
            )
    return rows


def _stars_hash(stars: Sequence[GaiaStar]) -> str:
    """SHA-256 of the raw star list (ra, dec, mag triples)."""
    payload = json.dumps(
        [[float(r), float(d), float(m)] for r, d, m in stars],
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_gaia_pixel_catalog(
    center_ra_deg: float,
    center_dec_deg: float,
    radius_deg: float,
    mag_limit: float,
    width: int,
    height: int,
    pixel_scale_rad: float,
    *,
    roll_deg: float = 0.0,
    row_limit: int = 3000,
    fetch: GaiaFetch | None = None,
    return_record: bool = False,
    cache_key: tuple | None = None,
    cache_hit: bool = False,
) -> list[dict] | tuple[list[dict], GaiaQueryRecord]:
    """Query Gaia and project to in-frame pixel catalog rows.

    When *return_record* is True, returns ``(rows, record)`` where
    *record* is a :class:`GaiaQueryRecord` capturing the full query
    provenance for traceability.
    """

    stars = query_gaia_cone(
        center_ra_deg, center_dec_deg, radius_deg, mag_limit,
        row_limit=row_limit, fetch=fetch,
    )
    rows = project_to_pixels(
        stars, center_ra_deg, center_dec_deg, width, height, pixel_scale_rad,
        roll_deg=roll_deg,
    )
    if not return_record:
        return rows
    record = GaiaQueryRecord(
        center_ra_deg=float(center_ra_deg),
        center_dec_deg=float(center_dec_deg),
        radius_deg=float(radius_deg),
        mag_limit=float(mag_limit),
        row_limit=int(row_limit),
        raw_row_count=len(stars),
        filtered_row_count=len(rows),
        result_hash=_stars_hash(stars),
        cache_key=cache_key,
        cache_hit=cache_hit,
    )
    return rows, record


def write_pixel_catalog_csv(rows: Sequence[dict], path: str | Path) -> Path:
    """Write projected pixel catalog rows as a csv_pixel catalog file."""

    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["name", "x", "y", "apparent_magnitude"]
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return out


def pixel_scale_rad(pixel_pitch_um: float, focal_length_m: float) -> float:
    """Detector plate scale in radians per pixel from pitch and focal length."""

    return (float(pixel_pitch_um) * 1e-6) / float(focal_length_m)
