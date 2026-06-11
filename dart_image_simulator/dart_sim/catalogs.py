"""Adapters for projected star catalogs used by full-frame simulations."""

from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np


def projected_rows_to_pixel_catalog(rows: list[dict]) -> list[dict]:
    """Convert rendered projected-catalog truth rows into simulator targets."""

    stars = []
    for row in rows:
        if not row.get("rendered", False):
            continue
        stars.append(
            {
                "name": str(row["catalog_id"]),
                "kind": "star",
                "model": "fixed_pixel",
                "x": float(row["x"]),
                "y": float(row["y"]),
                "signal_electrons": float(row["expected_electrons"]),
                "apparent_magnitude": (
                    float(row["converted_magnitude"])
                    if row.get("converted_magnitude") is not None
                    else None
                ),
                "catalog_id": str(row["catalog_id"]),
                "ra_deg": row.get("ra_deg"),
                "dec_deg": row.get("dec_deg"),
                "epoch_utc": row.get("epoch_utc"),
                "source_magnitude": row.get("source_magnitude"),
                "converted_magnitude": row.get("converted_magnitude"),
            }
        )
    return stars


def _number(row: dict[str, str], key: str) -> float | None:
    value = row.get(key, "").strip()
    return None if not value else float(value)


def load_pixel_catalog(path: str | Path) -> list[dict]:
    """Load a CSV catalog already projected into detector pixel coordinates.

    Required columns are ``name``, ``x``, and ``y``. One photometric column
    should be supplied: ``apparent_magnitude``, ``signal_electrons``, or
    ``signal_electrons_per_s``.
    """

    source = Path(path)
    with source.open("r", newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    stars: list[dict] = []
    for index, row in enumerate(rows, start=1):
        try:
            x, y = float(row["x"]), float(row["y"])
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"catalog row {index} requires numeric x and y") from error
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError(f"catalog row {index} has non-finite coordinates")
        star = {
            "name": row.get("name", "").strip() or f"STAR_{index:05d}",
            "kind": "star",
            "model": "fixed_pixel",
            "x": x,
            "y": y,
        }
        for key in (
            "apparent_magnitude",
            "signal_electrons",
            "signal_electrons_per_s",
        ):
            value = _number(row, key)
            if value is not None:
                star[key] = value
        stars.append(star)
    return stars


def random_pixel_catalog(
    count: int,
    *,
    width: int,
    height: int,
    seed: int | None = None,
    magnitude_range: tuple[float, float] = (10.5, 14.5),
    margin_px: float = 2.0,
) -> list[dict]:
    """Generate a reproducible sparse catalog for algorithm demonstrations."""

    if isinstance(count, bool) or int(count) < 0:
        raise ValueError("catalog count must be a non-negative integer")
    low, high = map(float, magnitude_range)
    if not (math.isfinite(low) and math.isfinite(high) and low <= high):
        raise ValueError("magnitude_range must be finite and increasing")
    if width <= 2 * margin_px or height <= 2 * margin_px:
        raise ValueError("catalog margin leaves no usable detector area")
    rng = np.random.default_rng(seed)
    stars = []
    for index in range(int(count)):
        stars.append(
            {
                "name": f"STAR_{index + 1:05d}",
                "kind": "star",
                "model": "fixed_pixel",
                "x": float(rng.uniform(margin_px, width - margin_px)),
                "y": float(rng.uniform(margin_px, height - margin_px)),
                "apparent_magnitude": float(rng.uniform(low, high)),
            }
        )
    return stars
