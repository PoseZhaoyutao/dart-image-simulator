"""Tycho-2 parsing, proper-motion propagation, caching, and projection."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
from typing import Any

import numpy as np
from astropy.table import Table

from .geometry import CameraProjection, project_los
from .models import DetectorConfig, ObservabilityConfig, OpticsConfig
from .snr import expected_snr_for_magnitude


PARSER_SCHEMA_VERSION = "tycho2-main-v2"
MAGNITUDE_CONVERSION_VERSION = "johnson-v-esa-sp1200-v1"
SOURCE_RELEASE = "I/259 Tycho-2"
PROJECTED_SUBSET_COLUMNS = (
    "catalog_id",
    "ra_deg",
    "dec_deg",
    "epoch_utc",
    "source_magnitude",
    "converted_magnitude",
    "x",
    "y",
    "expected_electrons",
    "snr",
    "snr_valid",
    "in_fov",
    "detectable",
    "saturated",
    "rendered",
    "rejection_reason",
)


class Tycho2ParseError(ValueError):
    """A malformed Tycho-2 row with stable catalog error code and location."""


@dataclass(frozen=True)
class Tycho2Record:
    catalog_id: str
    ra_deg: float
    dec_deg: float
    ra_epoch_year: float
    dec_epoch_year: float
    pm_ra_cosdec_mas_yr: float | None
    pm_dec_mas_yr: float | None
    bt_mag: float | None
    vt_mag: float | None
    johnson_v_mag: float | None


def _optional_float(value: str) -> float | None:
    text = value.strip()
    return None if not text else float(text)


def johnson_v_magnitude(bt_mag: float | None, vt_mag: float | None) -> float | None:
    """Approximate Johnson V using the Tycho-2 ReadMe conversion."""

    if vt_mag is None:
        return None
    if bt_mag is None:
        return float(vt_mag)
    return float(vt_mag - 0.090 * (bt_mag - vt_mag))


def parse_tycho2_line(
    line: str,
    *,
    source_name: str = "<memory>",
    line_number: int = 1,
) -> Tycho2Record:
    """Parse one main-catalog row from CDS catalog I/259."""

    try:
        fields = line.rstrip("\r\n").split("|")
        if len(fields) < 20:
            raise ValueError("row has fewer than 20 fields")
        identifiers = fields[0].split()
        if len(identifiers) != 3:
            raise ValueError("invalid TYC identifier")
        tyc1, tyc2, tyc3 = (int(value) for value in identifiers)
        if fields[1].strip() == "X":
            if len(fields) < 28:
                raise ValueError("X record lacks observed position fields")
            ra_deg = float(fields[24])
            dec_deg = float(fields[25])
            ra_epoch_year = 1990.0 + float(fields[26])
            dec_epoch_year = 1990.0 + float(fields[27])
        else:
            ra_deg = float(fields[2])
            dec_deg = float(fields[3])
            ra_epoch_year = 2000.0
            dec_epoch_year = 2000.0
        if not math.isfinite(ra_deg) or not 0 <= ra_deg < 360:
            raise ValueError("RA is outside [0, 360)")
        if not math.isfinite(dec_deg) or not -90 <= dec_deg <= 90:
            raise ValueError("declination is outside [-90, 90]")
        pm_ra = _optional_float(fields[4])
        pm_dec = _optional_float(fields[5])
        bt_mag = _optional_float(fields[17])
        vt_mag = _optional_float(fields[19])
    except (TypeError, ValueError, IndexError) as error:
        raise Tycho2ParseError(
            f"[CAT-E001] Tycho-2 行格式无效: {source_name}:{line_number}: {error}"
        ) from error

    return Tycho2Record(
        catalog_id=f"TYC {tyc1}-{tyc2}-{tyc3}",
        ra_deg=ra_deg,
        dec_deg=dec_deg,
        ra_epoch_year=ra_epoch_year,
        dec_epoch_year=dec_epoch_year,
        pm_ra_cosdec_mas_yr=pm_ra,
        pm_dec_mas_yr=pm_dec,
        bt_mag=bt_mag,
        vt_mag=vt_mag,
        johnson_v_mag=johnson_v_magnitude(bt_mag, vt_mag),
    )


def decimal_year(epoch: float | datetime) -> float:
    if not isinstance(epoch, datetime):
        value = float(epoch)
        if not math.isfinite(value):
            raise ValueError("epoch must be finite")
        return value
    value = epoch
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    value = value.astimezone(timezone.utc)
    start = datetime(value.year, 1, 1, tzinfo=timezone.utc)
    end = datetime(value.year + 1, 1, 1, tzinfo=timezone.utc)
    return value.year + (value - start).total_seconds() / (
        end - start
    ).total_seconds()


def propagate_j2000(
    record: Tycho2Record,
    epoch: float | datetime,
) -> tuple[float, float]:
    """Apply linear catalog proper motion from J2000.0."""

    epoch_year = decimal_year(epoch)
    ra_years = epoch_year - record.ra_epoch_year
    dec_years = epoch_year - record.dec_epoch_year
    pm_ra = record.pm_ra_cosdec_mas_yr or 0.0
    pm_dec = record.pm_dec_mas_yr or 0.0
    dec_deg = record.dec_deg + pm_dec * dec_years / 3_600_000.0
    cos_dec = math.cos(math.radians(record.dec_deg))
    ra_delta = 0.0 if abs(cos_dec) < 1e-12 else pm_ra * ra_years / (
        3_600_000.0 * cos_dec
    )
    return (record.ra_deg + ra_delta) % 360.0, dec_deg


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_record(record: Tycho2Record) -> bytes:
    return (
        json.dumps(
            asdict(record),
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n"
    ).encode("ascii")


def _record_values(record: Tycho2Record) -> tuple[Any, ...]:
    return (
        record.catalog_id,
        record.ra_deg,
        record.dec_deg,
        record.ra_epoch_year,
        record.dec_epoch_year,
        record.pm_ra_cosdec_mas_yr,
        record.pm_dec_mas_yr,
        record.bt_mag,
        record.vt_mag,
        record.johnson_v_mag,
    )


def build_tycho2_cache(
    source_files: Sequence[str | Path],
    output_path: str | Path,
    *,
    on_malformed: str = "error",
    created_at: str | None = None,
) -> dict[str, Any]:
    """Build a streaming, atomic SQLite cache from Tycho-2 main files."""

    if on_malformed not in {"error", "skip"}:
        raise ValueError("on_malformed must be 'error' or 'skip'")
    sources = tuple(Path(path).resolve() for path in source_files)
    if not sources:
        raise ValueError("at least one Tycho-2 source file is required")
    for source in sources:
        if not source.is_file():
            raise FileNotFoundError(source)

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    if temporary.exists():
        temporary.unlink()

    source_hashes = [
        {"name": source.name, "sha256": _sha256_file(source)}
        for source in sources
    ]
    scientific_digest = hashlib.sha256()
    scientific_digest.update(PARSER_SCHEMA_VERSION.encode("ascii"))
    scientific_digest.update(MAGNITUDE_CONVERSION_VERSION.encode("ascii"))
    for item in source_hashes:
        scientific_digest.update(
            json.dumps(item, sort_keys=True, separators=(",", ":")).encode("ascii")
        )

    count = 0
    rejected = 0
    connection = sqlite3.connect(temporary)
    try:
        connection.execute(
            """
            CREATE TABLE stars (
                catalog_id TEXT PRIMARY KEY,
                ra_deg REAL NOT NULL,
                dec_deg REAL NOT NULL,
                ra_epoch_year REAL NOT NULL,
                dec_epoch_year REAL NOT NULL,
                pm_ra_cosdec_mas_yr REAL,
                pm_dec_mas_yr REAL,
                bt_mag REAL,
                vt_mag REAL,
                johnson_v_mag REAL
            )
            """
        )
        connection.execute(
            "CREATE TABLE metadata (key TEXT PRIMARY KEY, value_json TEXT NOT NULL)"
        )
        insert_sql = "INSERT INTO stars VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"
        pending: list[tuple[Any, ...]] = []
        for source in sources:
            with source.open("r", encoding="ascii", errors="strict") as handle:
                for line_number, line in enumerate(handle, start=1):
                    try:
                        record = parse_tycho2_line(
                            line,
                            source_name=source.name,
                            line_number=line_number,
                        )
                    except Tycho2ParseError:
                        if on_malformed == "error":
                            raise
                        rejected += 1
                        continue
                    pending.append(_record_values(record))
                    scientific_digest.update(_canonical_record(record))
                    count += 1
                    if len(pending) >= 10_000:
                        connection.executemany(insert_sql, pending)
                        pending.clear()
        if pending:
            connection.executemany(insert_sql, pending)

        metadata = {
            "source_release": SOURCE_RELEASE,
            "source_file_sha256": source_hashes,
            "parser_schema_version": PARSER_SCHEMA_VERSION,
            "magnitude_conversion_version": MAGNITUDE_CONVERSION_VERSION,
            "record_count": count,
            "rejected_count": rejected,
            "creation_time_utc": created_at
            or datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "scientific_hash": scientific_digest.hexdigest(),
        }
        connection.executemany(
            "INSERT INTO metadata(key, value_json) VALUES (?, ?)",
            [
                (key, json.dumps(value, ensure_ascii=False, sort_keys=True))
                for key, value in metadata.items()
            ],
        )
        connection.commit()
    except BaseException:
        connection.close()
        if temporary.exists():
            temporary.unlink()
        raise
    else:
        connection.close()
    os.replace(temporary, output)
    return metadata


def _row_to_record(row: Sequence[Any]) -> Tycho2Record:
    return Tycho2Record(*row)


def iter_tycho2_cache(path: str | Path) -> Iterator[Tycho2Record]:
    connection = sqlite3.connect(f"file:{Path(path).resolve()}?mode=ro", uri=True)
    try:
        cursor = connection.execute(
            """
            SELECT catalog_id, ra_deg, dec_deg, ra_epoch_year, dec_epoch_year,
                   pm_ra_cosdec_mas_yr, pm_dec_mas_yr, bt_mag, vt_mag,
                   johnson_v_mag
            FROM stars ORDER BY catalog_id
            """
        )
        for row in cursor:
            yield _row_to_record(row)
    finally:
        connection.close()


def load_tycho2_cache(
    path: str | Path,
) -> tuple[list[Tycho2Record], dict[str, Any]]:
    connection = sqlite3.connect(f"file:{Path(path).resolve()}?mode=ro", uri=True)
    try:
        metadata = {
            key: json.loads(value)
            for key, value in connection.execute(
                "SELECT key, value_json FROM metadata"
            )
        }
    finally:
        connection.close()
    return list(iter_tycho2_cache(path)), metadata


def _radec_unit(ra_deg: float, dec_deg: float) -> np.ndarray:
    ra = math.radians(ra_deg)
    dec = math.radians(dec_deg)
    cos_dec = math.cos(dec)
    return np.array(
        [cos_dec * math.cos(ra), cos_dec * math.sin(ra), math.sin(dec)],
        dtype=float,
    )


def build_projected_subset(
    records: Iterable[Tycho2Record],
    *,
    epoch: float | datetime,
    exposure_s: float,
    camera_to_j2000: np.ndarray,
    camera: CameraProjection,
    image_width: int,
    image_height: int,
    optics: OpticsConfig,
    detector: DetectorConfig,
    observability: ObservabilityConfig,
) -> list[dict[str, Any]]:
    """Project catalog rows and evaluate visibility with the shared SNR model."""

    epoch_value = decimal_year(epoch)
    epoch_text = (
        epoch.astimezone(timezone.utc).isoformat()
        if isinstance(epoch, datetime) and epoch.tzinfo is not None
        else str(epoch)
    )
    rows: list[dict[str, Any]] = []
    for record in records:
        ra_deg, dec_deg = propagate_j2000(record, epoch_value)
        x = math.nan
        y = math.nan
        in_fov = False
        projection_reason = ""
        try:
            x, y = project_los(
                _radec_unit(ra_deg, dec_deg),
                camera_to_j2000,
                camera,
            )
            in_fov = 0 <= x < image_width and 0 <= y < image_height
            if not in_fov:
                projection_reason = "outside_fov"
        except ValueError:
            projection_reason = "behind_camera"

        magnitude = record.johnson_v_mag
        expected_electrons = math.nan
        snr = math.nan
        snr_valid = False
        detectable = False
        saturated = False
        rejection_reason = projection_reason
        if magnitude is None:
            rejection_reason = rejection_reason or "missing_photometry"
        else:
            expected_electrons, budget = expected_snr_for_magnitude(
                magnitude,
                exposure_s,
                optics,
                detector,
                observability,
            )
            snr = math.nan if budget.snr is None else budget.snr
            snr_valid = budget.snr_valid
            detectable = budget.detectable
            saturated = budget.saturated
            if in_fov and not detectable:
                rejection_reason = "below_snr_threshold"

        rendered = in_fov and detectable and magnitude is not None
        if rendered:
            rejection_reason = ""
        rows.append(
            {
                "catalog_id": record.catalog_id,
                "ra_deg": ra_deg,
                "dec_deg": dec_deg,
                "epoch_utc": epoch_text,
                "source_magnitude": record.vt_mag,
                "converted_magnitude": magnitude,
                "x": x,
                "y": y,
                "expected_electrons": expected_electrons,
                "snr": snr,
                "snr_valid": snr_valid,
                "in_fov": in_fov,
                "detectable": detectable,
                "saturated": saturated,
                "rendered": rendered,
                "rejection_reason": rejection_reason,
            }
        )
    return rows


def write_projected_subset(
    rows: Sequence[dict[str, Any]],
    csv_path: str | Path,
    fits_path: str | Path,
) -> dict[str, Path]:
    """Write the same projected catalog truth schema to CSV and FITS."""

    csv_output = Path(csv_path)
    fits_output = Path(fits_path)
    csv_output.parent.mkdir(parents=True, exist_ok=True)
    fits_output.parent.mkdir(parents=True, exist_ok=True)

    with csv_output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=PROJECTED_SUBSET_COLUMNS)
        writer.writeheader()
        writer.writerows(
            {
                key: row.get(key, "")
                for key in PROJECTED_SUBSET_COLUMNS
            }
            for row in rows
        )

    table_rows = [
        tuple(row.get(key, "") for key in PROJECTED_SUBSET_COLUMNS)
        for row in rows
    ]
    table = Table(rows=table_rows, names=PROJECTED_SUBSET_COLUMNS)
    table.meta["EXTNAME"] = "TYCHO2"
    table.meta["CATALOG"] = SOURCE_RELEASE
    table.write(fits_output, format="fits", overwrite=True)
    return {"csv": csv_output, "fits": fits_output}
