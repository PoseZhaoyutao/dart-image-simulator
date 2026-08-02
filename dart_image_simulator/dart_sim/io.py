"""Run-directory writers for scientific and display products."""

from __future__ import annotations

from dataclasses import asdict
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from PIL import Image

from .raw_models import RawRestorationResult
from .simulator import SimulationResult


_OPTIONAL_FLOAT_FIELDS = {
    "ra_deg",
    "dec_deg",
    "source_magnitude",
    "converted_magnitude",
    "snr",
    "distance_km",
}
_OPTIONAL_TEXT_FIELDS = {"epoch_utc"}


def _fits_truth_rows(rows: list[dict]) -> list[dict]:
    normalized = []
    for row in rows:
        item = dict(row)
        for key in _OPTIONAL_FLOAT_FIELDS:
            if item.get(key) is None:
                item[key] = float("nan")
        for key in _OPTIONAL_TEXT_FIELDS:
            if item.get(key) is None:
                item[key] = ""
        normalized.append(item)
    return normalized


def _display(array: np.ndarray, bits: int) -> np.ndarray:
    data = np.asarray(array, dtype=float)
    lo, hi = np.percentile(data[np.isfinite(data)], [0.1, 99.9])
    if hi <= lo:
        hi = lo + 1
    maximum = 2**bits - 1
    return np.rint(np.clip((data - lo) / (hi - lo), 0, 1) * maximum).astype(
        np.uint16 if bits == 16 else np.uint8
    )


def _verify_saved_hash(
    fits_path: Path,
    expected_hash: str | None,
) -> bool | None:
    """Re-read a saved FITS file and verify its data SHA-256.

    Returns ``True`` when the re-read data hash matches *expected_hash*,
    ``False`` on mismatch or read error, and ``None`` when verification
    is not possible (no expected hash supplied).
    """
    if expected_hash is None:
        return None
    try:
        with fits.open(fits_path) as hdul:
            raw = hdul[0].data
            if raw is None:
                return False
            data = np.asarray(raw)
            # FITS stores arrays in big-endian; normalise to native byte
            # order so ``tobytes()`` matches the in-memory original.
            if data.dtype.byteorder not in ('=', '|'):
                data = data.astype(data.dtype.newbyteorder('='))
            actual = hashlib.sha256(data.tobytes()).hexdigest()
            return actual == expected_hash
    except Exception:
        return False


def write_run(
    result: SimulationResult,
    output_dir: str | Path,
    *,
    run_id: str | None = None,
    config_hash: str | None = None,
    layer_hashes: list[dict] | None = None,
    catalog_info: dict | None = None,
    seed: int | None = None,
    git_commit: str | None = None,
    sky_e_per_px_s: float = 0.0,
) -> dict:
    root = Path(output_dir)
    fits_dir, image_dir, truth_dir = root / "fits", root / "images", root / "truth"
    product_dirs = {
        name: fits_dir / name
        for name in ("scene_float", "detector_float", "raw_dn")
    }
    for directory in (fits_dir, image_dir, truth_dir, *product_dirs.values()):
        directory.mkdir(parents=True, exist_ok=True)
    product_paths = {name: [] for name in product_dirs}
    png_paths, tiff_paths = [], []
    target_rows, star_rows = [], []
    for frame in result.frames:
        stem = f"frame_{frame.index:04d}"
        header = fits.Header()
        header["SIMULATE"] = True
        header["EXPTIME"] = frame.exposure_s
        header["NTARGET"] = len(frame.targets)
        header["NSTAR"] = sum(truth.kind == "star" for truth in frame.targets)
        header["GAIN"] = result.config.detector.gain_e_per_dn
        header["BIASDN"] = result.config.detector.bias_dn
        header["RDNOISE"] = result.config.detector.read_noise_e
        header["ROWHALF"] = result.config.detector.row_half_offset_dn
        header["PSFMODE"] = result.config.psf.model
        if result.config.seed is not None:
            header["SIMSEED"] = result.config.seed
        if frame.start_utc is not None:
            header["DATE-BEG"] = frame.start_utc.isoformat()
        if frame.end_utc is not None:
            header["DATE-END"] = frame.end_utc.isoformat()
        for product_name, unit, array in (
            ("scene_float", "electron", frame.scene_float),
            ("detector_float", "DN", frame.detector_float),
            ("raw_dn", "DN", frame.raw_dn),
        ):
            product_header = header.copy()
            product_header["PRODTYPE"] = product_name
            product_header["BUNIT"] = unit
            product_path = product_dirs[product_name] / f"{stem}_{product_name}.fits"
            fits.PrimaryHDU(array, product_header).writeto(
                product_path,
                overwrite=True,
            )
            product_paths[product_name].append(product_path)
        png_path = image_dir / f"{stem}.png"
        tiff_path = image_dir / f"{stem}.tiff"
        Image.fromarray(_display(frame.detector_float, 8)).save(png_path)
        Image.fromarray(_display(frame.detector_float, 16)).save(tiff_path)
        png_paths.append(png_path)
        tiff_paths.append(tiff_path)
        for truth in frame.targets:
            row = {"frame": frame.index, "exposure_s": frame.exposure_s, **asdict(truth)}
            (star_rows if truth.kind == "star" else target_rows).append(row)
    targets_path = truth_dir / "targets.csv"
    stars_path = truth_dir / "stars.csv"
    for path, rows in ((targets_path, target_rows), (stars_path, star_rows)):
        with path.open("w", newline="", encoding="utf-8") as handle:
            if not rows:
                continue
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    targets_fits_path = truth_dir / "targets.fits"
    stars_fits_path = truth_dir / "stars.fits"
    for path, rows, extension_name in (
        (targets_fits_path, target_rows, "TARGETTRUTH"),
        (stars_fits_path, star_rows, "STARTRUTH"),
    ):
        if rows:
            table = Table(rows=_fits_truth_rows(rows))
            table.meta["EXTNAME"] = extension_name
            table.write(path, format="fits", overwrite=True)
        else:
            fits.HDUList(
                [fits.PrimaryHDU(), fits.BinTableHDU(name=extension_name)]
            ).writeto(path, overwrite=True)
    sequence_index_path = root / "sequence_index.csv"
    with sequence_index_path.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = [
            "frame",
            "start_utc",
            "midpoint_utc",
            "end_utc",
            "exposure_s",
            "status",
            "target_count",
            "star_count",
            "scene_float",
            "detector_float",
            "raw_dn",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index, frame in enumerate(result.frames):
            writer.writerow(
                {
                    "frame": frame.index,
                    "start_utc": frame.start_utc.isoformat()
                    if frame.start_utc
                    else "",
                    "midpoint_utc": frame.midpoint_utc.isoformat()
                    if frame.midpoint_utc
                    else "",
                    "end_utc": frame.end_utc.isoformat() if frame.end_utc else "",
                    "exposure_s": frame.exposure_s,
                    "status": "valid" if frame.valid else "invalid",
                    "target_count": sum(
                        truth.kind != "star" for truth in frame.targets
                    ),
                    "star_count": sum(
                        truth.kind == "star" for truth in frame.targets
                    ),
                    "scene_float": product_paths["scene_float"][index],
                    "detector_float": product_paths["detector_float"][index],
                    "raw_dn": product_paths["raw_dn"][index],
                }
            )
    cubes: dict[str, Path] = {}
    if result.frames and len(
        {
            frame.scene_float.shape
            for frame in result.frames
        }
    ) == 1:
        for product_name, unit in (
            ("scene_float", "electron"),
            ("detector_float", "DN"),
            ("raw_dn", "DN"),
        ):
            cube_path = fits_dir / f"{product_name}_cube.fits"
            cube_header = fits.Header()
            cube_header["PRODTYPE"] = product_name
            cube_header["BUNIT"] = unit
            cube_header["NFRAMES"] = len(result.frames)
            cube = np.stack(
                [getattr(frame, product_name) for frame in result.frames]
            )
            fits.PrimaryHDU(cube, cube_header).writeto(cube_path, overwrite=True)
            cubes[product_name] = cube_path
    summary = {
        "frame_count": len(result.frames),
        "target_rows": len(target_rows),
        "star_rows": len(star_rows),
        "fits": [str(path) for path in product_paths["detector_float"]],
    }
    summary_path = root / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------
    # Run manifest – provenance and integrity metadata
    # ------------------------------------------------------------------
    if layer_hashes is not None:
        manifest_frames = layer_hashes
    else:
        manifest_frames = [
            {"frame_index": frame.index, "exposure_s": frame.exposure_s}
            for frame in result.frames
        ]

    save_verified: bool | None = None
    if layer_hashes and product_paths["scene_float"]:
        first_fits = product_paths["scene_float"][0]
        expected_hash = layer_hashes[0].get("scene_float_sha256")
        save_verified = _verify_saved_hash(first_fits, expected_hash)

    manifest = {
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit,
        "seed": seed,
        "config_sha256": config_hash,
        "sky_e_per_px_s": sky_e_per_px_s,
        "catalog": catalog_info,
        "frames": manifest_frames,
        "files": {
            "fits": [str(path) for path in product_paths["detector_float"]],
            "png": [str(path) for path in png_paths],
        },
        "save_verified": save_verified,
    }
    manifest_path = root / "run_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return {
        "fits": product_paths["detector_float"],
        **product_paths,
        "png": png_paths,
        "tiff": tiff_paths,
        "targets": targets_path,
        "stars": stars_path,
        "targets_fits": targets_fits_path,
        "stars_fits": stars_fits_path,
        "sequence_index": sequence_index_path,
        "cubes": cubes,
        "summary": summary_path,
        "run_manifest": manifest_path,
    }


def write_raw_restoration(
    result: RawRestorationResult,
    output_dir: str | Path,
    *,
    overwrite: bool = False,
) -> dict[str, Path]:
    """Write real-observation restoration products as estimates, never truth."""

    root = Path(output_dir) / "estimates"
    root.mkdir(parents=True, exist_ok=True)
    arrays = {
        "calibrated_raw": result.calibrated_raw,
        "denoised_estimate": result.denoised_estimate,
        "residual": result.residual,
        "valid_mask": np.asarray(result.valid_mask, dtype=np.uint8),
    }
    paths = {name: root / f"{name}.fits" for name in arrays}
    paths.update(
        {
            "quality_report": root / "quality_report.json",
            "provenance": root / "provenance.json",
            "preview": root / "denoised_estimate.png",
        }
    )
    if not overwrite:
        existing = [path for path in paths.values() if path.exists()]
        if existing:
            raise FileExistsError(f"RAW restoration output exists: {existing[0]}")

    base_header = fits.Header()
    base_header["HIERARCH PRODUCT_ROLE"] = str(
        result.provenance.get("product_role", "estimate")
    )
    base_header["TRUTHAVL"] = bool(
        result.provenance.get("truth_available", False)
    )
    base_header["HIERARCH SOURCE_ROLE"] = str(
        result.provenance.get("source_role", "real_observation")
    )
    for name, array in arrays.items():
        header = base_header.copy()
        header["PRODTYPE"] = name
        header["BUNIT"] = "mask" if name == "valid_mask" else "DN"
        fits.PrimaryHDU(np.asarray(array), header).writeto(
            paths[name],
            overwrite=overwrite,
        )

    paths["quality_report"].write_text(
        json.dumps(result.quality_report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    paths["provenance"].write_text(
        json.dumps(result.provenance, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    Image.fromarray(_display(result.denoised_estimate, 8)).save(paths["preview"])
    return paths
