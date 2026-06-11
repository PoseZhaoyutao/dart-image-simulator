"""Run-directory writers for scientific and display products."""

from __future__ import annotations

from dataclasses import asdict
import csv
import json
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.table import Table
from PIL import Image

from .simulator import SimulationResult


_OPTIONAL_FLOAT_FIELDS = {
    "ra_deg",
    "dec_deg",
    "source_magnitude",
    "converted_magnitude",
    "snr",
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


def write_run(result: SimulationResult, output_dir: str | Path) -> dict:
    root = Path(output_dir)
    fits_dir, image_dir, truth_dir = root / "fits", root / "images", root / "truth"
    for directory in (fits_dir, image_dir, truth_dir):
        directory.mkdir(parents=True, exist_ok=True)
    fits_paths, png_paths, tiff_paths = [], [], []
    target_rows, star_rows = [], []
    for frame in result.frames:
        stem = f"frame_{frame.index:04d}"
        header = fits.Header()
        header["SIMULATE"] = True
        header["EXPTIME"] = frame.exposure_s
        header["NTARGET"] = len(frame.targets)
        header["NSTAR"] = sum(truth.kind == "star" for truth in frame.targets)
        header["BUNIT"] = "DN"
        header["GAIN"] = result.config.detector.gain_e_per_dn
        header["BIASDN"] = result.config.detector.bias_dn
        header["RDNOISE"] = result.config.detector.read_noise_e
        header["ROWHALF"] = result.config.detector.row_half_offset_dn
        header["PSFMODE"] = result.config.psf.model
        if result.config.seed is not None:
            header["SIMSEED"] = result.config.seed
        fits_path = fits_dir / f"{stem}.fits"
        fits.PrimaryHDU(frame.image.astype(np.float32), header).writeto(
            fits_path, overwrite=True
        )
        png_path = image_dir / f"{stem}.png"
        tiff_path = image_dir / f"{stem}.tiff"
        Image.fromarray(_display(frame.image, 8)).save(png_path)
        Image.fromarray(_display(frame.image, 16)).save(tiff_path)
        fits_paths.append(fits_path)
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
    summary = {
        "frame_count": len(result.frames),
        "target_rows": len(target_rows),
        "star_rows": len(star_rows),
        "fits": [str(path) for path in fits_paths],
    }
    summary_path = root / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return {
        "fits": fits_paths,
        "png": png_paths,
        "tiff": tiff_paths,
        "targets": targets_path,
        "stars": stars_path,
        "targets_fits": targets_fits_path,
        "stars_fits": stars_fits_path,
        "summary": summary_path,
    }
