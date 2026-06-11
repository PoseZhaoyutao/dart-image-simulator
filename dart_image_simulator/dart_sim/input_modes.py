"""Input adapters for real FITS templates and physical configurations."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from astropy.io import fits


@dataclass(frozen=True)
class TemplateMetadata:
    path: Path
    shape: tuple[int, int]
    exposure_s: float | None
    gain_label: str | None
    boresight_radec: tuple[float, float] | None
    detector_temperature_c: float | None
    pixel_scale_urad: float | None
    window: tuple[int, int, int, int]
    missing_value: float
    outside_window_value: float
    background: np.ndarray | None


def _float(header, key):
    value = header.get(key)
    return None if value is None else float(value)


def load_template_metadata(
    path: str | Path,
    *,
    transfer_background: bool = False,
) -> TemplateMetadata:
    source = Path(path)
    with fits.open(source, memmap=False) as hdul:
        data = np.asarray(hdul[0].data, dtype=np.float32)
        header = hdul[0].header
    if data.ndim != 2:
        raise ValueError("template FITS must contain a 2-D primary image")
    height, width = data.shape
    ra, dec = _float(header, "BORERA"), _float(header, "BOREDEC")
    return TemplateMetadata(
        path=source,
        shape=(height, width),
        exposure_s=_float(header, "EXPTIME"),
        gain_label=(
            None if header.get("GAIN") is None else str(header.get("GAIN")).strip()
        ),
        boresight_radec=None if ra is None or dec is None else (ra, dec),
        detector_temperature_c=_float(header, "DETTEMP1"),
        pixel_scale_urad=_float(header, "PXMRAD"),
        window=(
            int(header.get("WINDOWX", 0)),
            int(header.get("WINDOWY", 0)),
            int(header.get("WINDOWW", width)),
            int(header.get("WINDOWH", height)),
        ),
        missing_value=float(header.get("MISPXVAL", -32768)),
        outside_window_value=float(header.get("PXOUTWIN", 32767)),
        background=data.copy() if transfer_background else None,
    )
