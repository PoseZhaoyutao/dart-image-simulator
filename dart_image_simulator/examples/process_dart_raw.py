"""One-click DART/DRACO RAW restoration with explicit scientific provenance."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
from astropy.io import fits
from PIL import Image

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from dart_sim.io import write_raw_restoration
from dart_sim.models import TaskCapabilities
from dart_sim.raw_pipeline import (
    calibrate_raw,
    load_raw_input,
    process_real_raw,
    resolve_authoritative_raw_path,
)


def _load_array(path: str | None) -> np.ndarray | None:
    if not path:
        return None
    source = Path(path)
    if source.suffix.lower() in {".fits", ".fit", ".fts"}:
        return np.asarray(fits.getdata(source))
    if source.suffix.lower() == ".npy":
        return np.asarray(np.load(source, allow_pickle=False))
    return np.asarray(Image.open(source))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="处理 DART/DRACO RAW，并输出明确标注为估计值的恢复产品。"
    )
    parser.add_argument("--mission", choices=["dart"], default="dart")
    parser.add_argument("--input", required=True, help="DART RAW FITS 或同名浏览 PNG")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--preset",
        choices=["conservative", "standard", "strong"],
        default="standard",
    )
    parser.add_argument("--gain-e-per-dn", type=float, default=15.0)
    parser.add_argument("--bit-depth", type=int, default=16)
    parser.add_argument("--orientation", default="detector_native")
    parser.add_argument("--bias")
    parser.add_argument("--dark-per-s")
    parser.add_argument("--flat")
    parser.add_argument("--bad-pixel-mask")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    requested = Path(args.input)
    source = resolve_authoritative_raw_path(requested)
    if requested != source:
        print(f"检测到浏览 PNG，改用同名权威科学产品：{source}")

    raw = load_raw_input(
        source,
        capabilities=TaskCapabilities(simulation=True, spice=True, real_raw=True),
        fits_metadata={
            "product_role": "raw_dn",
            "gain_e_per_dn": args.gain_e_per_dn,
            "bit_depth": args.bit_depth,
            "orientation": args.orientation,
            "instrument": "DRACO",
        },
    )
    bias = _load_array(args.bias)
    dark = _load_array(args.dark_per_s)
    flat = _load_array(args.flat)
    bad = _load_array(args.bad_pixel_mask)
    if any(value is not None for value in (bias, dark, flat, bad)):
        calibrated, valid = calibrate_raw(
            raw.data,
            exposure_s=raw.exposure_s,
            bias=bias,
            dark_per_s=dark,
            flat=flat,
            bad_pixel_mask=None if bad is None else np.asarray(bad, dtype=bool),
        )
        raw = replace(raw, data=calibrated, valid_mask=raw.valid_mask & valid)

    result = process_real_raw(raw, preset=args.preset)
    paths = write_raw_restoration(
        result,
        args.output_dir,
        overwrite=args.overwrite,
    )
    print(f"处理完成：{paths['denoised_estimate']}")
    print("注意：该产品是星点保持去噪估计，不是真实无噪声真值。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
