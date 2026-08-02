"""Build the bundled DART demo star-field catalog (projected pixel CSV).

DRACO's field of view is so small that a faithful Tycho-2 projection contains
almost no stars, so for an out-of-the-box DART star background we ship a
deterministic representative star field that uses *real* Tycho-2 V magnitudes
laid out across the detector. The result is written to
``configs/catalogs/dart_demo_starfield.csv`` and referenced by the DART preset
through a relative path, so the catalog imports without the user building
anything.

Usage (regenerate the bundled CSV)::

    python examples/build_demo_starfield.py \
        --tycho2-npz D:/Project/SmallTargetDetect/output/tycho2_cache/tycho2_main_catalog.npz
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = PACKAGE_ROOT / "configs" / "catalogs" / "dart_demo_starfield.csv"


def _magnitudes(npz_path: Path | None, count: int, rng: np.random.Generator,
                mag_lo: float, mag_hi: float) -> np.ndarray:
    if npz_path is not None and npz_path.is_file():
        data = np.load(npz_path)
        v = np.asarray(data["v_mag"], dtype=float)
        v = v[np.isfinite(v) & (v >= mag_lo) & (v <= mag_hi)]
        if v.size >= count:
            # deterministic brightness sample spanning the range
            quantiles = np.linspace(0.02, 0.98, count)
            return np.quantile(v, quantiles)
    # fallback: representative magnitude ladder within range
    return np.linspace(mag_lo, mag_hi, count)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tycho2-npz", type=Path, default=None)
    p.add_argument("--output", type=Path, default=DEFAULT_OUT)
    p.add_argument("--dimensions", type=int, default=1024)
    p.add_argument("--count", type=int, default=40)
    p.add_argument("--margin", type=int, default=24)
    p.add_argument("--mag-lo", type=float, default=6.5)
    p.add_argument("--mag-hi", type=float, default=11.5)
    p.add_argument("--seed", type=int, default=20260612)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    mags = _magnitudes(args.tycho2_npz, args.count, rng, args.mag_lo, args.mag_hi)
    lo, hi = args.margin, args.dimensions - args.margin
    xs = rng.uniform(lo, hi, size=args.count)
    ys = rng.uniform(lo, hi, size=args.count)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["name", "x", "y", "apparent_magnitude"])
        for i in range(args.count):
            writer.writerow(
                [f"TYC_DEMO_{i:03d}", f"{xs[i]:.3f}", f"{ys[i]:.3f}", f"{mags[i]:.3f}"]
            )
    print(f"wrote {args.count} stars to {args.output}")
    print(f"magnitude range: {float(mags.min()):.2f} .. {float(mags.max()):.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
