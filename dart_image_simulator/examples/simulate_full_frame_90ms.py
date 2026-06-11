from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from astropy.io import fits
import matplotlib.pyplot as plt

from dart_sim import Simulator, prepare_config
from dart_sim.io import write_run


REFERENCE_SHA256 = "86EB5EED4FA9B887C95139BFD12087D264F03580A96E2CF6A4DEED89B588ECBC"


def statistics(image):
    values = np.asarray(image, dtype=float)
    median = float(np.median(values))
    robust = float(1.4826 * np.median(np.abs(values - median)))
    return {
        "median_dn": median,
        "robust_noise_dn": robust,
        "column_median_std_dn": float(np.std(np.median(values, axis=0))),
        "row_median_std_dn": float(np.std(np.median(values, axis=1))),
        "bright_count": int(np.sum(values > median + 10 * robust)),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=Path(__file__).parents[1] / "configs" / "long_exposure_90ms.yaml")
    parser.add_argument("--reference-fits", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("output/dart_image_simulator_examples/long_exposure_90ms"))
    args = parser.parse_args()
    config = prepare_config(args.config)
    if args.seed is not None:
        from dataclasses import replace
        config = replace(config, seed=args.seed)
    result = Simulator(config).run()
    write_run(result, args.output_dir)
    sim = result.frames[0].image
    report = {"simulation": statistics(sim), "reference": None, "reference_sha256": None}
    if args.reference_fits:
        digest = hashlib.sha256(args.reference_fits.read_bytes()).hexdigest().upper()
        report["reference_sha256"] = digest
        if digest != REFERENCE_SHA256:
            raise ValueError(f"reference SHA-256 mismatch: {digest}")
        real = fits.getdata(args.reference_fits)
        report["reference"] = statistics(real)
        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        for ax, image, title in zip(axes, [real, sim], ["DART reference", "Simulation"]):
            lo, hi = np.percentile(image, [1, 99.9])
            ax.imshow(image, cmap="gray", vmin=lo, vmax=hi)
            ax.set_title(title)
            ax.set_axis_off()
        fig.tight_layout()
        fig.savefig(args.output_dir / "reference_vs_simulation.png", dpi=160)
        plt.close(fig)
    (args.output_dir / "comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
