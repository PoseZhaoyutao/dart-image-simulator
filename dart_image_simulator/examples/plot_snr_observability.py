"""Generate observability products from the simulator's shared SNR model."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dart_sim import prepare_config
from dart_sim.snr import (
    limiting_magnitude,
    magnitude_exposure_grid,
    visible_star_counts,
)


def _write_grid(
    path: Path,
    magnitudes: np.ndarray,
    exposures_s: np.ndarray,
    grid: np.ndarray,
) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["exposure_s", "magnitude", "snr"])
        for row, exposure_s in enumerate(exposures_s):
            for column, magnitude in enumerate(magnitudes):
                writer.writerow(
                    [
                        f"{exposure_s:.12g}",
                        f"{magnitude:.8g}",
                        f"{grid[row, column]:.12g}",
                    ]
                )


def _plot_heatmap(
    path: Path,
    magnitudes: np.ndarray,
    exposures_s: np.ndarray,
    grid: np.ndarray,
) -> None:
    figure, axis = plt.subplots(figsize=(7.2, 4.8))
    mesh = axis.pcolormesh(
        exposures_s * 1000.0,
        magnitudes,
        np.log10(np.maximum(grid.T, 1e-6)),
        shading="auto",
        cmap="viridis",
    )
    contours = axis.contour(
        exposures_s * 1000.0,
        magnitudes,
        grid.T,
        levels=[3.0, 5.0, 10.0],
        colors="white",
        linewidths=0.8,
    )
    axis.clabel(contours, fmt="SNR %.0f", fontsize=8)
    axis.set_xscale("log")
    axis.invert_yaxis()
    axis.set_xlabel("Exposure time / ms")
    axis.set_ylabel("Apparent magnitude")
    colorbar = figure.colorbar(mesh, ax=axis)
    colorbar.set_label("log10(SNR)")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _plot_visible_counts(
    path: Path,
    exposures_s: np.ndarray,
    counts: np.ndarray,
) -> None:
    figure, axis = plt.subplots(figsize=(6.4, 4.0))
    axis.plot(exposures_s * 1000.0, counts, color="#147d64", linewidth=2.0)
    axis.set_xscale("log")
    axis.set_xlabel("Exposure time / ms")
    axis.set_ylabel("Visible catalog-star count")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def _plot_overlay(
    path: Path,
    *,
    width: int,
    height: int,
    magnitudes: np.ndarray,
    detectable: np.ndarray,
    seed: int = 20260611,
) -> None:
    rng = np.random.default_rng(seed)
    sample_count = max(32, len(magnitudes))
    x = rng.uniform(0, width, sample_count)
    y = rng.uniform(0, height, sample_count)
    visible = np.resize(detectable, sample_count)
    figure, axis = plt.subplots(figsize=(6.0, 6.0))
    axis.set_facecolor("#15181c")
    axis.scatter(x[~visible], y[~visible], s=10, color="#d05a52", label="Rejected")
    axis.scatter(x[visible], y[visible], s=12, color="#f4f1dc", label="Rendered")
    axis.set_xlim(0, width)
    axis.set_ylim(height, 0)
    axis.set_aspect("equal")
    axis.set_xlabel("Detector x / pixel")
    axis.set_ylabel("Detector y / pixel")
    axis.legend(loc="upper right")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="生成 DRACO 星等/曝光/SNR 可观测性产品")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).parents[1] / "configs" / "instruments" / "draco.yaml",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/dart_image_simulator_observability"),
    )
    parser.add_argument("--min-mag", type=float, default=5.0)
    parser.add_argument("--max-mag", type=float, default=16.0)
    parser.add_argument("--mag-steps", type=int, default=111)
    parser.add_argument("--min-exposure-ms", type=float, default=1.0)
    parser.add_argument("--max-exposure-ms", type=float, default=100.0)
    parser.add_argument("--exposure-steps", type=int, default=81)
    args = parser.parse_args()

    config = prepare_config(args.config)
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    magnitudes = np.linspace(args.min_mag, args.max_mag, args.mag_steps)
    exposures_s = (
        np.geomspace(
            args.min_exposure_ms,
            args.max_exposure_ms,
            args.exposure_steps,
        )
        * 1e-3
    )
    grid = magnitude_exposure_grid(
        magnitudes,
        exposures_s,
        config.optics,
        config.detector,
        config.observability,
    )
    _write_grid(output / "snr_grid.csv", magnitudes, exposures_s, grid)
    _plot_heatmap(output / "snr_heatmap.png", magnitudes, exposures_s, grid)

    limits = [
        {
            "exposure_s": float(exposure_s),
            "limiting_magnitude": limiting_magnitude(
                float(exposure_s),
                config.optics,
                config.detector,
                config.observability,
            ),
        }
        for exposure_s in exposures_s
    ]
    (output / "limiting_magnitude.json").write_text(
        json.dumps(
            {
                "detection_product": config.observability.detection_product,
                "threshold_snr": config.observability.detection_threshold_snr,
                "rows": limits,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    counts = visible_star_counts(
        magnitudes,
        exposures_s,
        config.optics,
        config.detector,
        config.observability,
    )
    with (output / "visible_star_count.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(["exposure_s", "visible_star_count"])
        writer.writerows(zip(exposures_s, counts))
    _plot_visible_counts(output / "visible_star_count.png", exposures_s, counts)
    detectable = grid[-1] >= config.observability.detection_threshold_snr
    _plot_overlay(
        output / "star_overlay.png",
        width=config.camera.width,
        height=config.camera.height,
        magnitudes=magnitudes,
        detectable=detectable,
    )
    print(f"可观测性产品已写入: {output.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
