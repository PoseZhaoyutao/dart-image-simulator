from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from adsunet.dart_raw_simulator import (
    SimulationConfig,
    signal_electrons_from_magnitude,
    target_snr,
)


def compute_snr_grid(
    magnitudes: np.ndarray,
    exposure_ms: np.ndarray,
    cfg: SimulationConfig,
) -> np.ndarray:
    out = np.zeros((magnitudes.size, exposure_ms.size), dtype=np.float64)
    for row, mag in enumerate(magnitudes):
        for col, exp_ms in enumerate(exposure_ms):
            exposure_s = max(float(exp_ms), 0.0) / 1000.0
            signal = signal_electrons_from_magnitude(float(mag), exposure_s, cfg)
            out[row, col] = target_snr(signal, exposure_s, cfg)
    return out


def save_grid_csv(path: Path, magnitudes: np.ndarray, exposure_ms: np.ndarray, snr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["magnitude", *[f"snr_{int(ms)}ms" for ms in exposure_ms]])
        for mag, row in zip(magnitudes, snr):
            writer.writerow([f"{float(mag):.3f}", *[f"{float(value):.8f}" for value in row]])


def plot_heatmap(
    out_base: Path,
    magnitudes: np.ndarray,
    exposure_ms: np.ndarray,
    snr: np.ndarray,
    cfg: SimulationConfig,
) -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 8,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.8,
        "legend.frameon": False,
    })

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    log_snr = np.log10(np.maximum(snr, 1.0e-3))
    mesh = ax.pcolormesh(
        exposure_ms,
        magnitudes,
        log_snr,
        cmap="viridis",
        shading="auto",
    )
    levels = [3.0, 5.0, 10.0, 20.0, 50.0]
    contour = ax.contour(
        exposure_ms,
        magnitudes,
        snr,
        levels=levels,
        colors=["#FFFFFF"] * len(levels),
        linewidths=0.7,
        alpha=0.9,
    )
    ax.clabel(contour, inline=True, fmt=lambda v: f"SNR {v:g}", fontsize=7)
    cbar = fig.colorbar(mesh, ax=ax, pad=0.015)
    cbar.set_label("log10(SNR)")
    fig.text(
        0.12,
        0.965,
        "DRACO point-source detectability across exposure and magnitude",
        ha="left",
        va="top",
        fontweight="bold",
        fontsize=10,
    )
    fig.text(
        0.12,
        0.925,
        "Signal model uses aperture, throughput, QE, gain, read noise and aperture-pixel noise terms.",
        ha="left",
        va="top",
        color="#626A7F",
        fontsize=7.5,
    )
    ax.set_xlabel("Exposure time (ms)")
    ax.set_ylabel("Apparent magnitude (V/Tycho V approx.)")
    ax.set_xlim(float(exposure_ms.min()), float(exposure_ms.max()))
    ax.set_ylim(float(magnitudes.max()), float(magnitudes.min()))
    ax.grid(color="#E6E8F0", linewidth=0.5, alpha=0.8)
    ax.text(
        0.99,
        0.02,
        f"D={cfg.aperture_m:.3f} m, throughput={cfg.optical_throughput:.2f}, QE={cfg.quantum_efficiency:.2f}, "
        f"gain={cfg.gain_electrons_per_dn:.1f} e-/DN",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=6.8,
        color="#2B3142",
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72, "pad": 2.0},
    )
    fig.subplots_adjust(left=0.12, right=0.88, top=0.86, bottom=0.12)
    fig.savefig(f"{out_base}.png", dpi=300, bbox_inches="tight")
    fig.savefig(f"{out_base}.svg", bbox_inches="tight")
    fig.savefig(f"{out_base}.pdf", bbox_inches="tight")
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot DRACO SNR versus exposure time and apparent magnitude.")
    parser.add_argument("--output-dir", type=Path, default=Path("output/draco_snr_mag_exptime_heatmap"))
    parser.add_argument("--min-mag", type=float, default=6.0)
    parser.add_argument("--max-mag", type=float, default=16.0)
    parser.add_argument("--mag-steps", type=int, default=241)
    parser.add_argument("--min-exposure-ms", type=float, default=0.0)
    parser.add_argument("--max-exposure-ms", type=float, default=1000.0)
    parser.add_argument("--exposure-steps", type=int, default=251)
    parser.add_argument("--read-noise-e", type=float, default=SimulationConfig.read_noise_e)
    parser.add_argument("--sky-background-e-per-pix-s", type=float, default=SimulationConfig.sky_background_e_per_pix_s)
    parser.add_argument("--gain-electrons-per-dn", type=float, default=SimulationConfig.gain_electrons_per_dn)
    parser.add_argument("--psf-aperture-pixels", type=float, default=SimulationConfig.aperture_pixels)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    os.environ.setdefault("MPLCONFIGDIR", str(Path("output/.matplotlib").resolve()))
    cfg = SimulationConfig(
        read_noise_e=float(args.read_noise_e),
        sky_background_e_per_pix_s=float(args.sky_background_e_per_pix_s),
        gain_electrons_per_dn=float(args.gain_electrons_per_dn),
        aperture_pixels=float(args.psf_aperture_pixels),
    )
    magnitudes = np.linspace(float(args.min_mag), float(args.max_mag), int(args.mag_steps))
    exposure_ms = np.linspace(float(args.min_exposure_ms), float(args.max_exposure_ms), int(args.exposure_steps))
    snr = compute_snr_grid(magnitudes, exposure_ms, cfg)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_grid_csv(out_dir / "draco_snr_exposure_magnitude_grid.csv", magnitudes, exposure_ms, snr)
    plot_heatmap(out_dir / "draco_snr_exposure_magnitude_heatmap", magnitudes, exposure_ms, snr, cfg)
    summary = {
        "output_dir": str(out_dir),
        "grid_csv": str(out_dir / "draco_snr_exposure_magnitude_grid.csv"),
        "heatmap_png": str(out_dir / "draco_snr_exposure_magnitude_heatmap.png"),
        "heatmap_svg": str(out_dir / "draco_snr_exposure_magnitude_heatmap.svg"),
        "heatmap_pdf": str(out_dir / "draco_snr_exposure_magnitude_heatmap.pdf"),
        "magnitude_range": [float(magnitudes.min()), float(magnitudes.max())],
        "exposure_ms_range": [float(exposure_ms.min()), float(exposure_ms.max())],
        "config": {
            "aperture_m": cfg.aperture_m,
            "optical_throughput": cfg.optical_throughput,
            "quantum_efficiency": cfg.quantum_efficiency,
            "gain_electrons_per_dn": cfg.gain_electrons_per_dn,
            "read_noise_e": cfg.read_noise_e,
            "dark_current_e_per_pix_s": cfg.dark_current_e_per_pix_s,
            "sky_background_e_per_pix_s": cfg.sky_background_e_per_pix_s,
            "aperture_pixels": cfg.aperture_pixels,
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
