"""Plot DART/DRACO target observability versus exposure and range.

The model combines geometry read from terminal FITS headers with a simple
reflected-light magnitude model and a camera SNR model. It is intended as a
transparent sensitivity map rather than a replacement for calibrated DRACO
photometry.
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import seaborn as sns
from astropy.io import fits
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize


AU_KM = 149_597_870.7
DEFAULT_INPUT_DIR = Path(r"E:/Datasets/DART/data_dracocal/terminal/2022/269")
DEFAULT_OUTPUT_DIR = Path("output/terminal_observability")

FONT_FAMILY = ["DejaVu Sans", "Segoe UI", "Arial", "sans-serif"]
MONO_FONT_FAMILY = ["DejaVu Sans Mono", "Consolas", "monospace"]

TOKENS = {
    "surface": "#FCFCFD",
    "panel": "#FFFFFF",
    "ink": "#1F2430",
    "muted": "#6F768A",
    "grid": "#E6E8F0",
    "axis": "#D7DBE7",
}

BLUE = {
    "xlight": "#EAF1FE",
    "light": "#CEDFFE",
    "base": "#A3BEFA",
    "mid": "#5477C4",
    "dark": "#2E4780",
}

GOLD = {
    "xlight": "#FFF4C2",
    "light": "#FFEA8F",
    "base": "#FFE15B",
    "mid": "#B8A037",
    "dark": "#736422",
}

ORANGE = {
    "xlight": "#FFEDDE",
    "light": "#FFBDA1",
    "base": "#F0986E",
    "mid": "#CC6F47",
    "dark": "#804126",
}

OBSERVABILITY_CMAP = LinearSegmentedColormap.from_list(
    "observability",
    [
        TOKENS["panel"],
        BLUE["xlight"],
        BLUE["base"],
        BLUE["mid"],
        GOLD["base"],
        ORANGE["base"],
    ],
)

MAGNITUDE_CMAP = LinearSegmentedColormap.from_list(
    "apparent_magnitude",
    [
        ORANGE["base"],
        GOLD["base"],
        BLUE["base"],
        BLUE["xlight"],
        TOKENS["panel"],
    ],
)


@dataclass(frozen=True)
class HeaderGeometry:
    range_min_km: float
    range_max_km: float
    heliocentric_au: float
    phase_deg: float
    exposure_s: float
    frame_count: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create a DRACO observability heatmap over exposure time and "
            "target-spacecraft distance."
        )
    )
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--glob", default="*_02_iof.fits")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--object-radius-km",
        type=float,
        default=0.08,
        help="Effective target radius in km. Default is Dimorphos-scale.",
    )
    parser.add_argument("--geometric-albedo", type=float, default=0.15)
    parser.add_argument("--phase-slope-mag-per-deg", type=float, default=0.03)
    parser.add_argument("--sun-mag", type=float, default=-26.74)
    parser.add_argument(
        "--aperture-m",
        type=float,
        default=0.20828,
        help="DRACO aperture diameter in meters.",
    )
    parser.add_argument("--optical-throughput", type=float, default=0.5)
    parser.add_argument("--quantum-efficiency", type=float, default=0.5)
    parser.add_argument(
        "--encircled-energy",
        type=float,
        default=0.8,
        help="Fraction of point-source signal captured by the aperture sum.",
    )
    parser.add_argument(
        "--aperture-pixels",
        type=float,
        default=25.0,
        help="Effective aperture area for noise calculation, in pixels.",
    )
    parser.add_argument("--read-noise-e", type=float, default=5.0)
    parser.add_argument("--dark-current-e-per-pix-s", type=float, default=0.02)
    parser.add_argument("--sky-background-e-per-pix-s", type=float, default=0.0)
    parser.add_argument("--gain-electrons-per-dn", type=float, default=15.0)
    parser.add_argument(
        "--zero-mag-photon-flux-m2-s",
        type=float,
        default=8.8e9,
        help="Approximate zero-mag photon flux, photons s^-1 m^-2.",
    )
    parser.add_argument("--exposure-min-ms", type=float, default=0.0)
    parser.add_argument(
        "--exposure-positive-min-ms",
        type=float,
        default=0.001,
        help="Smallest positive exposure used when --exposure-min-ms is 0.",
    )
    parser.add_argument("--exposure-max-ms", type=float, default=1000.0)
    parser.add_argument(
        "--relationship-exposures-ms",
        default="0.1,1,4.985619,10,100,1000",
        help="Comma-separated exposure times for the SNR-vs-magnitude plot.",
    )
    parser.add_argument(
        "--distance-min-km",
        type=float,
        default=0.0,
        help="0 uses header minimum range.",
    )
    parser.add_argument(
        "--distance-max-km",
        type=float,
        default=0.0,
        help="0 uses header maximum range.",
    )
    parser.add_argument("--distance-points", type=int, default=180)
    parser.add_argument("--exposure-points", type=int, default=150)
    return parser.parse_args()


def read_header_geometry(input_dir: Path, glob: str) -> HeaderGeometry:
    files = sorted(input_dir.glob(glob))
    if not files:
        raise FileNotFoundError(f"No FITS files matched {input_dir / glob}")

    ranges = []
    heliocentric = []
    phases = []
    exposures = []
    for path in files:
        header = fits.getheader(path)
        ranges.append(float(header["PSCRNG"]))
        heliocentric.append(float(header["PHDIST"]))
        phases.append(float(header["PSPHASE"]))
        exposures.append(float(header["EXPTIME"]))

    return HeaderGeometry(
        range_min_km=float(np.min(ranges)),
        range_max_km=float(np.max(ranges)),
        heliocentric_au=float(np.median(heliocentric)),
        phase_deg=float(np.median(phases)),
        exposure_s=float(np.median(exposures)),
        frame_count=len(files),
    )


def apparent_magnitude(
    range_km: np.ndarray,
    *,
    sun_mag: float,
    geometric_albedo: float,
    radius_km: float,
    heliocentric_au: float,
    phase_deg: float,
    phase_slope_mag_per_deg: float,
) -> np.ndarray:
    radius_au = radius_km / AU_KM
    range_au = range_km / AU_KM
    reflected_ratio = (
        geometric_albedo
        * radius_au**2
        / (heliocentric_au**2 * range_au**2)
    )
    return (
        sun_mag
        - 2.5 * np.log10(reflected_ratio)
        + phase_slope_mag_per_deg * phase_deg
    )


def snr_grid(
    ranges_km: np.ndarray,
    exposures_s: np.ndarray,
    args: argparse.Namespace,
    geometry: HeaderGeometry,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    range_mesh, exposure_mesh = np.meshgrid(ranges_km, exposures_s)
    mag_mesh = apparent_magnitude(
        range_mesh,
        sun_mag=args.sun_mag,
        geometric_albedo=args.geometric_albedo,
        radius_km=args.object_radius_km,
        heliocentric_au=geometry.heliocentric_au,
        phase_deg=geometry.phase_deg,
        phase_slope_mag_per_deg=args.phase_slope_mag_per_deg,
    )

    collecting_area_m2 = math.pi * (args.aperture_m / 2.0) ** 2
    photon_flux_m2_s = args.zero_mag_photon_flux_m2_s * 10.0 ** (-0.4 * mag_mesh)
    total_signal_e = (
        photon_flux_m2_s
        * collecting_area_m2
        * args.optical_throughput
        * args.quantum_efficiency
        * exposure_mesh
    )
    aperture_signal_e = total_signal_e * args.encircled_energy
    background_e = (
        args.sky_background_e_per_pix_s + args.dark_current_e_per_pix_s
    ) * exposure_mesh
    noise_var = (
        aperture_signal_e
        + args.aperture_pixels * background_e
        + args.aperture_pixels * args.read_noise_e**2
    )
    snr = aperture_signal_e / np.sqrt(np.maximum(noise_var, 1e-12))
    estimated_dn = aperture_signal_e / args.gain_electrons_per_dn
    return range_mesh, exposure_mesh, mag_mesh, snr, estimated_dn


def build_exposure_grid(args: argparse.Namespace) -> np.ndarray:
    if args.exposure_max_ms <= 0:
        raise ValueError("--exposure-max-ms must be positive")
    if args.exposure_min_ms < 0:
        raise ValueError("--exposure-min-ms cannot be negative")
    if args.exposure_min_ms == 0:
        positive_min_ms = max(args.exposure_positive_min_ms, 1e-9)
        positive = np.geomspace(
            positive_min_ms / 1000.0,
            args.exposure_max_ms / 1000.0,
            max(2, args.exposure_points - 1),
        )
        return np.concatenate(([0.0], positive))
    return np.geomspace(
        args.exposure_min_ms / 1000.0,
        args.exposure_max_ms / 1000.0,
        args.exposure_points,
    )


def parse_relationship_exposures(value: str, header_exposure_ms: float) -> np.ndarray:
    exposures = []
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        if item.lower() in {"header", "actual"}:
            exposures.append(header_exposure_ms)
        else:
            exposures.append(float(item))
    exposures.append(header_exposure_ms)
    cleaned = sorted({round(x, 9) for x in exposures if x > 0})
    return np.array(cleaned, dtype=float) / 1000.0


def add_chart_header(fig, title: str, subtitle: str) -> None:
    fig.text(
        0.07,
        0.965,
        title,
        ha="left",
        va="top",
        fontsize=17,
        fontweight=700,
        color=TOKENS["ink"],
    )
    fig.text(
        0.07,
        0.925,
        subtitle,
        ha="left",
        va="top",
        fontsize=10.5,
        color=TOKENS["muted"],
    )


def style_axes(ax) -> None:
    ax.set_facecolor(TOKENS["panel"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(TOKENS["axis"])
    ax.spines["bottom"].set_color(TOKENS["axis"])
    ax.tick_params(colors=TOKENS["muted"])
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontfamily(MONO_FONT_FAMILY)
        label.set_fontsize(9)


def format_exposure_axis(ax, exposure_max_ms: float) -> None:
    ax.set_yscale("symlog", linthresh=0.1, linscale=0.85)
    ticks = [0, 0.1, 1, 10, 100, 1000]
    ticks = [tick for tick in ticks if tick <= exposure_max_ms * 1.0001]
    ax.yaxis.set_major_locator(mticker.FixedLocator(ticks))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{y:g}"))
    ax.set_ylim(0, exposure_max_ms)


def common_heatmap_axes(ax, args: argparse.Namespace, geometry: HeaderGeometry) -> None:
    header_exp_ms = geometry.exposure_s * 1000.0
    ax.axhline(
        header_exp_ms,
        color=ORANGE["dark"],
        linewidth=1.6,
        linestyle="-",
        label=f"Header exposure {header_exp_ms:.3f} ms",
    )
    ax.axvspan(
        geometry.range_min_km,
        geometry.range_max_km,
        color=BLUE["xlight"],
        alpha=0.18,
        label="Terminal header range span",
    )
    ax.set_xscale("log")
    format_exposure_axis(ax, args.exposure_max_ms)
    ax.set_xlabel("Target-spacecraft range (km)")
    ax.set_ylabel("Exposure time (ms)")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:g}"))
    ax.grid(True, which="major", color=TOKENS["grid"], linewidth=0.9)
    ax.grid(True, which="minor", color=TOKENS["grid"], linewidth=0.45, alpha=0.55)


def write_grid_csv(
    output_path: Path,
    range_mesh: np.ndarray,
    exposure_mesh: np.ndarray,
    mag_mesh: np.ndarray,
    snr: np.ndarray,
    estimated_dn: np.ndarray,
) -> None:
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "range_km",
                "exposure_ms",
                "apparent_mag",
                "snr",
                "estimated_aperture_dn",
            ],
        )
        writer.writeheader()
        for r, t, m, s, dn in zip(
            range_mesh.ravel(),
            exposure_mesh.ravel(),
            mag_mesh.ravel(),
            snr.ravel(),
            estimated_dn.ravel(),
        ):
            writer.writerow(
                {
                    "range_km": f"{r:.6g}",
                    "exposure_ms": f"{t * 1000.0:.6g}",
                    "apparent_mag": f"{m:.6g}",
                    "snr": f"{s:.6g}",
                    "estimated_aperture_dn": f"{dn:.6g}",
                }
            )


def limiting_distance_for_snr(
    ranges_km: np.ndarray,
    exposures_s: np.ndarray,
    snr: np.ndarray,
    threshold: float,
    target_exposure_s: float,
) -> tuple[float, float] | None:
    row_idx = int(np.argmin(np.abs(exposures_s - target_exposure_s)))
    row = snr[row_idx]
    valid = row >= threshold
    if not np.any(valid):
        return None
    distance = float(np.max(ranges_km[valid]))
    return distance, float(row_idx)


def nearest_snr_and_mag(
    ranges_km: np.ndarray,
    mag_row: np.ndarray,
    snr_row: np.ndarray,
    target_range_km: float,
) -> tuple[float, float, float]:
    idx = int(np.argmin(np.abs(ranges_km - target_range_km)))
    return float(ranges_km[idx]), float(snr_row[idx]), float(mag_row[idx])


def plot_heatmap(
    args: argparse.Namespace,
    geometry: HeaderGeometry,
    ranges_km: np.ndarray,
    exposures_s: np.ndarray,
    range_mesh: np.ndarray,
    exposure_mesh: np.ndarray,
    mag_mesh: np.ndarray,
    snr: np.ndarray,
) -> Path:
    sns.set_theme(style="white")
    plt.rcParams.update(
        {
            "font.family": FONT_FAMILY,
            "figure.facecolor": TOKENS["surface"],
            "axes.facecolor": TOKENS["panel"],
            "axes.labelcolor": TOKENS["ink"],
            "text.color": TOKENS["ink"],
        }
    )

    fig, ax = plt.subplots(figsize=(11.6, 7.2))
    fig.patch.set_facecolor(TOKENS["surface"])
    style_axes(ax)

    snr_for_color = np.clip(snr, 0.1, 1e4)
    mesh = ax.pcolormesh(
        range_mesh,
        exposure_mesh * 1000.0,
        snr_for_color,
        shading="auto",
        cmap=OBSERVABILITY_CMAP,
        norm=LogNorm(vmin=0.5, vmax=max(100.0, float(np.nanmax(snr_for_color)))),
    )
    colorbar = fig.colorbar(mesh, ax=ax, pad=0.015)
    colorbar.set_label("Aperture SNR", color=TOKENS["ink"])
    colorbar.ax.tick_params(colors=TOKENS["muted"])

    contour_levels = [3, 5, 10, 30, 100]
    contours = ax.contour(
        range_mesh,
        exposure_mesh * 1000.0,
        snr,
        levels=contour_levels,
        colors=[TOKENS["ink"]],
        linewidths=1.0,
        alpha=0.78,
    )
    ax.clabel(contours, inline=True, fmt=lambda x: f"SNR {x:g}", fontsize=8)

    mag_levels = [6, 8, 10, 12, 14, 16]
    mag_contours = ax.contour(
        range_mesh,
        exposure_mesh * 1000.0,
        mag_mesh,
        levels=mag_levels,
        colors=[GOLD["dark"]],
        linewidths=0.85,
        linestyles="dashed",
        alpha=0.58,
    )
    ax.clabel(mag_contours, inline=True, fmt=lambda x: f"{x:g} mag", fontsize=7)

    common_heatmap_axes(ax, args, geometry)

    ax.legend(
        loc="lower left",
        frameon=True,
        facecolor=TOKENS["panel"],
        edgecolor=TOKENS["axis"],
        fontsize=9,
    )

    title = "DRACO short-exposure target observability map"
    subtitle = (
        f"R={args.object_radius_km:g} km, p={args.geometric_albedo:g}, "
        f"r_h={geometry.heliocentric_au:.2f} AU, phase={geometry.phase_deg:.2f} deg; "
        f"SNR includes shot noise, {args.read_noise_e:g} e- read noise, "
        f"{args.aperture_pixels:g}-pixel aperture"
    )
    add_chart_header(fig, title, subtitle)
    fig.text(
        0.07,
        0.025,
        (
            "Model: m = m_sun - 2.5 log10[p R^2/(r_h^2 Delta^2)] + beta alpha; "
            "signal = photon flux x aperture area x throughput x QE x exposure x encircled energy."
        ),
        ha="left",
        va="bottom",
        fontsize=8.7,
        color=TOKENS["muted"],
    )
    fig.subplots_adjust(top=0.85, bottom=0.12, left=0.085, right=0.96)

    output_path = args.output_dir / "dart_draco_observability_heatmap.png"
    fig.savefig(output_path, dpi=180)
    fig.savefig(output_path.with_suffix(".svg"))
    plt.close(fig)
    return output_path


def plot_magnitude_heatmap(
    args: argparse.Namespace,
    geometry: HeaderGeometry,
    range_mesh: np.ndarray,
    exposure_mesh: np.ndarray,
    mag_mesh: np.ndarray,
) -> Path:
    sns.set_theme(style="white")
    plt.rcParams.update(
        {
            "font.family": FONT_FAMILY,
            "figure.facecolor": TOKENS["surface"],
            "axes.facecolor": TOKENS["panel"],
            "axes.labelcolor": TOKENS["ink"],
            "text.color": TOKENS["ink"],
        }
    )

    fig, ax = plt.subplots(figsize=(11.6, 7.2))
    fig.patch.set_facecolor(TOKENS["surface"])
    style_axes(ax)

    mesh = ax.pcolormesh(
        range_mesh,
        exposure_mesh * 1000.0,
        mag_mesh,
        shading="auto",
        cmap=MAGNITUDE_CMAP,
        norm=Normalize(vmin=float(np.nanmin(mag_mesh)), vmax=float(np.nanmax(mag_mesh))),
    )
    colorbar = fig.colorbar(mesh, ax=ax, pad=0.015)
    colorbar.set_label("Apparent magnitude", color=TOKENS["ink"])
    colorbar.ax.invert_yaxis()
    colorbar.ax.tick_params(colors=TOKENS["muted"])

    mag_levels = [0, 2, 4, 6, 8, 10, 12, 14, 16]
    mag_levels = [
        level
        for level in mag_levels
        if np.nanmin(mag_mesh) <= level <= np.nanmax(mag_mesh)
    ]
    if mag_levels:
        contours = ax.contour(
            range_mesh,
            exposure_mesh * 1000.0,
            mag_mesh,
            levels=mag_levels,
            colors=[TOKENS["ink"]],
            linewidths=0.9,
            alpha=0.72,
        )
        ax.clabel(contours, inline=True, fmt=lambda x: f"{x:g} mag", fontsize=8)

    common_heatmap_axes(ax, args, geometry)
    ax.legend(
        loc="lower left",
        frameon=True,
        facecolor=TOKENS["panel"],
        edgecolor=TOKENS["axis"],
        fontsize=9,
    )

    add_chart_header(
        fig,
        "Target apparent magnitude over range and exposure",
        (
            f"R={args.object_radius_km:g} km, p={args.geometric_albedo:g}; "
            "exposure changes SNR/DN, not apparent magnitude, so bands are vertical"
        ),
    )
    fig.text(
        0.07,
        0.025,
        (
            "Apparent magnitude is set by Sun-target-camera geometry and target "
            "reflectance; exposure time only changes the collected signal."
        ),
        ha="left",
        va="bottom",
        fontsize=8.7,
        color=TOKENS["muted"],
    )
    fig.subplots_adjust(top=0.85, bottom=0.12, left=0.085, right=0.96)

    output_path = args.output_dir / "dart_draco_apparent_magnitude_heatmap.png"
    fig.savefig(output_path, dpi=180)
    fig.savefig(output_path.with_suffix(".svg"))
    plt.close(fig)
    return output_path


def plot_snr_magnitude_relation(
    args: argparse.Namespace,
    geometry: HeaderGeometry,
    ranges_km: np.ndarray,
) -> Path:
    exposure_samples_s = parse_relationship_exposures(
        args.relationship_exposures_ms, geometry.exposure_s * 1000.0
    )
    _, _, mag_mesh, snr, _ = snr_grid(ranges_km, exposure_samples_s, args, geometry)
    mag = mag_mesh[0]

    sns.set_theme(style="whitegrid")
    plt.rcParams.update(
        {
            "font.family": FONT_FAMILY,
            "figure.facecolor": TOKENS["surface"],
            "axes.facecolor": TOKENS["panel"],
            "axes.labelcolor": TOKENS["ink"],
            "text.color": TOKENS["ink"],
        }
    )
    fig, ax = plt.subplots(figsize=(10.8, 6.6))
    fig.patch.set_facecolor(TOKENS["surface"])
    style_axes(ax)

    colors = [BLUE["dark"], BLUE["mid"], BLUE["base"], GOLD["mid"], ORANGE["base"], ORANGE["dark"]]
    for idx, exposure_s in enumerate(exposure_samples_s):
        label = f"{exposure_s * 1000.0:g} ms"
        if abs(exposure_s - geometry.exposure_s) / geometry.exposure_s < 0.02:
            label = f"header {geometry.exposure_s * 1000.0:.3f} ms"
            linewidth = 2.8
            linestyle = "-"
        else:
            linewidth = 1.8
            linestyle = "--" if exposure_s * 1000.0 < geometry.exposure_s * 1000.0 else "-"
        ax.plot(
            mag,
            np.maximum(snr[idx], 1e-3),
            label=label,
            color=colors[idx % len(colors)],
            linewidth=linewidth,
            linestyle=linestyle,
        )

    for threshold in [3, 5, 10]:
        ax.axhline(
            threshold,
            color=TOKENS["muted"],
            linewidth=0.9,
            linestyle=":",
        )
        ax.text(
            float(np.nanmax(mag)),
            threshold * 1.04,
            f"SNR {threshold}",
            ha="right",
            va="bottom",
            fontsize=8,
            color=TOKENS["muted"],
        )

    ax.set_yscale("log")
    ax.set_xlabel("Apparent magnitude (fainter to the right)")
    ax.set_ylabel("Aperture SNR")
    ax.set_xlim(float(np.nanmin(mag)), float(np.nanmax(mag)))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda y, _: f"{y:g}"))
    ax.grid(True, which="major", color=TOKENS["grid"], linewidth=0.9)
    ax.grid(True, which="minor", color=TOKENS["grid"], linewidth=0.45, alpha=0.55)
    ax.legend(
        loc="upper right",
        frameon=True,
        facecolor=TOKENS["panel"],
        edgecolor=TOKENS["axis"],
        fontsize=8.5,
        title="Exposure",
    )

    add_chart_header(
        fig,
        "SNR falls with fainter apparent magnitude, with exposure as the lever",
        (
            "Each curve holds exposure fixed and sweeps distance; detection "
            "thresholds are shown at SNR 3, 5, and 10"
        ),
    )
    fig.text(
        0.07,
        0.025,
        (
            "This is the clearest view of the relationship: apparent magnitude "
            "sets photon rate, exposure scales collected signal, and noise sets the SNR floor."
        ),
        ha="left",
        va="bottom",
        fontsize=8.7,
        color=TOKENS["muted"],
    )
    fig.subplots_adjust(top=0.84, bottom=0.14, left=0.09, right=0.975)

    output_path = args.output_dir / "dart_draco_snr_vs_apparent_magnitude.png"
    fig.savefig(output_path, dpi=180)
    fig.savefig(output_path.with_suffix(".svg"))
    plt.close(fig)
    return output_path


def write_summary(
    args: argparse.Namespace,
    geometry: HeaderGeometry,
    ranges_km: np.ndarray,
    exposures_s: np.ndarray,
    mag_mesh: np.ndarray,
    snr: np.ndarray,
) -> Path:
    header_row = int(np.argmin(np.abs(exposures_s - geometry.exposure_s)))
    snr_header = snr[header_row]
    mag_header = mag_mesh[header_row]
    thresholds = [3, 5, 10, 30]
    lines = [
        "DART/DRACO observability heatmap summary",
        f"Input directory: {args.input_dir}",
        f"FITS glob: {args.glob}",
        f"Frames read: {geometry.frame_count}",
        f"Header terminal range span: {geometry.range_min_km:.3f} to {geometry.range_max_km:.3f} km",
        f"Header exposure: {geometry.exposure_s * 1000.0:.6f} ms",
        f"Exposure grid: {exposures_s[0] * 1000.0:.6g} to {exposures_s[-1] * 1000.0:.6g} ms",
        f"Distance grid: {ranges_km[0]:.6g} to {ranges_km[-1]:.6g} km",
        f"Heliocentric distance: {geometry.heliocentric_au:.4f} AU",
        f"Phase angle: {geometry.phase_deg:.4f} deg",
        f"Target radius: {args.object_radius_km:g} km",
        f"Geometric albedo: {args.geometric_albedo:g}",
        f"Aperture diameter: {args.aperture_m:g} m",
        f"Throughput: {args.optical_throughput:g}",
        f"Quantum efficiency: {args.quantum_efficiency:g}",
        f"Encircled energy: {args.encircled_energy:g}",
        f"Aperture pixels: {args.aperture_pixels:g}",
        f"Read noise: {args.read_noise_e:g} e-",
        f"Gain: {args.gain_electrons_per_dn:g} e-/DN",
        "",
        "At the header exposure:",
        f"  Nearest grid exposure: {exposures_s[header_row] * 1000.0:.6f} ms",
        f"  SNR at grid minimum range ({ranges_km[0]:.3f} km): {snr_header[0]:.3g}",
        f"  SNR at grid maximum range ({ranges_km[-1]:.3f} km): {snr_header[-1]:.3g}",
        f"  Apparent mag at grid minimum range: {mag_header[0]:.3f}",
        f"  Apparent mag at grid maximum range: {mag_header[-1]:.3f}",
    ]
    terminal_near = nearest_snr_and_mag(
        ranges_km, mag_header, snr_header, geometry.range_min_km
    )
    terminal_far = nearest_snr_and_mag(
        ranges_km, mag_header, snr_header, geometry.range_max_km
    )
    lines.extend(
        [
            f"  SNR near terminal minimum range ({terminal_near[0]:.3f} km): {terminal_near[1]:.3g}, mag {terminal_near[2]:.3f}",
            f"  SNR near terminal maximum range ({terminal_far[0]:.3f} km): {terminal_far[1]:.3g}, mag {terminal_far[2]:.3f}",
        ]
    )
    for threshold in thresholds:
        result = limiting_distance_for_snr(
            ranges_km, exposures_s, snr, threshold, geometry.exposure_s
        )
        if result is None:
            lines.append(f"  SNR>={threshold:g}: not reached anywhere on the grid")
            continue
        distance, _ = result
        mag = float(
            apparent_magnitude(
                np.array([distance]),
                sun_mag=args.sun_mag,
                geometric_albedo=args.geometric_albedo,
                radius_km=args.object_radius_km,
                heliocentric_au=geometry.heliocentric_au,
                phase_deg=geometry.phase_deg,
                phase_slope_mag_per_deg=args.phase_slope_mag_per_deg,
            )[0]
        )
        lines.append(
            f"  SNR>={threshold:g}: up to {distance:.3f} km, target mag {mag:.3f}"
        )

    path = args.output_dir / "dart_draco_observability_summary.txt"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    geometry = read_header_geometry(args.input_dir, args.glob)
    distance_min = args.distance_min_km or geometry.range_min_km
    distance_max = args.distance_max_km or geometry.range_max_km
    ranges_km = np.geomspace(distance_min, distance_max, args.distance_points)
    exposures_s = build_exposure_grid(args)

    range_mesh, exposure_mesh, mag_mesh, snr, estimated_dn = snr_grid(
        ranges_km, exposures_s, args, geometry
    )
    csv_path = args.output_dir / "dart_draco_observability_grid.csv"
    write_grid_csv(csv_path, range_mesh, exposure_mesh, mag_mesh, snr, estimated_dn)
    chart_path = plot_heatmap(
        args, geometry, ranges_km, exposures_s, range_mesh, exposure_mesh, mag_mesh, snr
    )
    mag_chart_path = plot_magnitude_heatmap(
        args, geometry, range_mesh, exposure_mesh, mag_mesh
    )
    relation_chart_path = plot_snr_magnitude_relation(args, geometry, ranges_km)
    summary_path = write_summary(args, geometry, ranges_km, exposures_s, mag_mesh, snr)

    header_row = int(np.argmin(np.abs(exposures_s - geometry.exposure_s)))
    print(f"frames={geometry.frame_count}")
    print(f"header_exposure_ms={geometry.exposure_s * 1000.0:.6f}")
    print(f"range_grid_km={ranges_km[0]:.3f}..{ranges_km[-1]:.3f}")
    print(
        "header_exposure_snr_near_far={:.3g},{:.3g}".format(
            snr[header_row, 0], snr[header_row, -1]
        )
    )
    print(f"csv={csv_path}")
    print(f"snr_heatmap={chart_path}")
    print(f"magnitude_heatmap={mag_chart_path}")
    print(f"snr_magnitude_relation={relation_chart_path}")
    print(f"summary={summary_path}")


if __name__ == "__main__":
    main()
