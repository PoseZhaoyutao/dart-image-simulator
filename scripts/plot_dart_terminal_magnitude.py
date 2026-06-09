"""Estimate and plot DART terminal-phase target magnitude from FITS headers.

The script reads DRACO FITS headers, uses the target-spacecraft range,
heliocentric distance, and phase angle stored in the PDS products, and writes
both a CSV table and static magnitude trend charts.
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import seaborn as sns
from astropy.io import fits


AU_KM = 149_597_870.7
DEFAULT_INPUT_DIR = Path(
    r"E:/Datasets/DART/data_dracocal/terminal/2022/269"
)
DEFAULT_OUTPUT_DIR = Path("output/terminal_magnitude")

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


@dataclass(frozen=True)
class MagnitudeSample:
    file_name: str
    utc: datetime
    elapsed_s: float
    range_km: float
    heliocentric_au: float
    phase_deg: float
    exposure_s: float
    delta_mag_geometry: float
    delta_mag_phase: float
    delta_mag_total: float
    apparent_mag: float
    brightness_factor: float
    photon_flux_m2_s: float
    estimated_electrons: float
    estimated_dn: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compute DART/DRACO terminal-phase apparent magnitude estimates "
            "from FITS header geometry and plot the time variation."
        )
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=DEFAULT_INPUT_DIR,
        help="Directory containing terminal DRACO FITS products.",
    )
    parser.add_argument(
        "--glob",
        default="*_02_iof.fits",
        help="FITS file glob under --input-dir.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for CSV and chart outputs.",
    )
    parser.add_argument(
        "--object-radius-km",
        type=float,
        default=0.39,
        help="Effective target radius in km. Default approximates Didymos.",
    )
    parser.add_argument(
        "--geometric-albedo",
        type=float,
        default=0.15,
        help="Target geometric albedo in the observing band.",
    )
    parser.add_argument(
        "--phase-slope-mag-per-deg",
        type=float,
        default=0.03,
        help="Linear phase darkening coefficient beta, mag/deg.",
    )
    parser.add_argument(
        "--sun-mag",
        type=float,
        default=-26.74,
        help="Solar magnitude in the chosen band, default close to V band.",
    )
    parser.add_argument(
        "--aperture-m",
        type=float,
        default=0.20828,
        help="Telescope aperture diameter in meters. Default is DRACO's 208.28 mm aperture.",
    )
    parser.add_argument(
        "--optical-throughput",
        type=float,
        default=0.5,
        help="Band-integrated optical throughput multiplier for rough electron estimates.",
    )
    parser.add_argument(
        "--quantum-efficiency",
        type=float,
        default=0.5,
        help="Band-integrated detector QE multiplier for rough electron estimates.",
    )
    parser.add_argument(
        "--gain-electrons-per-dn",
        type=float,
        default=1.0,
        help="Electrons per DN for rough DN estimates; set to calibrated gain if known.",
    )
    parser.add_argument(
        "--zero-mag-photon-flux-m2-s",
        type=float,
        default=8.8e9,
        help=(
            "Approximate band-integrated photon flux for a zero-magnitude source, "
            "photons s^-1 m^-2."
        ),
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=0,
        help="Optional cap for quick checks; 0 reads all matching files.",
    )
    return parser.parse_args()


def parse_utc(value: str) -> datetime:
    if "." in value:
        return datetime.strptime(value, "%Y-%m-%dT%H:%M:%S.%f")
    return datetime.strptime(value, "%Y-%m-%dT%H:%M:%S")


def apparent_magnitude(
    *,
    sun_mag: float,
    geometric_albedo: float,
    radius_km: float,
    heliocentric_au: float,
    range_km: float,
    phase_deg: float,
    phase_slope_mag_per_deg: float,
) -> float:
    """Estimate reflected-light apparent magnitude.

    F_obj/F_sun ~= p * R^2 / (r_h^2 * Delta^2), with R and Delta converted
    to AU and a linear phase correction added in magnitudes.
    """
    radius_au = radius_km / AU_KM
    range_au = range_km / AU_KM
    reflected_ratio = (
        geometric_albedo
        * radius_au**2
        / (heliocentric_au**2 * range_au**2)
    )
    return (
        sun_mag
        - 2.5 * math.log10(reflected_ratio)
        + phase_slope_mag_per_deg * phase_deg
    )


def camera_signal_estimate(
    *,
    apparent_mag: float,
    exposure_s: float,
    aperture_m: float,
    optical_throughput: float,
    quantum_efficiency: float,
    gain_electrons_per_dn: float,
    zero_mag_photon_flux_m2_s: float,
) -> tuple[float, float, float]:
    """Estimate detected photons/electrons/DN from apparent magnitude.

    This is a rough camera-level conversion. For calibrated DRACO photometry,
    replace the default throughput, QE, and gain with instrument calibration
    values or use a measured zero point.
    """
    collecting_area_m2 = math.pi * (aperture_m / 2.0) ** 2
    photon_flux_m2_s = zero_mag_photon_flux_m2_s * 10.0 ** (-0.4 * apparent_mag)
    electrons = (
        photon_flux_m2_s
        * collecting_area_m2
        * optical_throughput
        * quantum_efficiency
        * exposure_s
    )
    estimated_dn = electrons / gain_electrons_per_dn
    return photon_flux_m2_s, electrons, estimated_dn


def read_samples(args: argparse.Namespace) -> list[MagnitudeSample]:
    files = sorted(args.input_dir.glob(args.glob))
    if args.max_files > 0:
        files = files[: args.max_files]
    if not files:
        raise FileNotFoundError(f"No FITS files matched {args.input_dir / args.glob}")

    header_rows = []
    for path in files:
        header = fits.getheader(path)
        try:
            utc = parse_utc(header.get("ACQ_UTC") or header["COR_UTC"])
            range_km = float(header["PSCRNG"])
            heliocentric_au = float(header["PHDIST"])
            phase_deg = float(header["PSPHASE"])
            exposure_s = float(header["EXPTIME"])
        except KeyError as exc:
            raise KeyError(f"{path} is missing required header card {exc}") from exc
        header_rows.append(
            (path.name, utc, range_km, heliocentric_au, phase_deg, exposure_s)
        )

    first_utc = header_rows[0][1]
    range0 = header_rows[0][2]
    heliocentric0 = header_rows[0][3]
    phase0 = header_rows[0][4]
    mag0 = apparent_magnitude(
        sun_mag=args.sun_mag,
        geometric_albedo=args.geometric_albedo,
        radius_km=args.object_radius_km,
        heliocentric_au=heliocentric0,
        range_km=range0,
        phase_deg=phase0,
        phase_slope_mag_per_deg=args.phase_slope_mag_per_deg,
    )

    samples = []
    for file_name, utc, range_km, heliocentric_au, phase_deg, exposure_s in header_rows:
        delta_mag_geometry = (
            5.0 * math.log10(range_km / range0)
            + 5.0 * math.log10(heliocentric_au / heliocentric0)
        )
        delta_mag_phase = args.phase_slope_mag_per_deg * (phase_deg - phase0)
        delta_mag_total = delta_mag_geometry + delta_mag_phase
        mag = apparent_magnitude(
            sun_mag=args.sun_mag,
            geometric_albedo=args.geometric_albedo,
            radius_km=args.object_radius_km,
            heliocentric_au=heliocentric_au,
            range_km=range_km,
            phase_deg=phase_deg,
            phase_slope_mag_per_deg=args.phase_slope_mag_per_deg,
        )
        photon_flux_m2_s, estimated_electrons, estimated_dn = camera_signal_estimate(
            apparent_mag=mag,
            exposure_s=exposure_s,
            aperture_m=args.aperture_m,
            optical_throughput=args.optical_throughput,
            quantum_efficiency=args.quantum_efficiency,
            gain_electrons_per_dn=args.gain_electrons_per_dn,
            zero_mag_photon_flux_m2_s=args.zero_mag_photon_flux_m2_s,
        )
        samples.append(
            MagnitudeSample(
                file_name=file_name,
                utc=utc,
                elapsed_s=(utc - first_utc).total_seconds(),
                range_km=range_km,
                heliocentric_au=heliocentric_au,
                phase_deg=phase_deg,
                exposure_s=exposure_s,
                delta_mag_geometry=delta_mag_geometry,
                delta_mag_phase=delta_mag_phase,
                delta_mag_total=delta_mag_total,
                apparent_mag=mag,
                brightness_factor=10.0 ** (-0.4 * (mag - mag0)),
                photon_flux_m2_s=photon_flux_m2_s,
                estimated_electrons=estimated_electrons,
                estimated_dn=estimated_dn,
            )
        )
    return samples


def write_csv(samples: list[MagnitudeSample], output_path: Path) -> None:
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "file_name",
                "utc",
                "elapsed_s",
                "range_km",
                "heliocentric_au",
                "phase_deg",
                "exposure_s",
                "delta_mag_geometry",
                "delta_mag_phase",
                "delta_mag_total",
                "apparent_mag",
                "brightness_factor",
                "photon_flux_m2_s",
                "estimated_electrons",
                "estimated_dn",
            ],
        )
        writer.writeheader()
        for sample in samples:
            row = sample.__dict__.copy()
            row["utc"] = sample.utc.isoformat(timespec="milliseconds")
            writer.writerow(row)


def add_chart_header(fig, title: str, subtitle: str) -> None:
    fig.text(
        0.08,
        0.965,
        title,
        ha="left",
        va="top",
        fontsize=17,
        fontweight=700,
        color=TOKENS["ink"],
    )
    fig.text(
        0.08,
        0.925,
        subtitle,
        ha="left",
        va="top",
        fontsize=10.5,
        color=TOKENS["muted"],
    )


def format_time_axis(ax) -> None:
    locator = mdates.HourLocator(interval=1)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.tick_params(axis="x", labelrotation=0)


def style_axes(ax) -> None:
    ax.set_facecolor(TOKENS["panel"])
    ax.grid(True, axis="y", color=TOKENS["grid"], linewidth=1.0)
    ax.grid(True, axis="x", color=TOKENS["grid"], linewidth=0.7, alpha=0.55)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(TOKENS["axis"])
    ax.spines["bottom"].set_color(TOKENS["axis"])
    ax.tick_params(colors=TOKENS["muted"])
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontfamily(MONO_FONT_FAMILY)
        label.set_fontsize(9)


def plot_magnitude(samples: list[MagnitudeSample], args: argparse.Namespace) -> Path:
    times = [sample.utc for sample in samples]
    apparent_mag = [sample.apparent_mag for sample in samples]
    delta_mag = [sample.delta_mag_total for sample in samples]
    ranges = [sample.range_km for sample in samples]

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

    fig, axes = plt.subplots(
        2,
        1,
        figsize=(11.5, 8.2),
        sharex=True,
        gridspec_kw={"height_ratios": [2.2, 1.0], "hspace": 0.18},
    )
    fig.patch.set_facecolor(TOKENS["surface"])

    ax_mag, ax_range = axes
    sns.lineplot(
        x=times,
        y=apparent_mag,
        ax=ax_mag,
        color=BLUE["mid"],
        linewidth=2.2,
        errorbar=None,
    )
    ax_mag.scatter(times[0], apparent_mag[0], s=46, color=GOLD["mid"], zorder=4)
    ax_mag.scatter(times[-1], apparent_mag[-1], s=46, color=GOLD["mid"], zorder=4)
    ax_mag.invert_yaxis()
    ax_mag.set_ylabel("Apparent magnitude")
    ax_mag.yaxis.set_major_locator(mticker.MaxNLocator(8))
    style_axes(ax_mag)
    ax_mag.annotate(
        f"{apparent_mag[0]:.2f} mag",
        xy=(times[0], apparent_mag[0]),
        xytext=(16, 12),
        textcoords="offset points",
        fontsize=9.5,
        color=TOKENS["ink"],
        arrowprops={"arrowstyle": "-", "color": TOKENS["muted"], "linewidth": 1},
    )
    ax_mag.annotate(
        f"{apparent_mag[-1]:.2f} mag",
        xy=(times[-1], apparent_mag[-1]),
        xytext=(-88, -24),
        textcoords="offset points",
        fontsize=9.5,
        color=TOKENS["ink"],
        arrowprops={"arrowstyle": "-", "color": TOKENS["muted"], "linewidth": 1},
    )

    sns.lineplot(
        x=times,
        y=ranges,
        ax=ax_range,
        color=GOLD["mid"],
        linewidth=2.0,
        errorbar=None,
    )
    ax_range.set_yscale("log")
    ax_range.set_ylabel("Range (km)")
    ax_range.set_xlabel("UTC time on 2022-09-26")
    style_axes(ax_range)
    format_time_axis(ax_range)

    start = samples[0]
    end = samples[-1]
    duration_h = (end.elapsed_s - start.elapsed_s) / 3600.0
    subtitle = (
        f"{len(samples):,} DRACO terminal FITS headers; "
        f"R={args.object_radius_km:g} km, p={args.geometric_albedo:g}, "
        f"beta={args.phase_slope_mag_per_deg:g} mag/deg; "
        f"range {start.range_km:,.0f}->{end.range_km:,.0f} km over {duration_h:.2f} h"
    )
    add_chart_header(
        fig,
        "DART terminal target brightened by about 8.8 magnitudes",
        subtitle,
    )

    fig.text(
        0.08,
        0.025,
        (
            "Magnitude model: m = m_sun - 2.5 log10[p R^2 / "
            "(r_h^2 Delta^2)] + beta alpha. Lower magnitude is brighter."
        ),
        ha="left",
        va="bottom",
        fontsize=9,
        color=TOKENS["muted"],
    )
    fig.subplots_adjust(top=0.86, bottom=0.105, left=0.085, right=0.975)

    png_path = args.output_dir / "dart_terminal_apparent_magnitude.png"
    svg_path = args.output_dir / "dart_terminal_apparent_magnitude.svg"
    fig.savefig(png_path, dpi=180)
    fig.savefig(svg_path)
    plt.close(fig)

    delta_path = args.output_dir / "dart_terminal_delta_magnitude.png"
    plot_delta_mag(times, delta_mag, samples, args, delta_path)
    return png_path


def plot_delta_mag(
    times: list[datetime],
    delta_mag: list[float],
    samples: list[MagnitudeSample],
    args: argparse.Namespace,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(10.8, 5.8))
    fig.patch.set_facecolor(TOKENS["surface"])
    sns.lineplot(
        x=times,
        y=delta_mag,
        ax=ax,
        color=BLUE["mid"],
        linewidth=2.2,
        errorbar=None,
    )
    ax.axhline(0, color=TOKENS["axis"], linewidth=1)
    ax.invert_yaxis()
    ax.set_ylabel("Magnitude change from first frame")
    ax.set_xlabel("UTC time on 2022-09-26")
    style_axes(ax)
    format_time_axis(ax)
    add_chart_header(
        fig,
        "Relative magnitude change during terminal approach",
        (
            f"Geometry from PSCRNG/PHDIST/PSPHASE; final Δm="
            f"{samples[-1].delta_mag_total:.2f}, brightness factor "
            f"{samples[-1].brightness_factor:,.0f}x"
        ),
    )
    fig.subplots_adjust(top=0.82, bottom=0.15, left=0.09, right=0.98)
    fig.savefig(output_path, dpi=180)
    fig.savefig(output_path.with_suffix(".svg"))
    plt.close(fig)


def write_summary(samples: list[MagnitudeSample], args: argparse.Namespace) -> Path:
    start = samples[0]
    end = samples[-1]
    path = args.output_dir / "dart_terminal_magnitude_summary.txt"
    text = "\n".join(
        [
            "DART terminal apparent magnitude estimate",
            f"Input directory: {args.input_dir}",
            f"FITS glob: {args.glob}",
            f"Frames: {len(samples)}",
            f"Time span: {start.utc.isoformat()} to {end.utc.isoformat()}",
            f"Range: {start.range_km:.3f} km to {end.range_km:.3f} km",
            f"Heliocentric distance: {start.heliocentric_au:.4f} AU to {end.heliocentric_au:.4f} AU",
            f"Phase angle: {start.phase_deg:.3f} deg to {end.phase_deg:.3f} deg",
            f"Assumed radius: {args.object_radius_km:g} km",
            f"Assumed geometric albedo: {args.geometric_albedo:g}",
            f"Assumed phase slope: {args.phase_slope_mag_per_deg:g} mag/deg",
            f"Solar magnitude: {args.sun_mag:g}",
            f"Camera aperture diameter: {args.aperture_m:g} m",
            f"Optical throughput: {args.optical_throughput:g}",
            f"Quantum efficiency: {args.quantum_efficiency:g}",
            f"Gain: {args.gain_electrons_per_dn:g} e-/DN",
            f"Zero-mag photon flux: {args.zero_mag_photon_flux_m2_s:g} photons s^-1 m^-2",
            f"Apparent magnitude: {start.apparent_mag:.3f} to {end.apparent_mag:.3f}",
            f"Delta magnitude: {end.delta_mag_total:.3f}",
            f"Brightness factor: {end.brightness_factor:.3f}x",
            f"Estimated electrons per exposure: {start.estimated_electrons:.3e} to {end.estimated_electrons:.3e}",
            f"Estimated DN per exposure: {start.estimated_dn:.3e} to {end.estimated_dn:.3e}",
        ]
    )
    path.write_text(text, encoding="utf-8")
    return path


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    samples = read_samples(args)
    csv_path = args.output_dir / "dart_terminal_magnitude.csv"
    write_csv(samples, csv_path)
    chart_path = plot_magnitude(samples, args)
    summary_path = write_summary(samples, args)
    print(f"frames={len(samples)}")
    print(f"csv={csv_path}")
    print(f"chart={chart_path}")
    print(f"summary={summary_path}")
    print(
        "start_mag={:.3f} end_mag={:.3f} delta_mag={:.3f} brightness_factor={:.1f}x".format(
            samples[0].apparent_mag,
            samples[-1].apparent_mag,
            samples[-1].delta_mag_total,
            samples[-1].brightness_factor,
        )
    )


if __name__ == "__main__":
    main()
