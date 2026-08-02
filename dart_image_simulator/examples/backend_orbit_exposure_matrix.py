from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

from dart_sim import Simulator, prepare_config
from dart_sim.io import write_run
from dart_sim.timeline import build_timeline


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SIM_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = SIM_ROOT / "output" / "backend_orbit_exposure_matrix_20260615"
SPICE_META_KERNEL = PROJECT_ROOT / "output" / "spice_kernels" / "dart_local.tm"


def _utc_text(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _common_config() -> dict[str, Any]:
    return {
        "dimensions": [256, 256],
        "seed": 20260615,
        "camera": {"pixel_pitch_um": 13.0},
        "optics": {
            "focal_length_m": 2.6283343,
            "aperture_m": 0.20828,
            "throughput": 0.5,
            "quantum_efficiency": 0.5,
            "zero_mag_photon_flux_m2_s": 8.8e9,
        },
        "detector": {
            "gain_e_per_dn": 15.0,
            "read_noise_e": 5.0,
            "dark_current_e_per_s": 0.02,
            "saturation_dn": 4095.0,
            "bias_dn": 20.0,
            "row_fpn_dn": 0.03,
            "column_fpn_dn": 0.05,
            "quantize": False,
            "adc_bits": 12,
        },
        "psf": {"model": "gaussian_integrated", "sigma_px": 1.15},
        "observability": {"detection_threshold_snr": 5.0},
    }


def _spice_config(
    *,
    exposure_ms: float,
    start_epoch_utc: str,
    integration_samples: int,
    frame_count: int = 1,
    cadence_s: float = 0.2,
) -> dict[str, Any]:
    config = _common_config()
    config.update(
        {
            "input_mode": "spice",
            "dimensions": [1024, 1024],
            "exposure_ms": exposure_ms,
            "timeline": {
                "start_epoch_utc": start_epoch_utc,
                "cadence_s": cadence_s,
                "frame_count": frame_count,
                "integration_samples": integration_samples,
                "integration_rule": "midpoint",
                "on_frame_error": "fail_run",
            },
            "detector": {
                **config["detector"],
                "read_noise_e": 5.0,
                "row_fpn_dn": 0.0,
                "column_fpn_dn": 0.0,
            },
            "spice": {
                "meta_kernel": str(SPICE_META_KERNEL),
                "observer": "-135",
                "camera_frame": "DART_DRACO",
                "inertial_frame": "J2000",
                "aberration": "LT+S",
                "attitude_source": "ck",
                "phase_law": "lambert",
            },
            "targets": [
                {
                    "name": "didymos_spice",
                    "model": "spice",
                    "target": "920065803",
                    "radius_km": 0.39,
                    "albedo": 0.15,
                },
                {
                    "name": "dimorphos_spice",
                    "model": "spice",
                    "target": "120065803",
                    "radius_km": 0.08,
                    "albedo": 0.15,
                },
            ],
        }
    )
    return config


def _manual_config(
    *,
    exposure_ms: float,
    integration_samples: int,
    targets: list[dict[str, Any]],
    frame_count: int = 1,
    cadence_s: float = 0.2,
) -> dict[str, Any]:
    config = _common_config()
    config.update(
        {
            "input_mode": "direct",
            "exposure_ms": exposure_ms,
            "timeline": {
                "start_epoch_utc": "2022-09-26T23:14:00Z",
                "cadence_s": cadence_s,
                "frame_count": frame_count,
                "integration_samples": integration_samples,
                "integration_rule": "midpoint",
                "on_frame_error": "fail_run",
            },
            "targets": targets,
        }
    )
    return config


def _distance_to_frame(x: float, y: float, width: int, height: int) -> float:
    dx = max(0.0, -x, x - (width - 1))
    dy = max(0.0, -y, y - (height - 1))
    return math.hypot(dx, dy)


def _find_spice_epoch() -> tuple[str, bool, list[dict[str, Any]]]:
    scan = prepare_config(
        _spice_config(
            exposure_ms=5.0,
            start_epoch_utc="2022-09-26T23:12:00Z",
            integration_samples=1,
            frame_count=361,
            cadence_s=0.5,
        ),
        input_mode="spice",
        base_dir=SIM_ROOT,
    )
    timeline = build_timeline(scan.exposure, scan.timeline)
    sim = Simulator(scan)
    provider, owned = sim._provider()
    best: tuple[tuple[int, float, float], str, bool, list[dict[str, Any]]] | None = None
    try:
        for frame in timeline.frames:
            rows = []
            frame_inside = False
            frame_score = float("inf")
            center_score = float("inf")
            transform_cache: dict[float, np.ndarray] = {}
            for target in scan.targets:
                try:
                    x, y, _, distance_km = sim._sample_position(
                        target,
                        frame,
                        frame.midpoint_utc,
                        provider,
                        transform_cache,
                    )
                    inside = 0 <= x < scan.camera.width and 0 <= y < scan.camera.height
                    frame_inside = frame_inside or inside
                    outside = _distance_to_frame(x, y, scan.camera.width, scan.camera.height)
                    center = math.hypot(
                        x - (scan.camera.width - 1) / 2,
                        y - (scan.camera.height - 1) / 2,
                    )
                    frame_score = min(frame_score, outside)
                    center_score = min(center_score, center)
                    rows.append(
                        {
                            "name": target.name,
                            "x": x,
                            "y": y,
                            "inside_frame": inside,
                            "distance_km": distance_km,
                            "error": "",
                        }
                    )
                except Exception as error:
                    rows.append(
                        {
                            "name": target.name,
                            "x": "",
                            "y": "",
                            "inside_frame": False,
                            "distance_km": "",
                            "error": str(error),
                        }
                    )
            # Prefer any in-frame target, then the one closest to the center.
            key = (0 if frame_inside else 1, center_score if frame_inside else frame_score, center_score)
            if best is None or key < best[0]:
                best = (key, _utc_text(frame.start_utc), frame_inside, rows)
    finally:
        if owned and provider is not None:
            provider.close()
    if best is None:
        raise RuntimeError("SPICE epoch scan produced no candidate frames")
    _, epoch, inside, rows = best
    return epoch, inside, rows


def _display(array: np.ndarray) -> np.ndarray:
    data = np.asarray(array, dtype=float)
    finite = data[np.isfinite(data)]
    if finite.size == 0:
        return np.zeros(data.shape, dtype=np.uint8)
    median = float(np.median(finite))
    sigma = float(np.median(np.abs(finite - median)) * 1.4826)
    if sigma <= 0:
        sigma = float(np.std(finite))
    if sigma <= 0:
        sigma = 1.0
    lo = median - 4.0 * sigma
    hi = max(float(np.percentile(finite, 99.8)), median + 24.0 * sigma, median + 8.0)
    if hi <= lo:
        hi = lo + 1.0
    scaled = np.nan_to_num(
        np.clip((data - lo) / (hi - lo), 0.0, 1.0),
        nan=0.0,
        posinf=1.0,
        neginf=0.0,
    )
    return np.rint(scaled * 255).astype(np.uint8)


def _crop_around(array: np.ndarray, x: float, y: float, size: int) -> np.ndarray:
    half = size // 2
    height, width = array.shape
    cx = int(round(min(max(x, 0.0), width - 1)))
    cy = int(round(min(max(y, 0.0), height - 1)))
    padded = np.pad(array, half, mode="constant", constant_values=np.nan)
    cx += half
    cy += half
    return padded[cy - half : cy + half, cx - half : cx + half]


def _best_truth(frame) -> Any:
    truths = [target for target in frame.targets if math.isfinite(target.x) and math.isfinite(target.y)]
    rendered = [target for target in truths if target.rendered]
    if rendered:
        return max(rendered, key=lambda target: target.total_electrons)
    if truths:
        height, width = frame.detector_float.shape
        return min(
            truths,
            key=lambda target: _distance_to_frame(target.x, target.y, width, height),
        )
    return None


def _background_metrics(array: np.ndarray) -> dict[str, float]:
    data = np.asarray(array, dtype=float)
    finite = data[np.isfinite(data)]
    if finite.size == 0:
        return {"background_median_dn": float("nan"), "background_sigma_dn": float("nan")}
    median = float(np.median(finite))
    sigma = float(np.median(np.abs(finite - median)) * 1.4826)
    return {"background_median_dn": median, "background_sigma_dn": sigma}


def _write_panel(
    path: Path,
    array: np.ndarray,
    title: str,
    lines: list[str],
    *,
    target=None,
    crop_size: int = 96,
    scale: int = 3,
) -> Image.Image:
    if target is not None:
        crop = _crop_around(array, target.x, target.y, crop_size)
    else:
        crop = array
    image = Image.fromarray(_display(crop)).resize(
        (crop.shape[1] * scale, crop.shape[0] * scale),
        Image.Resampling.NEAREST,
    ).convert("RGB")
    top = 78
    panel = Image.new("RGB", (image.width, image.height + top), "white")
    panel.paste(image, (0, top))
    draw = ImageDraw.Draw(panel)
    draw.text((8, 6), title, fill="black")
    for index, line in enumerate(lines[:3]):
        draw.text((8, 26 + 16 * index), line, fill="black")
    if target is not None and 0 <= target.x < array.shape[1] and 0 <= target.y < array.shape[0]:
        cx = image.width // 2
        cy = top + image.height // 2
        draw.line((cx - 12, cy, cx + 12, cy), fill="red")
        draw.line((cx, cy - 12, cx, cy + 12), fill="red")
    panel.save(path)
    return panel


def _text_panel(title: str, lines: list[str], width: int = 288, height: int = 366) -> Image.Image:
    panel = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(panel)
    draw.text((8, 8), title, fill="black")
    y = 36
    for line in lines:
        draw.text((8, y), line[:48], fill="black")
        y += 17
    return panel


def _write_contact_sheet(path: Path, panels: list[Image.Image]) -> None:
    width = max(panel.width for panel in panels)
    height = max(panel.height for panel in panels)
    columns = 3
    rows = math.ceil(len(panels) / columns)
    sheet = Image.new("RGB", (columns * width, rows * height), "white")
    for index, panel in enumerate(panels):
        x = (index % columns) * width
        y = (index // columns) * height
        sheet.paste(panel, (x, y))
    sheet.save(path)


def _target_rows(case_name: str, result, status: str, error: str = "") -> list[dict[str, Any]]:
    rows = []
    for frame in result.frames if result is not None else []:
        for truth in frame.targets:
            row = asdict(truth)
            row.update(
                {
                    "case": case_name,
                    "frame": frame.index,
                    "exposure_s": frame.exposure_s,
                    "status": status,
                    "error": error,
                }
            )
            rows.append(row)
    return rows


def _parameter_rows(case_name: str, orbit_mode: str, config: dict[str, Any], status: str, error: str) -> list[dict[str, Any]]:
    rows = []
    timeline = config.get("timeline", {})
    detector = config.get("detector", {})
    optics = config.get("optics", {})
    camera = config.get("camera", {})
    psf = config.get("psf", {})
    dimensions = config.get("dimensions", ["", ""])
    for target in config.get("targets", []):
        rows.append(
            {
                "case": case_name,
                "status": status,
                "error": error,
                "orbit_mode": orbit_mode,
                "input_mode": config.get("input_mode", "direct"),
                "exposure_ms": config.get("exposure_ms"),
                "start_epoch_utc": timeline.get("start_epoch_utc"),
                "cadence_s": timeline.get("cadence_s"),
                "frame_count": timeline.get("frame_count"),
                "integration_samples": timeline.get("integration_samples"),
                "height": dimensions[0],
                "width": dimensions[1],
                "pixel_pitch_um": camera.get("pixel_pitch_um"),
                "focal_length_m": optics.get("focal_length_m"),
                "aperture_m": optics.get("aperture_m"),
                "throughput": optics.get("throughput"),
                "quantum_efficiency": optics.get("quantum_efficiency"),
                "gain_e_per_dn": detector.get("gain_e_per_dn"),
                "read_noise_e": detector.get("read_noise_e"),
                "bias_dn": detector.get("bias_dn"),
                "psf_model": (target.get("psf") or psf).get("model"),
                "psf_sigma_px": (target.get("psf") or psf).get("sigma_px"),
                "target_name": target.get("name"),
                "target_model": target.get("model"),
                "spice_target": target.get("target", ""),
                "x": target.get("x", ""),
                "y": target.get("y", ""),
                "velocity_x_px_s": target.get("velocity_x_px_s", ""),
                "velocity_y_px_s": target.get("velocity_y_px_s", ""),
                "apparent_magnitude": target.get("apparent_magnitude", ""),
                "signal_electrons_per_s": target.get("signal_electrons_per_s", ""),
                "radius_km": target.get("radius_km", ""),
                "distance_km": target.get("distance_km", ""),
                "meta_kernel": config.get("spice", {}).get("meta_kernel", ""),
            }
        )
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _run_case(
    root: Path,
    case_name: str,
    orbit_mode: str,
    config_map: dict[str, Any],
    figure_label: str,
) -> tuple[dict[str, Any], list[dict[str, Any]], Image.Image]:
    case_dir = root / "cases" / case_name
    case_dir.mkdir(parents=True, exist_ok=True)
    config_path = case_dir / "requested_config.json"
    config_path.write_text(json.dumps(config_map, ensure_ascii=False, indent=2), encoding="utf-8")
    try:
        config = prepare_config(
            config_map,
            input_mode=config_map.get("input_mode"),
            base_dir=SIM_ROOT,
        )
        result = Simulator(config).run()
        write_run(result, case_dir)
        truth = _best_truth(result.frames[0])
        if truth and truth.snr is not None:
            truth_line = f"{truth.name}: SNR={truth.snr:.2f}, rendered={truth.rendered}"
        elif truth:
            truth_line = f"{truth.name}: SNR=n/a, rendered={truth.rendered}"
        else:
            truth_line = "no valid target truth"
        panel_lines = [
            f"exp={config_map['exposure_ms']} ms, samples={config_map['timeline']['integration_samples']}",
            truth_line,
            (
                f"x={truth.x:.1f}, y={truth.y:.1f}, d={truth.distance_km:.1f} km"
                if truth and truth.distance_km is not None
                else (f"x={truth.x:.1f}, y={truth.y:.1f}" if truth else "")
            ),
        ]
        panel = _write_panel(
            root / "figures" / f"{case_name}.png",
            result.frames[0].detector_float,
            figure_label,
            panel_lines,
            target=truth,
            crop_size=128 if orbit_mode == "spice" else 96,
        )
        summary = {
            "case": case_name,
            "status": "ok",
            "error": "",
            "output_dir": str(case_dir),
            "figure": str(root / "figures" / f"{case_name}.png"),
            "frame_count": len(result.frames),
            "rendered_targets": sum(t.rendered for t in result.frames[0].targets),
            **_background_metrics(result.frames[0].detector_float),
        }
        return summary, _target_rows(case_name, result, "ok"), panel
    except Exception as error:
        message = str(error)
        panel = _text_panel(figure_label, ["FAILED", *message.splitlines()[:12]])
        panel.save(root / "figures" / f"{case_name}.png")
        summary = {
            "case": case_name,
            "status": "failed",
            "error": message,
            "output_dir": str(case_dir),
            "figure": str(root / "figures" / f"{case_name}.png"),
            "frame_count": 0,
            "rendered_targets": 0,
        }
        return summary, [], panel


def build_outputs(output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "figures").mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, Any]] = []
    truth_rows: list[dict[str, Any]] = []
    parameter_rows: list[dict[str, Any]] = []
    panels: list[Image.Image] = []

    spice_epoch = "2022-09-26T23:14:00Z"
    spice_scan_rows: list[dict[str, Any]] = []
    spice_inside = False
    try:
        spice_epoch, spice_inside, spice_scan_rows = _find_spice_epoch()
    except Exception as error:
        spice_scan_rows = [{"name": "spice_scan", "error": str(error)}]

    (output_dir / "spice_epoch_scan_choice.json").write_text(
        json.dumps(
            {
                "chosen_epoch_utc": spice_epoch,
                "any_target_inside_frame": spice_inside,
                "rows": spice_scan_rows,
            },
            ensure_ascii=False,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    manual_targets = [
        {
            "name": "primary_manual",
            "model": "fixed_pixel",
            "x": 118.25,
            "y": 130.75,
            "apparent_magnitude": 6.0,
            "radius_km": 0.08,
            "distance_km": 100000.0,
        },
        {
            "name": "companion_manual",
            "model": "fixed_pixel",
            "x": 156.5,
            "y": 112.25,
            "apparent_magnitude": 9.0,
            "radius_km": 0.04,
            "distance_km": 120000.0,
        },
    ]
    trail_targets = [
        {
            "name": "trail_manual",
            "model": "fixed_pixel",
            "x": 70.0,
            "y": 132.0,
            "velocity_x_px_s": 55.0,
            "velocity_y_px_s": -5.0,
            "signal_electrons_per_s": 80000.0,
            "reference_epoch_utc": "2022-09-26T23:14:00Z",
            "radius_km": 0.02,
            "distance_km": 100000.0,
        },
        {
            "name": "static_reference",
            "model": "fixed_pixel",
            "x": 195.0,
            "y": 86.0,
            "signal_electrons_per_s": 6000.0,
        },
    ]

    cases = [
        (
            "spice_short_exposure",
            "spice",
            _spice_config(exposure_ms=5.0, start_epoch_utc=spice_epoch, integration_samples=1),
            "true orbit / short exposure",
        ),
        (
            "spice_long_exposure",
            "spice",
            _spice_config(exposure_ms=90.003543, start_epoch_utc=spice_epoch, integration_samples=9),
            "true orbit / long exposure",
        ),
        (
            "manual_short_exposure",
            "manual",
            _manual_config(exposure_ms=5.0, integration_samples=1, targets=manual_targets),
            "no orbit / short exposure",
        ),
        (
            "manual_long_exposure",
            "manual",
            _manual_config(exposure_ms=90.003543, integration_samples=5, targets=manual_targets),
            "no orbit / long exposure",
        ),
        (
            "manual_very_long_motion_trail",
            "manual",
            _manual_config(exposure_ms=1800.0, integration_samples=61, targets=trail_targets),
            "no orbit / very long moving",
        ),
    ]

    for case_name, orbit_mode, config_map, label in cases:
        summary, rows, panel = _run_case(output_dir, case_name, orbit_mode, config_map, label)
        summaries.append(summary)
        truth_rows.extend(rows)
        parameter_rows.extend(
            _parameter_rows(
                case_name,
                orbit_mode,
                config_map,
                summary["status"],
                summary["error"],
            )
        )
        panels.append(panel)

    _write_contact_sheet(output_dir / "figures" / "exposure_matrix_contact_sheet.png", panels)
    _write_csv(output_dir / "case_summary.csv", summaries)
    _write_csv(output_dir / "truth_summary.csv", truth_rows)
    _write_csv(output_dir / "parameters.csv", parameter_rows)

    summary_md = output_dir / "PARAMETERS_AND_RESULTS.md"
    lines = [
        "# Backend Orbit/Exposure Simulation Matrix",
        "",
        f"- Generated output: `{output_dir}`",
        f"- SPICE meta-kernel: `{SPICE_META_KERNEL}`",
        f"- Chosen SPICE epoch: `{spice_epoch}`",
        f"- SPICE target inside frame during scan: `{spice_inside}`",
        "",
        "| Case | Orbit mode | Exposure ms | Integration samples | Status | Rendered targets | Background sigma DN |",
        "| --- | --- | ---: | ---: | --- | ---: | ---: |",
    ]
    config_by_case = {name: config for name, _, config, _ in cases}
    mode_by_case = {name: mode for name, mode, _, _ in cases}
    for summary in summaries:
        config = config_by_case[summary["case"]]
        lines.append(
            "| {case} | {mode} | {exp} | {samples} | {status} | {rendered} | {sigma:.4f} |".format(
                case=summary["case"],
                mode=mode_by_case[summary["case"]],
                exp=config["exposure_ms"],
                samples=config["timeline"]["integration_samples"],
                status=summary["status"],
                rendered=summary["rendered_targets"],
                sigma=summary.get("background_sigma_dn", float("nan")),
            )
        )
    lines.extend(
        [
            "",
            "## Files",
            "",
            "- `figures/exposure_matrix_contact_sheet.png`: all generated visual checks.",
            "- `figures/manual_very_long_motion_trail.png`: crop showing motion trail.",
            "- `parameters.csv`: scenario, camera, detector, PSF, exposure, and target parameters.",
            "- `truth_summary.csv`: per-target truth, SNR, range, angular size, and render state.",
            "- `case_summary.csv`: case-level status and output directories.",
        ]
    )
    summary_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_dir


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = build_outputs(args.output_dir)
    print(output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
