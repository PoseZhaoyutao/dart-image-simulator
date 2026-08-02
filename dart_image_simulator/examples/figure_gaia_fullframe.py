"""Gaia DR3 full-frame showcase with offline or live catalog input.

Queries a real Gaia field, projects it onto a 1024x1024 DRACO-like frame, runs
the float-truth simulator, and shows:
  Left : the simulated full frame (float detector product, percentile stretch).
  Right: truth overlay -- stars that passed the SNR render gate (green +) vs
         recorded-but-not-rendered stars (red x), plus the target.

The default path reuses the landed projected Gaia CSV and does not require
network access. Use ``--live-query`` only when refreshing the catalog.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

PKG = Path(__file__).resolve().parents[1]
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))
try:
    from paper_figure_style import apply_paper_style, output_dir, save_figure
except ImportError:
    sys.path.insert(0, str(PKG.parent / "scripts"))
    from paper_figure_style import apply_paper_style, output_dir, save_figure

from dart_sim import Simulator, prepare_config
from dart_sim.gaia import build_gaia_pixel_catalog, pixel_scale_rad, write_pixel_catalog_csv
from dart_sim.io import write_run

# Real, dense Gaia field toward the galactic centre (Sagittarius) so the SNR
# gate has a clear story: bright stars render, faint ones are recorded only.
RA, DEC, RADIUS, MAGLIM = 271.0, -25.0, 0.22, 13.0
EXPOSURE_MS = 150.0
WIDTH = HEIGHT = 1024
PIXEL_PITCH_UM, FOCAL_M = 13.0, 2.6283343
ROW_LIMIT = 8000
ROLL_DEG = 0.0
SNR_THRESHOLD = 5.0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def _read_projected_catalog(path: Path) -> list[dict[str, object]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {"name", "x", "y", "apparent_magnitude"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"invalid projected Gaia catalog: {path}")
    return [
        {
            "name": row["name"],
            "x": float(row["x"]),
            "y": float(row["y"]),
            "apparent_magnitude": float(row["apparent_magnitude"]),
        }
        for row in rows
    ]


def main(argv: list[str] | None = None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--catalog-csv",
        type=Path,
        default=PKG / "output" / "backend_showcase" / "gaia_field.csv",
    )
    parser.add_argument("--live-query", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--results-dir", type=Path)
    parser.add_argument("--roll-deg", type=float, default=ROLL_DEG)
    args = parser.parse_args(argv)

    apply_paper_style()
    out_dir = args.output_dir.resolve() if args.output_dir else output_dir(
        PKG / "output" / "backend_showcase"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    results_dir = (args.results_dir or out_dir / "gaia_run").resolve()
    results_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "fig_gaia_fullframe"

    scale = pixel_scale_rad(PIXEL_PITCH_UM, FOCAL_M)
    if args.live_query:
        rows = build_gaia_pixel_catalog(
            RA,
            DEC,
            RADIUS,
            MAGLIM,
            WIDTH,
            HEIGHT,
            scale,
            roll_deg=args.roll_deg,
            row_limit=ROW_LIMIT,
        )
        source_csv = results_dir / "gaia_field_live.csv"
        write_pixel_catalog_csv(rows, source_csv)
        catalog_mode = "live_astroquery_gaia_dr3"
    else:
        source_csv = args.catalog_csv.resolve()
        rows = _read_projected_catalog(source_csv)
        catalog_mode = "offline_landed_projected_csv"
    csv_path = results_dir / "gaia_field_input.csv"
    shutil.copyfile(source_csv, csv_path)
    print(f"Gaia in-frame stars: {len(rows)} -> {csv_path}")

    # Reuse the clean projected-starfield detector config; swap in the Gaia CSV.
    base = yaml.safe_load((PKG / "configs" / "dart_projected_starfield.yaml").read_text("utf-8"))
    base["dimensions"] = [HEIGHT, WIDTH]
    base["exposure_ms"] = EXPOSURE_MS
    base["catalog"] = {"mode": "csv_pixel", "path": str(csv_path)}
    base["observability"] = {
        **base.get("observability", {}),
        "detection_threshold_snr": SNR_THRESHOLD,
    }
    base["targets"] = [{
        "name": "TARGET", "model": "fixed_pixel", "x": 512.0, "y": 512.0,
        "signal_electrons": 40000.0,
    }]
    cfg = prepare_config(base)
    result = Simulator(cfg).run()
    frame = result.frames[0]
    write_run(result, results_dir / "simulator_run")

    stars = [t for t in frame.targets if t.kind == "star"]
    rendered = [t for t in stars if getattr(t, "rendered", False)]
    gated = [t for t in stars if not getattr(t, "rendered", False)]
    tgt = [t for t in frame.targets if t.kind == "target"]
    print(f"rendered stars: {len(rendered)} / {len(stars)}")

    truth_path = results_dir / "gaia_star_truth.csv"
    input_magnitudes = {str(row["name"]): float(row["apparent_magnitude"]) for row in rows}
    with truth_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "name",
                "x",
                "y",
                "gaia_g_magnitude_input",
                "snr",
                "snr_valid",
                "detectable",
                "rendered",
                "rejection_reason",
                "expected_electrons",
            ],
        )
        writer.writeheader()
        for star in stars:
            writer.writerow(
                {
                    "name": star.name,
                    "x": f"{star.x:.4f}",
                    "y": f"{star.y:.4f}",
                    "gaia_g_magnitude_input": input_magnitudes.get(star.name, ""),
                    "snr": "" if star.snr is None else f"{star.snr:.8f}",
                    "snr_valid": star.snr_valid,
                    "detectable": star.detectable,
                    "rendered": star.rendered,
                    "rejection_reason": star.rejection_reason,
                    "expected_electrons": f"{star.expected_electrons:.8f}",
                }
            )

    snr_values = [star.snr for star in stars if star.snr is not None]
    results = {
        "experiment_type": "frozen_gaia_g_projected_csv_gate_showcase",
        "catalog_mode": catalog_mode,
        "catalog_source": str(source_csv),
        "catalog_sha256": _sha256(source_csv),
        "landed_evidence_start": "frozen_projected_csv",
        "raw_query_replay_evidence": args.live_query,
        "frozen_csv_record_contract": {
            "table": "gaiadr3.gaia_source",
            "fields": ["ra", "dec", "phot_g_mean_mag"],
            "center_ra_deg": RA,
            "center_dec_deg": DEC,
            "radius_deg": RADIUS,
            "gaia_g_magnitude_limit": MAGLIM,
            "row_limit": ROW_LIMIT,
        },
        "implementation_projection_capability": {
            "type": "gnomonic_tangent_plane",
            "roll_deg": args.roll_deg,
            "width_px": WIDTH,
            "height_px": HEIGHT,
            "pixel_pitch_um": PIXEL_PITCH_UM,
            "focal_length_m": FOCAL_M,
            "pixel_scale_rad_per_px": scale,
        },
        "exposure_ms": EXPOSURE_MS,
        "snr_threshold": SNR_THRESHOLD,
        "in_frame_stars": len(stars),
        "rendered_stars": len(rendered),
        "gated_stars": len(gated),
        "rendered_fraction": len(rendered) / len(stars) if stars else 0.0,
        "input_g_mag_min": min(input_magnitudes.values()),
        "input_g_mag_max": max(input_magnitudes.values()),
        "snr_min": min(snr_values) if snr_values else None,
        "snr_max": max(snr_values) if snr_values else None,
        "truth_csv": str(truth_path),
        "interpretation_boundary": (
            "The offline result closes frozen Gaia G-band projected CSV to "
            "SNR gate, truth, and rendering only. No raw query-return table "
            "is archived for replaying the 51 rows from ra/dec. Gaia G is "
            "not converted to Johnson V."
        ),
    }
    results_path = results_dir / "gaia_results.json"
    results_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    img = frame.detector_float
    # Stretch from the background median up so the rendered stars stand out
    # instead of being buried in the noise band.
    lo, hi = np.percentile(img, [55, 99.9])
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(15 / 2.54, 8.4 / 2.54))

    axL.imshow(img, cmap="gray", vmin=lo, vmax=hi, origin="upper")
    axL.set_title("a  Detector image", loc="left", pad=6)
    axL.set_xlabel("x / pixel"); axL.set_ylabel("y / pixel")

    axR.imshow(img, cmap="gray", vmin=lo, vmax=hi, origin="upper")
    if rendered:
        axR.scatter([t.x for t in rendered], [t.y for t in rendered], s=40,
                    facecolors="none", edgecolors="#1f9d55", linewidths=1.3,
                    label=f"Rendered stars (SNR≥5): {len(rendered)}")
    if gated:
        axR.scatter([t.x for t in gated], [t.y for t in gated], s=22, marker="x",
                    c="#c54f36", linewidths=1.0,
                    label=f"Gated stars (SNR<5): {len(gated)}")
    if tgt:
        axR.scatter([t.x for t in tgt], [t.y for t in tgt], s=120, marker="+",
                    c="#22a0d6", linewidths=2.0, label="Target")
    axR.set_xlim(0, WIDTH); axR.set_ylim(HEIGHT, 0)
    axR.set_title("b  Truth and rendering status", loc="left", pad=6)
    axR.set_xlabel("x / pixel")
    handles, labels = axR.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.98),
               ncol=3, fontsize=7, frameon=False, columnspacing=1.1, handletextpad=0.4)
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.12, top=0.80, wspace=0.26)
    save_figure(fig, out)
    print(f"wrote {out.with_suffix('.png')}")
    print(f"results {results_path}")
    return out.with_suffix(".png")


if __name__ == "__main__":
    main()
