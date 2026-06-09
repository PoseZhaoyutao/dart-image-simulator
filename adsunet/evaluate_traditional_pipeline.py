from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from tqdm import tqdm

from .dataset import read_image_2d
from .evaluate_raw_centroid import ARCSEC_TO_URAD, error_row, summarize_rows
from .traditional_pipeline import (
    TrackState,
    candidate_rows_for_frame,
    detect_candidate_near_prior,
    detect_candidates,
    detect_multiframe_candidate_near_prior,
    local_centroid_methods,
    select_candidate_for_track,
    update_track_state,
)


DEFAULT_MANIFEST = Path("output/adsunet_cal_png_did_window/test_manifest.csv")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate traditional detection, tracking, and centroiding on a manifest subset."
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=Path("output/adsunet_cal_png_did_window/traditional_subset"))
    parser.add_argument("--sample-count", type=int, default=300)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-candidates", type=int, default=8)
    parser.add_argument("--threshold-sigma", type=float, default=4.5)
    parser.add_argument("--min-distance", type=int, default=7)
    parser.add_argument("--gate-radius", type=float, default=32.0)
    parser.add_argument("--centroid-window", type=int, default=17)
    parser.add_argument("--prior-search-radius", type=float, default=24.0)
    parser.add_argument("--multiframe-search-radius", type=float, default=None)
    parser.add_argument("--pixscale-arcsec", type=float, default=None)
    return parser.parse_args()


def read_subset(manifest: Path, start_index: int, sample_count: int) -> pd.DataFrame:
    df = pd.read_csv(manifest)
    if df.empty:
        raise ValueError(f"Empty manifest: {manifest}")
    start = max(0, int(start_index))
    end = min(len(df), start + int(sample_count))
    subset = df.iloc[start:end].copy()
    if subset.empty:
        raise ValueError(f"Requested empty subset start={start_index} count={sample_count}")
    return subset


def _resolve_path(path_text: str, manifest: Path) -> Path:
    path = Path(str(path_text))
    if path.is_absolute():
        return path
    for candidate in [Path.cwd() / path, manifest.parent / path]:
        if candidate.exists():
            return candidate
    return Path.cwd() / path


def _read_row_image(row: dict[str, Any] | pd.Series, manifest: Path) -> np.ndarray:
    image_path = _resolve_path(str(row["image_fits"]), manifest)
    return read_image_2d(image_path).astype(np.float32)


def _align_to_origin(
    image: np.ndarray,
    source_origin_x: float,
    source_origin_y: float,
    target_origin_x: float,
    target_origin_y: float,
) -> np.ndarray:
    shift_y = float(source_origin_y) - float(target_origin_y)
    shift_x = float(source_origin_x) - float(target_origin_x)
    if abs(shift_y) < 1.0e-9 and abs(shift_x) < 1.0e-9:
        return np.asarray(image, dtype=np.float32)
    finite = np.isfinite(image)
    fill = float(np.median(image[finite])) if finite.any() else 0.0
    return ndi.shift(
        np.asarray(image, dtype=np.float32),
        shift=(shift_y, shift_x),
        order=1,
        mode="constant",
        cval=fill,
        prefilter=False,
    ).astype(np.float32)


def _method_summary(rows: list[dict[str, Any]]) -> pd.DataFrame:
    summary_rows = []
    for method, group in pd.DataFrame(rows).groupby("method"):
        summary = summarize_rows(group.to_dict("records"))
        summary["method"] = method
        summary_rows.append(summary)
    return pd.DataFrame(summary_rows).sort_values(["err_px_median", "err_px_rmse"])


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        if not rows:
            handle.write("")
            return
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _apply_style() -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 7,
        "axes.titlesize": 8,
        "axes.labelsize": 7,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "legend.fontsize": 6.5,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.7,
        "legend.frameon": False,
    })


def plot_results(summary: pd.DataFrame, per_frame: pd.DataFrame, output_dir: Path) -> None:
    _apply_style()
    selected = summary[summary["method"].isin([
        "centroid_iwc",
        "centroid_threshold",
        "centroid_moment",
        "centroid_quadratic_peak",
        "centroid_psf_like",
        "search_center_centroid_iwc",
        "search_center_centroid_threshold",
        "search_center_centroid_moment",
        "search_center_centroid_quadratic_peak",
        "search_center_centroid_psf_like",
        "prior_detection_peak",
        "prior_centroid_iwc",
        "prior_centroid_threshold",
        "prior_centroid_moment",
        "prior_centroid_quadratic_peak",
        "prior_centroid_psf_like",
        "multiframe_detection_peak",
        "multiframe_centroid_iwc",
        "multiframe_centroid_threshold",
        "multiframe_centroid_moment",
        "multiframe_centroid_quadratic_peak",
        "multiframe_centroid_psf_like",
        "detection_peak",
        "track_filtered",
        "search_window_center",
    ])].copy()
    selected = selected.sort_values("err_px_median")
    colors = {
        "centroid_iwc": "#0F4D92",
        "centroid_threshold": "#7884B4",
        "centroid_moment": "#B4C0E4",
        "centroid_quadratic_peak": "#E4CCD8",
        "centroid_psf_like": "#E4E4F0",
        "search_center_centroid_iwc": "#3B7A57",
        "search_center_centroid_threshold": "#7CB342",
        "search_center_centroid_moment": "#A6C96A",
        "search_center_centroid_quadratic_peak": "#C9D88A",
        "search_center_centroid_psf_like": "#DCE8B2",
        "prior_detection_peak": "#4B7F52",
        "prior_centroid_iwc": "#8FBF88",
        "prior_centroid_threshold": "#B6D7A8",
        "prior_centroid_moment": "#6C9A8B",
        "prior_centroid_quadratic_peak": "#9BC1BC",
        "prior_centroid_psf_like": "#D8E7C8",
        "multiframe_detection_peak": "#7C3AED",
        "multiframe_centroid_iwc": "#A78BFA",
        "multiframe_centroid_threshold": "#C4B5FD",
        "multiframe_centroid_moment": "#DDD6FE",
        "multiframe_centroid_quadratic_peak": "#A855F7",
        "multiframe_centroid_psf_like": "#8B5CF6",
        "detection_peak": "#A8A8A8",
        "track_filtered": "#42949E",
        "search_window_center": "#D8D8D8",
    }
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), constrained_layout=True)
    y = np.arange(len(selected))
    axes[0].barh(
        y,
        selected["err_px_median"],
        color=[colors.get(m, "#767676") for m in selected["method"]],
        edgecolor="white",
        linewidth=0.6,
    )
    axes[0].errorbar(
        selected["err_px_median"],
        y,
        xerr=[np.zeros(len(selected)), selected["err_px_p95"] - selected["err_px_median"]],
        fmt="none",
        ecolor="#4D4D4D",
        elinewidth=0.8,
        capsize=2,
    )
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(selected["method"])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Pixel error, median with p95 whisker")
    axes[0].set_title("Traditional centroiding methods on sampled PNG windows", loc="left")
    axes[0].grid(axis="x", color="#D8D8D8", linewidth=0.6, alpha=0.8)
    axes[0].set_axisbelow(True)

    line_methods = [
        "search_window_center",
        "search_center_centroid_iwc",
        "prior_detection_peak",
        "prior_centroid_psf_like",
        "multiframe_detection_peak",
        "multiframe_centroid_psf_like",
        "detection_peak",
        "track_filtered",
    ]
    for method in line_methods:
        part = per_frame[per_frame["method"] == method].sort_values("rank")
        if part.empty:
            continue
        axes[1].plot(
            part["rank"],
            part["err_px"],
            linewidth=1.0,
            marker="o",
            markersize=2,
            label=method,
            color=colors.get(method),
        )
    axes[1].set_xlabel("Subset frame rank")
    axes[1].set_ylabel("Pixel error")
    axes[1].set_title("Error over the contiguous subset", loc="left")
    axes[1].grid(axis="y", color="#D8D8D8", linewidth=0.6, alpha=0.8)
    axes[1].legend(loc="upper right")
    for suffix, kwargs in [
        (".png", {"dpi": 400}),
        (".svg", {}),
        (".pdf", {}),
    ]:
        fig.savefig(output_dir / f"traditional_pipeline_error_summary{suffix}", bbox_inches="tight", **kwargs)
    plt.close(fig)


def evaluate_subset(args: argparse.Namespace) -> dict[str, Any]:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    subset = read_subset(args.manifest, args.start_index, args.sample_count)
    subset.to_csv(args.output_dir / "sampled_manifest.csv", index=False)

    error_rows: list[dict[str, Any]] = []
    detection_rows: list[dict[str, Any]] = []
    prior_detection_rows: list[dict[str, Any]] = []
    multiframe_detection_rows: list[dict[str, Any]] = []
    track_state: TrackState | None = None
    records = subset.to_dict("records")
    image_cache: dict[str, np.ndarray] = {}
    for position, row in enumerate(tqdm(records, total=len(records), desc="traditional pipeline")):
        rank = int(row["rank"])
        stem = str(row["stem"])
        image_key = str(row["image_fits"])
        if image_key not in image_cache:
            image_cache[image_key] = _read_row_image(row, args.manifest)
        image = image_cache[image_key]
        origin_x = float(row["origin_x"])
        origin_y = float(row["origin_y"])
        gt_x = float(row["gt_x"])
        gt_y = float(row["gt_y"])
        pixscale = float(args.pixscale_arcsec or row.get("pixscale_arcsec", 1.02) or 1.02)

        local_candidates = detect_candidates(
            image,
            max_candidates=args.max_candidates,
            threshold_sigma=args.threshold_sigma,
            min_distance=args.min_distance,
        )
        global_candidates = []
        for candidate in local_candidates:
            enriched = dict(candidate)
            enriched["local_x"] = float(candidate["x"])
            enriched["local_y"] = float(candidate["y"])
            enriched["x"] = origin_x + float(candidate["x"])
            enriched["y"] = origin_y + float(candidate["y"])
            global_candidates.append(enriched)

        selected, matched = select_candidate_for_track(
            global_candidates,
            track_state,
            gate_radius=args.gate_radius,
        )
        track_state = update_track_state(track_state, selected, matched)
        detection_rows.extend(candidate_rows_for_frame(stem, rank, global_candidates, selected, matched))

        center_local_x = float(selected["local_x"])
        center_local_y = float(selected["local_y"])
        centroids = local_centroid_methods(
            image,
            center_local_x,
            center_local_y,
            window=args.centroid_window,
        )
        centroids["track_filtered"] = (track_state.x - origin_x, track_state.y - origin_y)
        prior_local_x = float(row["candidate_x"]) - origin_x
        prior_local_y = float(row["candidate_y"]) - origin_y
        centroids["search_window_center"] = (prior_local_x, prior_local_y)
        for method, point in local_centroid_methods(
            image,
            prior_local_x,
            prior_local_y,
            window=args.centroid_window,
        ).items():
            centroids[f"search_center_{method}"] = point
        prior_candidate = detect_candidate_near_prior(
            image,
            prior_local_x,
            prior_local_y,
            search_radius=args.prior_search_radius,
        )
        prior_detection_rows.append({
            "rank": rank,
            "stem": stem,
            "prior_x": float(row["candidate_x"]),
            "prior_y": float(row["candidate_y"]),
            "x": origin_x + float(prior_candidate["x"]),
            "y": origin_y + float(prior_candidate["y"]),
            "local_x": float(prior_candidate["x"]),
            "local_y": float(prior_candidate["y"]),
            "score": float(prior_candidate.get("score", float("nan"))),
            "prior_dx": float(prior_candidate.get("prior_dx", float("nan"))),
            "prior_dy": float(prior_candidate.get("prior_dy", float("nan"))),
            "search_radius": float(args.prior_search_radius),
        })
        for method, point in local_centroid_methods(
            image,
            float(prior_candidate["x"]),
            float(prior_candidate["y"]),
            window=args.centroid_window,
        ).items():
            centroids[f"prior_{method}"] = point

        prev_row = records[position - 1] if position > 0 else row
        next_row = records[position + 1] if position + 1 < len(records) else row
        prev_key = str(prev_row["image_fits"])
        next_key = str(next_row["image_fits"])
        if prev_key not in image_cache:
            image_cache[prev_key] = _read_row_image(prev_row, args.manifest)
        if next_key not in image_cache:
            image_cache[next_key] = _read_row_image(next_row, args.manifest)
        prev_image = _align_to_origin(
            image_cache[prev_key],
            float(prev_row["origin_x"]),
            float(prev_row["origin_y"]),
            origin_x,
            origin_y,
        )
        next_image = _align_to_origin(
            image_cache[next_key],
            float(next_row["origin_x"]),
            float(next_row["origin_y"]),
            origin_x,
            origin_y,
        )
        multiframe_radius = float(args.multiframe_search_radius or args.prior_search_radius)
        multiframe_candidate = detect_multiframe_candidate_near_prior(
            prev_image,
            image,
            next_image,
            prior_local_x,
            prior_local_y,
            search_radius=multiframe_radius,
        )
        multiframe_detection_rows.append({
            "rank": rank,
            "stem": stem,
            "prev_stem": str(prev_row["stem"]),
            "next_stem": str(next_row["stem"]),
            "prior_x": float(row["candidate_x"]),
            "prior_y": float(row["candidate_y"]),
            "x": origin_x + float(multiframe_candidate["x"]),
            "y": origin_y + float(multiframe_candidate["y"]),
            "local_x": float(multiframe_candidate["x"]),
            "local_y": float(multiframe_candidate["y"]),
            "score": float(multiframe_candidate.get("score", float("nan"))),
            "temporal_score": float(multiframe_candidate.get("temporal_score", float("nan"))),
            "prior_dx": float(multiframe_candidate.get("prior_dx", float("nan"))),
            "prior_dy": float(multiframe_candidate.get("prior_dy", float("nan"))),
            "search_radius": multiframe_radius,
            "prev_origin_dx": float(prev_row["origin_x"]) - origin_x,
            "prev_origin_dy": float(prev_row["origin_y"]) - origin_y,
            "next_origin_dx": float(next_row["origin_x"]) - origin_x,
            "next_origin_dy": float(next_row["origin_y"]) - origin_y,
        })
        for method, point in local_centroid_methods(
            image,
            float(multiframe_candidate["x"]),
            float(multiframe_candidate["y"]),
            window=args.centroid_window,
        ).items():
            centroids[f"multiframe_{method}"] = point
        for method, (local_x, local_y) in centroids.items():
            metric = error_row(
                stem,
                method,
                gt_x,
                gt_y,
                origin_x + float(local_x),
                origin_y + float(local_y),
                pixscale,
            )
            metric.update({
                "rank": rank,
                "source_index": int(row["source_index"]),
                "selected_score": float(selected.get("score", float("nan"))),
                "prior_score": float(prior_candidate.get("score", float("nan"))),
                "multiframe_score": float(multiframe_candidate.get("score", float("nan"))),
                "multiframe_temporal_score": float(multiframe_candidate.get("temporal_score", float("nan"))),
                "track_matched": bool(matched),
                "num_candidates": int(len(global_candidates)),
                "prior_search_radius": float(args.prior_search_radius),
                "multiframe_search_radius": multiframe_radius,
                "origin_x": origin_x,
                "origin_y": origin_y,
            })
            error_rows.append(metric)

    _write_csv(args.output_dir / "detections_per_frame.csv", detection_rows)
    _write_csv(args.output_dir / "prior_detections_per_frame.csv", prior_detection_rows)
    _write_csv(args.output_dir / "multiframe_detections_per_frame.csv", multiframe_detection_rows)
    _write_csv(args.output_dir / "traditional_per_frame_errors.csv", error_rows)
    per_frame = pd.DataFrame(error_rows)
    summary = _method_summary(error_rows)
    summary.to_csv(args.output_dir / "traditional_method_summary.csv", index=False)
    detection_df = pd.DataFrame(detection_rows)
    tracking_summary = {
        "sample_count": int(len(subset)),
        "detected_frame_count": int(detection_df["stem"].nunique()) if not detection_df.empty else 0,
        "mean_candidates_per_frame": float(detection_df.groupby("stem").size().mean()) if not detection_df.empty else 0.0,
        "track_match_rate": float(per_frame.drop_duplicates("stem")["track_matched"].mean()) if not per_frame.empty else 0.0,
        "pixscale_arcsec": float(args.pixscale_arcsec or subset["pixscale_arcsec"].astype(float).median()),
        "arcsec_to_urad": ARCSEC_TO_URAD,
    }
    (args.output_dir / "tracking_summary.json").write_text(
        json.dumps(tracking_summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    run_config = vars(args).copy()
    run_config["manifest"] = str(args.manifest)
    run_config["output_dir"] = str(args.output_dir)
    (args.output_dir / "run_config.json").write_text(
        json.dumps(run_config, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    plot_results(summary, per_frame, args.output_dir)
    return {
        "output_dir": str(args.output_dir),
        "sample_count": int(len(subset)),
        "summary": str(args.output_dir / "traditional_method_summary.csv"),
        "per_frame": str(args.output_dir / "traditional_per_frame_errors.csv"),
        "detections": str(args.output_dir / "detections_per_frame.csv"),
        "prior_detections": str(args.output_dir / "prior_detections_per_frame.csv"),
        "multiframe_detections": str(args.output_dir / "multiframe_detections_per_frame.csv"),
        "figure": str(args.output_dir / "traditional_pipeline_error_summary.png"),
        "tracking_summary": tracking_summary,
    }


def main() -> int:
    args = parse_args()
    result = evaluate_subset(args)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
