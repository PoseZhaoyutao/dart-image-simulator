from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DEFAULT_INPUT_DIR = Path("output/adsunet_cal_png_did_window/traditional_test_subset_300_prior24_w25")

DISPLAY_METHODS = [
    "search_window_center",
    "prior_detection_peak",
    "search_center_centroid_psf_like",
    "search_center_centroid_iwc",
    "search_center_centroid_threshold",
    "search_center_centroid_quadratic_peak",
    "multiframe_detection_peak",
    "multiframe_centroid_psf_like",
    "multiframe_centroid_iwc",
    "multiframe_centroid_threshold",
    "multiframe_centroid_quadratic_peak",
    "prior_centroid_psf_like",
    "prior_centroid_iwc",
    "prior_centroid_threshold",
    "prior_centroid_quadratic_peak",
]

LINE_METHODS = [
    "search_window_center",
    "prior_detection_peak",
    "multiframe_detection_peak",
    "multiframe_centroid_psf_like",
    "search_center_centroid_psf_like",
]

METHOD_LABELS = {
    "search_window_center": "coarse center",
    "prior_detection_peak": "prior local peak",
    "search_center_centroid_psf_like": "center PSF-like",
    "search_center_centroid_iwc": "center IWC",
    "search_center_centroid_threshold": "center threshold",
    "search_center_centroid_moment": "center moment",
    "search_center_centroid_quadratic_peak": "center quadratic",
    "multiframe_detection_peak": "multi-frame peak",
    "multiframe_centroid_psf_like": "multi-frame PSF-like",
    "multiframe_centroid_iwc": "multi-frame IWC",
    "multiframe_centroid_threshold": "multi-frame threshold",
    "multiframe_centroid_moment": "multi-frame moment",
    "multiframe_centroid_quadratic_peak": "multi-frame quadratic",
    "prior_centroid_psf_like": "peak PSF-like",
    "prior_centroid_iwc": "peak IWC",
    "prior_centroid_threshold": "peak threshold",
    "prior_centroid_moment": "peak moment",
    "prior_centroid_quadratic_peak": "peak quadratic",
}

COLORS = {
    "search_window_center": "#6B7280",
    "prior_detection_peak": "#1B9AAA",
    "search_center_centroid_psf_like": "#4B7F52",
    "search_center_centroid_iwc": "#A7C957",
    "search_center_centroid_threshold": "#8C6D31",
    "search_center_centroid_quadratic_peak": "#C0B283",
    "multiframe_detection_peak": "#7C3AED",
    "multiframe_centroid_psf_like": "#8B5CF6",
    "multiframe_centroid_iwc": "#A78BFA",
    "multiframe_centroid_threshold": "#C4B5FD",
    "multiframe_centroid_quadratic_peak": "#6D28D9",
    "prior_centroid_psf_like": "#D97706",
    "prior_centroid_iwc": "#B45309",
    "prior_centroid_threshold": "#C08457",
    "prior_centroid_quadratic_peak": "#9A3412",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Draw prior-only traditional centroiding overview.")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-prefix", default="traditional_prior_only_overview")
    return parser.parse_args()


def _is_prior_method(method: str) -> bool:
    return (
        method == "search_window_center"
        or method.startswith("search_center_")
        or method.startswith("prior_")
        or method.startswith("multiframe_")
    )


def _canonical_prior_method(method: str) -> str:
    if method in {"search_center_detection_peak", "search_window_center"}:
        return "search_window_center"
    if method.endswith("_threshold_local"):
        return method.removesuffix("_local")
    if method.endswith("_quadratic_local"):
        return method.removesuffix("_quadratic_local") + "_quadratic_peak"
    return method


def load_prior_tables(input_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    summary = pd.read_csv(input_dir / "traditional_method_summary.csv")
    per_frame = pd.read_csv(input_dir / "traditional_per_frame_errors.csv")
    diagnostics_path = input_dir / "traditional_candidate_diagnostics.json"
    diagnostics = _load_or_compute_diagnostics(input_dir, diagnostics_path)
    if diagnostics:
        diagnostics_path.write_text(json.dumps(diagnostics, indent=2, ensure_ascii=False), encoding="utf-8")

    summary = summary[summary["method"].map(_is_prior_method)].copy()
    per_frame = per_frame[per_frame["method"].map(_is_prior_method)].copy()
    summary["method"] = summary["method"].map(_canonical_prior_method)
    per_frame["method"] = per_frame["method"].map(_canonical_prior_method)

    numeric_cols = [col for col in summary.columns if col != "method"]
    summary = (
        summary.groupby("method", as_index=False)[numeric_cols]
        .first()
        .sort_values(["err_px_median", "err_px_rmse"])
    )
    per_frame = per_frame.drop_duplicates(["stem", "rank", "method"])
    return summary, per_frame, diagnostics


def _load_or_compute_diagnostics(input_dir: Path, diagnostics_path: Path) -> dict[str, Any]:
    if diagnostics_path.exists():
        return json.loads(diagnostics_path.read_text(encoding="utf-8"))
    manifest_path = input_dir / "sampled_manifest.csv"
    if not manifest_path.exists():
        return {}
    manifest = pd.read_csv(manifest_path)
    diagnostics: dict[str, Any] = {"sample_count": int(len(manifest))}

    def add_detector(prefix: str, path: Path) -> None:
        if not path.exists():
            return
        detections = pd.read_csv(path)
        merged = detections.merge(
            manifest[["stem", "rank", "gt_x", "gt_y"]],
            on=["stem", "rank"],
            how="left",
        )
        merged["candidate_gt_err_px"] = np.hypot(merged["x"] - merged["gt_x"], merged["y"] - merged["gt_y"])
        radii = [2, 3, 5, 8, 10, 16, 32]
        diagnostics[f"{prefix}_success"] = {
            f"{prefix}_within_{radius}px": float((merged["candidate_gt_err_px"] <= radius).mean())
            for radius in radii
        }
        peak = {
            "mean": float(merged["candidate_gt_err_px"].mean()),
            "median": float(merged["candidate_gt_err_px"].median()),
            "p95": float(np.percentile(merged["candidate_gt_err_px"], 95)),
            "max": float(merged["candidate_gt_err_px"].max()),
        }
        if {"score", "prior_x", "prior_y", "x", "y"}.issubset(merged.columns):
            peak["fallback_to_center_rate"] = float(
                ((merged["score"] <= 0.0) & (np.hypot(merged["x"] - merged["prior_x"], merged["y"] - merged["prior_y"]) < 1.0e-9)).mean()
            )
        if "temporal_score" in merged.columns:
            peak["zero_temporal_score_rate"] = float((merged["temporal_score"] <= 0.0).mean())
        diagnostics[f"{prefix}_px"] = peak

    add_detector("prior_peak", input_dir / "prior_detections_per_frame.csv")
    add_detector("multiframe_peak", input_dir / "multiframe_detections_per_frame.csv")
    return diagnostics


def write_prior_report(summary: pd.DataFrame, output_dir: Path) -> Path:
    report = summary[summary["method"].isin(DISPLAY_METHODS)].copy()
    report["order"] = report["method"].map({method: idx for idx, method in enumerate(DISPLAY_METHODS)})
    report = report.sort_values(["err_px_median", "order"])
    report = report[
        [
            "method",
            "n",
            "err_px_median",
            "err_px_rmse",
            "err_px_p95",
            "err_arcsec_median",
            "err_urad_median",
            "err_urad_p95",
        ]
    ].copy()
    report["label"] = report["method"].map(lambda method: METHOD_LABELS.get(method, method))
    path = output_dir / "traditional_prior_only_report_table.csv"
    report.to_csv(path, index=False)
    return path


def _style() -> None:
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
        "legend.fontsize": 6.3,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.75,
        "legend.frameon": False,
    })


def _panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.13,
        1.05,
        label,
        transform=ax.transAxes,
        fontsize=9,
        fontweight="bold",
        va="bottom",
        ha="left",
    )


def _plot_summary(ax: plt.Axes, summary: pd.DataFrame) -> None:
    data = summary[summary["method"].isin(DISPLAY_METHODS)].copy()
    data["order"] = data["method"].map({method: idx for idx, method in enumerate(DISPLAY_METHODS)})
    data = data.sort_values(["err_px_median", "order"])
    y = np.arange(len(data))
    ax.barh(
        y,
        data["err_px_median"],
        color=[COLORS.get(method, "#8A8A8A") for method in data["method"]],
        edgecolor="white",
        linewidth=0.7,
    )
    ax.errorbar(
        data["err_px_median"],
        y,
        xerr=[np.zeros(len(data)), data["err_px_p95"] - data["err_px_median"]],
        fmt="none",
        ecolor="#4A4A4A",
        elinewidth=0.85,
        capsize=2.2,
    )
    ax.set_yticks(y)
    ax.set_yticklabels([METHOD_LABELS.get(method, method) for method in data["method"]])
    ax.invert_yaxis()
    ax.set_xlabel("Pixel error, median with p95 whisker")
    ax.set_title("A  Prior-constrained methods only", loc="left", fontweight="bold")
    ax.grid(axis="x", color="#D9DDE3", linewidth=0.65, alpha=0.9)
    ax.set_axisbelow(True)
    ax.set_xlim(0, max(30.0, float(data["err_px_p95"].max()) * 1.08))


def _plot_timeseries(ax: plt.Axes, per_frame: pd.DataFrame) -> None:
    for method in LINE_METHODS:
        part = per_frame[per_frame["method"] == method].sort_values("rank")
        if part.empty:
            continue
        ax.plot(
            part["rank"],
            part["err_px"],
            linewidth=1.0,
            alpha=0.82,
            label=METHOD_LABELS.get(method, method),
            color=COLORS.get(method, "#767676"),
        )
    ax.set_xlabel("Subset frame rank")
    ax.set_ylabel("Pixel error")
    ax.set_title("B  Frame-wise error without no-prior failures", loc="left", fontweight="bold")
    ax.grid(axis="y", color="#D9DDE3", linewidth=0.65, alpha=0.9)
    ax.legend(loc="upper right", ncols=1)
    ax.set_ylim(0, 36)


def _plot_cdf(ax: plt.Axes, per_frame: pd.DataFrame, diagnostics: dict[str, Any]) -> None:
    for method in LINE_METHODS:
        part = per_frame[per_frame["method"] == method]
        if part.empty:
            continue
        vals = np.sort(part["err_px"].to_numpy(dtype=float))
        prob = np.arange(1, len(vals) + 1, dtype=float) / len(vals)
        ax.plot(
            vals,
            prob,
            linewidth=1.35,
            label=METHOD_LABELS.get(method, method),
            color=COLORS.get(method, "#767676"),
        )
    ax.set_xlabel("Pixel error threshold")
    ax.set_ylabel("Fraction of frames")
    ax.set_title("C  Robustness distribution", loc="left", fontweight="bold")
    ax.grid(color="#D9DDE3", linewidth=0.65, alpha=0.9)
    ax.set_xlim(0, 32)
    ax.set_ylim(0, 1.02)
    if diagnostics:
        prior = diagnostics.get("prior_peak_success", {})
        multiframe = diagnostics.get("multiframe_peak_success", {})
        prior_8 = float(prior.get("prior_peak_within_8px", 0.0)) * 100.0
        prior_16 = float(prior.get("prior_peak_within_16px", 0.0)) * 100.0
        multi_8 = float(multiframe.get("multiframe_peak_within_8px", 0.0)) * 100.0
        multi_16 = float(multiframe.get("multiframe_peak_within_16px", 0.0)) * 100.0
        fallback = float(diagnostics.get("prior_peak_px", {}).get("fallback_to_center_rate", 0.0)) * 100.0
        zero_temporal = float(diagnostics.get("multiframe_peak_px", {}).get("zero_temporal_score_rate", 0.0)) * 100.0
        ax.text(
            0.04,
            0.95,
            f"Prior peak: {prior_8:.1f}% / {prior_16:.1f}% within 8/16 px\n"
            f"Multi-frame peak: {multi_8:.1f}% / {multi_16:.1f}% within 8/16 px\n"
            f"prior fallback {fallback:.1f}%; zero temporal {zero_temporal:.1f}%",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=6.7,
            color="#4A4A4A",
            bbox={
                "boxstyle": "round,pad=0.28",
                "facecolor": "white",
                "edgecolor": "#D9DDE3",
                "linewidth": 0.6,
                "alpha": 0.92,
            },
        )


def plot_prior_overview(
    summary: pd.DataFrame,
    per_frame: pd.DataFrame,
    diagnostics: dict[str, Any],
    output_dir: Path,
    output_prefix: str,
) -> dict[str, str]:
    _style()
    fig = plt.figure(figsize=(7.2, 5.2), constrained_layout=True)
    grid = fig.add_gridspec(2, 2, width_ratios=[1.12, 1.0], height_ratios=[1.15, 0.85])
    ax_summary = fig.add_subplot(grid[:, 0])
    ax_time = fig.add_subplot(grid[0, 1])
    ax_cdf = fig.add_subplot(grid[1, 1])
    _plot_summary(ax_summary, summary)
    _plot_timeseries(ax_time, per_frame)
    _plot_cdf(ax_cdf, per_frame, diagnostics)

    paths = {}
    for suffix, kwargs in [
        (".png", {"dpi": 500}),
        (".svg", {}),
        (".pdf", {}),
    ]:
        path = output_dir / f"{output_prefix}{suffix}"
        fig.savefig(path, bbox_inches="tight", **kwargs)
        paths[suffix.lstrip(".")] = str(path)
    plt.close(fig)
    return paths


def main() -> int:
    args = parse_args()
    summary, per_frame, diagnostics = load_prior_tables(args.input_dir)
    report = write_prior_report(summary, args.input_dir)
    figures = plot_prior_overview(summary, per_frame, diagnostics, args.input_dir, args.output_prefix)
    result = {
        "input_dir": str(args.input_dir),
        "report": str(report),
        "figures": figures,
        "methods": summary["method"].tolist(),
    }
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
