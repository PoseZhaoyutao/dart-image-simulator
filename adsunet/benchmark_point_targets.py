from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from astropy.io import fits

from .dataset import build_temporal_channels
from .raw_centroid_benchmark import (
    ARCSEC_TO_URAD,
    build_candidate_mask,
    probability_centroid,
    traditional_centroids_for_detection,
)
from .raw_preprocess import crop_with_origin


POINT_METHOD_LABELS = {
    "adsunet_local_iwc": "ADSUNet local IWC",
    "adsunet_weighted": "ADSUNet weighted",
    "adsunet_peak": "ADSUNet peak",
    "peak_center": "Integer peak",
    "mask_center": "Mask center",
    "masked_iwc": "Masked IWC",
    "masked_threshold": "Masked threshold",
    "masked_quadratic": "Quadratic peak",
    "single_gaussian_psf": "Single-frame PSF",
}

TOKENS = {
    "surface": "#FCFCFD",
    "panel": "#FFFFFF",
    "ink": "#1F2430",
    "muted": "#6F768A",
    "grid": "#E6E8F0",
    "axis": "#D7DBE7",
    "blue_light": "#CEDFFE",
    "blue_mid": "#5477C4",
    "blue_dark": "#2E4780",
    "orange_mid": "#CC6F47",
    "olive_mid": "#71B436",
    "pink_mid": "#BD569B",
    "gold_mid": "#B8A037",
}


def detected_center_from_row(row: pd.Series, source: str = "peak") -> tuple[float, float]:
    if source == "peak":
        return float(row["peak_x"]), float(row["peak_y"])
    if source == "centroid":
        return float(row["x"]), float(row["y"])
    raise ValueError(f"Unsupported detected-center source {source!r}")


def load_detect_image(path_text: str | Path) -> np.ndarray:
    return np.asarray(fits.getdata(path_text), dtype=np.float64)


def point_error_row(
    row: pd.Series,
    method: str,
    pred_x: float,
    pred_y: float,
    ref_x: float | None = None,
    ref_y: float | None = None,
    pixscale_arcsec: float = 1.02,
) -> dict[str, Any]:
    ref_x = float(row["x"]) if ref_x is None else float(ref_x)
    ref_y = float(row["y"]) if ref_y is None else float(ref_y)
    dx = float(pred_x - ref_x)
    dy = float(pred_y - ref_y)
    err_px = float(math.hypot(dx, dy))
    err_arcsec = err_px * float(pixscale_arcsec)
    return {
        "rank": int(row["rank"]),
        "stem": str(row["stem"]),
        "method": method,
        "method_label": POINT_METHOD_LABELS.get(method, method),
        "ref_x": ref_x,
        "ref_y": ref_y,
        "pred_x": float(pred_x),
        "pred_y": float(pred_y),
        "dx_px": dx,
        "dy_px": dy,
        "err_px": err_px,
        "err_arcsec": err_arcsec,
        "err_urad": err_arcsec * ARCSEC_TO_URAD,
        "snr": float(row.get("snr", float("nan"))),
        "range_km": float(row.get("range_km", float("nan"))),
        "detected_center_source": "",
    }


def load_adsunet_bundle(checkpoint_path: str | Path) -> dict[str, Any]:
    import torch

    from .model import ADSUNetLite

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    saved_args = checkpoint.get("args", {})
    base_channels = int(saved_args.get("base_channels", 16))
    crop_size = int(saved_args.get("crop_size", 128))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ADSUNetLite(in_channels=3, base_channels=base_channels).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return {
        "torch": torch,
        "model": model,
        "device": device,
        "crop_size": crop_size,
        "saved_args": saved_args,
        "checkpoint": str(checkpoint_path),
    }


def load_e2e_gt(gt_csv: str | Path) -> dict[str, tuple[float, float]]:
    df = pd.read_csv(gt_csv)
    out: dict[str, tuple[float, float]] = {}
    for _, row in df.dropna(subset=["filename", "gt_x", "gt_y"]).iterrows():
        filename = str(row["filename"])
        stem = filename.replace("_raw.fits", "")
        out[stem] = (float(row["gt_x"]), float(row["gt_y"]))
    return out


def adsunet_point_centroids(
    prev_image: np.ndarray,
    cur_image: np.ndarray,
    next_image: np.ndarray,
    detected_center: tuple[float, float],
    bundle: dict[str, Any],
    mask_radius_px: float,
    centroid_window: int = 13,
    threshold_rel: float = 0.45,
) -> dict[str, tuple[float, float]]:
    torch = bundle["torch"]
    model = bundle["model"]
    device = bundle["device"]
    crop_size = int(bundle["crop_size"])
    center_x, center_y = detected_center

    prev_crop, origin_x, origin_y = crop_with_origin(prev_image, center_x, center_y, crop_size)
    cur_crop, _, _ = crop_with_origin(cur_image, center_x, center_y, crop_size)
    next_crop, _, _ = crop_with_origin(next_image, center_x, center_y, crop_size)
    local_center = (center_x - origin_x, center_y - origin_y)
    mask = build_candidate_mask(cur_crop.shape, local_center, mask_radius_px, mask_shape="circle")
    channels = build_temporal_channels(prev_crop, cur_crop, next_crop)

    with torch.no_grad():
        tensor = torch.from_numpy(channels[None]).to(device=device, dtype=torch.float32)
        prob = torch.sigmoid(model(tensor))[0, 0].detach().cpu().numpy()

    out = {}
    for method, mode in [
        ("adsunet_local_iwc", "local_iwc"),
        ("adsunet_weighted", "weighted"),
        ("adsunet_peak", "peak"),
    ]:
        local_x, local_y = probability_centroid(
            prob,
            mask=mask,
            mode=mode,
            window=centroid_window,
            threshold_rel=threshold_rel,
        )
        out[method] = (float(origin_x + local_x), float(origin_y + local_y))
    return out


def add_snr_bins(df: pd.DataFrame, snr_bins: int) -> pd.DataFrame:
    out = df.copy()
    frame_snr = out[["stem", "snr"]].drop_duplicates("stem").copy()
    q = min(max(1, int(snr_bins)), int(frame_snr["snr"].nunique()))
    frame_snr["snr_bin_order"] = pd.qcut(
        frame_snr["snr"],
        q=q,
        labels=False,
        duplicates="drop",
    ).astype(int) + 1
    labels = {}
    for order, group in frame_snr.groupby("snr_bin_order"):
        lo = float(group["snr"].min())
        hi = float(group["snr"].max())
        labels[int(order)] = f"Q{int(order)}\n{lo:.1f}-{hi:.1f}"
    frame_snr["snr_bin"] = frame_snr["snr_bin_order"].map(labels)
    return out.merge(frame_snr[["stem", "snr_bin_order", "snr_bin"]], on="stem", how="left")


def _rmse(values: pd.Series) -> float:
    arr = pd.to_numeric(values, errors="coerce").dropna().to_numpy(dtype=np.float64)
    if arr.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean(arr * arr)))


def summarize_by_method(df: pd.DataFrame) -> pd.DataFrame:
    grouped = df.groupby(["method", "method_label"], sort=False)
    out = grouped.agg(
        n=("err_px", "size"),
        err_px_mean=("err_px", "mean"),
        err_px_median=("err_px", "median"),
        err_px_rmse=("err_px", _rmse),
        err_px_p95=("err_px", lambda s: float(np.quantile(s, 0.95))),
        err_urad_median=("err_urad", "median"),
        err_urad_rmse=("err_urad", _rmse),
    ).reset_index()
    return out.sort_values("err_px_median", kind="stable").reset_index(drop=True)


def summarize_by_method_snr(df: pd.DataFrame) -> pd.DataFrame:
    grouped = df.groupby(["method", "method_label", "snr_bin_order", "snr_bin"], sort=False)
    out = grouped.agg(
        n=("err_px", "size"),
        snr_min=("snr", "min"),
        snr_max=("snr", "max"),
        err_px_median=("err_px", "median"),
        err_px_rmse=("err_px", _rmse),
        err_px_p95=("err_px", lambda s: float(np.quantile(s, 0.95))),
        err_urad_median=("err_urad", "median"),
    ).reset_index()
    return out.sort_values(["snr_bin_order", "err_px_median"], kind="stable").reset_index(drop=True)


def _prepare_matplotlib() -> None:
    cache_dir = Path(os.environ.get("MPLCONFIGDIR", Path.cwd() / "output" / ".matplotlib"))
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(cache_dir))


def _apply_style() -> None:
    import matplotlib as mpl

    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Aptos", "Inter", "Segoe UI", "DejaVu Sans", "Arial", "sans-serif"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "figure.facecolor": TOKENS["surface"],
        "axes.facecolor": TOKENS["panel"],
        "savefig.facecolor": TOKENS["surface"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": TOKENS["axis"],
        "axes.labelcolor": TOKENS["ink"],
        "xtick.color": TOKENS["muted"],
        "ytick.color": TOKENS["muted"],
        "grid.color": TOKENS["grid"],
        "grid.alpha": 0.75,
        "legend.frameon": False,
    })


def _add_header(fig: Any, title: str, subtitle: str) -> None:
    fig.text(0.02, 0.985, title, ha="left", va="top", fontsize=11, color=TOKENS["ink"], weight="bold")
    fig.text(0.02, 0.94, subtitle, ha="left", va="top", fontsize=8, color=TOKENS["muted"])


def _save_figure(fig: Any, stem: Path) -> tuple[Path, Path]:
    png = stem.with_suffix(".png")
    svg = stem.with_suffix(".svg")
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(svg, bbox_inches="tight")
    return png, svg


def plot_outputs(df: pd.DataFrame, output_dir: Path) -> dict[str, Path]:
    _prepare_matplotlib()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    _apply_style()
    summary = summarize_by_method(df)
    snr_summary = summarize_by_method_snr(df)
    method_order = summary["method"].tolist()
    method_labels = [POINT_METHOD_LABELS.get(method, method) for method in method_order]
    bin_order = sorted(snr_summary["snr_bin_order"].dropna().unique())
    bin_labels = [snr_summary.loc[snr_summary["snr_bin_order"] == order, "snr_bin"].iloc[0] for order in bin_order]
    reference_source = str(df["reference_source"].iloc[0]) if "reference_source" in df.columns and not df.empty else "selected_xy"
    if reference_source == "e2e_gt":
        subtitle = "Traditional and ADSUNet methods use only the detected point-target ROI; dart_e2e gt_x,gt_y is used only for scoring."
    else:
        subtitle = "Traditional and ADSUNet methods use only the detected point-target ROI; selected x,y is used only for scoring."

    paths: dict[str, Path] = {}
    for metric, title, key in [
        ("err_px_median", "Point-target centroid median error by SNR bin", "median_heatmap"),
        ("err_px_rmse", "Point-target centroid RMSE by SNR bin", "rmse_heatmap"),
    ]:
        pivot = snr_summary.pivot_table(
            index="method",
            columns="snr_bin_order",
            values=metric,
            aggfunc="median",
        ).reindex(index=method_order, columns=bin_order)
        values = pivot.to_numpy(dtype=np.float64)
        fig, ax = plt.subplots(figsize=(8.8, 4.3))
        cmap = LinearSegmentedColormap.from_list("centroid_blue", ["#F4F5F7", "#CEDFFE", "#5477C4"])
        image = ax.imshow(values, cmap=cmap, aspect="auto")
        finite = values[np.isfinite(values)]
        vmin = float(np.min(finite)) if finite.size else 0.0
        vmax = float(np.max(finite)) if finite.size else 1.0
        span = max(vmax - vmin, 1.0e-12)
        for y_idx in range(values.shape[0]):
            for x_idx in range(values.shape[1]):
                value = values[y_idx, x_idx]
                if not np.isfinite(value):
                    continue
                norm = (float(value) - vmin) / span
                color = "white" if norm > 0.55 else "#333333"
                ax.text(x_idx, y_idx, f"{value:.3f}", ha="center", va="center", fontsize=7, color=color)
        ax.set_xticks(np.arange(len(bin_labels)))
        ax.set_yticks(np.arange(len(method_labels)))
        ax.set_xticklabels(bin_labels, rotation=0)
        ax.set_yticklabels(method_labels, rotation=0)
        ax.set_xticks(np.arange(-0.5, len(bin_labels), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(method_labels), 1), minor=True)
        ax.grid(which="minor", color=TOKENS["grid"], linewidth=0.8)
        ax.tick_params(which="minor", bottom=False, left=False)
        ax.set_xlabel("SNR quantile bin")
        ax.set_ylabel("Centroid method")
        cbar = fig.colorbar(image, ax=ax, shrink=0.90)
        cbar.set_label("Error (px)")
        _add_header(
            fig,
            title,
            subtitle,
        )
        fig.subplots_adjust(top=0.80, left=0.22, right=0.94, bottom=0.18)
        png, svg = _save_figure(fig, output_dir / f"point_target_centroid_{key}")
        paths[key] = png
        paths[f"{key}_svg"] = svg
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.8, 4.0))
    plot_df = df.copy()
    palette = {
        "adsunet_local_iwc": TOKENS["blue_dark"],
        "adsunet_weighted": TOKENS["blue_mid"],
        "adsunet_peak": TOKENS["blue_light"],
        "peak_center": "#C5CAD3",
        "mask_center": "#A9B0BC",
        "masked_iwc": TOKENS["gold_mid"],
        "masked_threshold": TOKENS["orange_mid"],
        "masked_quadratic": TOKENS["pink_mid"],
        "single_gaussian_psf": TOKENS["olive_mid"],
    }
    for method in method_order:
        sub = plot_df[plot_df["method"] == method]
        color = palette.get(method, TOKENS["muted"])
        ax.scatter(sub["snr"], sub["err_px"], s=12, alpha=0.22, color=color, linewidths=0)
        trend = sub.groupby("snr_bin_order", sort=True).agg(
            snr=("snr", "median"),
            err_px=("err_px", "median"),
        )
        ax.plot(
            trend["snr"],
            trend["err_px"],
            marker="o",
            markersize=3.5,
            linewidth=1.1,
            color=color,
            label=POINT_METHOD_LABELS.get(method, method),
        )
    ax.set_xlabel("SNR")
    ax.set_ylabel("Centroid error (px)")
    ax.grid(True, which="major")
    ax.legend(ncol=3, loc="upper right")
    _add_header(
        fig,
        "Point-target centroid precision versus SNR",
        "Dots are per-frame errors; lines connect method medians across SNR quantile bins.",
    )
    fig.subplots_adjust(top=0.80, left=0.10, right=0.98, bottom=0.15)
    png, svg = _save_figure(fig, output_dir / "point_target_centroid_snr_error_trend")
    paths["snr_error_trend"] = png
    paths["snr_error_trend_svg"] = svg
    plt.close(fig)
    return paths


def evaluate_point_targets(
    manifest_path: str | Path,
    output_dir: str | Path,
    adsunet_checkpoint: str | Path | None,
    detected_center_source: str = "peak",
    reference_source: str = "selected_xy",
    gt_csv: str | Path = "dart_e2e/outputs/metrics/per_frame_results_full.csv",
    mask_radius_px: float = 10.0,
    snr_bins: int = 5,
    pixscale_arcsec: float = 1.02,
    adsunet_centroid_window: int = 13,
    adsunet_threshold_rel: float = 0.45,
) -> dict[str, Path]:
    manifest = Path(manifest_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(manifest)
    image_cache: dict[str, np.ndarray] = {}
    e2e_gt = load_e2e_gt(gt_csv) if reference_source == "e2e_gt" else {}

    def image_for(row: pd.Series) -> np.ndarray:
        path = str(row["detect_fits"])
        if path not in image_cache:
            image_cache[path] = load_detect_image(path)
        return image_cache[path]

    ads_bundle = load_adsunet_bundle(adsunet_checkpoint) if adsunet_checkpoint else None
    rows: list[dict[str, Any]] = []
    for idx, row in df.iterrows():
        if reference_source == "selected_xy":
            ref_xy = (float(row["x"]), float(row["y"]))
        elif reference_source == "e2e_gt":
            ref_xy = e2e_gt.get(str(row["stem"]))
            if ref_xy is None:
                continue
        else:
            raise ValueError(f"Unsupported reference_source={reference_source!r}")

        image = image_for(row)
        detected_center = detected_center_from_row(row, detected_center_source)
        centroids = {
            "peak_center": detected_center,
            **traditional_centroids_for_detection(
                image,
                detected_center=detected_center,
                mask_radius_px=mask_radius_px,
                mask_shape="circle",
            ),
        }
        if ads_bundle is not None:
            prev_image = image_for(df.iloc[max(0, idx - 1)])
            next_image = image_for(df.iloc[min(len(df) - 1, idx + 1)])
            centroids.update(
                adsunet_point_centroids(
                    prev_image,
                    image,
                    next_image,
                    detected_center=detected_center,
                    bundle=ads_bundle,
                    mask_radius_px=mask_radius_px,
                    centroid_window=adsunet_centroid_window,
                    threshold_rel=adsunet_threshold_rel,
                )
            )
        for method, (pred_x, pred_y) in centroids.items():
            out = point_error_row(
                row,
                method,
                pred_x,
                pred_y,
                ref_x=ref_xy[0],
                ref_y=ref_xy[1],
                pixscale_arcsec=pixscale_arcsec,
            )
            out["detected_center_source"] = detected_center_source
            out["reference_source"] = reference_source
            out["detected_center_x"] = float(detected_center[0])
            out["detected_center_y"] = float(detected_center[1])
            out["mask_radius_px"] = float(mask_radius_px)
            rows.append(out)

    per_frame = add_snr_bins(pd.DataFrame(rows), snr_bins=snr_bins)
    per_frame_path = out_dir / "point_target_centroid_per_frame.csv"
    summary_path = out_dir / "point_target_centroid_summary.csv"
    snr_summary_path = out_dir / "point_target_centroid_snr_summary.csv"
    config_path = out_dir / "point_target_centroid_config.json"

    per_frame.to_csv(per_frame_path, index=False)
    summarize_by_method(per_frame).to_csv(summary_path, index=False)
    summarize_by_method_snr(per_frame).to_csv(snr_summary_path, index=False)
    config_path.write_text(
        json.dumps(
            {
                "manifest": str(manifest),
                "n_frames": int(len(df)),
                "adsunet_checkpoint": None if adsunet_checkpoint is None else str(adsunet_checkpoint),
                "detected_center_source": detected_center_source,
                "reference_source": reference_source,
                "gt_csv": str(gt_csv) if reference_source == "e2e_gt" else None,
                "mask_radius_px": float(mask_radius_px),
                "snr_bins": int(snr_bins),
                "pixscale_arcsec": float(pixscale_arcsec),
                "adsunet_centroid_window": int(adsunet_centroid_window),
                "adsunet_threshold_rel": float(adsunet_threshold_rel),
                "scoring_reference": "selected_pairs.csv x,y columns" if reference_source == "selected_xy" else "dart_e2e gt_x,gt_y columns",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    figure_paths = plot_outputs(per_frame, out_dir)
    return {
        "per_frame": per_frame_path,
        "summary": summary_path,
        "snr_summary": snr_summary_path,
        "config": config_path,
        **figure_paths,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark traditional and ADSUNet centroiding on 100 point targets.")
    parser.add_argument("--manifest", default="output/raw_cal_point_targets_100/selected_pairs.csv")
    parser.add_argument("--output-dir", default="output/raw_cal_point_targets_100/centroid_benchmark")
    parser.add_argument("--adsunet-checkpoint", default="output/adsunet/pseudo_sigma1_e80/adsunet_lite_best.pt")
    parser.add_argument("--detected-center-source", choices=["peak", "centroid"], default="peak")
    parser.add_argument("--reference-source", choices=["selected_xy", "e2e_gt"], default="selected_xy")
    parser.add_argument("--gt-csv", default="dart_e2e/outputs/metrics/per_frame_results_full.csv")
    parser.add_argument("--mask-radius-px", type=float, default=10.0)
    parser.add_argument("--snr-bins", type=int, default=5)
    parser.add_argument("--pixscale-arcsec", type=float, default=1.02)
    parser.add_argument("--adsunet-centroid-window", type=int, default=13)
    parser.add_argument("--adsunet-threshold-rel", type=float, default=0.45)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    checkpoint = args.adsunet_checkpoint or None
    paths = evaluate_point_targets(
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        adsunet_checkpoint=checkpoint,
        detected_center_source=args.detected_center_source,
        reference_source=args.reference_source,
        gt_csv=args.gt_csv,
        mask_radius_px=args.mask_radius_px,
        snr_bins=args.snr_bins,
        pixscale_arcsec=args.pixscale_arcsec,
        adsunet_centroid_window=args.adsunet_centroid_window,
        adsunet_threshold_rel=args.adsunet_threshold_rel,
    )
    summary = pd.read_csv(paths["summary"])
    best = summary.sort_values("err_px_median").iloc[0]
    print(
        f"best_method={best['method']} "
        f"median_px={float(best['err_px_median']):.4f} "
        f"rmse_px={float(best['err_px_rmse']):.4f}"
    )
    for key, path in paths.items():
        print(f"{key}={path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
