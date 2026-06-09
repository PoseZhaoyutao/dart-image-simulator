from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from .dataset import DetectionSequenceDataset
from .model import ADSUNetLite


PIXELSCALE_ARCSEC = 1.02
ARCSEC_TO_URAD = math.pi / (180.0 * 3600.0) * 1.0e6


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate ADS-DART-UNet point-target centroid accuracy.")
    parser.add_argument("--manifest", default="output/raw_cal_point_targets_100/selected_pairs.csv")
    parser.add_argument("--truth-csv", default="output/raw_cal_point_accuracy/per_frame_method_errors.csv")
    parser.add_argument("--checkpoint", default="output/adsunet/adsunet_lite_best.pt")
    parser.add_argument("--output-dir", default="output/adsunet")
    parser.add_argument("--crop-size", type=int, default=128)
    parser.add_argument("--label-sigma", type=float, default=1.5)
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--threshold-rel", type=float, default=0.45)
    parser.add_argument(
        "--centroid-mode",
        choices=["weighted", "local_iwc", "peak", "quadratic"],
        default="local_iwc",
    )
    parser.add_argument("--centroid-window", type=int, default=7)
    parser.add_argument("--save-examples", type=int, default=8)
    return parser.parse_args()


def _peak_xy(arr: np.ndarray) -> tuple[float, float]:
    y, x = np.unravel_index(np.nanargmax(arr), arr.shape)
    return float(x), float(y)


def _quadratic_subpixel(arr: np.ndarray) -> tuple[float, float]:
    peak_x, peak_y = _peak_xy(arr)
    x0 = int(peak_x)
    y0 = int(peak_y)
    if x0 <= 0 or y0 <= 0 or x0 >= arr.shape[1] - 1 or y0 >= arr.shape[0] - 1:
        return peak_x, peak_y

    log_arr = np.log(np.maximum(arr, 1.0e-12))
    center = log_arr[y0, x0]
    left = log_arr[y0, x0 - 1]
    right = log_arr[y0, x0 + 1]
    up = log_arr[y0 - 1, x0]
    down = log_arr[y0 + 1, x0]

    def offset(a: float, b: float, c: float) -> float:
        denom = a - 2.0 * b + c
        if abs(denom) <= 1.0e-12:
            return 0.0
        return float(np.clip(0.5 * (a - c) / denom, -1.0, 1.0))

    return x0 + offset(left, center, right), y0 + offset(up, center, down)


def _local_iwc(arr: np.ndarray, window: int) -> tuple[float, float]:
    peak_x, peak_y = _peak_xy(arr)
    x0 = int(peak_x)
    y0 = int(peak_y)
    half = max(1, window // 2)
    x1 = max(0, x0 - half)
    y1 = max(0, y0 - half)
    x2 = min(arr.shape[1], x0 + half + 1)
    y2 = min(arr.shape[0], y0 + half + 1)
    patch = arr[y1:y2, x1:x2].astype(np.float64)
    weights = patch - float(np.nanmin(patch))
    weights = np.maximum(weights, 0.0)
    total = float(weights.sum())
    if total <= 1.0e-12:
        return peak_x, peak_y
    yy, xx = np.mgrid[y1:y2, x1:x2]
    return float((weights * xx).sum() / total), float((weights * yy).sum() / total)


def centroid_from_probability(
    prob: np.ndarray,
    threshold_rel: float = 0.45,
    mode: str = "local_iwc",
    window: int = 7,
) -> tuple[float, float]:
    arr = np.asarray(prob, dtype=np.float64)
    if mode == "peak":
        return _peak_xy(arr)
    if mode == "quadratic":
        return _quadratic_subpixel(arr)
    if mode == "local_iwc":
        return _local_iwc(arr, window)

    peak = float(np.nanmax(arr))
    if not np.isfinite(peak) or peak <= 0.0:
        return _peak_xy(arr)

    mask = arr >= peak * threshold_rel
    weights = np.where(mask, arr, 0.0)
    total = float(weights.sum())
    if total <= 1.0e-12:
        return _peak_xy(arr)

    yy, xx = np.mgrid[: arr.shape[0], : arr.shape[1]]
    x = float((weights * xx).sum() / total)
    y = float((weights * yy).sum() / total)
    return x, y


def load_truth(truth_csv: str | Path) -> dict[str, dict[str, float]]:
    path = Path(truth_csv)
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    if "method" in df.columns:
        df = df[df["method"] == "raw_psf_current"]
    truth = {}
    for _, row in df.iterrows():
        stem = str(row["stem"])
        truth[stem] = {
            "gt_x": float(row["gt_x"]),
            "gt_y": float(row["gt_y"]),
            "pixscale_arcsec": float(row.get("pixscale_arcsec", PIXELSCALE_ARCSEC)),
        }
    return truth


def summarize(errors: list[dict[str, Any]]) -> dict[str, float]:
    vals = np.asarray([row["err_px"] for row in errors if row["detected"]], dtype=np.float64)
    if vals.size == 0:
        return {
            "n": 0,
            "detected_rate": 0.0,
            "hit_le_1px": 0.0,
            "err_px_mean": float("nan"),
            "err_px_median": float("nan"),
            "err_px_rmse": float("nan"),
            "err_px_p95": float("nan"),
            "err_arcsec_median": float("nan"),
            "err_arcsec_rmse": float("nan"),
            "err_arcsec_p95": float("nan"),
            "err_urad_median": float("nan"),
            "err_urad_rmse": float("nan"),
            "err_urad_p95": float("nan"),
        }

    pixscale = float(np.mean([row["pixscale_arcsec"] for row in errors if row["detected"]]))
    arc = vals * pixscale
    urad = arc * ARCSEC_TO_URAD
    return {
        "n": int(vals.size),
        "detected_rate": float(vals.size / max(1, len(errors))),
        "hit_le_1px": float(np.mean(vals <= 1.0)),
        "hit_le_2px": float(np.mean(vals <= 2.0)),
        "hit_le_3px": float(np.mean(vals <= 3.0)),
        "hit_le_5px": float(np.mean(vals <= 5.0)),
        "err_px_mean": float(np.mean(vals)),
        "err_px_median": float(np.median(vals)),
        "err_px_rmse": float(np.sqrt(np.mean(vals * vals))),
        "err_px_p95": float(np.percentile(vals, 95)),
        "err_arcsec_median": float(np.median(arc)),
        "err_arcsec_rmse": float(np.sqrt(np.mean(arc * arc))),
        "err_arcsec_p95": float(np.percentile(arc, 95)),
        "err_urad_median": float(np.median(urad)),
        "err_urad_rmse": float(np.sqrt(np.mean(urad * urad))),
        "err_urad_p95": float(np.percentile(urad, 95)),
    }


def save_example_figure(
    output_dir: Path,
    examples: list[dict[str, Any]],
) -> None:
    if not examples:
        return
    fig, axes = plt.subplots(len(examples), 3, figsize=(8.0, 2.2 * len(examples)), squeeze=False)
    for row_idx, example in enumerate(examples):
        for col_idx, (title, image) in enumerate([
            ("current", example["image"][0]),
            ("probability", example["prob"]),
            ("label", example["label"][0]),
        ]):
            ax = axes[row_idx, col_idx]
            ax.imshow(image, cmap="magma" if col_idx == 1 else "viridis", origin="upper")
            ax.set_title(f"{example['stem']} | {title}", fontsize=8)
            ax.scatter(
                [example["local_pred_x"]],
                [example["local_pred_y"]],
                s=20,
                c="#00E5FF",
                marker="+",
                linewidths=1.2,
            )
            ax.set_xticks([])
            ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(output_dir / "adsunet_probability_examples.png", dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    saved_args = checkpoint.get("args", {})
    base_channels = int(saved_args.get("base_channels", args.base_channels))
    crop_size = int(saved_args.get("crop_size", args.crop_size))
    label_sigma = float(saved_args.get("label_sigma", args.label_sigma))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ADSUNetLite(in_channels=3, base_channels=base_channels).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    dataset = DetectionSequenceDataset(args.manifest, crop_size=crop_size, label_sigma=label_sigma)
    truth = load_truth(args.truth_csv)

    rows = []
    examples = []
    with torch.no_grad():
        for sample in tqdm(dataset, desc="evaluate"):
            meta = sample["meta"]
            stem = meta["stem"]
            if stem not in truth:
                continue
            image_tensor = torch.from_numpy(sample["image"][None]).to(device=device, dtype=torch.float32)
            prob = torch.sigmoid(model(image_tensor))[0, 0].detach().cpu().numpy()
            local_x, local_y = centroid_from_probability(
                prob,
                threshold_rel=args.threshold_rel,
                mode=args.centroid_mode,
                window=args.centroid_window,
            )
            pred_x = local_x + float(meta["origin_x"])
            pred_y = local_y + float(meta["origin_y"])

            gt = truth[stem]
            dx = pred_x - gt["gt_x"]
            dy = pred_y - gt["gt_y"]
            err_px = float(math.hypot(dx, dy))
            pixscale = float(gt["pixscale_arcsec"])
            rows.append({
                "rank": meta["rank"],
                "stem": stem,
                "method": "ads_dart_unet_lite",
                "centroid_mode": args.centroid_mode,
                "gt_x": gt["gt_x"],
                "gt_y": gt["gt_y"],
                "det_x": pred_x,
                "det_y": pred_y,
                "dx_px": dx,
                "dy_px": dy,
                "err_px": err_px,
                "pixscale_arcsec": pixscale,
                "err_arcsec": err_px * pixscale,
                "err_urad": err_px * pixscale * ARCSEC_TO_URAD,
                "detected": True,
            })

            if len(examples) < args.save_examples:
                examples.append({
                    "stem": stem,
                    "image": sample["image"],
                    "label": sample["label"],
                    "prob": prob,
                    "local_pred_x": local_x,
                    "local_pred_y": local_y,
                })

    per_frame_path = output_dir / "evaluation_per_frame.csv"
    fieldnames = [
        "rank",
        "stem",
        "method",
        "centroid_mode",
        "gt_x",
        "gt_y",
        "det_x",
        "det_y",
        "dx_px",
        "dy_px",
        "err_px",
        "pixscale_arcsec",
        "err_arcsec",
        "err_urad",
        "detected",
    ]
    with per_frame_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary = summarize(rows)
    summary["method"] = "ads_dart_unet_lite"
    summary["centroid_mode"] = args.centroid_mode
    summary["centroid_window"] = args.centroid_window
    summary["threshold_rel"] = args.threshold_rel
    summary["checkpoint"] = args.checkpoint
    summary_path = output_dir / "evaluation_summary.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["method", *[k for k in summary if k != "method"]])
        writer.writeheader()
        writer.writerow(summary)

    save_example_figure(output_dir, examples)
    print(f"per_frame={per_frame_path}")
    print(f"summary={summary_path}")
    print(summary)


if __name__ == "__main__":
    main()
