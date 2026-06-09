from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy import ndimage as ndi
from tqdm import tqdm

from .dataset import DetectionSequenceDataset, read_image_2d, robust_normalize
from .model import ADSUNetLite
from .raw_preprocess import local_background_response
from .evaluate import centroid_from_probability


ARCSEC_TO_URAD = math.pi / (180.0 * 3600.0) * 1.0e6


def _positive_weights(patch: np.ndarray) -> np.ndarray:
    arr = np.asarray(patch, dtype=np.float64)
    finite = np.isfinite(arr)
    fill = float(np.median(arr[finite])) if finite.any() else 0.0
    arr = np.where(finite, arr, fill)
    bg = float(np.median(arr))
    weights = np.clip(arr - bg, 0.0, None)
    return weights


def _weighted_centroid(weights: np.ndarray) -> tuple[float, float]:
    total = float(np.sum(weights))
    if total <= 1.0e-12:
        y, x = np.unravel_index(np.argmax(weights), weights.shape)
        return float(x), float(y)
    yy, xx = np.mgrid[: weights.shape[0], : weights.shape[1]]
    return float(np.sum(weights * xx) / total), float(np.sum(weights * yy) / total)


def _threshold_centroid(patch: np.ndarray) -> tuple[float, float]:
    arr = np.asarray(patch, dtype=np.float64)
    finite = np.isfinite(arr)
    valid = arr[finite]
    if valid.size == 0:
        return 0.0, 0.0
    med = float(np.median(valid))
    noise = float(np.median(np.abs(valid - med)) * 1.4826)
    threshold = med + max(3.0 * noise, 0.25 * (float(np.max(valid)) - med))
    weights = np.where(arr > threshold, arr - med, 0.0)
    return _weighted_centroid(weights)


def _quadratic_peak(patch: np.ndarray) -> tuple[float, float]:
    resp = local_background_response(patch)
    y0, x0 = np.unravel_index(int(np.argmax(resp)), resp.shape)
    if x0 <= 0 or y0 <= 0 or x0 >= resp.shape[1] - 1 or y0 >= resp.shape[0] - 1:
        return float(x0), float(y0)
    log_resp = np.log(np.maximum(resp, 1.0e-12))
    center = log_resp[y0, x0]

    def offset(a: float, b: float, c: float) -> float:
        denom = a - 2.0 * b + c
        if abs(denom) <= 1.0e-12:
            return 0.0
        return float(np.clip(0.5 * (a - c) / denom, -1.0, 1.0))

    dx = offset(log_resp[y0, x0 - 1], center, log_resp[y0, x0 + 1])
    dy = offset(log_resp[y0 - 1, x0], center, log_resp[y0 + 1, x0])
    return float(x0 + dx), float(y0 + dy)


def centroid_baselines(patch: np.ndarray) -> dict[str, tuple[float, float]]:
    arr = np.asarray(patch, dtype=np.float32)
    response = local_background_response(arr)
    smooth = ndi.gaussian_filter(response, sigma=1.1, mode="nearest")
    return {
        "raw_iwc": _weighted_centroid(_positive_weights(arr)),
        "raw_threshold_centroid": _threshold_centroid(arr),
        "raw_moment": _weighted_centroid(_positive_weights(response)),
        "raw_quadratic_peak": _quadratic_peak(arr),
        "psf_current": _weighted_centroid(np.clip(smooth - np.median(smooth), 0.0, None)),
    }


def error_row(
    stem: str,
    method: str,
    gt_x: float,
    gt_y: float,
    pred_x: float,
    pred_y: float,
    pixscale_arcsec: float,
) -> dict[str, Any]:
    dx = float(pred_x - gt_x)
    dy = float(pred_y - gt_y)
    err_px = float(math.hypot(dx, dy))
    err_arcsec = err_px * pixscale_arcsec
    return {
        "stem": stem,
        "method": method,
        "gt_x": float(gt_x),
        "gt_y": float(gt_y),
        "pred_x": float(pred_x),
        "pred_y": float(pred_y),
        "dx_px": dx,
        "dy_px": dy,
        "err_px": err_px,
        "pixscale_arcsec": float(pixscale_arcsec),
        "err_arcsec": err_arcsec,
        "err_urad": err_arcsec * ARCSEC_TO_URAD,
    }


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    vals = np.asarray([float(row["err_px"]) for row in rows], dtype=np.float64)
    arc = np.asarray([float(row["err_arcsec"]) for row in rows], dtype=np.float64)
    urad = np.asarray([float(row["err_urad"]) for row in rows], dtype=np.float64)
    if vals.size == 0:
        return {"n": 0}
    return {
        "n": int(vals.size),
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


def _load_model(checkpoint: Path, base_channels: int, device: torch.device) -> tuple[ADSUNetLite, dict]:
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    args = ckpt.get("args", {})
    model = ADSUNetLite(in_channels=3, base_channels=int(args.get("base_channels", base_channels))).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, args


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate raw-patch centroid extraction on a held-out test manifest.")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", default="output/adsunet_raw_patch/eval")
    parser.add_argument("--base-channels", type=int, default=16)
    parser.add_argument("--centroid-window", type=int, default=13)
    parser.add_argument("--max-samples", type=int, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, saved_args = _load_model(Path(args.checkpoint), args.base_channels, device)
    crop_size = int(saved_args.get("crop_size", 96))
    label_sigma = float(saved_args.get("label_sigma", 1.0))
    dataset = DetectionSequenceDataset(args.manifest, crop_size=crop_size, label_sigma=label_sigma)
    if args.max_samples is not None:
        dataset.rows = dataset.rows[: max(0, int(args.max_samples))]

    rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for sample in tqdm(dataset, desc="raw centroid eval"):
            meta = sample["meta"]
            gt_x = float(meta["global_x"])
            gt_y = float(meta["global_y"])
            origin_x = float(meta["origin_x"])
            origin_y = float(meta["origin_y"])
            pixscale = float(meta["pixscale_arcsec"])
            image = sample["image"]
            tensor = torch.from_numpy(image[None]).to(device=device, dtype=torch.float32)
            prob = torch.sigmoid(model(tensor))[0, 0].detach().cpu().numpy()
            for mode in ("local_iwc", "weighted", "peak"):
                local_x, local_y = centroid_from_probability(
                    prob,
                    mode=mode,
                    window=args.centroid_window,
                )
                rows.append(error_row(
                    meta["stem"],
                    f"network_{mode}",
                    gt_x,
                    gt_y,
                    origin_x + local_x,
                    origin_y + local_y,
                    pixscale,
                ))

            raw_patch = read_image_2d(meta["fits_path"]).astype(np.float32)
            for method, (local_x, local_y) in centroid_baselines(raw_patch).items():
                rows.append(error_row(
                    meta["stem"],
                    method,
                    gt_x,
                    gt_y,
                    origin_x + local_x,
                    origin_y + local_y,
                    pixscale,
                ))

    per_frame = output_dir / "raw_centroid_per_frame.csv"
    with per_frame.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = list(rows[0].keys()) if rows else []
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary_rows = []
    for method, group in pd.DataFrame(rows).groupby("method"):
        summary = summarize_rows(group.to_dict("records"))
        summary["method"] = method
        summary_rows.append(summary)
    summary = output_dir / "raw_centroid_summary.csv"
    with summary.open("w", newline="", encoding="utf-8") as handle:
        fieldnames = ["method", *[k for k in summary_rows[0] if k != "method"]]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"per_frame={per_frame}")
    print(f"summary={summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
