from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits
from PIL import Image
from tqdm import tqdm

from .build_raw_patch_dataset import audit_split_rows, split_time_blocks


DEFAULT_CAL_DIR = Path(r"E:\Datasets\DART\data_dracocal\terminal\2022\269")
DEFAULT_OUT = Path("output/adsunet_cal_png_did_window")


def finite_header_float(header: fits.Header, keys: list[str], default: float = float("nan")) -> float:
    for key in keys:
        if key in header:
            try:
                value = float(header[key])
            except (TypeError, ValueError):
                continue
            if math.isfinite(value) and value > 0.0:
                return value
    return default


def window_from_header(header: fits.Header) -> tuple[int, int, int, int]:
    width = int(float(header.get("WINDOWW", header.get("NAXIS1", 0))))
    height = int(float(header.get("WINDOWH", header.get("NAXIS2", 0))))
    x0 = int(round(float(header.get("WINDOWX", header.get("WIN2XSTA", 0)))))
    y0 = int(round(float(header.get("WINDOWY", header.get("WIN2YSTA", 0)))))
    if width <= 0 or height <= 0:
        raise ValueError("Invalid header window size")
    return x0, y0, width, height


def crop_png_window(png_path: Path, out_path: Path, window: tuple[int, int, int, int]) -> None:
    x0, y0, width, height = window
    image = Image.open(png_path).convert("L")
    crop = image.crop((x0, y0, x0 + width, y0 + height))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    crop.save(out_path)


def load_cal_png_rows(
    cal_dir: Path,
    use_fraction: float = 2.0 / 3.0,
    truth_x_keys: list[str] | None = None,
    truth_y_keys: list[str] | None = None,
    max_samples: int | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    truth_x_keys = truth_x_keys or ["DIX", "DID_X"]
    truth_y_keys = truth_y_keys or ["DIY", "DID_Y"]
    pngs = sorted(cal_dir.glob("*.png"))
    keep_count = int(len(pngs) * float(use_fraction))
    selected = pngs[:keep_count]
    rows: list[dict[str, Any]] = []
    invalid_zero = 0
    outside_window = 0
    missing_fits = 0

    for source_index, png_path in enumerate(selected):
        fits_path = png_path.with_suffix(".fits")
        if not fits_path.exists():
            missing_fits += 1
            continue
        header = fits.getheader(fits_path)
        gt_x = finite_header_float(header, truth_x_keys)
        gt_y = finite_header_float(header, truth_y_keys)
        if not (np.isfinite(gt_x) and np.isfinite(gt_y)):
            invalid_zero += 1
            continue
        win_x, win_y, win_w, win_h = window_from_header(header)
        label_x = float(gt_x) - win_x
        label_y = float(gt_y) - win_y
        if not (0.0 <= label_x < win_w and 0.0 <= label_y < win_h):
            outside_window += 1
            continue
        stem = png_path.name.replace("_iof.png", "")
        candidate_x = win_x + 0.5 * win_w
        candidate_y = win_y + 0.5 * win_h
        rows.append({
            "source_index": source_index,
            "stem": stem,
            "filename": png_path.name,
            "png_path": str(png_path),
            "fits_path": str(fits_path),
            "utc": header.get("DATE-OBS", header.get("UTC", "")),
            "gt_x": float(gt_x),
            "gt_y": float(gt_y),
            "candidate_x": float(candidate_x),
            "candidate_y": float(candidate_y),
            "origin_x": float(win_x),
            "origin_y": float(win_y),
            "label_x": float(label_x),
            "label_y": float(label_y),
            "window_x": int(win_x),
            "window_y": int(win_y),
            "window_w": int(win_w),
            "window_h": int(win_h),
            "pixscale_arcsec": float(header.get("PXARCS", 1.02)),
            "stage": "cal_png_first_two_thirds",
            "range_km": float(header.get("RANGE", float("nan"))) if str(header.get("RANGE", "")).strip() else float("nan"),
            "source_snr": float("nan"),
            "snr": float("nan"),
            "truth_x_key": ",".join(truth_x_keys),
            "truth_y_key": ",".join(truth_y_keys),
            "candidate_err_px": float(np.hypot(candidate_x - gt_x, candidate_y - gt_y)),
        })
        if max_samples is not None and len(rows) >= max_samples:
            break

    audit = {
        "cal_dir": str(cal_dir),
        "total_png": len(pngs),
        "use_fraction": float(use_fraction),
        "selected_first_count": keep_count,
        "usable_rows": len(rows),
        "invalid_or_zero_truth": invalid_zero,
        "outside_window": outside_window,
        "missing_fits": missing_fits,
        "truth_x_keys": truth_x_keys,
        "truth_y_keys": truth_y_keys,
    }
    return rows, audit


def write_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"No rows for {path}")
    fieldnames = [
        "rank", "source_index", "split", "stem", "filename", "utc",
        "png_path", "fits_path", "image_png", "image_fits",
        "prev_image_fits", "next_image_fits", "gt_x", "gt_y",
        "candidate_x", "candidate_y", "origin_x", "origin_y", "label_x", "label_y",
        "window_x", "window_y", "window_w", "window_h",
        "pixscale_arcsec", "stage", "range_km", "source_snr", "snr",
        "truth_x_key", "truth_y_key", "candidate_err_px",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def build_window_pngs(split: dict[str, list[dict[str, Any]]], out_dir: Path) -> dict[str, list[dict[str, Any]]]:
    patch_dir = out_dir / "png_windows"
    built: dict[str, list[dict[str, Any]]] = {}
    for split_name, rows in split.items():
        built_rows = []
        for rank, row in enumerate(tqdm(rows, desc=f"build {split_name} PNG windows"), start=1):
            out_path = patch_dir / f"{split_name}_{rank:05d}_{row['stem']}_window.png"
            crop_png_window(
                Path(row["png_path"]),
                out_path,
                (int(row["window_x"]), int(row["window_y"]), int(row["window_w"]), int(row["window_h"])),
            )
            built_row = dict(row)
            built_row.update({
                "rank": rank,
                "split": split_name,
                "image_png": str(out_path),
                "image_fits": str(out_path),
                "prev_image_fits": str(out_path),
                "next_image_fits": str(out_path),
            })
            built_rows.append(built_row)
        built[split_name] = built_rows
    return built


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build ADSUNet dataset from calibrated DRACO PNG windows and FITS-header DIX/DIY labels."
    )
    parser.add_argument("--cal-dir", type=Path, default=DEFAULT_CAL_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--use-fraction", type=float, default=2.0 / 3.0)
    parser.add_argument("--truth-x-keys", default="DIX,DID_X")
    parser.add_argument("--truth-y-keys", default="DIY,DID_Y")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--gap", type=int, default=50)
    parser.add_argument("--train-frac", type=float, default=0.7)
    parser.add_argument("--val-frac", type=float, default=0.15)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    truth_x_keys = [part.strip() for part in args.truth_x_keys.split(",") if part.strip()]
    truth_y_keys = [part.strip() for part in args.truth_y_keys.split(",") if part.strip()]
    rows, input_audit = load_cal_png_rows(
        args.cal_dir,
        use_fraction=args.use_fraction,
        truth_x_keys=truth_x_keys,
        truth_y_keys=truth_y_keys,
        max_samples=args.max_samples,
    )
    if len(rows) < 10:
        raise RuntimeError(f"Only {len(rows)} usable PNG/header rows found")
    split = split_time_blocks(rows, train_frac=args.train_frac, val_frac=args.val_frac, gap=args.gap)
    audit = audit_split_rows(split, gap=args.gap)
    if audit["overlap_count"] != 0 or not audit["gap_ok"]:
        raise RuntimeError(f"Unsafe split audit: {audit}")
    built = build_window_pngs(split, args.out_dir)
    built_audit = audit_split_rows(built, gap=args.gap)
    for name, part in built.items():
        write_manifest(args.out_dir / f"{name}_manifest.csv", part)
    all_rows = [row for name in ("train", "val", "test") for row in built[name]]
    write_manifest(args.out_dir / "all_manifest.csv", all_rows)
    audit.update({
        "input_audit": input_audit,
        "built_counts": {name: len(part) for name, part in built.items()},
        "built_audit": built_audit,
        "window_source": "FITS header WINDOWX/WINDOWY/WINDOWW/WINDOWH",
        "label_source": "FITS header DIX/DIY fallback DID_X/DID_Y",
    })
    (args.out_dir / "split_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
