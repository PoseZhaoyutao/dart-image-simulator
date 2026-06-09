from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from astropy.io import fits
from tqdm import tqdm

from draco_calibrate_terminal import load_refs, should_calibrate

from .raw_preprocess import (
    finite_float,
    raw_starfield_patch,
    terminal_cal_path_for_raw,
)


DEFAULT_GT = Path("dart_e2e/outputs/metrics/per_frame_results_full.csv")
DEFAULT_OUT = Path("output/adsunet_raw_patch")


def split_time_blocks(
    rows: list[dict[str, Any]],
    train_frac: float = 0.7,
    val_frac: float = 0.15,
    gap: int = 25,
) -> dict[str, list[dict[str, Any]]]:
    ordered = sorted(rows, key=lambda r: int(r["source_index"]))
    n = len(ordered)
    train_count = max(1, int(n * train_frac))
    val_count = max(1, int(n * val_frac))
    val_start = min(n, train_count + gap)
    val_end = min(n, val_start + val_count)
    test_start = min(n, val_end + gap)
    split = {
        "train": ordered[:train_count],
        "val": ordered[val_start:val_end],
        "test": ordered[test_start:],
    }
    for name, part in split.items():
        for row in part:
            row["split"] = name
    return split


def audit_split_rows(split: dict[str, list[dict[str, Any]]], gap: int = 25) -> dict[str, Any]:
    stems_by_split = {name: {r["stem"] for r in rows} for name, rows in split.items()}
    overlap = (
        stems_by_split.get("train", set()) & stems_by_split.get("val", set())
        | stems_by_split.get("train", set()) & stems_by_split.get("test", set())
        | stems_by_split.get("val", set()) & stems_by_split.get("test", set())
    )

    def source_range(rows: list[dict[str, Any]]) -> list[int | None]:
        if not rows:
            return [None, None]
        idx = [int(r["source_index"]) for r in rows]
        return [min(idx), max(idx)]

    ranges = {name: source_range(rows) for name, rows in split.items()}
    gap_ok = True
    if ranges["train"][1] is not None and ranges["val"][0] is not None:
        gap_ok = gap_ok and (ranges["train"][1] + gap < ranges["val"][0])
    if ranges["val"][1] is not None and ranges["test"][0] is not None:
        gap_ok = gap_ok and (ranges["val"][1] + gap < ranges["test"][0])

    return {
        "counts": {name: len(rows) for name, rows in split.items()},
        "source_ranges": ranges,
        "overlap_count": len(overlap),
        "overlap_stems": sorted(overlap),
        "gap": gap,
        "gap_ok": bool(gap_ok),
    }


def load_point_gt_rows(gt_csv: Path, max_samples: int | None = None) -> list[dict[str, Any]]:
    df = pd.read_csv(gt_csv)
    mask = (
        (df["stage"] == "point_source")
        & (df["has_gt"].fillna(False).astype(bool))
        & df["gt_x"].notna()
        & df["gt_y"].notna()
        & df["raw_path"].notna()
    )
    df = df[mask].copy().sort_values("frame")
    rows: list[dict[str, Any]] = []
    for _, row in df.iterrows():
        raw_path = Path(str(row["raw_path"]))
        cal_path = terminal_cal_path_for_raw(raw_path)
        if not raw_path.exists() or not cal_path.exists():
            continue
        stem = raw_path.name.replace("_raw.fits", "")
        candidate_x = finite_float(row.get("det_x"), finite_float(row.get("meas_x")))
        candidate_y = finite_float(row.get("det_y"), finite_float(row.get("meas_y")))
        if not (np.isfinite(candidate_x) and np.isfinite(candidate_y)):
            candidate_x = finite_float(row["gt_x"])
            candidate_y = finite_float(row["gt_y"])
        rows.append({
            "source_index": int(row["frame"]),
            "stem": stem,
            "filename": raw_path.name,
            "raw_path": str(raw_path),
            "cal_path": str(cal_path),
            "utc": row.get("utc", ""),
            "range_km": finite_float(row.get("range_km")),
            "gt_x": finite_float(row["gt_x"]),
            "gt_y": finite_float(row["gt_y"]),
            "candidate_x": candidate_x,
            "candidate_y": candidate_y,
            "pixscale_arcsec": finite_float(row.get("pixscale_arcsec"), 1.02),
            "source_snr": finite_float(row.get("snr")),
            "stage": row.get("stage", ""),
        })
        if max_samples is not None and len(rows) >= max_samples:
            break
    return rows


def write_manifest(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"No rows for {path}")
    fieldnames = [
        "rank", "source_index", "split", "stem", "filename", "utc", "raw_path", "cal_path",
        "image_fits", "prev_image_fits", "next_image_fits", "gt_x", "gt_y",
        "candidate_x", "candidate_y", "origin_x", "origin_y", "label_x", "label_y",
        "pixscale_arcsec", "stage", "range_km", "source_snr", "snr", "candidate_err_px",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def save_patch_fits(path: Path, patch: np.ndarray, row: dict[str, Any]) -> None:
    h = fits.Header()
    h["STEM"] = row["stem"]
    h["SPLIT"] = row["split"]
    h["GT_X"] = float(row["gt_x"])
    h["GT_Y"] = float(row["gt_y"])
    h["CAND_X"] = float(row["candidate_x"])
    h["CAND_Y"] = float(row["candidate_y"])
    h["ORG_X"] = float(row["origin_x"])
    h["ORG_Y"] = float(row["origin_y"])
    h["LAB_X"] = float(row["label_x"])
    h["LAB_Y"] = float(row["label_y"])
    fits.PrimaryHDU(np.asarray(patch, dtype=np.float32), header=h).writeto(path, overwrite=True)


def build_patches(
    split: dict[str, list[dict[str, Any]]],
    out_dir: Path,
    crop_size: int,
    channel: str,
) -> dict[str, list[dict[str, Any]]]:
    refs = load_refs()
    patch_dir = out_dir / "raw_patches"
    patch_dir.mkdir(parents=True, exist_ok=True)
    built: dict[str, list[dict[str, Any]]] = {}
    for split_name, rows in split.items():
        built_rows = []
        for rank, row in enumerate(tqdm(rows, desc=f"build {split_name} patches"), start=1):
            raw_path = Path(row["raw_path"])
            if np.isfinite(row["candidate_x"]) and np.isfinite(row["candidate_y"]):
                center_x = float(row["candidate_x"])
                center_y = float(row["candidate_y"])
            else:
                center_x = float(row["gt_x"])
                center_y = float(row["gt_y"])
                row["candidate_x"] = center_x
                row["candidate_y"] = center_y
            patch, header, origin_x, origin_y = raw_starfield_patch(
                raw_path,
                refs,
                center_x,
                center_y,
                crop_size,
                channel=channel,
            )
            ok, _why = should_calibrate(header)
            if not ok:
                continue
            label_x = float(row["gt_x"]) - origin_x
            label_y = float(row["gt_y"]) - origin_y
            if not (0.0 <= label_x < crop_size and 0.0 <= label_y < crop_size):
                continue
            out_path = patch_dir / f"{split_name}_{rank:05d}_{row['stem']}_raw_patch.fits"
            built_row = dict(row)
            built_row.update({
                "rank": rank,
                "split": split_name,
                "image_fits": str(out_path),
                "prev_image_fits": str(out_path),
                "next_image_fits": str(out_path),
                "origin_x": float(origin_x),
                "origin_y": float(origin_y),
                "label_x": label_x,
                "label_y": label_y,
                "snr": float(row.get("source_snr", float("nan"))),
                "candidate_err_px": float(np.hypot(center_x - float(row["gt_x"]), center_y - float(row["gt_y"]))),
            })
            save_patch_fits(out_path, patch, built_row)
            built_rows.append(built_row)
        built[split_name] = built_rows
    return built


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build noisy raw-patch ADSUNet dataset with strict time-block split.")
    parser.add_argument("--gt-csv", type=Path, default=DEFAULT_GT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--max-samples", type=int, default=1200)
    parser.add_argument("--crop-size", type=int, default=96)
    parser.add_argument("--gap", type=int, default=50)
    parser.add_argument("--train-frac", type=float, default=0.7)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--channel", choices=["masked_dn", "denoised_dn"], default="masked_dn")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_point_gt_rows(args.gt_csv, max_samples=args.max_samples)
    if len(rows) < 10:
        raise RuntimeError(f"Only {len(rows)} usable GT point rows found")
    split = split_time_blocks(rows, train_frac=args.train_frac, val_frac=args.val_frac, gap=args.gap)
    audit = audit_split_rows(split, gap=args.gap)
    if audit["overlap_count"] != 0 or not audit["gap_ok"]:
        raise RuntimeError(f"Unsafe split audit: {audit}")
    built = build_patches(split, args.out_dir, args.crop_size, args.channel)
    built_audit = audit_split_rows(built, gap=args.gap)
    for name, part in built.items():
        write_manifest(args.out_dir / f"{name}_manifest.csv", part)
    all_rows = [row for name in ("train", "val", "test") for row in built[name]]
    write_manifest(args.out_dir / "all_manifest.csv", all_rows)
    audit.update({
        "built_counts": {name: len(part) for name, part in built.items()},
        "built_audit": built_audit,
        "crop_size": args.crop_size,
        "channel": args.channel,
        "max_samples": args.max_samples,
    })
    (args.out_dir / "split_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
