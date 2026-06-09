from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits


DEFAULT_INPUT_MANIFEST = Path("output/dart_sim_did_dim_100/simulated_manifest.csv")
DEFAULT_OUTPUT_DIR = Path("output/dart_sim_did_dim_100_candidate_patches")


def finite_float(value: object, default: float = float("nan")) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return float(default)
    return float(out) if np.isfinite(out) else float(default)


def resolve_path(path_text: str | Path, base_dir: Path) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path
    for candidate in (Path.cwd() / path, base_dir / path):
        if candidate.exists():
            return candidate
    return Path.cwd() / path


def crop_with_origin(
    image: np.ndarray,
    center_x: float,
    center_y: float,
    crop_size: int,
) -> tuple[np.ndarray, int, int]:
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2-D image, got {arr.shape}")
    height, width = arr.shape
    half = int(crop_size) // 2
    x0 = int(round(float(center_x))) - half
    y0 = int(round(float(center_y))) - half
    x1 = x0 + int(crop_size)
    y1 = y0 + int(crop_size)
    src_x0 = max(0, x0)
    src_y0 = max(0, y0)
    src_x1 = min(width, x1)
    src_y1 = min(height, y1)
    crop = np.zeros((int(crop_size), int(crop_size)), dtype=np.float32)
    dst_x0 = src_x0 - x0
    dst_y0 = src_y0 - y0
    crop[
        dst_y0:dst_y0 + (src_y1 - src_y0),
        dst_x0:dst_x0 + (src_x1 - src_x0),
    ] = arr[src_y0:src_y1, src_x0:src_x1]
    return crop, int(x0), int(y0)


def _read_manifest(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    rows.sort(key=lambda row: (finite_float(row.get("source_index"), finite_float(row.get("rank"), 0.0)), row.get("target", "")))
    return rows


def split_rows_by_stem(
    rows: list[dict[str, Any]],
    train_frac: float = 0.7,
    val_frac: float = 0.15,
    seed: int = 20260609,
) -> list[dict[str, Any]]:
    by_stem: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_stem[str(row.get("stem", ""))].append(row)
    stems = list(by_stem.keys())
    rng = random.Random(int(seed))
    rng.shuffle(stems)
    n = len(stems)
    if n == 0:
        return []
    train_count = int(round(n * float(train_frac)))
    val_count = int(round(n * float(val_frac)))
    if n >= 3:
        train_count = min(max(1, train_count), n - 2)
        val_count = min(max(1, val_count), n - train_count - 1)
    else:
        train_count = min(max(1, train_count), n)
        val_count = min(max(0, val_count), n - train_count)
    split_for_stem = {}
    for idx, stem in enumerate(stems):
        if idx < train_count:
            split = "train"
        elif idx < train_count + val_count:
            split = "val"
        else:
            split = "test"
        split_for_stem[stem] = split
    out = []
    for row in rows:
        item = dict(row)
        item["split"] = split_for_stem[str(row.get("stem", ""))]
        out.append(item)
    return out


def _unique_stem(row: dict[str, Any]) -> str:
    return f"{row.get('stem', 'sample')}_{str(row.get('target', 'target')).lower()}"


def _load_image_and_header(path: Path, cache: dict[Path, tuple[np.ndarray, fits.Header]]) -> tuple[np.ndarray, fits.Header]:
    if path not in cache:
        with fits.open(path, memmap=False) as hdul:
            cache[path] = (np.asarray(hdul[0].data, dtype=np.float32), hdul[0].header.copy())
    return cache[path]


def _neighbor_rows(rows: list[dict[str, Any]]) -> dict[int, tuple[int, int]]:
    by_target_split: dict[tuple[str, str], list[int]] = defaultdict(list)
    for idx, row in enumerate(rows):
        by_target_split[(str(row.get("target", "")), str(row.get("split", "")))].append(idx)
    out = {}
    for indices in by_target_split.values():
        indices.sort(key=lambda i: (finite_float(rows[i].get("source_index"), finite_float(rows[i].get("rank"), 0.0)), rows[i].get("stem", "")))
        for pos, idx in enumerate(indices):
            out[idx] = (indices[max(0, pos - 1)], indices[min(len(indices) - 1, pos + 1)])
    return out


def _patch_header(
    source_header: fits.Header,
    row: dict[str, Any],
    origin_x: int,
    origin_y: int,
    crop_size: int,
) -> fits.Header:
    h = source_header.copy()
    h["SIMCROP"] = (True, "candidate-centered simulation crop")
    h["ORIGINX"] = (float(origin_x), "full-frame x origin of crop")
    h["ORIGINY"] = (float(origin_y), "full-frame y origin of crop")
    h["CROPSIZE"] = (int(crop_size), "candidate crop width/height")
    h["TGTNAME"] = (str(row.get("target", "")), "simulated target label")
    h["GT_X"] = (finite_float(row.get("gt_x")), "exact full-frame centroid x")
    h["GT_Y"] = (finite_float(row.get("gt_y")), "exact full-frame centroid y")
    h["CAND_X"] = (finite_float(row.get("candidate_x")), "detected candidate x")
    h["CAND_Y"] = (finite_float(row.get("candidate_y")), "detected candidate y")
    h["LABEL_X"] = (finite_float(row.get("gt_x")) - float(origin_x), "exact crop-local centroid x")
    h["LABEL_Y"] = (finite_float(row.get("gt_y")) - float(origin_y), "exact crop-local centroid y")
    return h


def _write_manifest(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows and fieldnames is None:
        raise ValueError("No candidate patch rows were generated")
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_candidate_patch_dataset(
    manifest_path: str | Path,
    output_dir: str | Path,
    crop_size: int = 128,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
    seed: int = 20260609,
    workspace_root: str | Path | None = None,
) -> dict[str, Path]:
    manifest = Path(manifest_path)
    root = Path(workspace_root) if workspace_root is not None else Path.cwd()
    out_dir = Path(output_dir)
    patch_dir = out_dir / "patches"
    rows = split_rows_by_stem(_read_manifest(manifest), train_frac=train_frac, val_frac=val_frac, seed=seed)
    neighbors = _neighbor_rows(rows)
    image_cache: dict[Path, tuple[np.ndarray, fits.Header]] = {}

    out_rows: list[dict[str, Any]] = []
    for row_idx, row in enumerate(rows):
        image_path = resolve_path(str(row.get("image_fits", "")), manifest.parent)
        image, header = _load_image_and_header(image_path, image_cache)
        candidate_x = finite_float(row.get("candidate_x"), finite_float(row.get("gt_x")))
        candidate_y = finite_float(row.get("candidate_y"), finite_float(row.get("gt_y")))
        crop, origin_x, origin_y = crop_with_origin(image, candidate_x, candidate_y, crop_size)
        split = str(row["split"])
        unique = _unique_stem(row)
        target_dir = patch_dir / split
        target_dir.mkdir(parents=True, exist_ok=True)
        patch_path = target_dir / f"{unique}.fits"
        patch_header = _patch_header(header, row, origin_x, origin_y, crop_size)
        fits.PrimaryHDU(crop.astype(np.float32), header=patch_header).writeto(patch_path, overwrite=True)

        prev_idx, next_idx = neighbors[row_idx]
        neighbor_paths = {}
        for key, nidx, suffix in [("prev_image_fits", prev_idx, "prev"), ("next_image_fits", next_idx, "next")]:
            nrow = rows[nidx]
            npath = resolve_path(str(nrow.get("image_fits", "")), manifest.parent)
            nimage, nheader = _load_image_and_header(npath, image_cache)
            ncrop, _, _ = crop_with_origin(nimage, candidate_x, candidate_y, crop_size)
            nout = target_dir / f"{unique}_{suffix}.fits"
            fits.PrimaryHDU(ncrop.astype(np.float32), header=_patch_header(nheader, row, origin_x, origin_y, crop_size)).writeto(nout, overwrite=True)
            neighbor_paths[key] = str(nout)

        gt_x = finite_float(row.get("gt_x"))
        gt_y = finite_float(row.get("gt_y"))
        out_row = {
            "rank": len(out_rows),
            "source_index": int(finite_float(row.get("source_index"), finite_float(row.get("rank"), row_idx))),
            "split": split,
            "stem": unique,
            "source_stem": str(row.get("stem", "")),
            "target": str(row.get("target", "")),
            "image_fits": str(patch_path),
            "prev_image_fits": neighbor_paths["prev_image_fits"],
            "next_image_fits": neighbor_paths["next_image_fits"],
            "template_raw_path": str(row.get("template_raw_path", "")),
            "candidate_x": f"{candidate_x:.8f}",
            "candidate_y": f"{candidate_y:.8f}",
            "candidate_local_x": f"{candidate_x - origin_x:.8f}",
            "candidate_local_y": f"{candidate_y - origin_y:.8f}",
            "gt_x": f"{gt_x:.8f}",
            "gt_y": f"{gt_y:.8f}",
            "origin_x": f"{float(origin_x):.8f}",
            "origin_y": f"{float(origin_y):.8f}",
            "label_x": f"{gt_x - origin_x:.8f}",
            "label_y": f"{gt_y - origin_y:.8f}",
            "mask_radius_px": str(row.get("mask_radius_px", "12.0")),
            "integer_center": str(row.get("integer_center", "")),
            "snr": str(row.get("snr", "")),
            "range_km": str(row.get("range_km", "")),
            "apparent_mag": str(row.get("apparent_mag", "")),
            "signal_electrons": str(row.get("signal_electrons", "")),
            "exptime_s": str(row.get("exptime_s", "")),
            "pixscale_arcsec": str(row.get("pixscale_arcsec", "1.02")),
            "pixscale_urad": str(row.get("pixscale_urad", "4.95")),
            "candidate_err_px": f"{math.hypot(candidate_x - gt_x, candidate_y - gt_y):.8f}",
        }
        out_rows.append(out_row)

    paths: dict[str, Path] = {}
    all_manifest = out_dir / "all_manifest.csv"
    _write_manifest(all_manifest, out_rows)
    fieldnames = list(out_rows[0].keys())
    paths["all_manifest"] = all_manifest
    for split in ("train", "val", "test"):
        split_rows = [row for row in out_rows if row["split"] == split]
        path = out_dir / f"{split}_manifest.csv"
        _write_manifest(path, split_rows, fieldnames=fieldnames)
        paths[f"{split}_manifest"] = path
    summary = {
        "input_manifest": str(manifest),
        "output_dir": str(out_dir),
        "crop_size": int(crop_size),
        "rows": len(out_rows),
        "split_counts": {split: sum(1 for row in out_rows if row["split"] == split) for split in ("train", "val", "test")},
        "target_counts": {target: sum(1 for row in out_rows if row["target"] == target) for target in sorted({row["target"] for row in out_rows})},
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    paths["summary"] = summary_path
    return paths


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build candidate-centered ADSUNet crops from a simulated DART manifest.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_INPUT_MANIFEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--crop-size", type=int, default=128)
    parser.add_argument("--train-frac", type=float, default=0.7)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=20260609)
    parser.add_argument("--workspace-root", type=Path, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    paths = build_candidate_patch_dataset(
        manifest_path=args.manifest,
        output_dir=args.output_dir,
        crop_size=args.crop_size,
        train_frac=args.train_frac,
        val_frac=args.val_frac,
        seed=args.seed,
        workspace_root=args.workspace_root,
    )
    for key, path in paths.items():
        print(f"{key}={path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
