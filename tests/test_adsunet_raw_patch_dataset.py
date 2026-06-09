import csv
import os
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from adsunet.build_raw_patch_dataset import split_time_blocks, audit_split_rows
from adsunet.dataset import DetectionSequenceDataset


def test_time_block_split_keeps_splits_disjoint_with_rank_gap():
    rows = [{"stem": f"frame_{i:03d}", "source_index": i} for i in range(100)]

    split = split_time_blocks(rows, train_frac=0.6, val_frac=0.2, gap=4)
    audit = audit_split_rows(split, gap=4)

    assert audit["overlap_count"] == 0
    assert audit["gap_ok"] is True
    assert len(split["train"]) > len(split["val"]) > 0
    assert len(split["test"]) > 0
    assert max(r["source_index"] for r in split["train"]) + 4 < min(
        r["source_index"] for r in split["val"]
    )
    assert max(r["source_index"] for r in split["val"]) + 4 < min(
        r["source_index"] for r in split["test"]
    )


def test_precropped_raw_patch_dataset_uses_gt_label_not_candidate_center(tmp_path):
    patch_dir = tmp_path / "patches"
    patch_dir.mkdir()
    rows = []
    for idx in range(3):
        image = np.zeros((16, 16), dtype=np.float32)
        image[8, 8] = 10.0
        fits_path = patch_dir / f"frame_{idx:03d}_raw_patch.fits"
        fits.writeto(fits_path, image, overwrite=True)
        rows.append({
            "rank": idx + 1,
            "source_index": idx,
            "split": "train",
            "stem": f"frame_{idx:03d}",
            "image_fits": str(fits_path),
            "prev_image_fits": str(fits_path),
            "next_image_fits": str(fits_path),
            "candidate_x": 40.0,
            "candidate_y": 50.0,
            "gt_x": 42.5,
            "gt_y": 51.5,
            "origin_x": 35.0,
            "origin_y": 45.0,
            "label_x": 7.5,
            "label_y": 6.5,
            "pixscale_arcsec": 1.02,
        })

    manifest = tmp_path / "train_manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    dataset = DetectionSequenceDataset(manifest, crop_size=16, label_sigma=1.0)
    sample = dataset[1]
    peak_y, peak_x = np.unravel_index(np.argmax(sample["label"][0]), sample["label"][0].shape)

    assert sample["image"].shape == (3, 16, 16)
    assert sample["meta"]["candidate_x"] == 40.0
    assert sample["meta"]["global_x"] == 42.5
    assert sample["meta"]["global_y"] == 51.5
    assert abs(peak_x - 7.5) <= 1
    assert abs(peak_y - 6.5) <= 1


def test_precropped_raw_patch_shift_augmentation_moves_image_and_label(tmp_path, monkeypatch):
    patch_dir = tmp_path / "patches"
    patch_dir.mkdir()
    rng = np.random.default_rng(20260608)
    image = rng.normal(0.0, 0.05, size=(12, 12)).astype(np.float32)
    image[5, 4] = 10.0
    fits_path = patch_dir / "frame_000_raw_patch.fits"
    fits.writeto(fits_path, image, overwrite=True)
    row = {
        "rank": 1,
        "source_index": 1,
        "split": "train",
        "stem": "frame_000",
        "image_fits": str(fits_path),
        "prev_image_fits": str(fits_path),
        "next_image_fits": str(fits_path),
        "candidate_x": 20.0,
        "candidate_y": 30.0,
        "gt_x": 16.0,
        "gt_y": 25.0,
        "origin_x": 12.0,
        "origin_y": 20.0,
        "label_x": 4.0,
        "label_y": 5.0,
        "pixscale_arcsec": 1.02,
    }

    manifest = tmp_path / "train_manifest.csv"
    with manifest.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        writer.writeheader()
        writer.writerow(row)

    monkeypatch.setattr(np.random, "randint", lambda low, high=None: 2)
    dataset = DetectionSequenceDataset(
        manifest,
        crop_size=12,
        label_sigma=0.8,
        shift_augment_px=2,
    )
    sample = dataset[0]
    image_peak_y, image_peak_x = np.unravel_index(
        np.argmax(sample["image"][0]),
        sample["image"][0].shape,
    )
    label_peak_y, label_peak_x = np.unravel_index(
        np.argmax(sample["label"][0]),
        sample["label"][0].shape,
    )

    assert (image_peak_x, image_peak_y) == (6, 7)
    assert (label_peak_x, label_peak_y) == (6, 7)
    assert sample["meta"]["origin_x"] == 10.0
    assert sample["meta"]["origin_y"] == 18.0
