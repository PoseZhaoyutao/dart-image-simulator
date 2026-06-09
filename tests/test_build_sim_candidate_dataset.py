import csv
from pathlib import Path

import numpy as np
from astropy.io import fits

from adsunet.build_sim_candidate_dataset import (
    build_candidate_patch_dataset,
    crop_with_origin,
    split_rows_by_stem,
)


def _write_manifest(path: Path, rows: list[dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def test_crop_with_origin_centers_candidate_not_truth():
    image = np.arange(32 * 32, dtype=np.float32).reshape(32, 32)

    crop, origin_x, origin_y = crop_with_origin(image, center_x=18.0, center_y=16.0, crop_size=16)

    assert crop.shape == (16, 16)
    assert origin_x == 10
    assert origin_y == 8
    assert crop[0, 0] == image[8, 10]
    assert crop[8, 8] == image[16, 18]


def test_build_candidate_patch_dataset_uses_candidate_crop_and_truth_label(tmp_path):
    full_dir = tmp_path / "full"
    full_dir.mkdir()
    full_path = full_dir / "frame_000_sim_raw.fits"
    image = np.zeros((32, 32), dtype=np.float32)
    image[15, 19] = 100.0
    fits.writeto(full_path, image, overwrite=True)
    manifest = tmp_path / "simulated_manifest.csv"
    _write_manifest(
        manifest,
        [{
            "rank": 0,
            "source_index": 0,
            "stem": "frame_000_sim_raw",
            "target": "DID",
            "image_fits": str(full_path),
            "gt_x": 19.25,
            "gt_y": 14.75,
            "candidate_x": 18.0,
            "candidate_y": 16.0,
            "snr": 12.5,
            "range_km": 1234.0,
        }],
    )

    outputs = build_candidate_patch_dataset(
        manifest,
        tmp_path / "patches",
        crop_size=16,
        train_frac=1.0,
        val_frac=0.0,
        seed=7,
    )

    row = list(csv.DictReader(outputs["all_manifest"].open("r", encoding="utf-8")))[0]
    patch = fits.getdata(row["image_fits"])

    assert patch.shape == (16, 16)
    assert row["stem"] == "frame_000_sim_raw_did"
    assert float(row["origin_x"]) == 10.0
    assert float(row["origin_y"]) == 8.0
    assert float(row["label_x"]) == 9.25
    assert float(row["label_y"]) == 6.75
    assert float(row["candidate_x"]) == 18.0
    assert float(row["candidate_y"]) == 16.0
    assert row["split"] == "train"


def test_split_rows_by_stem_keeps_targets_from_same_frame_together():
    rows = [
        {"stem": "frame_a", "target": "DID"},
        {"stem": "frame_a", "target": "DIM"},
        {"stem": "frame_b", "target": "DID"},
        {"stem": "frame_b", "target": "DIM"},
        {"stem": "frame_c", "target": "DID"},
        {"stem": "frame_c", "target": "DIM"},
        {"stem": "frame_d", "target": "DID"},
        {"stem": "frame_d", "target": "DIM"},
    ]

    split = split_rows_by_stem(rows, train_frac=0.5, val_frac=0.25, seed=11)

    split_by_stem = {}
    for row in split:
        split_by_stem.setdefault(row["stem"], set()).add(row["split"])
    assert all(len(values) == 1 for values in split_by_stem.values())
    assert {row["split"] for row in split} == {"train", "val", "test"}
