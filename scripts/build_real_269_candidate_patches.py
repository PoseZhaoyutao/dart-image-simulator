"""Build a REAL DART/DRACO terminal-269 candidate-patch dataset that matches the
simulated candidate-patch format exactly, so sim and real are directly comparable.

Motivation (reviewer/user critique of the first cross-domain run): the previous
real test set was a later time-slice with ~11.6 px detection-tracking candidates,
and used a different image representation. A fair sim->real / joint-training
comparison needs real patches that are:
  - from the SAME period as the simulation (terminal 2022/269),
  - cropped around a GIVEN candidate point (small, controlled offset), not an
    11 px-off tracked detection,
  - in the SAME pre-cropped 128x128 raw-DN FITS format as the sim patches.

Truth (real Didymos centroid) and the time-blocked train/val/test split are taken
from the existing cal_png_window dataset (built from DIX/DIY). Because the raw and
cal products for a stem share the same pixel grid, the cal-derived gt is valid in
the raw frame. Candidates are regenerated as gt + N(0, sigma) so the task is
"centroid on a candidate point". Per-patch robust normalization in the dataset
loader makes the raw-DN vs sim-DN scale difference non-dominant.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from adsunet.build_sim_candidate_dataset import crop_with_origin  # noqa: E402

RAW_SENTINELS = (4095.0, 32767.0, -32768.0)


def empirical_snr(patch: np.ndarray, cx: float, cy: float, r: float = 6.0) -> float:
    """Crude aperture SNR: (peak-background)/robust noise, target near (cx,cy)."""
    a = np.asarray(patch, dtype=np.float64)
    finite = np.isfinite(a)
    for s in RAW_SENTINELS:
        finite &= ~np.isclose(a, s, atol=1e-6)
    vals = a[finite]
    if vals.size == 0:
        return float("nan")
    med = float(np.median(vals))
    mad = 1.4826 * float(np.median(np.abs(vals - med))) or 1.0
    h, w = a.shape
    yy, xx = np.mgrid[:h, :w]
    near = ((xx - cx) ** 2 + (yy - cy) ** 2 <= r * r) & finite
    if not near.any():
        return 0.0
    peak = float(np.max(a[near]))
    return float((peak - med) / mad)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cal-dataset", type=Path, default=PROJECT_ROOT / "output/adsunet_cal_png_did_window")
    p.add_argument("--raw-dir", default=r"E:/Datasets/DART/data_dracoraw/terminal/2022/269")
    p.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "output" / "real_269_candidate_patches")
    p.add_argument("--crop-size", type=int, default=128)
    p.add_argument("--candidate-sigma-px", type=float, default=2.0)
    p.add_argument("--seed", type=int, default=20260609)
    args = p.parse_args()

    rng = np.random.default_rng(args.seed)
    out_dir = Path(args.out_dir)
    crop = int(args.crop_size)
    raw_dir = Path(args.raw_dir)

    import glob as _glob
    # Full time-ordered raw frame list -> temporal neighbours for prev/next channels.
    raw_list = sorted(_glob.glob(str(raw_dir / "*_raw.fits")))
    stem_to_idx = {Path(p).name.replace("_raw.fits", ""): i for i, p in enumerate(raw_list)}

    def load_raw(path: str) -> np.ndarray | None:
        try:
            with fits.open(path, memmap=False) as h:
                a = np.asarray(h[0].data, dtype=np.float32)
            return a if a.ndim == 2 else None
        except Exception:
            return None

    import pandas as pd

    all_rows: list[dict] = []
    split_counts: dict[str, int] = {}
    for split in ("train", "val", "test"):
        man = args.cal_dataset / f"{split}_manifest.csv"
        if not man.exists():
            continue
        df = pd.read_csv(man)
        (out_dir / "patches" / split).mkdir(parents=True, exist_ok=True)
        kept = 0
        for i, r in df.iterrows():
            stem = str(r["stem"])
            raw_path = raw_dir / f"{stem}_raw.fits"
            if not raw_path.exists():
                continue
            try:
                gt_x, gt_y = float(r["gt_x"]), float(r["gt_y"])
            except (TypeError, ValueError):
                continue
            if not (np.isfinite(gt_x) and np.isfinite(gt_y)):
                continue
            with fits.open(raw_path, memmap=False) as hdul:
                data = np.asarray(hdul[0].data, dtype=np.float32)
            if data.ndim != 2:
                continue
            # gt must lie inside the frame
            if not (0 <= gt_x < data.shape[1] and 0 <= gt_y < data.shape[0]):
                continue
            cand_x = gt_x + float(rng.normal(0.0, args.candidate_sigma_px))
            cand_y = gt_y + float(rng.normal(0.0, args.candidate_sigma_px))
            patch, ox, oy = crop_with_origin(data, cand_x, cand_y, crop)
            label_x, label_y = gt_x - ox, gt_y - oy
            # sanity: gt must be inside the crop
            if not (0 <= label_x < crop and 0 <= label_y < crop):
                continue
            patch_path = out_dir / "patches" / split / f"{stem}.fits"
            hdr = fits.Header()
            hdr["ORIGINX"] = float(ox)
            hdr["ORIGINY"] = float(oy)
            hdr["CROPSIZE"] = crop
            hdr["LABEL_X"] = float(label_x)
            hdr["LABEL_Y"] = float(label_y)
            hdr["CAND_X"] = float(cand_x)
            hdr["CAND_Y"] = float(cand_y)
            fits.PrimaryHDU(patch.astype(np.float32), header=hdr).writeto(patch_path, overwrite=True)

            # Temporal neighbours: adjacent raw frames cropped at the SAME origin.
            idx = stem_to_idx.get(stem)
            prev_path = next_path = str(patch_path)
            if idx is not None:
                for nbr_off, suffix, ptr in ((-1, "prev", "prev"), (1, "next", "next")):
                    j = min(max(idx + nbr_off, 0), len(raw_list) - 1)
                    nbr = load_raw(raw_list[j])
                    if nbr is not None and nbr.shape == data.shape:
                        ncrop, _, _ = crop_with_origin(nbr, cand_x, cand_y, crop)
                    else:
                        ncrop = patch
                    npath = out_dir / "patches" / split / f"{stem}_{suffix}.fits"
                    fits.PrimaryHDU(ncrop.astype(np.float32)).writeto(npath, overwrite=True)
                    if suffix == "prev":
                        prev_path = str(npath)
                    else:
                        next_path = str(npath)
            snr = empirical_snr(patch, cand_x - ox, cand_y - oy)
            row = {
                "rank": kept,
                "source_index": int(i),
                "split": split,
                "stem": stem,
                "target": "DID",
                "image_fits": str(patch_path),
                "prev_image_fits": prev_path,
                "next_image_fits": next_path,
                "template_raw_path": str(raw_path),
                "gt_x": gt_x,
                "gt_y": gt_y,
                "candidate_x": cand_x,
                "candidate_y": cand_y,
                "candidate_local_x": cand_x - ox,
                "candidate_local_y": cand_y - oy,
                "label_x": label_x,
                "label_y": label_y,
                "origin_x": float(ox),
                "origin_y": float(oy),
                "mask_radius_px": 12.0,
                "integer_center": False,
                "snr": snr,
                "candidate_err_px": float(np.hypot(cand_x - gt_x, cand_y - gt_y)),
            }
            all_rows.append(row)
            kept += 1
        split_counts[split] = kept
        print(f"[build-real] {split}: kept {kept}/{len(df)}")

    if not all_rows:
        raise RuntimeError("no real patches built")

    cols = list(all_rows[0].keys())
    for split in ("train", "val", "test", "all"):
        rows = all_rows if split == "all" else [r for r in all_rows if r["split"] == split]
        if not rows:
            continue
        name = "all_manifest.csv" if split == "all" else f"{split}_manifest.csv"
        with (out_dir / name).open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)

    import json
    cand_err = np.array([r["candidate_err_px"] for r in all_rows])
    snrs = np.array([r["snr"] for r in all_rows if np.isfinite(r["snr"])])
    summary = {
        "out_dir": str(out_dir),
        "crop_size": crop,
        "candidate_sigma_px": float(args.candidate_sigma_px),
        "split_counts": split_counts,
        "candidate_err_px_median": float(np.median(cand_err)),
        "snr_median": float(np.median(snrs)) if snrs.size else None,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[build-real] summary:", json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
