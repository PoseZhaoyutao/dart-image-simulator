# ADSUNet Raw Patch Centroid Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Train and evaluate an ADSUNet-inspired network on noisy DART/DRACO raw star-field patches, using GT heatmaps for supervision and strict time-block train/val/test separation.

**Architecture:** Add a raw-patch data builder that scans terminal raw/cal pairs, joins `gt_x/gt_y` from `dart_e2e` metrics, generates candidate boxes from a traditional dynamic-range detector, and saves raw-derived FITS patches plus split manifests. Reuse `ADSUNetLite` for two roles: direct target heatmap prediction inside a noisy raw patch, and precision centroid extraction after a candidate box is provided. Evaluation compares network centroids against PSF, local IWC, threshold, moment, and quadratic/peak baselines on the same test patches.

**Tech Stack:** Python 3.11 conda environment `dart-adsunet`, PyTorch CUDA, Astropy, SciPy, NumPy, Pandas, Matplotlib, pytest.

---

## File Structure

- Create `adsunet/raw_preprocess.py`: raw FITS loading, simple raw calibration wrapper, noisy raw-channel selection, candidate detection, patch extraction.
- Create `adsunet/build_raw_patch_dataset.py`: scan E-drive terminal DART data, join GT, create time-block splits with gaps, save patch FITS and manifests.
- Modify `adsunet/dataset.py`: support `image_fits`, `prev_image_fits`, `next_image_fits`, `label_x/label_y`, and candidate center separate from label center.
- Modify `adsunet/train.py`: accept explicit split manifest, avoid random splitting when split manifests exist.
- Create `adsunet/evaluate_raw_centroid.py`: test-only evaluation for network and traditional centroid baselines on identical candidate boxes.
- Create `adsunet/compare_raw_centroid_results.py`: produce comparison CSV and Nature-style figure.
- Add tests:
  - `tests/test_adsunet_raw_patch_dataset.py`
  - `tests/test_adsunet_raw_centroid_eval.py`

## Chunk 1: Data Isolation and Manifests

- [ ] Write tests for split audit: no stem overlap and minimum time/rank gap between splits.
- [ ] Implement deterministic time-block split with gap frames.
- [ ] Implement manifest schema with `split`, `stem`, `raw_path`, `cal_path`, `image_fits`, `prev_image_fits`, `next_image_fits`, `gt_x`, `gt_y`, `candidate_x`, `candidate_y`, `origin_x`, `origin_y`, `label_x`, `label_y`, `pixscale_arcsec`, `stage`, `range_km`, `snr`, `candidate_err_px`.
- [ ] Save `split_audit.json` with counts, ranges, overlap checks, and gap checks.

## Chunk 2: Raw Patch Data Builder

- [ ] Reuse `simple_raw_to_detection` for bias/dark/flat/bad-pixel corrected noisy images.
- [ ] Use `masked_dn` or `denoised_dn` as the raw star-field input, not `point_response`.
- [ ] Use the dynamic-range detector only to define candidate boxes and baselines.
- [ ] Write patch FITS under `output/adsunet_raw_patch/raw_patches/`.
- [ ] Save a small contact sheet for QA, not all PNGs.

## Chunk 3: Dataset and Training

- [ ] Extend dataset loading so training labels come from GT coordinates.
- [ ] Keep candidate coordinates available only for crop origins and metadata.
- [ ] Ensure training code reads only the requested manifest.
- [ ] Run unit tests before training.

## Chunk 4: Candidate-Box Centroid Evaluation

- [ ] Implement baselines on each test patch:
  - `network_local_iwc`
  - `network_weighted`
  - `psf_current`
  - `raw_iwc`
  - `raw_threshold_centroid`
  - `raw_moment`
  - `raw_quadratic_peak`
- [ ] Compute pixel, arcsec, and microradian errors from `gt_x/gt_y`.
- [ ] Report by SNR/range bins for robustness.
- [ ] Save per-frame errors, summary CSV, and comparison figure.

## Acceptance Criteria

- `pytest -p no:cacheprovider --basetemp .tmp/pytest_adsunet tests/test_adsunet_*.py -q` passes in `dart-adsunet`.
- `python -m adsunet.build_raw_patch_dataset --max-samples ...` writes `train_manifest.csv`, `val_manifest.csv`, `test_manifest.csv`, and `split_audit.json` with zero overlap.
- `python -m adsunet.train --manifest train_manifest.csv --val-manifest val_manifest.csv ...` writes a checkpoint without reading test data.
- `python -m adsunet.evaluate_raw_centroid --manifest test_manifest.csv ...` writes test-only metrics and a comparison figure.
- Final answer states that the network has two roles: direct heatmap detection inside raw patches and precise centroid extraction after candidate-box detection.
