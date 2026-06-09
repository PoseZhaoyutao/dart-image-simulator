# ADS-DART-UNet Implementation Plan

> **For agentic workers:** REQUIRED: Use superpowers:subagent-driven-development (if subagents available) or superpowers:executing-plans to implement this plan. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add an ADSUNet-inspired temporal deep-learning branch for DART/DRACO point-target detection without disturbing the existing traditional PSF pipeline.

**Architecture:** Keep the current raw-to-detect products as the input layer. Add a separate `adsunet/` package that builds temporal accumulation-difference samples, generates Gaussian soft labels from available reference coordinates, trains a lightweight Siamese/U-Net model, and evaluates pixel/angular error against the same metrics used by the traditional detector.

**Tech Stack:** Python 3.11 conda environment `dart-adsunet`, PyTorch CUDA wheel, NumPy/SciPy/Astropy/Matplotlib/Pandas, pytest for non-GPU unit tests.

---

## File Structure

- Create `adsunet/__init__.py`: package marker.
- Create `adsunet/dataset.py`: selected-pair loading, temporal neighbor lookup, normalization, Gaussian soft-label generation.
- Create `adsunet/model.py`: compact ADS-DART-UNet model with current-frame and temporal-difference branches.
- Create `adsunet/losses.py`: BCE + Dice + optional centroid loss.
- Create `adsunet/train.py`: CLI for training and checkpoint export.
- Create `adsunet/evaluate.py`: CLI for probability-map thresholding, centroid extraction, pixel/angular metrics.
- Create `tests/test_adsunet_dataset.py`: tests for label generation and temporal sample shape.
- Create `tests/test_adsunet_model.py`: tests for forward shape when PyTorch is installed.
- Write outputs under `output/adsunet/`.

## Task 1: Environment

- [ ] Create conda environment `dart-adsunet` with Python 3.11 and pip.
- [ ] Install PyTorch CUDA wheel using the official PyTorch cu128 index.
- [ ] Install project science dependencies into that environment.
- [ ] Verify `torch.cuda.is_available()` and write the result to `output/adsunet/env_check.txt`.

## Task 2: Dataset and Soft Labels

- [ ] Write failing tests for Gaussian label peak, shape, and value range.
- [ ] Implement label generation with subpixel center support.
- [ ] Write failing tests for temporal sample channel count.
- [ ] Implement selected-pair loading and neighbor lookup from `selected_pairs.csv`.
- [ ] Verify tests pass.

## Task 3: Model

- [ ] Write failing forward-shape test for `ADSUNetLite(in_channels=3)`.
- [ ] Implement compact encoder-decoder with skip connections and sigmoid/logit output.
- [ ] Verify forward pass on CPU and CUDA if available.

## Task 4: Training and Evaluation

- [ ] Implement training CLI with small smoke mode.
- [ ] Implement evaluation CLI that saves per-frame errors and summary CSV.
- [ ] Run a short smoke training on the 100-frame point-target set.
- [ ] Compare ADS-DART-UNet against `raw_psf_current` in `output/raw_cal_point_accuracy/method_summary.csv`.

## Acceptance Criteria

- `pytest tests/test_adsunet_dataset.py tests/test_adsunet_model.py -q` passes in the new environment.
- `python -m adsunet.train --epochs 1 --smoke` writes a checkpoint.
- `python -m adsunet.evaluate` writes `output/adsunet/evaluation_summary.csv`.
- Final report states whether ADS-DART-UNet improves over the current PSF baseline: median `0.363 px`, RMSE `0.421 px`, p95 `0.758 px`.
