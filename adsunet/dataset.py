from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np
from astropy.io import fits
from PIL import Image


def gaussian_label(
    shape: tuple[int, int],
    x: float,
    y: float,
    sigma: float = 1.5,
) -> np.ndarray:
    """Build a normalized soft point label at subpixel center (x, y)."""
    height, width = shape
    yy, xx = np.mgrid[:height, :width].astype(np.float32)
    dist2 = (xx - float(x)) ** 2 + (yy - float(y)) ** 2
    label = np.exp(-0.5 * dist2 / float(sigma) ** 2).astype(np.float32)
    peak = float(label.max())
    if peak > 0.0:
        label /= peak
    return label


def robust_normalize(image: np.ndarray, clip: float = 6.0) -> np.ndarray:
    """Robust z-score normalization for astronomical response images."""
    arr = np.asarray(image, dtype=np.float32)
    finite = np.isfinite(arr)
    if not finite.any():
        return np.zeros_like(arr, dtype=np.float32)

    valid = arr[finite]
    median = float(np.median(valid))
    mad = float(np.median(np.abs(valid - median)))
    scale = 1.4826 * mad
    if scale <= 1.0e-6:
        lo, hi = np.percentile(valid, [1.0, 99.0])
        scale = float(hi - lo)
        median = float(lo)
    if scale <= 1.0e-6:
        return np.zeros_like(arr, dtype=np.float32)

    norm = (arr - median) / scale
    norm = np.clip(norm, -clip, clip) / clip
    norm[~finite] = 0.0
    return norm.astype(np.float32)


def _positive_unit(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image, dtype=np.float32)
    arr = np.where(np.isfinite(arr), arr, 0.0)
    arr = np.maximum(arr, 0.0)
    peak = float(arr.max())
    if peak <= 1.0e-6:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr / peak).astype(np.float32)


def build_temporal_channels(
    prev_image: np.ndarray,
    cur_image: np.ndarray,
    next_image: np.ndarray,
) -> np.ndarray:
    """Return [current, current-prev, current-next] temporal ADS channels."""
    prev_arr = np.asarray(prev_image, dtype=np.float32)
    cur_arr = np.asarray(cur_image, dtype=np.float32)
    next_arr = np.asarray(next_image, dtype=np.float32)

    current = robust_normalize(cur_arr)
    backward_diff = _positive_unit(cur_arr - prev_arr)
    forward_diff = _positive_unit(cur_arr - next_arr)
    return np.stack([current, backward_diff, forward_diff], axis=0).astype(np.float32)


def _translate_2d(image: np.ndarray, shift_x: int, shift_y: int) -> np.ndarray:
    if shift_x == 0 and shift_y == 0:
        return np.asarray(image, dtype=np.float32).copy()
    arr = np.asarray(image, dtype=np.float32)
    height, width = arr.shape
    out = np.zeros_like(arr, dtype=np.float32)

    src_x0 = max(0, -shift_x)
    src_x1 = min(width, width - shift_x)
    src_y0 = max(0, -shift_y)
    src_y1 = min(height, height - shift_y)
    if src_x1 <= src_x0 or src_y1 <= src_y0:
        return out

    dst_x0 = src_x0 + shift_x
    dst_x1 = src_x1 + shift_x
    dst_y0 = src_y0 + shift_y
    dst_y1 = src_y1 + shift_y
    out[dst_y0:dst_y1, dst_x0:dst_x1] = arr[src_y0:src_y1, src_x0:src_x1]
    return out


def _bounded_shift(
    local_x: float,
    local_y: float,
    shape: tuple[int, int],
    max_shift: int,
    label_sigma: float,
) -> tuple[int, int]:
    if max_shift <= 0:
        return 0, 0
    height, width = shape
    margin = max(2, int(np.ceil(3.0 * label_sigma)))
    raw_dx = int(np.random.randint(-max_shift, max_shift + 1))
    raw_dy = int(np.random.randint(-max_shift, max_shift + 1))
    min_dx = int(np.ceil(margin - local_x))
    max_dx = int(np.floor((width - 1 - margin) - local_x))
    min_dy = int(np.ceil(margin - local_y))
    max_dy = int(np.floor((height - 1 - margin) - local_y))
    return int(np.clip(raw_dx, min_dx, max_dx)), int(np.clip(raw_dy, min_dy, max_dy))


def resolve_path(path_text: str, manifest_path: Path, workspace_root: Path | None = None) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        return path

    candidates = []
    if workspace_root is not None:
        candidates.append(workspace_root / path)
    candidates.extend([Path.cwd() / path, manifest_path.parent / path])
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def load_detection_manifest(
    manifest_path: str | Path,
    workspace_root: str | Path | None = None,
) -> list[dict[str, Any]]:
    manifest = Path(manifest_path)
    root = Path(workspace_root) if workspace_root is not None else None
    with manifest.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    def sort_key(row: dict[str, Any]) -> tuple[int, str]:
        try:
            return int(row.get("rank", 0)), row.get("stem", "")
        except ValueError:
            return 0, row.get("stem", "")

    out = []
    for row in sorted(rows, key=sort_key):
        image_fits = row.get("image_fits") or row.get("detect_fits", "")
        if not image_fits:
            continue
        x_text = row.get("label_x") or row.get("gt_x") or row.get("x") or row.get("peak_x")
        y_text = row.get("label_y") or row.get("gt_y") or row.get("y") or row.get("peak_y")
        if x_text in (None, "") or y_text in (None, ""):
            continue
        item = dict(row)
        item["image_fits_path"] = resolve_path(image_fits, manifest, root)
        if row.get("prev_image_fits"):
            item["prev_image_fits_path"] = resolve_path(row["prev_image_fits"], manifest, root)
        if row.get("next_image_fits"):
            item["next_image_fits_path"] = resolve_path(row["next_image_fits"], manifest, root)
        item["detect_fits_path"] = item["image_fits_path"]
        item["x_float"] = float(x_text)
        item["y_float"] = float(y_text)
        if row.get("gt_x") not in (None, ""):
            item["gt_x_float"] = float(row["gt_x"])
        if row.get("gt_y") not in (None, ""):
            item["gt_y_float"] = float(row["gt_y"])
        if row.get("candidate_x") not in (None, ""):
            item["candidate_x_float"] = float(row["candidate_x"])
        if row.get("candidate_y") not in (None, ""):
            item["candidate_y_float"] = float(row["candidate_y"])
        if row.get("origin_x") not in (None, ""):
            item["origin_x_float"] = float(row["origin_x"])
        if row.get("origin_y") not in (None, ""):
            item["origin_y_float"] = float(row["origin_y"])
        out.append(item)
    return out


def read_image_2d(path: str | Path) -> np.ndarray:
    path = Path(path)
    if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff"}:
        image = Image.open(path)
        arr = np.asarray(image, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[..., :3].mean(axis=2)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2-D image, got shape {arr.shape} from {path}")
        return arr.astype(np.float32)
    data = fits.getdata(path)
    if data.ndim != 2:
        raise ValueError(f"Expected 2-D FITS image, got shape {data.shape} from {path}")
    return np.asarray(data, dtype=np.float32)


def _crop_with_origin(
    image: np.ndarray,
    center_x: float,
    center_y: float,
    crop_size: int,
) -> tuple[np.ndarray, int, int]:
    height, width = image.shape
    half = crop_size // 2
    x0 = int(round(center_x)) - half
    y0 = int(round(center_y)) - half
    x1 = x0 + crop_size
    y1 = y0 + crop_size

    src_x0 = max(0, x0)
    src_y0 = max(0, y0)
    src_x1 = min(width, x1)
    src_y1 = min(height, y1)

    crop = np.zeros((crop_size, crop_size), dtype=np.float32)
    dst_x0 = src_x0 - x0
    dst_y0 = src_y0 - y0
    crop[
        dst_y0:dst_y0 + (src_y1 - src_y0),
        dst_x0:dst_x0 + (src_x1 - src_x0),
    ] = image[src_y0:src_y1, src_x0:src_x1]
    return crop, x0, y0


class DetectionSequenceDataset:
    """Temporal FITS crop dataset for ADS-DART-UNet training and evaluation."""

    def __init__(
        self,
        manifest_path: str | Path = "output/raw_cal_point_targets_100/selected_pairs.csv",
        crop_size: int = 128,
        label_sigma: float = 1.5,
        shift_augment_px: int = 0,
        workspace_root: str | Path | None = None,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        self.crop_size = int(crop_size)
        self.label_sigma = float(label_sigma)
        self.shift_augment_px = int(shift_augment_px)
        self.workspace_root = Path(workspace_root) if workspace_root is not None else Path.cwd()
        self.rows = load_detection_manifest(self.manifest_path, self.workspace_root)
        if not self.rows:
            raise ValueError(f"No usable detection rows found in {self.manifest_path}")

    def __len__(self) -> int:
        return len(self.rows)

    def _neighbor_index(self, index: int, offset: int) -> int:
        return min(max(index + offset, 0), len(self.rows) - 1)

    def _load_image(self, index: int) -> np.ndarray:
        return read_image_2d(Path(self.rows[index]["detect_fits_path"]))

    def _load_precropped_image(
        self,
        row: dict[str, Any],
        key: str,
        cache: dict[Path, np.ndarray] | None = None,
    ) -> np.ndarray:
        path = row.get(key)
        if path is None:
            path = row["image_fits_path"]
        resolved = Path(path)
        if cache is None:
            return read_image_2d(resolved)
        if resolved not in cache:
            cache[resolved] = read_image_2d(resolved)
        return cache[resolved]

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        if "origin_x_float" in row and "origin_y_float" in row:
            image_cache: dict[Path, np.ndarray] = {}
            prev_img = self._load_precropped_image(row, "prev_image_fits_path", image_cache)
            cur_img = self._load_precropped_image(row, "image_fits_path", image_cache)
            next_img = self._load_precropped_image(row, "next_image_fits_path", image_cache)
            origin_x = float(row["origin_x_float"])
            origin_y = float(row["origin_y_float"])
            local_x = float(row["x_float"])
            local_y = float(row["y_float"])
            global_x = float(row.get("gt_x_float", origin_x + local_x))
            global_y = float(row.get("gt_y_float", origin_y + local_y))
            candidate_x = float(row.get("candidate_x_float", global_x))
            candidate_y = float(row.get("candidate_y_float", global_y))
            shift_x, shift_y = _bounded_shift(
                local_x,
                local_y,
                cur_img.shape,
                self.shift_augment_px,
                self.label_sigma,
            )
            if shift_x or shift_y:
                if prev_img is cur_img and cur_img is next_img:
                    cur_img = _translate_2d(cur_img, shift_x, shift_y)
                    prev_img = cur_img
                    next_img = cur_img
                else:
                    prev_img = _translate_2d(prev_img, shift_x, shift_y)
                    cur_img = _translate_2d(cur_img, shift_x, shift_y)
                    next_img = _translate_2d(next_img, shift_x, shift_y)
                local_x += shift_x
                local_y += shift_y
                origin_x -= shift_x
                origin_y -= shift_y
            image = build_temporal_channels(prev_img, cur_img, next_img)
            label = gaussian_label(
                cur_img.shape,
                local_x,
                local_y,
                sigma=self.label_sigma,
            )[None, :, :]
            return {
                "image": image.astype(np.float32),
                "label": label.astype(np.float32),
                "meta": {
                    "rank": int(float(row.get("rank", index + 1))),
                    "stem": row.get("stem", ""),
                    "split": row.get("split", ""),
                    "global_x": global_x,
                    "global_y": global_y,
                    "candidate_x": candidate_x,
                    "candidate_y": candidate_y,
                    "origin_x": origin_x,
                    "origin_y": origin_y,
                    "local_x": float(local_x),
                    "local_y": float(local_y),
                    "pixscale_arcsec": float(row.get("pixscale_arcsec", 1.02) or 1.02),
                    "fits_path": str(row["image_fits_path"]),
                },
            }

        prev_img = self._load_image(self._neighbor_index(index, -1))
        cur_img = self._load_image(index)
        next_img = self._load_image(self._neighbor_index(index, 1))

        global_x = float(row["x_float"])
        global_y = float(row["y_float"])
        prev_crop, origin_x, origin_y = _crop_with_origin(
            prev_img, global_x, global_y, self.crop_size
        )
        cur_crop, _, _ = _crop_with_origin(cur_img, global_x, global_y, self.crop_size)
        next_crop, _, _ = _crop_with_origin(next_img, global_x, global_y, self.crop_size)

        local_x = global_x - origin_x
        local_y = global_y - origin_y
        image = build_temporal_channels(prev_crop, cur_crop, next_crop)
        label = gaussian_label(
            (self.crop_size, self.crop_size),
            local_x,
            local_y,
            sigma=self.label_sigma,
        )[None, :, :]

        return {
            "image": image.astype(np.float32),
            "label": label.astype(np.float32),
            "meta": {
                "rank": int(float(row.get("rank", index + 1))),
                "stem": row.get("stem", ""),
                "global_x": global_x,
                "global_y": global_y,
                "origin_x": float(origin_x),
                "origin_y": float(origin_y),
                "local_x": float(local_x),
                "local_y": float(local_y),
                "fits_path": str(row["detect_fits_path"]),
            },
        }
