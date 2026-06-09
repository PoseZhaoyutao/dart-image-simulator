from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import ndimage as ndi

from .evaluate_raw_centroid import (
    _quadratic_peak,
    _threshold_centroid,
    _weighted_centroid,
    centroid_baselines,
)
from .raw_preprocess import local_background_response


@dataclass
class TrackState:
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    missing: int = 0

    def predict(self) -> tuple[float, float]:
        return self.x + self.vx, self.y + self.vy


def robust_stats(image: np.ndarray) -> tuple[float, float]:
    arr = np.asarray(image, dtype=np.float64)
    finite = np.isfinite(arr)
    if not finite.any():
        return 0.0, 1.0
    valid = arr[finite]
    med = float(np.median(valid))
    mad = float(np.median(np.abs(valid - med)))
    sigma = max(1.4826 * mad, 1.0e-6)
    return med, sigma


def detect_candidates(
    image: np.ndarray,
    max_candidates: int = 8,
    threshold_sigma: float = 4.5,
    min_distance: int = 7,
) -> list[dict[str, float]]:
    response = local_background_response(image)
    med, sigma = robust_stats(response)
    threshold = med + threshold_sigma * sigma
    if not np.isfinite(threshold) or threshold <= 0.0:
        threshold = float(np.percentile(response, 99.5))
    peaks = response == ndi.maximum_filter(response, size=max(3, int(min_distance)), mode="nearest")
    mask = peaks & (response >= threshold)
    ys, xs = np.nonzero(mask)
    candidates: list[dict[str, float]] = []
    for x, y in zip(xs, ys):
        score = float(response[y, x])
        candidates.append({"x": float(x), "y": float(y), "score": score, "threshold": float(threshold)})
    if not candidates:
        y, x = np.unravel_index(int(np.argmax(response)), response.shape)
        candidates.append({
            "x": float(x),
            "y": float(y),
            "score": float(response[y, x]),
            "threshold": float(threshold),
        })
    candidates.sort(key=lambda item: item["score"], reverse=True)
    return candidates[: int(max_candidates)]


def _peak_near_prior_from_response(
    response: np.ndarray,
    prior_x: float,
    prior_y: float,
    search_radius: float,
    score_key: str = "score",
) -> dict[str, float]:
    work_response = np.asarray(response, dtype=np.float32)
    height, width = work_response.shape
    radius = max(1, int(round(search_radius)))
    x0 = max(0, int(round(prior_x)) - radius)
    y0 = max(0, int(round(prior_y)) - radius)
    x1 = min(width, int(round(prior_x)) + radius + 1)
    y1 = min(height, int(round(prior_y)) + radius + 1)
    if x0 >= x1 or y0 >= y1:
        return {
            "x": float(np.clip(prior_x, 0, width - 1)),
            "y": float(np.clip(prior_y, 0, height - 1)),
            score_key: float("nan"),
            "threshold": float("nan"),
            "prior_dx": 0.0,
            "prior_dy": 0.0,
        }
    yy, xx = np.mgrid[y0:y1, x0:x1]
    roi = work_response[y0:y1, x0:x1].astype(np.float64)
    circular = np.hypot(xx - float(prior_x), yy - float(prior_y)) <= float(search_radius)
    work = np.where(circular, roi, -np.inf)
    if not np.isfinite(work).any():
        work = roi
    local_y, local_x = np.unravel_index(int(np.nanargmax(work)), work.shape)
    x = float(x0 + local_x)
    y = float(y0 + local_y)
    score = float(work_response[int(round(y)), int(round(x))])
    if not np.isfinite(score) or score <= 0.0:
        x = float(np.clip(prior_x, 0, width - 1))
        y = float(np.clip(prior_y, 0, height - 1))
        score = 0.0
    return {
        "x": x,
        "y": y,
        score_key: score,
        "threshold": float("nan"),
        "prior_dx": x - float(prior_x),
        "prior_dy": y - float(prior_y),
    }


def detect_candidate_near_prior(
    image: np.ndarray,
    prior_x: float,
    prior_y: float,
    search_radius: float = 24.0,
) -> dict[str, float]:
    response = local_background_response(image)
    return _peak_near_prior_from_response(response, prior_x, prior_y, search_radius, score_key="score")


def temporal_difference_response(
    previous_image: np.ndarray,
    current_image: np.ndarray,
    next_image: np.ndarray,
) -> np.ndarray:
    prev = local_background_response(previous_image)
    cur = local_background_response(current_image)
    nxt = local_background_response(next_image)
    if prev.shape != cur.shape or nxt.shape != cur.shape:
        raise ValueError(
            f"Multiframe inputs must share shape; got prev={prev.shape}, current={cur.shape}, next={nxt.shape}"
        )
    static_estimate = np.median(np.stack([prev, nxt], axis=0), axis=0)
    return np.clip(cur - static_estimate, 0.0, None).astype(np.float32)


def detect_multiframe_candidate_near_prior(
    previous_image: np.ndarray,
    current_image: np.ndarray,
    next_image: np.ndarray,
    prior_x: float,
    prior_y: float,
    search_radius: float = 24.0,
) -> dict[str, float]:
    response = temporal_difference_response(previous_image, current_image, next_image)
    candidate = _peak_near_prior_from_response(
        response,
        prior_x,
        prior_y,
        search_radius,
        score_key="temporal_score",
    )
    x = int(round(np.clip(candidate["x"], 0, response.shape[1] - 1)))
    y = int(round(np.clip(candidate["y"], 0, response.shape[0] - 1)))
    current_response = local_background_response(current_image)
    candidate["score"] = float(current_response[y, x])
    return candidate


def select_candidate_for_track(
    candidates: list[dict[str, float]],
    state: TrackState | None,
    gate_radius: float = 32.0,
) -> tuple[dict[str, float], bool]:
    if not candidates:
        raise ValueError("No candidates to select from")
    if state is None:
        return max(candidates, key=lambda item: item["score"]), False
    pred_x, pred_y = state.predict()
    ranked = []
    for candidate in candidates:
        dist = float(np.hypot(candidate["x"] - pred_x, candidate["y"] - pred_y))
        ranked.append((dist, -candidate["score"], candidate))
    ranked.sort(key=lambda item: (item[0] > gate_radius, item[0], item[1]))
    selected = ranked[0][2]
    return selected, bool(ranked[0][0] <= gate_radius)


def update_track_state(
    state: TrackState | None,
    measurement: dict[str, float],
    matched: bool,
    alpha: float = 0.65,
    beta: float = 0.35,
) -> TrackState:
    meas_x = float(measurement["x"])
    meas_y = float(measurement["y"])
    if state is None:
        return TrackState(x=meas_x, y=meas_y)
    pred_x, pred_y = state.predict()
    residual_x = meas_x - pred_x
    residual_y = meas_y - pred_y
    if matched:
        return TrackState(
            x=pred_x + alpha * residual_x,
            y=pred_y + alpha * residual_y,
            vx=state.vx + beta * residual_x,
            vy=state.vy + beta * residual_y,
            missing=0,
        )
    return TrackState(
        x=meas_x,
        y=meas_y,
        vx=0.5 * state.vx,
        vy=0.5 * state.vy,
        missing=state.missing + 1,
    )


def crop_local(
    image: np.ndarray,
    center_x: float,
    center_y: float,
    window: int,
) -> tuple[np.ndarray, int, int]:
    arr = np.asarray(image, dtype=np.float32)
    height, width = arr.shape
    half = int(window) // 2
    x0 = int(round(center_x)) - half
    y0 = int(round(center_y)) - half
    x1 = x0 + int(window)
    y1 = y0 + int(window)
    src_x0 = max(0, x0)
    src_y0 = max(0, y0)
    src_x1 = min(width, x1)
    src_y1 = min(height, y1)
    crop = np.zeros((int(window), int(window)), dtype=np.float32)
    dst_x0 = src_x0 - x0
    dst_y0 = src_y0 - y0
    crop[dst_y0:dst_y0 + (src_y1 - src_y0), dst_x0:dst_x0 + (src_x1 - src_x0)] = arr[
        src_y0:src_y1,
        src_x0:src_x1,
    ]
    return crop, x0, y0


def local_centroid_methods(
    image: np.ndarray,
    center_x: float,
    center_y: float,
    window: int = 17,
) -> dict[str, tuple[float, float]]:
    crop, origin_x, origin_y = crop_local(image, center_x, center_y, window)
    baselines = centroid_baselines(crop)
    out = {
        "detection_peak": (float(center_x), float(center_y)),
    }
    name_map = {
        "raw_iwc": "centroid_iwc",
        "raw_threshold_centroid": "centroid_threshold",
        "raw_moment": "centroid_moment",
        "raw_quadratic_peak": "centroid_quadratic_peak",
        "psf_current": "centroid_psf_like",
    }
    for old_name, new_name in name_map.items():
        local_x, local_y = baselines[old_name]
        out[new_name] = (origin_x + float(local_x), origin_y + float(local_y))
    response = local_background_response(crop)
    out["centroid_response_iwc"] = tuple(
        origin + coord for origin, coord in zip(
            (origin_x, origin_y),
            _weighted_centroid(np.clip(response - np.median(response), 0.0, None)),
        )
    )
    out["centroid_threshold_local"] = tuple(
        origin + coord for origin, coord in zip((origin_x, origin_y), _threshold_centroid(crop))
    )
    out["centroid_quadratic_local"] = tuple(
        origin + coord for origin, coord in zip((origin_x, origin_y), _quadratic_peak(crop))
    )
    return out


def candidate_rows_for_frame(
    stem: str,
    rank: int,
    candidates: list[dict[str, float]],
    selected: dict[str, float],
    matched: bool,
) -> list[dict[str, Any]]:
    rows = []
    for idx, candidate in enumerate(candidates, start=1):
        rows.append({
            "rank": int(rank),
            "stem": stem,
            "candidate_rank": idx,
            "x": float(candidate["x"]),
            "y": float(candidate["y"]),
            "score": float(candidate["score"]),
            "threshold": float(candidate.get("threshold", float("nan"))),
            "selected": bool(candidate is selected),
            "track_matched": bool(matched) if candidate is selected else False,
        })
    return rows
