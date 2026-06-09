import inspect

import numpy as np

from adsunet.raw_centroid_benchmark import (
    build_candidate_mask,
    constrained_iterative_psf_centroid,
    estimate_detection_snr,
    gaussian_psf_centroid,
    multiframe_gaussian_psf_centroid,
    probability_centroid,
    reference_psf_centroid,
    traditional_centroids_for_detection,
)


def _synthetic_gaussian(shape=(31, 31), x=14.35, y=16.7, sigma=1.35, amp=120.0, bg=3.0):
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    image = bg + amp * np.exp(-0.5 * (((xx - x) / sigma) ** 2 + ((yy - y) / sigma) ** 2))
    return image.astype(np.float32)


def test_gaussian_psf_centroid_recovers_subpixel_center():
    image = _synthetic_gaussian(x=14.35, y=16.7)

    x, y = gaussian_psf_centroid(image)

    assert abs(x - 14.35) < 0.08
    assert abs(y - 16.7) < 0.08


def test_gaussian_psf_centroid_is_stable_inside_large_detection_mask():
    image = _synthetic_gaussian(x=13.8, y=17.2, sigma=1.25, amp=80.0, bg=8.0)
    image[7, 25] += 32.0
    image[24, 8] += 28.0
    mask = np.zeros_like(image, dtype=bool)
    mask[4:28, 3:29] = True

    x, y = gaussian_psf_centroid(image, mask=mask)

    assert abs(x - 13.8) < 0.12
    assert abs(y - 17.2) < 0.12


def test_reference_psf_centroid_uses_detected_core_not_header_shift():
    image = _synthetic_gaussian(x=12.4, y=18.6, sigma=1.2, amp=90.0, bg=6.0)
    large_mask = np.zeros_like(image, dtype=bool)
    large_mask[3:28, 3:28] = True
    header_like_center = (21.0, 10.0)

    x, y = reference_psf_centroid(
        image,
        large_mask,
        header_like_center=header_like_center,
        reference_radius_px=5.0,
    )

    assert abs(x - 12.4) < 0.08
    assert abs(y - 18.6) < 0.08


def test_estimate_detection_snr_uses_masked_signal_and_background_noise():
    rng = np.random.default_rng(7)
    image = _synthetic_gaussian(x=15.0, y=15.0, sigma=1.3, amp=48.0, bg=12.0)
    image = image + rng.normal(0.0, 3.0, size=image.shape)
    mask = np.ones_like(image, dtype=bool)

    snr = estimate_detection_snr(image, mask)

    assert 8.0 < snr < 30.0


def test_traditional_centroid_entrypoint_has_no_truth_inputs():
    signature = inspect.signature(traditional_centroids_for_detection)
    forbidden = {"gt_x", "gt_y", "truth", "truth_xy", "truth_local_xy", "header_like_center"}

    assert forbidden.isdisjoint(signature.parameters)


def test_traditional_centroids_run_from_detection_mask_only():
    image = _synthetic_gaussian(x=17.4, y=13.7, sigma=1.15, amp=70.0, bg=4.0)

    centroids = traditional_centroids_for_detection(
        image,
        detected_center=(16.0, 15.0),
        mask_radius_px=10.0,
    )

    assert {
        "mask_center",
        "masked_iwc",
        "masked_threshold",
        "masked_quadratic",
        "single_gaussian_psf",
        "constrained_iterative_psf",
    } <= set(centroids)
    assert centroids["mask_center"] == (16.0, 15.0)
    assert abs(centroids["masked_threshold"][0] - 17.4) < 0.2
    assert abs(centroids["masked_threshold"][1] - 13.7) < 0.2


def test_constrained_iterative_psf_uses_candidate_prior_inside_large_mask():
    primary = _synthetic_gaussian(shape=(41, 41), x=18.35, y=19.7, sigma=1.18, amp=75.0, bg=5.0)
    distractor = _synthetic_gaussian(shape=(41, 41), x=29.1, y=14.2, sigma=1.05, amp=120.0, bg=0.0)
    image = primary + distractor
    detected_center = (17.2, 20.5)
    large_mask = build_candidate_mask(image.shape, detected_center, radius_px=15.0)

    x, y = constrained_iterative_psf_centroid(
        image,
        detected_center=detected_center,
        large_mask=large_mask,
        search_radius_px=7.0,
        fit_radius_px=4.5,
    )

    assert abs(x - 18.35) < 0.12
    assert abs(y - 19.7) < 0.12


def test_constrained_iterative_psf_ignores_raw_bad_pixel_sentinel():
    image = _synthetic_gaussian(shape=(41, 41), x=20.4, y=18.6, sigma=1.2, amp=85.0, bg=4.0)
    image[17, 23] = 4095.0
    detected_center = (21.2, 19.1)
    large_mask = build_candidate_mask(image.shape, detected_center, radius_px=12.0)

    x, y = constrained_iterative_psf_centroid(
        image,
        detected_center=detected_center,
        large_mask=large_mask,
        search_radius_px=5.0,
        fit_radius_px=4.5,
    )

    assert abs(x - 20.4) < 0.12
    assert abs(y - 18.6) < 0.12


def test_probability_centroid_respects_detection_mask():
    prob = np.zeros((21, 21), dtype=np.float32)
    prob[4, 4] = 1.0
    prob[13, 15] = 0.6
    mask = np.zeros_like(prob, dtype=bool)
    mask[9:18, 11:19] = True

    x, y = probability_centroid(prob, mask=mask, mode="peak")

    assert (x, y) == (15.0, 13.0)


def test_multiframe_gaussian_psf_centroid_uses_multiple_noisy_frames():
    rng = np.random.default_rng(123)
    truth = (15.2, 14.6)
    frames = []
    for noise in (3.0, 2.5, 3.5):
        frame = _synthetic_gaussian(x=truth[0], y=truth[1], amp=55.0, bg=5.0)
        frame = frame + rng.normal(0.0, noise, size=frame.shape)
        frames.append(frame.astype(np.float32))

    x, y = multiframe_gaussian_psf_centroid(frames)

    assert abs(x - truth[0]) < 0.2
    assert abs(y - truth[1]) < 0.2
