import math

import numpy as np
from astropy.io import fits

from adsunet.dart_raw_simulator import (
    SimulationConfig,
    TargetTruth,
    build_simulated_header,
    normalize_visible_targets,
    render_integrated_gaussian,
    simulate_frame,
)


def test_integrated_gaussian_preserves_flux_and_subpixel_centroid():
    image = render_integrated_gaussian(
        shape=(64, 64),
        x=30.35,
        y=20.72,
        total_electrons=1200.0,
        sigma_px=1.15,
    )
    yy, xx = np.mgrid[:64, :64]
    total = float(image.sum())

    assert math.isclose(total, 1200.0, rel_tol=1.0e-6)
    assert abs(float((image * xx).sum() / total) - 30.35) < 1.0e-5
    assert abs(float((image * yy).sum() / total) - 20.72) < 1.0e-5


def test_build_simulated_header_keeps_dart_keys_and_exact_float_labels():
    header = fits.Header()
    header["EXPTIME"] = 0.004985619
    header["GAIN"] = "1X"
    header["WINDOWX"] = 8
    header["WINDOWY"] = 10
    header["WINDOWW"] = 32
    header["WINDOWH"] = 32
    header["DID_X"] = 20
    header["DID_Y"] = 22
    header["DIM_X"] = 24
    header["DIM_Y"] = 18
    truths = [
        TargetTruth(
            name="DID",
            x=20.0,
            y=22.0,
            integer_center=True,
            range_km=65000.0,
            apparent_mag=14.2,
            signal_electrons=300.0,
            snr=18.0,
            candidate_x=20.6,
            candidate_y=21.5,
        ),
        TargetTruth(
            name="DIM",
            x=24.375,
            y=18.625,
            integer_center=False,
            range_km=65000.0,
            apparent_mag=16.4,
            signal_electrons=80.0,
            snr=7.0,
            candidate_x=23.8,
            candidate_y=19.3,
        ),
    ]

    simulated = build_simulated_header(header, truths, SimulationConfig(seed=5), frame_index=3)

    assert simulated["SIMULATE"] is True
    assert simulated["GAIN"] == "1X"
    assert simulated["EXPTIME"] == 0.004985619
    assert simulated["DID_X"] == 20
    assert simulated["DID_Y"] == 22
    assert simulated["DIM_X"] == 24
    assert simulated["DIM_Y"] == 19
    assert simulated["DID_XF"] == 20.0
    assert simulated["DID_YF"] == 22.0
    assert simulated["DIM_XF"] == 24.375
    assert simulated["DIM_YF"] == 18.625
    assert simulated["DID_INT"] is True
    assert simulated["DIM_INT"] is False


def test_simulate_frame_keeps_window_sentinel_and_one_manifest_row_per_target():
    header = fits.Header()
    header["NAXIS1"] = 64
    header["NAXIS2"] = 64
    header["EXPTIME"] = 0.01
    header["GAIN"] = "1X"
    header["MISPXVAL"] = -32768
    header["PXOUTWIN"] = 32767
    header["WINDOWX"] = 8
    header["WINDOWY"] = 8
    header["WINDOWW"] = 48
    header["WINDOWH"] = 48
    header["PHDIST"] = 1.05
    header["PSCRNG"] = 30000.0
    header["SSCRNG"] = 30000.5
    header["PSPHASE"] = 60.0
    header["DID_X"] = 28
    header["DID_Y"] = 30
    header["DIM_X"] = 36
    header["DIM_Y"] = 32
    template = np.full((64, 64), 32767.0, dtype=np.float32)
    template[8:56, 8:56] = 0.0
    cfg = SimulationConfig(
        seed=123,
        background_star_count=6,
        read_noise_e=0.0,
        sky_background_e_per_pix_s=0.0,
        dark_current_e_per_pix_s=0.0,
        target_integer_fraction=1.0,
    )

    frame = simulate_frame(template, header, cfg, frame_index=0)

    assert frame.image.shape == (64, 64)
    assert float(frame.image[0, 0]) == 32767.0
    assert np.isfinite(frame.image[8:56, 8:56]).all()
    assert {row["target"] for row in frame.label_rows} == {"DID", "DIM"}
    assert all(float(row["gt_x"]).is_integer() for row in frame.label_rows)
    assert all(float(row["gt_y"]).is_integer() for row in frame.label_rows)
    assert frame.header["DID_XF"] == float(frame.header["DID_X"])
    assert frame.header["DIM_XF"] == float(frame.header["DIM_X"])


def test_simulate_frame_can_hide_dimorphos_for_did_only_benchmark():
    header = fits.Header()
    header["NAXIS1"] = 64
    header["NAXIS2"] = 64
    header["EXPTIME"] = 0.01
    header["GAIN"] = "1X"
    header["MISPXVAL"] = -32768
    header["PXOUTWIN"] = 32767
    header["WINDOWX"] = 8
    header["WINDOWY"] = 8
    header["WINDOWW"] = 48
    header["WINDOWH"] = 48
    header["PHDIST"] = 1.05
    header["PSCRNG"] = 30000.0
    header["SSCRNG"] = 30000.5
    header["PSPHASE"] = 60.0
    header["DID_X"] = 28
    header["DID_Y"] = 30
    header["DIM_X"] = 36
    header["DIM_Y"] = 32
    template = np.full((64, 64), 32767.0, dtype=np.float32)
    template[8:56, 8:56] = 0.0
    cfg = SimulationConfig(
        seed=123,
        visible_targets=("DID",),
        background_star_count=0,
        read_noise_e=0.0,
        sky_background_e_per_pix_s=0.0,
        dark_current_e_per_pix_s=0.0,
        target_integer_fraction=1.0,
    )

    frame = simulate_frame(template, header, cfg, frame_index=0)

    assert [truth.name for truth in frame.truths] == ["DID"]
    assert {row["target"] for row in frame.label_rows} == {"DID"}
    assert frame.header["SIMTARGS"] == "DID"
    assert "DID_XF" in frame.header
    assert "DIM_XF" not in frame.header


def test_normalize_visible_targets_rejects_unknown_targets():
    assert normalize_visible_targets("did,dim,did") == ("DID", "DIM")
    try:
        normalize_visible_targets("did,moon")
    except ValueError as exc:
        assert "MOON" in str(exc)
    else:
        raise AssertionError("Expected unknown target to be rejected")
