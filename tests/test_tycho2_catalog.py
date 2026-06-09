import numpy as np
from astropy.io import fits

from adsunet.tycho2_catalog import (
    Tycho2Catalog,
    johnson_v_from_tycho,
    parse_tycho2_line,
    project_icrs_to_detector,
    query_tycho2_in_dart_fov,
)


SAMPLE_LINE = (
    "0001 00013 1| |  1.12558209|  2.26739400|   27.7|   -0.5|  9| 12|"
    " 1.2| 1.2|1990.76|1989.25| 8|1.0|0.8|1.0|0.7|10.488|0.038|"
    " 8.670|0.015|999|T|         |  1.12551889|  2.26739556|1.81|1.52|"
    "  9.3| 12.7| |-0.2"
)


def test_parse_tycho2_line_and_johnson_v_conversion():
    row = parse_tycho2_line(SAMPLE_LINE)

    assert row["tyc1"] == 1
    assert row["tyc2"] == 13
    assert row["tyc3"] == 1
    assert abs(float(row["ra_deg"]) - 1.12558209) < 1.0e-8
    assert abs(float(row["dec_deg"]) - 2.26739400) < 1.0e-8
    assert abs(float(row["pm_ra_masyr"]) - 27.7) < 1.0e-6
    assert abs(float(row["pm_dec_masyr"]) + 0.5) < 1.0e-6
    assert abs(float(row["bt_mag"]) - 10.488) < 1.0e-6
    assert abs(float(row["vt_mag"]) - 8.670) < 1.0e-6
    assert abs(johnson_v_from_tycho(10.488, 8.670) - 8.50638) < 1.0e-5


def test_project_icrs_to_detector_maps_boresight_to_detector_center():
    header = fits.Header()
    header["NAXIS1"] = 64
    header["NAXIS2"] = 64
    header["BORERA"] = 120.0
    header["BOREDEC"] = -10.0
    header["PXMRAD"] = 4.95

    x, y = project_icrs_to_detector(
        np.asarray([120.0]),
        np.asarray([-10.0]),
        header,
        (64, 64),
    )

    assert abs(float(x[0]) - 31.5) < 1.0e-6
    assert abs(float(y[0]) - 31.5) < 1.0e-6


def test_query_tycho2_in_dart_fov_returns_only_visible_stars():
    header = fits.Header()
    header["NAXIS1"] = 64
    header["NAXIS2"] = 64
    header["BORERA"] = 120.0
    header["BOREDEC"] = -10.0
    header["PXMRAD"] = 4.95
    header["WINDOWX"] = 0
    header["WINDOWY"] = 0
    header["WINDOWW"] = 64
    header["WINDOWH"] = 64
    header["DATE"] = "2022-09-26T20:18:15"
    catalog = Tycho2Catalog(
        tyc1=np.asarray([1, 2], dtype=np.int32),
        tyc2=np.asarray([10, 20], dtype=np.int32),
        tyc3=np.asarray([1, 1], dtype=np.int16),
        ra_deg=np.asarray([120.0, 121.0], dtype=np.float64),
        dec_deg=np.asarray([-10.0, -10.0], dtype=np.float64),
        pm_ra_masyr=np.asarray([0.0, 0.0], dtype=np.float32),
        pm_dec_masyr=np.asarray([0.0, 0.0], dtype=np.float32),
        bt_mag=np.asarray([9.3, 9.5], dtype=np.float32),
        vt_mag=np.asarray([9.0, 9.2], dtype=np.float32),
        v_mag=np.asarray([8.973, 9.173], dtype=np.float32),
    )

    stars = query_tycho2_in_dart_fov(catalog, header, mag_limit=12.0, margin_px=2.0)

    assert len(stars) == 1
    assert stars[0].tyc_id == "TYC 1-10-1"
    assert abs(stars[0].x - 31.5) < 1.0e-6
    assert abs(stars[0].y - 31.5) < 1.0e-6
