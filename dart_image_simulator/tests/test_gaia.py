"""Gaia import + projection tests (network fully mocked via injected fetch)."""

from __future__ import annotations

import math

from dart_sim.catalogs import load_pixel_catalog
from dart_sim.gaia import (
    build_gaia_pixel_catalog,
    pixel_scale_rad,
    project_to_pixels,
    query_gaia_cone,
    write_pixel_catalog_csv,
)

CENTER_RA, CENTER_DEC = 307.55, -17.56
WIDTH = HEIGHT = 1024
SCALE = pixel_scale_rad(13.0, 2.6283343)  # ~4.95 urad/px


def _fake_fetch(stars):
    def fetch(ra, dec, radius, mag_limit, row_limit):
        return [s for s in stars if s[2] < mag_limit][:row_limit]
    return fetch


def test_pixel_scale_rad():
    assert math.isclose(SCALE, 13e-6 / 2.6283343, rel_tol=1e-9)


def test_query_gaia_cone_uses_injected_fetch_and_mag_limit():
    stars = [(307.55, -17.56, 8.0), (307.6, -17.5, 13.0), (307.5, -17.6, 18.0)]
    got = query_gaia_cone(CENTER_RA, CENTER_DEC, 0.1, 15.0, fetch=_fake_fetch(stars))
    assert len(got) == 2  # the 18.0-mag star is excluded by the limit


def test_center_star_maps_to_image_centre():
    rows = project_to_pixels(
        [(CENTER_RA, CENTER_DEC, 9.0)], CENTER_RA, CENTER_DEC, WIDTH, HEIGHT, SCALE
    )
    assert len(rows) == 1
    assert abs(rows[0]["x"] - (WIDTH - 1) / 2) < 1e-3
    assert abs(rows[0]["y"] - (HEIGHT - 1) / 2) < 1e-3
    assert rows[0]["apparent_magnitude"] == 9.0


def test_offset_star_is_off_centre_and_far_star_dropped():
    # a star ~0.001 deg east lands off-centre but in-frame
    near = (CENTER_RA + 0.001, CENTER_DEC, 10.0)
    # a star 5 deg away projects far outside a 1024 frame
    far = (CENTER_RA + 5.0, CENTER_DEC, 10.0)
    rows = project_to_pixels(
        [near, far], CENTER_RA, CENTER_DEC, WIDTH, HEIGHT, SCALE
    )
    assert len(rows) == 1
    assert abs(rows[0]["x"] - (WIDTH - 1) / 2) > 1.0


def test_build_and_write_roundtrip(tmp_path):
    stars = [
        (CENTER_RA, CENTER_DEC, 7.0),
        (CENTER_RA + 0.0008, CENTER_DEC + 0.0008, 11.0),
        (CENTER_RA + 9.0, CENTER_DEC, 10.0),  # out of frame -> dropped
    ]
    rows = build_gaia_pixel_catalog(
        CENTER_RA, CENTER_DEC, 0.2, 16.0, WIDTH, HEIGHT, SCALE,
        fetch=_fake_fetch(stars),
    )
    assert len(rows) == 2
    path = write_pixel_catalog_csv(rows, tmp_path / "gaia.csv")
    assert path.is_file()
    loaded = load_pixel_catalog(path)
    assert len(loaded) == 2
    assert all(s["kind"] == "star" for s in loaded)
    assert all("apparent_magnitude" in s for s in loaded)
