from pathlib import Path

from dart_sim.catalogs import (
    load_pixel_catalog,
    projected_rows_to_pixel_catalog,
    random_pixel_catalog,
)


def test_load_pixel_catalog_accepts_projected_csv(tmp_path: Path):
    path = tmp_path / "stars.csv"
    path.write_text(
        "name,x,y,apparent_magnitude\nTYC-1,12.25,14.75,11.2\n",
        encoding="utf-8",
    )

    stars = load_pixel_catalog(path)

    assert stars[0]["kind"] == "star"
    assert stars[0]["model"] == "fixed_pixel"
    assert stars[0]["x"] == 12.25


def test_random_pixel_catalog_is_reproducible_and_in_frame():
    first = random_pixel_catalog(5, width=64, height=48, seed=12)
    second = random_pixel_catalog(5, width=64, height=48, seed=12)

    assert first == second
    assert all(0 <= row["x"] < 64 and 0 <= row["y"] < 48 for row in first)


def test_projected_rows_only_convert_rendered_stars():
    rows = [
        {
            "catalog_id": "TYC 1-1-1",
            "x": 12.5,
            "y": 13.5,
            "converted_magnitude": 8.2,
            "expected_electrons": 100.0,
            "rendered": True,
        },
        {
            "catalog_id": "TYC 1-2-1",
            "x": 20.0,
            "y": 21.0,
            "converted_magnitude": 15.0,
            "expected_electrons": 0.1,
            "rendered": False,
        },
    ]

    stars = projected_rows_to_pixel_catalog(rows)

    assert [star["name"] for star in stars] == ["TYC 1-1-1"]
    assert stars[0]["signal_electrons"] == 100.0
