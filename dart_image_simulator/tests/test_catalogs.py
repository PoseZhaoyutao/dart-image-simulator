from pathlib import Path

from dart_sim.catalogs import load_pixel_catalog, random_pixel_catalog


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
