"""Bundled DART asset tests: prepared star catalog and its preset wiring."""

from __future__ import annotations

from pathlib import Path

import yaml

from dart_sim.catalogs import load_pixel_catalog
from dart_sim.cli import build_parser

PACKAGE_ROOT = Path(__file__).parents[1]
CATALOG_CSV = PACKAGE_ROOT / "configs" / "catalogs" / "dart_demo_starfield.csv"
GUI_CATALOG_CSV = PACKAGE_ROOT / "configs" / "catalogs" / "gui_demo_starfield.csv"
STARFIELD_PRESET = PACKAGE_ROOT / "configs" / "dart_projected_starfield.yaml"


def test_bundled_starfield_catalog_exists_and_loads():
    assert CATALOG_CSV.is_file()
    stars = load_pixel_catalog(CATALOG_CSV)
    assert len(stars) >= 20
    for star in stars:
        assert star["kind"] == "star"
        assert "apparent_magnitude" in star
        assert 0.0 <= star["x"] <= 1024.0
        assert 0.0 <= star["y"] <= 1024.0


def test_gui_background_starfield_exists_and_is_bright_enough():
    # The GUI default star source: brighter than the calibration catalog so a
    # fresh run at the calibrated DART noise renders a visible star field.
    assert GUI_CATALOG_CSV.is_file()
    stars = load_pixel_catalog(GUI_CATALOG_CSV)
    assert len(stars) >= 40
    mags = [s["apparent_magnitude"] for s in stars]
    assert min(mags) <= 5.0  # several bright stars guaranteed to render
    assert sum(1 for m in mags if m <= 7.5) >= 20  # enough above the SNR floor


def test_dart_starfield_preset_uses_relative_catalog_path():
    assert STARFIELD_PRESET.is_file()
    data = yaml.safe_load(STARFIELD_PRESET.read_text(encoding="utf-8"))
    catalog = data["catalog"]
    assert catalog["mode"] == "csv_pixel"
    rel = catalog["path"]
    assert not Path(rel).is_absolute()  # relative path, portable
    # resolves (relative to the config file's directory) to the bundled CSV
    assert (STARFIELD_PRESET.parent / rel).resolve() == CATALOG_CSV.resolve()


def test_cli_parser_accepts_fetch_dart_spice():
    args = build_parser().parse_args(
        ["fetch", "dart-spice", "--dest", "out/spice", "--force"]
    )
    assert args.command == "fetch"
    assert args.fetch_command == "dart-spice"
    assert args.dest == "out/spice"
    assert args.force is True
