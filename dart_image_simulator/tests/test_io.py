from pathlib import Path

import numpy as np
from astropy.io import fits
from PIL import Image

from dart_sim.config import load_config
from dart_sim.io import write_run
from dart_sim.simulator import Simulator


def test_write_run_creates_scientific_and_display_products(tmp_path: Path):
    config = load_config(
        {
            "dimensions": [32, 32],
            "seed": 4,
            "targets": [
                {
                    "name": "target",
                    "model": "fixed_pixel",
                    "x": 15.25,
                    "y": 16.75,
                    "signal_electrons": 1000,
                }
            ],
        }
    )
    result = Simulator(config).run()
    before = result.frames[0].image.copy()
    paths = write_run(result, tmp_path)
    np.testing.assert_array_equal(before, result.frames[0].image)
    assert fits.getdata(paths["fits"][0]).dtype.kind == "f"
    assert fits.getdata(paths["fits"][0]).dtype.itemsize == 4
    assert Image.open(paths["tiff"][0]).mode in {"I;16", "I"}
    assert Image.open(paths["png"][0]).mode == "L"
    assert paths["targets"].exists()
    assert paths["stars"].exists()
    assert paths["summary"].exists()


def test_write_run_separates_catalog_star_truth(tmp_path: Path):
    config = load_config(
        {
            "dimensions": [32, 32],
            "targets": [
                {
                    "name": "target",
                    "kind": "target",
                    "model": "fixed_pixel",
                    "x": 10,
                    "y": 10,
                    "signal_electrons": 100,
                },
                {
                    "name": "TYC-1",
                    "kind": "star",
                    "model": "fixed_pixel",
                    "x": 20,
                    "y": 20,
                    "signal_electrons": 50,
                },
            ],
        }
    )

    paths = write_run(Simulator(config).run(), tmp_path)

    assert "target" in paths["targets"].read_text(encoding="utf-8")
    assert "TYC-1" not in paths["targets"].read_text(encoding="utf-8")
    assert "TYC-1" in paths["stars"].read_text(encoding="utf-8")


def test_write_run_emits_authoritative_product_fits(tmp_path: Path):
    config = load_config(
        {
            "dimensions": [16, 16],
            "seed": 8,
            "detector": {"quantize": True, "adc_bits": 12},
            "targets": [
                {
                    "name": "target",
                    "model": "fixed_pixel",
                    "x": 8,
                    "y": 8,
                    "signal_electrons": 100,
                }
            ],
        }
    )

    paths = write_run(Simulator(config).run(), tmp_path)

    for product, unit, kind in (
        ("scene_float", "electron", "f"),
        ("detector_float", "DN", "f"),
        ("raw_dn", "DN", "u"),
    ):
        path = paths[product][0]
        header = fits.getheader(path)
        data = fits.getdata(path)
        assert header["PRODTYPE"] == product
        assert header["BUNIT"] == unit
        assert data.dtype.kind == kind
    assert paths["sequence_index"].is_file()
    for product in ("scene_float", "detector_float", "raw_dn"):
        cube = fits.getdata(paths["cubes"][product])
        assert cube.shape == (1, 16, 16)
