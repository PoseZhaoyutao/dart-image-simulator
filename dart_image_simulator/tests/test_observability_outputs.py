import csv
import subprocess
from pathlib import Path
import sys

import numpy as np
from astropy.io import fits

from dart_sim.config import load_config
from dart_sim.io import write_run
from dart_sim.simulator import Simulator


REQUIRED_STAR_COLUMNS = {
    "catalog_id",
    "ra_deg",
    "dec_deg",
    "epoch_utc",
    "source_magnitude",
    "converted_magnitude",
    "x",
    "y",
    "expected_electrons",
    "snr",
    "snr_valid",
    "in_fov",
    "detectable",
    "rendered",
    "rejection_reason",
}


def test_faint_catalog_star_is_recorded_but_not_rendered():
    config = load_config(
        {
            "dimensions": [32, 32],
            "seed": 7,
            "detector": {
                "gain_e_per_dn": 1.0,
                "read_noise_e": 0.0,
                "dark_current_e_per_s": 0.0,
                "saturation_dn": 65535,
            },
            "observability": {"detection_threshold_snr": 5.0},
            "targets": [
                {
                    "name": "TYC 1-1-1",
                    "catalog_id": "TYC 1-1-1",
                    "kind": "star",
                    "model": "fixed_pixel",
                    "x": 16,
                    "y": 16,
                    "signal_electrons": 16.0,
                    "source_magnitude": 15.1,
                    "converted_magnitude": 15.0,
                    "ra_deg": 1.0,
                    "dec_deg": 2.0,
                    "epoch_utc": "2022-09-26T23:14:00Z",
                }
            ],
        }
    )

    frame = Simulator(config).run().frames[0]
    truth = frame.targets[0]

    assert np.count_nonzero(frame.image) == 0
    assert truth.catalog_id == "TYC 1-1-1"
    assert truth.in_fov
    assert not truth.detectable
    assert not truth.rendered
    assert truth.rejection_reason == "below_snr_threshold"


def test_saturated_catalog_star_is_rendered_with_invalid_snr():
    config = load_config(
        {
            "dimensions": [32, 32],
            "detector": {
                "gain_e_per_dn": 1.0,
                "read_noise_e": 0.0,
                "saturation_dn": 100.0,
            },
            "targets": [
                {
                    "name": "bright",
                    "catalog_id": "TYC 1-2-1",
                    "kind": "star",
                    "model": "fixed_pixel",
                    "x": 16,
                    "y": 16,
                    "signal_electrons": 500.0,
                }
            ],
        }
    )

    frame = Simulator(config).run().frames[0]
    truth = frame.targets[0]

    assert frame.image.max() > 0
    assert truth.saturated
    assert truth.detectable
    assert truth.rendered
    assert not truth.snr_valid
    assert truth.snr is None


def test_star_truth_csv_and_fits_share_observability_schema(tmp_path: Path):
    config = load_config(
        {
            "dimensions": [32, 32],
            "targets": [
                {
                    "name": "TYC 1-3-1",
                    "catalog_id": "TYC 1-3-1",
                    "kind": "star",
                    "model": "fixed_pixel",
                    "x": 10,
                    "y": 11,
                    "signal_electrons": 100.0,
                    "source_magnitude": 9.1,
                    "converted_magnitude": 9.0,
                    "ra_deg": 3.0,
                    "dec_deg": 4.0,
                    "epoch_utc": "2022-09-26T23:14:00Z",
                }
            ],
        }
    )

    paths = write_run(Simulator(config).run(), tmp_path)

    with paths["stars"].open(newline="", encoding="utf-8") as handle:
        row = next(csv.DictReader(handle))
    assert REQUIRED_STAR_COLUMNS <= set(row)
    with fits.open(paths["stars_fits"]) as hdus:
        assert hdus[1].header["EXTNAME"] == "STARTRUTH"
        assert REQUIRED_STAR_COLUMNS <= set(hdus[1].columns.names)


def test_observability_example_writes_standard_analysis_products(tmp_path: Path):
    package_root = Path(__file__).parents[1]
    script = package_root / "examples" / "plot_snr_observability.py"
    config = package_root / "configs" / "instruments" / "draco.yaml"

    result = subprocess.run(
        [
            sys.executable,
            str(script),
            "--config",
            str(config),
            "--output-dir",
            str(tmp_path),
            "--mag-steps",
            "5",
            "--exposure-steps",
            "4",
        ],
        cwd=package_root,
        text=True,
        capture_output=True,
        encoding="utf-8",
        check=False,
    )

    assert result.returncode == 0, result.stderr
    for name in (
        "snr_grid.csv",
        "snr_heatmap.png",
        "limiting_magnitude.json",
        "visible_star_count.csv",
        "visible_star_count.png",
        "star_overlay.png",
    ):
        assert (tmp_path / name).is_file()
