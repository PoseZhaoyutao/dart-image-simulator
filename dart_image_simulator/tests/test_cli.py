from pathlib import Path

import numpy as np
from astropy.io import fits

from dart_sim.cli import build_parser, main


def test_cli_exposes_public_commands():
    parser = build_parser()
    assert parser.parse_args(["validate-config", "config.yaml"]).command == "validate-config"
    assert parser.parse_args(["inspect", "frame.fits"]).command == "inspect"
    args = parser.parse_args(
        [
            "simulate",
            "--config",
            "config.yaml",
            "--input-mode",
            "template",
            "--output-dir",
            "output/run",
        ]
    )
    assert args.command == "simulate"
    assert args.input_mode == "template"
    assert parser.parse_args(
        ["catalog", "build", "--source-root", "catalog", "--output", "cache.sqlite"]
    ).catalog_command == "build"
    assert parser.parse_args(
        ["catalog", "subset", "--cache", "cache.sqlite", "--output", "stars.csv"]
    ).catalog_command == "subset"
    assert parser.parse_args(
        ["snr", "plot", "--config", "config.yaml", "--output-dir", "snr"]
    ).snr_command == "plot"
    assert parser.parse_args(
        ["raw", "process", "--input", "raw.fits", "--output-dir", "restored"]
    ).raw_command == "process"
    assert parser.parse_args(["gui"]).command == "gui"


def test_cli_simulate_writes_normalized_config_and_provenance(tmp_path: Path):
    config = tmp_path / "config.yaml"
    config.write_text(
        """
dimensions: [16, 16]
exposure_ms: 5
seed: 3
targets:
  - name: DID
    model: fixed_pixel
    x: 8
    y: 8
    signal_electrons: 500
""".strip(),
        encoding="utf-8",
    )
    output = tmp_path / "run"

    exit_code = main(
        ["simulate", "--config", str(config), "--output-dir", str(output)]
    )

    assert exit_code == 0
    assert (output / "normalized_config.json").is_file()
    assert (output / "run_provenance.json").is_file()


def test_cli_raw_process_writes_estimate_products(tmp_path: Path):
    source = tmp_path / "raw.fits"
    header = fits.Header()
    header["INSTRUME"] = "DRACO"
    header["EXPTIME"] = 0.1
    header["GAIN"] = 15.0
    header["FULLFRAM"] = True
    header["ORIENT"] = "detector_native"
    fits.writeto(
        source,
        np.arange(256, dtype=np.uint16).reshape(16, 16),
        header,
    )
    output = tmp_path / "restored"

    exit_code = main(
        [
            "raw",
            "process",
            "--input",
            str(source),
            "--output-dir",
            str(output),
        ]
    )

    assert exit_code == 0
    assert (output / "estimates" / "denoised_estimate.fits").is_file()
