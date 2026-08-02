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


def test_cli_fetch_dart_spice_with_mocked_network(tmp_path: Path, monkeypatch):
    import dart_sim.data_fetch as df

    original = df.fetch_dart_spice

    def patched(root, **kwargs):
        kwargs.pop("opener", None)
        return original(root, opener=lambda url: b"FAKE-KERNEL-BYTES", **kwargs)

    # cli imports fetch_dart_spice lazily at dispatch time, so this is picked up
    monkeypatch.setattr(df, "fetch_dart_spice", patched)

    exit_code = main(["fetch", "dart-spice", "--dest", str(tmp_path)])

    assert exit_code == 0
    assert (tmp_path / "dart_local.tm").is_file()
    # at least one kernel subdir was created and populated
    assert (tmp_path / "lsk" / "naif0012.tls").is_file()


def _write_raw_fixture(path: Path) -> None:
    header = fits.Header()
    header["INSTRUME"] = "DRACO"
    header["EXPTIME"] = 0.1
    header["GAIN"] = 15.0
    header["FULLFRAM"] = True
    header["ORIENT"] = "detector_native"
    fits.writeto(path, np.arange(256, dtype=np.uint16).reshape(16, 16), header)


def test_cli_raw_process_writes_estimate_products(tmp_path: Path):
    source = tmp_path / "raw.fits"
    _write_raw_fixture(source)
    output = tmp_path / "restored"

    exit_code = main(
        ["raw", "process", "--input", str(source), "--output-dir", str(output)]
    )

    assert exit_code == 0
    assert (output / "estimates" / "denoised_estimate.fits").is_file()


def test_cli_raw_process_overwrite_allows_reprocessing(tmp_path: Path):
    source = tmp_path / "raw.fits"
    _write_raw_fixture(source)
    output = tmp_path / "restored"
    args = ["raw", "process", "--input", str(source), "--output-dir", str(output)]

    assert main(args) == 0
    # re-processing the same image into the same location succeeds with --overwrite
    assert main(args + ["--overwrite"]) == 0
    assert (output / "estimates" / "denoised_estimate.fits").is_file()


def test_cli_catalog_gaia_with_mocked_fetch(tmp_path: Path, monkeypatch):
    import dart_sim.gaia as gaia

    monkeypatch.setattr(
        gaia,
        "_default_fetch",
        lambda ra, dec, radius, mag, row_limit: [(ra, dec, 9.0), (ra + 0.001, dec, 11.0)],
    )
    output = tmp_path / "gaia.csv"
    exit_code = main(
        ["catalog", "gaia", "--ra", "307.55", "--dec", "-17.56",
         "--output", str(output)]
    )
    assert exit_code == 0
    assert output.is_file()
    assert output.read_text(encoding="utf-8").count("GAIA_") >= 1


def test_cli_raw_process_folder_batch(tmp_path: Path):
    for i in range(2):
        _write_raw_fixture(tmp_path / f"dart_{i:03d}_raw.fits")

    exit_code = main(["raw", "process-folder", "--input-dir", str(tmp_path)])

    assert exit_code == 0
    dest = tmp_path / "processed"
    for i in range(2):
        assert (
            dest / f"dart_{i:03d}_raw" / "estimates" / "denoised_estimate.fits"
        ).is_file()
    # originals remain in place
    assert (tmp_path / "dart_000_raw.fits").is_file()
