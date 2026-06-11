from pathlib import Path

import numpy as np

from dart_sim.raw_models import RawInput
from dart_sim.services import (
    analyze_snr,
    build_catalog,
    process_real_raw,
    simulate,
    validate_config,
    write_products,
)


def _config():
    return {
        "dimensions": [16, 16],
        "exposure_ms": 5,
        "seed": 7,
        "targets": [
            {
                "name": "DID",
                "model": "fixed_pixel",
                "x": 8.0,
                "y": 8.0,
                "signal_electrons": 1000.0,
            }
        ],
    }


def _tycho_row() -> str:
    fields = [""] * 32
    fields[0] = "0001 00001 1"
    fields[1] = " "
    fields[2] = "1.0"
    fields[3] = "2.0"
    fields[4] = "0"
    fields[5] = "0"
    fields[17] = "8.5"
    fields[19] = "8.0"
    return "|".join(fields)


def test_validate_simulate_and_write_products_share_structured_results(tmp_path: Path):
    validated = validate_config(_config(), base_dir=tmp_path)
    simulated = simulate(_config(), base_dir=tmp_path)
    written = write_products(simulated.data["result"], tmp_path / "run")

    assert validated.ok
    assert len(validated.data["config_hash"]) == 64
    assert simulated.ok
    assert len(simulated.data["result"].frames) == 1
    assert written.data["paths"]["raw_dn"][0].is_file()


def test_snr_and_catalog_services_return_scientific_metadata(tmp_path: Path):
    analyzed = analyze_snr(
        _config(),
        magnitudes=[8.0, 12.0],
        exposures_s=[0.001, 0.1],
        base_dir=tmp_path,
    )
    source = tmp_path / "tyc2.dat.00"
    source.write_text(_tycho_row() + "\n", encoding="ascii")
    catalog = build_catalog([source], tmp_path / "tycho.sqlite")

    assert analyzed.data["snr_grid"].shape == (2, 2)
    assert len(analyzed.data["limiting_magnitude"]) == 2
    assert catalog.data["metadata"]["record_count"] == 1
    assert catalog.data["path"].is_file()


def test_raw_service_and_writer_keep_estimate_role(tmp_path: Path):
    raw = RawInput(
        path=tmp_path / "raw.fits",
        data=np.full((16, 16), 250.0, dtype=np.float32),
        exposure_s=0.1,
        gain_e_per_dn=15.0,
        window=(0, 0, 16, 16),
        orientation="detector_native",
        instrument="DRACO",
        bit_depth=16,
        valid_mask=np.ones((16, 16), dtype=bool),
        metadata={},
    )

    restored = process_real_raw(raw, preset="standard")
    written = write_products(restored.data["result"], tmp_path / "raw_output")

    assert restored.data["result"].provenance["truth_available"] is False
    assert written.data["paths"]["denoised_estimate"].parent.name == "estimates"
