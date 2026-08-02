"""Shared service facade for Python, CLI, and Streamlit entry points."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

from .experiments import run_experiment
from .io import write_raw_restoration, write_run
from .paths import ConfigInput
from .raw_models import RawInput, RawRestorationResult
from .raw_pipeline import process_real_raw as restore_raw
from .scene import prepare_config
from .simulator import SimulationResult, Simulator
from .snr import limiting_magnitude, magnitude_exposure_grid
from .tycho2 import build_tycho2_cache


@dataclass(frozen=True)
class ServiceResult:
    operation: str
    data: dict[str, Any]
    diagnostics: tuple[dict[str, Any], ...] = ()
    ok: bool = True


def _config_hash(config: Any) -> str:
    payload_dict = asdict(config)
    # deterministic is a run-mode toggle, not a physical parameter.
    # Two runs with identical physics but different deterministic flags
    # must share the same config hash.
    payload_dict.pop("deterministic", None)
    payload = json.dumps(
        payload_dict,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _generate_run_id() -> str:
    import uuid
    return uuid.uuid4().hex


def _compute_layer_hashes(result: SimulationResult) -> list[dict]:
    """Compute SHA256 for each frame's three layers."""
    import hashlib
    frames_info = []
    for frame in result.frames:
        info = {
            "frame_index": frame.index,
            "exposure_s": frame.exposure_s,
            "scene_float_sha256": hashlib.sha256(frame.scene_float.tobytes()).hexdigest(),
            "detector_float_sha256": hashlib.sha256(frame.detector_float.tobytes()).hexdigest(),
            "raw_dn_sha256": hashlib.sha256(frame.raw_dn.tobytes()).hexdigest(),
        }
        frames_info.append(info)
    return frames_info


def validate_config(
    source: ConfigInput,
    *,
    input_mode: str | None = None,
    base_dir: str | Path | None = None,
) -> ServiceResult:
    config = prepare_config(source, input_mode=input_mode, base_dir=base_dir)
    return ServiceResult(
        operation="validate_config",
        data={"config": config, "config_hash": _config_hash(config)},
    )


def simulate(
    source: ConfigInput,
    *,
    input_mode: str | None = None,
    base_dir: str | Path | None = None,
) -> ServiceResult:
    validated = validate_config(
        source,
        input_mode=input_mode,
        base_dir=base_dir,
    )
    config = validated.data["config"]
    result = Simulator(config).run()
    run_id = _generate_run_id()
    layer_hashes = _compute_layer_hashes(result)
    return ServiceResult(
        operation="simulate",
        data={
            "config": config,
            "config_hash": validated.data["config_hash"],
            "run_id": run_id,
            "layer_hashes": layer_hashes,
            "result": result,
        },
    )


def analyze_snr(
    source: ConfigInput,
    *,
    magnitudes: Sequence[float],
    exposures_s: Sequence[float],
    base_dir: str | Path | None = None,
) -> ServiceResult:
    validated = validate_config(source, base_dir=base_dir)
    config = validated.data["config"]
    grid = magnitude_exposure_grid(
        magnitudes,
        exposures_s,
        config.optics,
        config.detector,
        config.observability,
    )
    limits = [
        limiting_magnitude(
            exposure_s,
            config.optics,
            config.detector,
            config.observability,
        )
        for exposure_s in exposures_s
    ]
    return ServiceResult(
        operation="analyze_snr",
        data={
            "config_hash": validated.data["config_hash"],
            "magnitudes": tuple(float(value) for value in magnitudes),
            "exposures_s": tuple(float(value) for value in exposures_s),
            "snr_grid": grid,
            "limiting_magnitude": limits,
        },
    )


def build_catalog(
    source_files: Sequence[str | Path],
    output_path: str | Path,
    *,
    on_malformed: str = "error",
) -> ServiceResult:
    output = Path(output_path)
    metadata = build_tycho2_cache(
        source_files,
        output,
        on_malformed=on_malformed,
    )
    return ServiceResult(
        operation="build_catalog",
        data={"path": output.resolve(), "metadata": metadata},
    )


def process_real_raw(
    raw: RawInput,
    *,
    preset: str = "standard",
) -> ServiceResult:
    result = restore_raw(raw, preset=preset)
    return ServiceResult(
        operation="process_real_raw",
        data={"result": result, "quality_report": result.quality_report},
    )


def run_experiment_service(
    source: ConfigInput,
    output_dir: str | Path,
    *,
    base_dir: str | Path | None = None,
    input_mode: str | None = None,
) -> ServiceResult:
    result = run_experiment(
        source,
        output_dir,
        base_dir=base_dir,
        input_mode=input_mode,
    )
    failed = sum(case.status == "failed" for case in result.cases)
    return ServiceResult(
        operation="run_experiment",
        data={
            "result": result,
            "case_count": len(result.cases),
            "failed_case_count": failed,
            "output_dir": result.output_dir,
        },
        ok=failed == 0,
    )


def write_products(
    result: SimulationResult | RawRestorationResult,
    output_dir: str | Path,
    *,
    overwrite: bool = False,
) -> ServiceResult:
    if isinstance(result, SimulationResult):
        paths = write_run(result, output_dir)
        operation = "write_simulation_products"
    elif isinstance(result, RawRestorationResult):
        paths = write_raw_restoration(
            result,
            output_dir,
            overwrite=overwrite,
        )
        operation = "write_raw_products"
    else:
        raise TypeError(f"unsupported result type: {type(result).__name__}")
    return ServiceResult(operation=operation, data={"paths": paths})
