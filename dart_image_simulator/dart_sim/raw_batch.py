"""Batch processing of real RAW folders into per-file estimate products.

This is a thin orchestration over the existing single-file RAW pipeline
(``load_raw_input`` -> ``process_real_raw`` -> ``write_products``). It never
overwrites the original input files: each processed result is written to a
per-input subfolder under a destination folder (default: a ``processed`` folder
inside the input folder), so results accumulate sequentially without clobbering
the originals or each other.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

from .models import TaskCapabilities
from .raw_pipeline import load_raw_input, resolve_authoritative_raw_path
from .services import process_real_raw, write_products

DEFAULT_PATTERNS: tuple[str, ...] = ("*_raw.fits", "*_raw.png")
_REAL_RAW_CAPS = TaskCapabilities(simulation=True, spice=True, real_raw=True)


@dataclass
class RawFileOutcome:
    source: Path
    status: str  # "processed" | "failed"
    output_dir: Path | None = None
    error: str | None = None


@dataclass
class RawBatchReport:
    dest: Path
    outcomes: list[RawFileOutcome] = field(default_factory=list)

    @property
    def processed(self) -> list[RawFileOutcome]:
        return [o for o in self.outcomes if o.status == "processed"]

    @property
    def failed(self) -> list[RawFileOutcome]:
        return [o for o in self.outcomes if o.status == "failed"]

    @property
    def ok(self) -> bool:
        return bool(self.outcomes) and not self.failed

    def summary(self) -> str:
        return f"成功 {len(self.processed)} 个，失败 {len(self.failed)} 个"


def default_dest(input_folder: str | Path) -> Path:
    """Default destination: a ``processed`` folder inside the input folder."""

    return Path(input_folder) / "processed"


def discover_raw_inputs(
    folder: str | Path, patterns: Sequence[str] = DEFAULT_PATTERNS
) -> list[Path]:
    """Find RAW inputs in ``folder`` (non-recursive), de-duplicated by the
    authoritative product (a browse PNG maps to its sibling FITS)."""

    folder = Path(folder)
    resolved: dict[Path, Path] = {}
    for pattern in patterns:
        for candidate in sorted(folder.glob(pattern)):
            try:
                authoritative = resolve_authoritative_raw_path(candidate)
            except Exception:
                authoritative = candidate
            resolved.setdefault(authoritative.resolve(), authoritative)
    return [resolved[key] for key in sorted(resolved)]


def process_one(
    source: str | Path,
    dest_root: str | Path,
    *,
    preset: str = "standard",
    gain_e_per_dn: float = 15.0,
    bit_depth: int = 16,
    orientation: str = "detector_native",
    overwrite: bool = True,
) -> RawFileOutcome:
    """Process a single RAW file into ``dest_root/<stem>/`` without touching it."""

    source = Path(source)
    try:
        authoritative = resolve_authoritative_raw_path(source)
        raw = load_raw_input(
            authoritative,
            capabilities=_REAL_RAW_CAPS,
            fits_metadata={
                "product_role": "raw_dn",
                "gain_e_per_dn": gain_e_per_dn,
                "bit_depth": bit_depth,
                "orientation": orientation,
                "instrument": "DRACO",
            },
        )
        restored = process_real_raw(raw, preset=preset)
        output_dir = Path(dest_root) / authoritative.stem
        write_products(restored.data["result"], output_dir, overwrite=overwrite)
        return RawFileOutcome(authoritative, "processed", output_dir)
    except Exception as exc:  # graceful per-file failure
        return RawFileOutcome(Path(source), "failed", None, str(exc))


def process_raw_folder(
    folder: str | Path,
    dest: str | Path | None = None,
    *,
    preset: str = "standard",
    gain_e_per_dn: float = 15.0,
    bit_depth: int = 16,
    orientation: str = "detector_native",
    overwrite: bool = True,
    patterns: Sequence[str] = DEFAULT_PATTERNS,
    on_progress: Callable[[int, int, Path], None] | None = None,
) -> RawBatchReport:
    """Process every RAW file in ``folder`` into per-file subfolders under
    ``dest`` (default ``folder/processed``). Originals are never modified."""

    folder = Path(folder)
    dest_root = Path(dest) if dest is not None else default_dest(folder)
    inputs = discover_raw_inputs(folder, patterns)
    report = RawBatchReport(dest=dest_root)
    total = len(inputs)
    for index, source in enumerate(inputs):
        if on_progress is not None:
            on_progress(index, total, source)
        report.outcomes.append(
            process_one(
                source,
                dest_root,
                preset=preset,
                gain_e_per_dn=gain_e_per_dn,
                bit_depth=bit_depth,
                orientation=orientation,
                overwrite=overwrite,
            )
        )
    return report
