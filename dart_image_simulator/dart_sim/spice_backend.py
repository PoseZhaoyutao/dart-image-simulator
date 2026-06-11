"""SpiceyPy backend and meta-kernel preflight."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import re

import numpy as np


@dataclass(frozen=True)
class KernelPreflight:
    meta_kernel: Path
    resolved: tuple[Path, ...]
    missing: tuple[Path, ...]
    sha256: dict[str, str]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_meta_kernel_paths(meta_kernel: str | Path) -> KernelPreflight:
    meta = Path(meta_kernel).resolve()
    text = meta.read_text(encoding="utf-8", errors="replace")
    symbols = re.findall(r"PATH_SYMBOLS\s*=\s*\(\s*'([^']+)'", text, re.I)
    values = re.findall(r"PATH_VALUES\s*=\s*\(\s*'([^']+)'", text, re.I)
    mapping = dict(zip(symbols, values))
    entries_match = re.search(
        r"KERNELS_TO_LOAD\s*=\s*\((.*?)\)\s*\\begintext",
        text,
        re.I | re.S,
    )
    entries = [] if entries_match is None else re.findall(r"'([^']+)'", entries_match.group(1))
    resolved, missing = [], []
    for entry in entries:
        expanded = entry
        for symbol, value in mapping.items():
            expanded = expanded.replace(f"${symbol}", value)
        path = (meta.parent / expanded).resolve()
        (resolved if path.exists() else missing).append(path)
    return KernelPreflight(
        meta_kernel=meta,
        resolved=tuple(resolved),
        missing=tuple(missing),
        sha256={str(path): _sha256(path) for path in resolved},
    )


class SpicePyProvider:
    def __init__(self, kernels: list[str | Path]):
        import spiceypy as spice

        self.spice = spice
        self.kernels = tuple(Path(path).resolve() for path in kernels)
        for path in self.kernels:
            spice.furnsh(str(path))

    def state(self, target, et, frame, abcorr, observer):
        state, _ = self.spice.spkezr(str(target), float(et), frame, abcorr, str(observer))
        return np.asarray(state, dtype=float)

    def transform(self, source, destination, et):
        return np.asarray(
            self.spice.pxform(source, destination, float(et)),
            dtype=float,
        )

    def close(self):
        self.spice.kclear()
