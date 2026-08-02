"""SpiceyPy backend and meta-kernel preflight."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import timezone
import hashlib
from pathlib import Path
import re

import numpy as np

from .errors import DartSimError


@dataclass(frozen=True)
class KernelPreflight:
    meta_kernel: Path
    resolved: tuple[Path, ...]
    missing: tuple[Path, ...]
    sha256: dict[str, str]
    parse_errors: tuple[str, ...] = ()
    kernel_types: dict[str, str] | None = None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _quoted_array(text: str, name: str) -> list[str]:
    match = re.search(rf"\b{name}\s*=\s*\((.*?)\)", text, re.I | re.S)
    return [] if match is None else re.findall(r"'([^']*)'", match.group(1))


def _kernel_type(path: Path) -> str:
    return {
        ".tls": "LSK",
        ".tpc": "PCK",
        ".tf": "FK",
        ".ti": "IK",
        ".tsc": "SCLK",
        ".bsp": "SPK",
        ".bc": "CK",
        ".bds": "DSK",
    }.get(path.suffix.lower(), "UNKNOWN")


def parse_meta_kernel_paths(meta_kernel: str | Path) -> KernelPreflight:
    meta = Path(meta_kernel).resolve()
    if not meta.is_file():
        raise DartSimError(
            code="SPICE-E001",
            message_zh="未找到 SPICE meta-kernel",
            context={"最终路径": str(meta)},
            suggestion_zh="检查任务配置中的 spice.meta_kernel 路径。",
        )
    text = meta.read_text(encoding="utf-8", errors="replace")
    symbols = _quoted_array(text, "PATH_SYMBOLS")
    values = _quoted_array(text, "PATH_VALUES")
    errors: list[str] = []
    if len(symbols) != len(values):
        errors.append(
            "PATH_SYMBOLS 与 PATH_VALUES 的数量不一致 "
            f"({len(symbols)} != {len(values)})"
        )
    mapping = dict(zip(symbols, values))
    entries = _quoted_array(text, "KERNELS_TO_LOAD")
    if not entries:
        errors.append("未找到 KERNELS_TO_LOAD 条目")

    resolved: list[Path] = []
    missing: list[Path] = []
    for entry in entries:
        used_symbols = re.findall(r"\$([A-Za-z0-9_]+)", entry)
        undefined = [symbol for symbol in used_symbols if symbol not in mapping]
        if undefined:
            errors.append(
                f"内核条目 {entry!r} 使用了未定义符号: {', '.join(undefined)}"
            )
            continue
        expanded = entry
        for symbol in used_symbols:
            expanded = expanded.replace(f"${symbol}", mapping[symbol])
        path = Path(expanded)
        path = path.resolve() if path.is_absolute() else (meta.parent / path).resolve()
        (resolved if path.exists() else missing).append(path)
    kernel_types = {
        str(path): _kernel_type(path) for path in (*resolved, *missing)
    }
    return KernelPreflight(
        meta_kernel=meta,
        resolved=tuple(resolved),
        missing=tuple(missing),
        sha256={str(path): _sha256(path) for path in resolved},
        parse_errors=tuple(errors),
        kernel_types=kernel_types,
    )


def materialize_absolute_meta_kernel(
    report: KernelPreflight,
    output_dir: str | Path,
) -> Path:
    """Write a temporary meta-kernel containing only absolute kernel paths."""

    if report.parse_errors:
        raise DartSimError(
            code="SPICE-E003",
            message_zh="无法解析 SPICE meta-kernel",
            context={"错误": "；".join(report.parse_errors)},
        )
    if report.missing:
        raise DartSimError(
            code="SPICE-E002",
            message_zh="SPICE meta-kernel 引用了缺失文件",
            context={"缺失数量": len(report.missing)},
        )
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    generated = destination / f"{report.meta_kernel.stem}_absolute.tm"
    entries = "\n".join(
        f"   '{str(path).replace(chr(92), '/')}'" for path in report.resolved
    )
    generated.write_text(
        "KPL/MK\n\\begindata\nKERNELS_TO_LOAD = (\n"
        f"{entries}\n)\n\\begintext\n",
        encoding="utf-8",
    )
    return generated


class SpicePyProvider:
    def __init__(self, kernels: list[str | Path]):
        import spiceypy as spice

        self.spice = spice
        self.kernels = tuple(Path(path).resolve() for path in kernels)
        for path in self.kernels:
            if path.suffix.lower() == ".tm":
                report = parse_meta_kernel_paths(path)
                if report.parse_errors:
                    raise DartSimError(
                        code="SPICE-E003",
                        message_zh="无法解析 SPICE meta-kernel",
                        context={"错误": "；".join(report.parse_errors)},
                    )
                if report.missing:
                    raise DartSimError(
                        code="SPICE-E002",
                        message_zh="SPICE meta-kernel 引用了缺失文件",
                        context={"缺失数量": len(report.missing)},
                    )
                for kernel_path in report.resolved:
                    spice.furnsh(str(kernel_path))
                continue
            spice.furnsh(str(path))

    def state(self, target, et, frame, abcorr, observer):
        state, _ = self.spice.spkezr(str(target), float(et), frame, abcorr, str(observer))
        return np.asarray(state, dtype=float)

    def transform(self, source, destination, et):
        return np.asarray(
            self.spice.pxform(source, destination, float(et)),
            dtype=float,
        )

    def to_et(self, utc):
        if hasattr(utc, "isoformat"):
            if getattr(utc, "tzinfo", None) is not None:
                utc = utc.astimezone(timezone.utc)
            text = utc.isoformat()
        else:
            text = str(utc)
        text = text.replace("+00:00", "Z")
        return float(self.spice.str2et(text))

    def close(self):
        self.spice.kclear()
