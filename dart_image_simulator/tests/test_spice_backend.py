from pathlib import Path

import pytest

from dart_sim.errors import DartSimError
from dart_sim.spice_backend import (
    materialize_absolute_meta_kernel,
    parse_meta_kernel_paths,
)


def test_meta_kernel_preflight_lists_resolved_and_missing_paths(tmp_path: Path):
    (tmp_path / "lsk").mkdir()
    (tmp_path / "lsk" / "naif.tls").write_text("KPL/LSK", encoding="ascii")
    meta = tmp_path / "meta.tm"
    meta.write_text(
        """KPL/MK
\\begindata
PATH_VALUES = ( '.' )
PATH_SYMBOLS = ( 'K' )
KERNELS_TO_LOAD = ( '$K/lsk/naif.tls' '$K/ck/missing.bc' )
\\begintext
""",
        encoding="ascii",
    )
    report = parse_meta_kernel_paths(meta)
    assert len(report.resolved) == 1
    assert report.missing[0].name == "missing.bc"
    assert report.parse_errors == ()
    assert report.kernel_types[str(report.resolved[0])] == "LSK"


def test_meta_kernel_supports_multiple_path_symbols(tmp_path: Path):
    (tmp_path / "kernels" / "lsk").mkdir(parents=True)
    (tmp_path / "kernels" / "spk").mkdir()
    (tmp_path / "kernels" / "lsk" / "naif.tls").write_text(
        "KPL/LSK", encoding="ascii"
    )
    (tmp_path / "kernels" / "spk" / "target.bsp").write_bytes(b"DAF/SPK")
    meta = tmp_path / "meta.tm"
    meta.write_text(
        """KPL/MK
\\begindata
PATH_SYMBOLS = ( 'ROOT', 'SPKROOT' )
PATH_VALUES  = ( 'kernels', 'kernels/spk' )
KERNELS_TO_LOAD = (
  '$ROOT/lsk/naif.tls'
  '$SPKROOT/target.bsp'
)
\\begintext
""",
        encoding="ascii",
    )

    report = parse_meta_kernel_paths(meta)

    assert report.missing == ()
    assert [path.name for path in report.resolved] == ["naif.tls", "target.bsp"]
    assert set(report.kernel_types.values()) == {"LSK", "SPK"}


def test_meta_kernel_reports_undefined_symbol(tmp_path: Path):
    meta = tmp_path / "meta.tm"
    meta.write_text(
        """KPL/MK
\\begindata
KERNELS_TO_LOAD = ( '$UNKNOWN/missing.bsp' )
\\begintext
""",
        encoding="ascii",
    )

    report = parse_meta_kernel_paths(meta)

    assert report.resolved == ()
    assert report.missing == ()
    assert "UNKNOWN" in report.parse_errors[0]


def test_missing_meta_kernel_uses_stable_chinese_error(tmp_path: Path):
    missing = tmp_path / "missing.tm"

    with pytest.raises(DartSimError, match=r"SPICE-E001.*未找到") as caught:
        parse_meta_kernel_paths(missing)

    assert caught.value.context["最终路径"] == str(missing.resolve())


def test_absolute_meta_kernel_is_generated_without_modifying_source(tmp_path: Path):
    kernel = tmp_path / "kernel.tls"
    kernel.write_text("KPL/LSK", encoding="ascii")
    meta = tmp_path / "meta.tm"
    original = """KPL/MK
\\begindata
KERNELS_TO_LOAD = ( 'kernel.tls' )
\\begintext
"""
    meta.write_text(original, encoding="ascii")
    report = parse_meta_kernel_paths(meta)

    generated = materialize_absolute_meta_kernel(report, tmp_path / "generated")

    text = generated.read_text(encoding="utf-8")
    assert str(kernel.resolve()).replace("\\", "/") in text
    assert meta.read_text(encoding="ascii") == original
