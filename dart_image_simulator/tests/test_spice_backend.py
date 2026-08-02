from pathlib import Path
from datetime import datetime, timezone
import sys
import types

import pytest

from dart_sim.errors import DartSimError
from dart_sim.spice_backend import (
    materialize_absolute_meta_kernel,
    parse_meta_kernel_paths,
    SpicePyProvider,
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


def test_spice_provider_loads_meta_kernel_entries_individually(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    (tmp_path / "lsk").mkdir()
    (tmp_path / "spk").mkdir()
    (tmp_path / "lsk" / "naif.tls").write_text("KPL/LSK", encoding="ascii")
    (tmp_path / "spk" / "target.bsp").write_bytes(b"DAF/SPK")
    meta = tmp_path / "meta.tm"
    meta.write_text(
        """KPL/MK
\\begindata
PATH_VALUES = ( '.' )
PATH_SYMBOLS = ( 'K' )
KERNELS_TO_LOAD = ( '$K/lsk/naif.tls' '$K/spk/target.bsp' )
\\begintext
""",
        encoding="ascii",
    )
    loaded: list[Path] = []

    fake_spice = types.SimpleNamespace(
        furnsh=lambda path: loaded.append(Path(path)),
        kclear=lambda: None,
    )
    monkeypatch.setitem(sys.modules, "spiceypy", fake_spice)

    provider = SpicePyProvider([meta])
    provider.close()

    assert [path.name for path in loaded] == ["naif.tls", "target.bsp"]


def test_spice_provider_formats_aware_utc_datetime_for_str2et(
    monkeypatch: pytest.MonkeyPatch,
):
    requested: list[str] = []
    fake_spice = types.SimpleNamespace(
        furnsh=lambda path: None,
        kclear=lambda: None,
        str2et=lambda text: requested.append(text) or 123.0,
    )
    monkeypatch.setitem(sys.modules, "spiceypy", fake_spice)
    provider = SpicePyProvider([])

    et = provider.to_et(datetime(2022, 9, 26, 23, 14, 0, 2500, tzinfo=timezone.utc))

    assert et == 123.0
    assert requested == ["2022-09-26T23:14:00.002500Z"]
