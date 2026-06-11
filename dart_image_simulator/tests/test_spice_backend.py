from pathlib import Path

from dart_sim.spice_backend import parse_meta_kernel_paths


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
