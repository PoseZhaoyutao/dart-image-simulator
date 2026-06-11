from pathlib import Path
import subprocess
import sys


TOOL = Path(__file__).parents[1] / "tools" / "spice_preflight.py"


def _meta_with_missing_kernel(tmp_path: Path) -> Path:
    meta = tmp_path / "meta.tm"
    meta.write_text(
        """KPL/MK
\\begindata
KERNELS_TO_LOAD = ( 'missing.bsp' )
\\begintext
""",
        encoding="ascii",
    )
    return meta


def test_spice_preflight_prints_chinese_report(tmp_path: Path):
    meta = _meta_with_missing_kernel(tmp_path)

    result = subprocess.run(
        [sys.executable, str(TOOL), "--meta-kernel", str(meta)],
        text=True,
        capture_output=True,
        encoding="utf-8",
        check=False,
    )

    assert result.returncode == 2
    assert "SPICE 内核预检" in result.stdout
    assert "缺失文件" in result.stdout
    assert str((tmp_path / "missing.bsp").resolve()) in result.stdout


def test_spice_preflight_supports_json(tmp_path: Path):
    meta = _meta_with_missing_kernel(tmp_path)

    result = subprocess.run(
        [sys.executable, str(TOOL), "--meta-kernel", str(meta), "--json"],
        text=True,
        capture_output=True,
        encoding="utf-8",
        check=False,
    )

    assert result.returncode == 2
    assert '"missing"' in result.stdout
    assert '"parse_errors"' in result.stdout
