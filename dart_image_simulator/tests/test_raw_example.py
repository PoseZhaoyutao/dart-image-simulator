import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from astropy.io import fits
from PIL import Image


def test_one_click_raw_example_prefers_sibling_fits(tmp_path: Path):
    browse = tmp_path / "dart_fixture_raw.png"
    scientific = browse.with_suffix(".fits")
    output = tmp_path / "output"
    Image.fromarray(np.zeros((16, 16), dtype=np.uint8)).save(browse)
    header = fits.Header()
    header["INSTRUME"] = "DRACO"
    header["EXPTIME"] = 0.09
    header["GAIN"] = "30X"
    header["CALIB"] = "OFF"
    header["WINDOWX"] = 0
    header["WINDOWY"] = 0
    header["WINDOWW"] = 16
    header["WINDOWH"] = 16
    fits.writeto(
        scientific,
        np.arange(256, dtype=np.float32).reshape(16, 16),
        header,
    )
    script = Path(__file__).parents[1] / "examples" / "process_dart_raw.py"

    completed = subprocess.run(
        [
            sys.executable,
            str(script),
            "--mission",
            "dart",
            "--input",
            str(browse),
            "--output-dir",
            str(output),
        ],
        text=True,
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr
    provenance = json.loads(
        (output / "estimates" / "provenance.json").read_text(encoding="utf-8")
    )
    assert Path(provenance["source_path"]) == scientific.resolve()
    assert provenance["truth_available"] is False
