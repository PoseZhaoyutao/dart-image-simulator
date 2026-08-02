"""Point -> resolved progression: the same body at decreasing observer range.

A DART-like terminal approach: far out the target is a sub-pixel point; as range
shrinks toward impact its angular diameter grows and the simulator switches to a
resolved limb-darkened disk that fills (and overflows) the frame. This is the
fix for "at this epoch the target should have basically hit, yet it is still a
point". Run:
    python examples/figure_resolved_progression.py
Writes output/backend_showcase/resolved_progression.png
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

PKG = Path(__file__).resolve().parents[1]
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))

for _fp in (r"C:\Windows\Fonts\simhei.ttf", r"C:\Windows\Fonts\msyh.ttc"):
    if Path(_fp).exists():
        font_manager.fontManager.addfont(_fp)
        plt.rcParams["font.sans-serif"] = [font_manager.FontProperties(fname=_fp).get_name()]
        break
plt.rcParams["axes.unicode_minus"] = False

from dart_sim import Simulator, prepare_config

RADIUS_KM = 0.39          # Didymos primary mean radius
DISTANCES_KM = [120000, 40000, 12000, 4000, 1200, 400]
DIM = 200


def _frame(distance_km):
    cfg = prepare_config({
        "dimensions": [DIM, DIM], "exposure_ms": 30, "seed": 4,
        "camera": {"pixel_pitch_um": 13.0},
        "optics": {"focal_length_m": 2.6283343, "aperture_m": 0.20828,
                   "throughput": 0.5, "quantum_efficiency": 0.5},
        "detector": {"gain_e_per_dn": 15.0, "read_noise_e": 4.0,
                     "dark_current_e_per_s": 0.02, "bias_dn": 40.0,
                     "saturation_dn": 60000.0},
        "psf": {"model": "gaussian_integrated", "sigma_px": 1.1},
        "targets": [{
            "name": "DID", "model": "fixed_pixel", "x": DIM / 2, "y": DIM / 2,
            "signal_electrons": 3.0e6, "radius_km": RADIUS_KM,
            "distance_km": distance_km,
        }],
    })
    return Simulator(cfg).run().frames[0]


def main() -> Path:
    out_dir = PKG / "output" / "backend_showcase"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "resolved_progression.png"

    n = len(DISTANCES_KM)
    fig, axes = plt.subplots(1, n, figsize=(2.4 * n, 3.0))
    for ax, d in zip(axes, DISTANCES_KM):
        frame = _frame(d)
        t = frame.targets[0]
        img = frame.detector_float
        lo, hi = np.percentile(img, [40, 99.9])
        ax.imshow(img, cmap="magma", vmin=lo, vmax=hi, origin="upper")
        ax.set_xticks([]); ax.set_yticks([])
        tag = "分辨圆面" if t.resolved else "点目标"
        ax.set_title(f"{d:,} km\n{tag} · r≈{t.angular_radius_px:.1f}px", fontsize=9)
    fig.suptitle(
        f"接近过程中同一目标（半径 {RADIUS_KM:g} km）的角直径与渲染：远=点目标，近=分辨圆面（填满画面）",
        fontsize=12, y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")
    return out


if __name__ == "__main__":
    main()
