"""Render exactly what the GUI left panel shows for a SPICE (ephemeris+attitude)
scene: Didymos projected from the reconstructed SPK+CK at a covered day-269 epoch,
rendered as a resolved disk. This is the frame the 星历+姿态 scene produces.

Run: python examples/figure_gui_spice_render.py
Writes output/backend_showcase/gui_spice_render.png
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

META = str(PKG.parent / "output" / "spice_kernels" / "dart_local.tm")
EPOCH = "2022-09-26T22:10:17Z"


def main() -> Path:
    out = PKG / "output" / "backend_showcase" / "gui_spice_render.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    cfg = prepare_config({
        "input_mode": "spice", "dimensions": [1024, 1024], "exposure_ms": 90, "seed": 1,
        "camera": {"pixel_pitch_um": 13.0},
        "optics": {"focal_length_m": 2.6283343, "aperture_m": 0.20828,
                   "throughput": 0.5, "quantum_efficiency": 0.5},
        "detector": {"gain_e_per_dn": 15, "read_noise_e": 8, "dark_current_e_per_s": 0.02,
                     "bias_dn": 30, "saturation_dn": 4095},
        "psf": {"model": "gaussian_integrated", "sigma_px": 1.2},
        "timeline": {"start_epoch_utc": EPOCH, "frame_count": 1},
        "spice": {"meta_kernel": META, "observer": "-135", "camera_frame": "DART_DRACO",
                  "inertial_frame": "J2000", "aberration": "LT+S", "epoch_utc": EPOCH},
        "targets": [{"name": "DIDYMOS", "model": "spice", "target": "DIDYMOS",
                     "radius_km": 0.39, "albedo": 0.15}],
    })
    frame = Simulator(cfg).run().frames[0]
    t = frame.targets[0]
    img = frame.image

    # Mirror the GUI left-panel display (imshow + resolved-disk marker).
    lo, hi = np.percentile(img, [1, 99.9])
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(13, 6.4))
    for ax in (axA, axB):
        ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, origin="upper")
        ax.add_patch(plt.Circle((t.x, t.y), t.angular_radius_px, fill=False,
                                edgecolor="#22a0d6", lw=1.8))
    axA.set_title(f"星历+姿态(SPICE) 全帧 @ {EPOCH}  ·  DIDYMOS 投影 ({t.x:.1f},{t.y:.1f})", fontsize=11)
    axA.set_xlabel("x / pixel"); axA.set_ylabel("y / pixel")
    w = 30
    axB.set_xlim(t.x - w, t.x + w); axB.set_ylim(t.y + w, t.y - w)
    axB.set_title(f"放大：分辨圆面 r≈{t.angular_radius_px:.1f}px（距离 {t.distance_km:,.0f} km）", fontsize=11)
    axB.set_xlabel("x / pixel")
    fig.suptitle("前端 星历+姿态 场景渲染结果（与左面板一致）", fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"target ({t.x:.1f},{t.y:.1f}) rendered={t.rendered} resolved={t.resolved} -> {out}")
    return out


if __name__ == "__main__":
    main()
