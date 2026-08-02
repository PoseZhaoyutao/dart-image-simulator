"""Render what the GUI's image-plane (像平面运动) scene now produces: a moving
target across a multi-frame sequence driven ONLY by the relative 帧间隔 (cadence),
with NO absolute epoch. Mirrors the refactored GUI config exactly:

  - input_mode = "direct"            (image-plane, default identity attitude)
  - timeline.start_epoch_utc = fixed placeholder (scene is epoch-free)
  - timeline.cadence_s = the 帧间隔; frame k sits at k*cadence
  - target velocity -> displacement = velocity * cadence per frame
  - target.reference_epoch_utc = the SAME placeholder (frame-0 elapsed = 0)

It also writes the full product tree with dart_sim.io.write_run, proving that
every frame is actually saved (the user's "多帧根本没有保存" concern).

Run: python examples/figure_image_plane_motion.py
Writes output/backend_showcase/image_plane_motion.png and a run/ product tree.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PKG = Path(__file__).resolve().parents[1]
if str(PKG) not in sys.path:
    sys.path.insert(0, str(PKG))
try:
    from paper_figure_style import apply_paper_style, output_dir, save_figure
except ImportError:
    sys.path.insert(0, str(PKG.parent / "scripts"))
    from paper_figure_style import apply_paper_style, output_dir, save_figure

from dart_sim import Simulator, prepare_config
from dart_sim.io import write_run

# The image-plane scene is epoch-free: a fixed placeholder anchors both the
# timeline start and the target motion reference (this is what app.py uses).
PLACEHOLDER_EPOCH = "2022-09-26T00:00:00Z"
CADENCE_S = 2.0
FRAME_COUNT = 5
VX, VY = 60.0, 24.0  # px/s -> 120, 48 px per 2 s frame
DIM = 1024
# The GUI default star source: the bundled offline star field (csv_pixel).
STARFIELD = PKG / "configs" / "catalogs" / "gui_demo_starfield.csv"


def main() -> Path:
    apply_paper_style()
    out_dir = output_dir(PKG / "output" / "backend_showcase")
    out = out_dir / "fig_image_plane_motion_starfield"
    run_dir = Path(
        os.environ.get(
            "PAPER_FIGURE_RESULTS_DIR",
            str(PKG / "output" / "backend_showcase" / "image_plane_motion_run"),
        )
    ).resolve()

    cfg = prepare_config(
        {
            "input_mode": "direct",
            "dimensions": [DIM, DIM],
            "exposure_ms": 90.003543,
            "seed": 7,
            "camera": {"pixel_pitch_um": 13.0},
            "optics": {
                "focal_length_m": 2.6283343,
                "aperture_m": 0.20828,
                "throughput": 0.5,
                "quantum_efficiency": 0.5,
            },
            # Calibrated DART/DRACO noise (read_noise 210 e-, bias 251 DN), so
            # the rendered field looks like the real instrument.
            "detector": {
                "gain_e_per_dn": 15,
                "read_noise_e": 210,
                "dark_current_e_per_s": 0.02,
                "bias_dn": 251.0,
                "saturation_dn": 4095,
            },
            "psf": {"model": "gaussian_integrated", "sigma_px": 1.2},
            "timeline": {
                "start_epoch_utc": PLACEHOLDER_EPOCH,
                "cadence_s": CADENCE_S,
                "frame_count": FRAME_COUNT,
                "integration_samples": 1,
                "allow_overlap": True,
            },
            # Background stars from the bundled offline catalog (GUI default).
            "catalog": {"mode": "csv_pixel", "path": str(STARFIELD)},
            "targets": [
                {
                    "name": "TARGET",
                    "model": "fixed_pixel",
                    "x": 150.0,
                    "y": 170.0,
                    "signal_electrons": 45000.0,
                    "velocity_x_px_s": VX,
                    "velocity_y_px_s": VY,
                    "reference_epoch_utc": PLACEHOLDER_EPOCH,
                    "psf": {"model": "gaussian_integrated", "sigma_px": 1.2},
                }
            ],
        }
    )
    result = Simulator(cfg).run()
    frames = result.frames

    # Save the full product tree (per-frame PNG/FITS, truth, cubes, index).
    paths = write_run(result, run_dir)

    moving = [next(t for t in f.targets if t.kind != "star") for f in frames]
    xs = [t.x for t in moving]
    ys = [t.y for t in moving]
    n_stars = sum(1 for t in frames[0].targets if t.kind == "star" and t.rendered)

    fig, axes = plt.subplots(2, 3, figsize=(15 / 2.54, 10.4 / 2.54))
    lo = hi = None
    for k, frame in enumerate(frames):
        ax = axes.flat[k]
        img = frame.image
        if lo is None:
            lo, hi = np.percentile(img, [40, 99.7])
        ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, origin="upper")
        ax.plot(xs[: k + 1], ys[: k + 1], "-", color="#c54f36", lw=1.0, alpha=0.8)
        ax.add_patch(
            plt.Circle((xs[k], ys[k]), 16, fill=False, edgecolor="#c54f36", lw=1.6)
        )
        ax.set_title(f"{chr(97 + k)}  Frame {k} ($t$={k * CADENCE_S:.0f} s)", loc="left", pad=5)
        ax.set_xlim(0, DIM)
        ax.set_ylim(DIM, 0)

    track = axes.flat[5]
    track.plot(xs, ys, "-o", color="#c54f36", lw=1.6, ms=5)
    for k, (x, y) in enumerate(zip(xs, ys)):
        track.annotate(str(k), (x, y), textcoords="offset points", xytext=(6, 4), fontsize=7)
    track.set_title("f  Image-plane trajectory", loc="left", pad=5)
    track.set_xlim(0, DIM)
    track.set_ylim(DIM, 0)
    track.set_xlabel("x / pixel")
    track.set_ylabel("y / pixel")
    track.grid(False)

    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.11, top=0.94, wspace=0.28, hspace=0.30)
    save_figure(fig, out)

    saved_pngs = sorted(Path(run_dir).glob("images/frame_*.png"))
    step = (xs[1] - xs[0], ys[1] - ys[0])
    print(f"frames={len(frames)} step_px={step} (expect ~{VX*CADENCE_S},{VY*CADENCE_S})")
    print(f"saved {len(saved_pngs)} frame PNGs under {run_dir / 'images'}")
    print(f"sequence_index={paths['sequence_index'].name}, cubes={list(paths['cubes'])}")
    print(f"contact sheet -> {out.with_suffix('.png')}")
    return out.with_suffix(".png")


if __name__ == "__main__":
    main()
