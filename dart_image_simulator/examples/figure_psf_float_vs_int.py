"""Float vs rounded-integer PSF: why the AI-evaluation truth must stay float.

Renders the SAME point source with (a) its true sub-pixel float centre and
(b) the centre snapped to the nearest integer pixel, across a sweep of
sub-pixel offsets. The series shows that integer rounding destroys the
sub-pixel information a centroiding/detection algorithm is evaluated on:
the float render moves smoothly, the integer render quantises into jumps,
and the recovered intensity-weighted centroid error is ~0 for float but a
sawtooth up to +-0.5 px for the rounded version.

Run:
    python examples/figure_psf_float_vs_int.py
Writes output/backend_showcase/psf_float_vs_int.png
"""

from __future__ import annotations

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

from dart_sim.models import PSFConfig
from dart_sim.psf import render_psf

PATCH = 15           # odd patch size in pixels
SIGMA = 1.15         # PSF sigma in pixels (DRACO-like)
BASE = PATCH // 2    # integer centre of the patch
OFFSETS = np.array([0.0, 0.2, 0.4, 0.5, 0.6, 0.8])  # sub-pixel x offsets to show


def _centroid_x(image: np.ndarray) -> float:
    total = float(image.sum())
    if total <= 0:
        return float("nan")
    xs = np.arange(image.shape[1], dtype=float)
    return float((image.sum(axis=0) * xs).sum() / total)


def _render(cx: float) -> np.ndarray:
    cfg = PSFConfig(model="gaussian_integrated", sigma_px=SIGMA)
    return render_psf((PATCH, PATCH), (cx, BASE), 1.0, cfg)


def main() -> Path:
    apply_paper_style()
    out_dir = output_dir(PKG / "output" / "backend_showcase")
    out = out_dir / "fig_psf_float_vs_int"

    # Dense sweep for the centroid-error curves.
    dense = np.linspace(0.0, 1.0, 101)
    float_err, int_err = [], []
    for d in dense:
        true_cx = BASE + d
        f_img = _render(true_cx)
        i_img = _render(round(true_cx))
        float_err.append(_centroid_x(f_img) - true_cx)
        int_err.append(_centroid_x(i_img) - true_cx)

    ncol = len(OFFSETS)
    fig = plt.figure(figsize=(15 / 2.54, 9.8 / 2.54))
    gs = fig.add_gridspec(4, ncol, height_ratios=[1, 1, 1, 1.35], hspace=0.38, wspace=0.12)

    vmax = float(_render(BASE).max())
    for col, d in enumerate(OFFSETS):
        true_cx = BASE + d
        f_img = _render(true_cx)
        i_img = _render(round(true_cx))
        diff = f_img - i_img
        for row, (img, cmap, vlim, tag) in enumerate((
            (f_img, "magma", (0, vmax), "float"),
            (i_img, "magma", (0, vmax), "int"),
            (diff, "coolwarm", (-vmax, vmax), "diff"),
        )):
            ax = fig.add_subplot(gs[row, col])
            ax.imshow(img, cmap=cmap, vmin=vlim[0], vmax=vlim[1], origin="upper")
            ax.set_xticks([]); ax.set_yticks([])
            if col == 0:
                label = {
                    "float": "Float",
                    "int": "Rounded",
                    "diff": "Difference",
                }[tag]
                ax.set_ylabel(label)
            if row == 0:
                ax.set_title(f"+{d:.1f} px")

    ax = fig.add_subplot(gs[3, :])
    ax.plot(dense, float_err, color="#1f9d55", lw=1.8, ls="-", marker="o",
            markevery=10, ms=3.0, label="Float-centred error")
    ax.plot(dense, int_err, color="#c54f36", lw=1.8, ls="--", marker="s",
            markevery=10, ms=3.0, label="Rounded-centre error")
    ax.axhline(0, color="#888", lw=0.8)
    ax.set_xlabel("True subpixel offset/pixel")
    ax.set_ylabel("Centroid error/pixel")
    ax.set_title("d  Centroid error across subpixel position", loc="center", pad=6)
    ax.set_xlim(0, 1); ax.grid(False)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.015),
               ncol=2, fontsize=7, frameon=False, columnspacing=1.6)
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.23, top=0.94)
    save_figure(fig, out)
    rms_int = float(np.sqrt(np.mean(np.square(int_err))))
    rms_float = float(np.sqrt(np.mean(np.square(float_err))))
    print(f"wrote {out.with_suffix('.png')}")
    print(f"centroid RMS error  float={rms_float:.4f}px  int={rms_int:.4f}px")
    return out.with_suffix(".png")


if __name__ == "__main__":
    main()
