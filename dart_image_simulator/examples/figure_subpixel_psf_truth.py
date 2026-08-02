"""Check that the continuous-truth contract survives pixel-integrated rendering.

A point source is NOT a shifted integer copy of a stamp. dart_sim integrates the
PSF analytically over each pixel (error function for the Gaussian), so a star
whose true centre sits at x=100.50 splits its energy between two columns (lower
peak, twin-pixel plateau), while x=100.00 concentrates energy in one column
(higher peak). The continuous focal-plane truth (float x,y) is what drives this.

This figure shows, for the SAME star and SAME sigma:
  (a) stamps at sub-pixel offsets 0.00 / 0.25 / 0.50 / 0.75 -> visibly different;
  (b) peak-pixel fraction vs sub-pixel offset -> a smooth, non-constant curve
      (integer ≠ half-pixel), which a nearest-integer renderer cannot reproduce;
  (c) the flux-weighted centroid recovered from the integrated pixels tracks the
      float truth to ~1e-3 px -> the sub-pixel truth is faithfully encoded.

Run: python examples/figure_subpixel_psf_truth.py
Writes output/backend_showcase/subpixel_psf_truth.png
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

SIGMA = 1.1
STAMP = 9  # odd, centred
FLUX = 1.0


def _stamp(offset: float) -> np.ndarray:
    """Pixel-integrated PSF stamp for a star at sub-pixel column offset."""
    center = (STAMP // 2 + offset, STAMP // 2)
    return render_psf((STAMP, STAMP), center, FLUX, PSFConfig(model="gaussian_integrated", sigma_px=SIGMA))


def _centroid_x(img: np.ndarray) -> float:
    xs = np.arange(img.shape[1])
    return float((img.sum(axis=0) * xs).sum() / img.sum())


def main() -> Path:
    apply_paper_style()
    out = output_dir(PKG / "output" / "backend_showcase") / "fig_subpixel_psf_truth"

    offsets = np.linspace(0.0, 1.0, 51)
    peak_frac = np.array([_stamp(o).max() for o in offsets])  # flux=1 -> peak = peak-pixel fraction
    recovered = np.array([_centroid_x(_stamp(o)) - STAMP // 2 for o in offsets])

    fig = plt.figure(figsize=(15 / 2.54, 9.2 / 2.54))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 1.2], hspace=0.42, wspace=0.48)

    # (a) four stamps at representative sub-pixel offsets
    show = [0.0, 0.25, 0.5, 0.75]
    vmax = _stamp(0.0).max()
    for i, o in enumerate(show):
        ax = fig.add_subplot(gs[0, i])
        s = _stamp(o)
        im = ax.imshow(s, cmap="magma", vmin=0, vmax=vmax, origin="upper")
        ax.axvline(STAMP // 2 + o, color="#22d3a0", lw=1.2, ls="--")
        ax.set_title(f"{chr(97 + i)}  Offset {o:+.2f} px\nPeak={s.max():.3f}", loc="left", pad=4)
        ax.set_xticks([]); ax.set_yticks([])

    # (b) peak-pixel fraction vs sub-pixel offset
    axb = fig.add_subplot(gs[1, :2])
    axb.plot(offsets, peak_frac, color="#c54f36", lw=1.8, marker="o",
             markevery=5, ms=3.0)
    for o in show:
        axb.plot(o, _stamp(o).max(), "o", color="#182126", ms=5)
    axb.set_title("e  Peak-pixel energy", loc="left", pad=6)
    axb.set_xlabel("True-centre subpixel offset/px")
    axb.set_ylabel("Peak energy fraction")
    axb.grid(False)
    axb.annotate("Integer", (0.0, peak_frac[0]), textcoords="offset points",
                 xytext=(8, -12), fontsize=7)
    axb.annotate("Half-pixel", (0.5, peak_frac[25]), textcoords="offset points",
                 xytext=(8, 9), fontsize=7, arrowprops=dict(arrowstyle="->", color="#888"))

    # (c) recovered centroid vs float truth
    axc = fig.add_subplot(gs[1, 2:])
    axc.plot(offsets, offsets, color="#666666", lw=1.2, ls="--", marker="s",
             markevery=5, ms=2.8, label="Float truth ($y=x$)")
    axc.plot(offsets, recovered, color="#22a0d6", lw=1.8, ls="-", marker="D",
             markevery=5, ms=3.0, label="Recovered centroid")
    err = float(np.max(np.abs(recovered - offsets)))
    axc.set_title("f  Centroid recovery", loc="left", pad=6)
    axc.set_xlabel("True subpixel offset/px")
    axc.set_ylabel("Recovered offset/px")
    handles, labels = axc.get_legend_handles_labels()
    axc.grid(False)

    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.015),
               ncol=2, fontsize=7, frameon=False, columnspacing=1.6)
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.23, top=0.93)
    save_figure(fig, out)

    print(f"peak-pixel fraction: integer(0.0)={peak_frac[0]:.4f}  half(0.5)={peak_frac[25]:.4f} "
          f"-> relative drop {100*(peak_frac[0]-peak_frac[25])/peak_frac[0]:.1f}%")
    print(f"centroid recovery max error = {err:.2e} px (float truth faithfully encoded)")
    print(f"-> {out.with_suffix('.png')}")
    return out.with_suffix(".png")


if __name__ == "__main__":
    main()
