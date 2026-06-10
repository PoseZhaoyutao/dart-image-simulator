"""Realism figure: simulated vs real DART/DRACO image at the SAME time instant.

For one terminal-269 frame (the simulated frame is rendered from the real raw
frame of the same stem, so both share the same epoch, geometry and camera state),
crop a patch around the point target and show, for each, the 2-D grey image and a
3-D surface of the pixel values. This visually compares the simulated point
target + noise field against the real one. Layout (2x2):
  row 1: simulated  [grey image | 3-D surface]
  row 2: real DART  [grey image | 3-D surface]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from astropy.io import fits
from scipy.ndimage import gaussian_filter, maximum_filter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
SENTINELS = (4095.0, 32767.0, -32768.0)


def clean(a: np.ndarray) -> np.ndarray:
    a = np.asarray(a, dtype=np.float64)
    bad = ~np.isfinite(a)
    for s in SENTINELS:
        bad |= np.isclose(a, s, atol=1e-6)
    med = float(np.median(a[~bad])) if (~bad).any() else 0.0
    a = a.copy(); a[bad] = med
    return a


def window_bounds(h, shape):
    H, W = shape
    x0 = int(round(float(h.get("WINDOWX", 0) or 0)))
    y0 = int(round(float(h.get("WINDOWY", 0) or 0)))
    w = int(round(float(h.get("WINDOWW", W) or W)))
    hh = int(round(float(h.get("WINDOWH", H) or H)))
    x0 = max(0, min(x0, W - 1)); y0 = max(0, min(y0, H - 1))
    return x0, y0, min(x0 + max(w, 1), W), min(y0 + max(hh, 1), H)


def find_target(a: np.ndarray, bounds) -> tuple[int, int]:
    """Brightest smoothed local maximum inside the readout window (robust to hot pixels)."""
    x0, y0, x1, y1 = bounds
    sub = a[y0:y1, x0:x1]
    resp = gaussian_filter(sub - np.median(sub), 1.2)
    # require it to be a local max (suppress isolated hot pixels)
    loc = resp == maximum_filter(resp, size=5)
    resp_masked = np.where(loc, resp, -np.inf)
    iy, ix = np.unravel_index(int(np.argmax(resp_masked)), resp.shape)
    return x0 + ix, y0 + iy


def crop(a: np.ndarray, cx: int, cy: int, half: int) -> np.ndarray:
    y0, y1 = cy - half, cy + half + 1
    x0, x1 = cx - half, cx + half + 1
    out = np.zeros((2 * half + 1, 2 * half + 1), dtype=np.float64)
    yy0, yy1 = max(0, y0), min(a.shape[0], y1)
    xx0, xx1 = max(0, x0), min(a.shape[1], x1)
    out[yy0 - y0:yy1 - y0, xx0 - x0:xx1 - x0] = a[yy0:yy1, xx0:xx1]
    return out


def load_patch(path: Path, half: int, gt=None):
    with fits.open(path, memmap=False) as hd:
        a = clean(hd[0].data)
        h = hd[0].header
    bounds = window_bounds(h, a.shape)
    if gt is not None:
        cx, cy = int(round(gt[0])), int(round(gt[1]))
    else:
        cx, cy = find_target(a, bounds)
    p = crop(a, cx, cy, half)
    return p - np.median(p)   # background-subtracted DN


def surface(ax, p, title):
    n = p.shape[0]
    xx, yy = np.meshgrid(np.arange(n), np.arange(n))
    z = np.clip(p, 0, None)
    ax.plot_surface(xx, yy, z, cmap="viridis", linewidth=0.15, edgecolor="0.3",
                    rstride=1, cstride=1, antialiased=True)
    ax.set_xlabel("x/pixel", labelpad=-6, fontsize=7)
    ax.set_ylabel("y/pixel", labelpad=-6, fontsize=7)
    ax.set_zlabel("Gray value/DN", labelpad=-6, fontsize=7)
    ax.tick_params(labelsize=6, pad=-2)
    ax.set_title(title, fontsize=8)
    ax.view_init(elev=32, azim=-58)


def image2d(ax, p, title):
    vmax = float(np.percentile(p, 99.5)) or 1.0
    ax.imshow(p, origin="lower", cmap="gray", vmin=0.0, vmax=vmax, interpolation="nearest")
    ax.set_xlabel("x/pixel", fontsize=7); ax.set_ylabel("y/pixel", fontsize=7)
    ax.tick_params(labelsize=6, direction="in")
    ax.set_title(title, fontsize=8)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stem", default="dart_0401914836_30267_02")
    p.add_argument("--sim-dir", type=Path, default=ROOT / "output/dart_sim_did_only_tycho2_300_clean")
    p.add_argument("--raw-dir", default=r"E:/Datasets/DART/data_dracoraw/terminal/2022/269")
    p.add_argument("--half", type=int, default=16)
    p.add_argument("--out", type=Path, default=ROOT / "output/paper_figures/fig_sim_vs_real_3d")
    args = p.parse_args()

    import pandas as pd
    man = pd.read_csv(args.sim_dir / "simulated_manifest.csv")
    row = man[man["stem"] == f"{args.stem}_sim_raw"].iloc[0]
    sim_patch = load_patch(args.sim_dir / "fits" / f"{args.stem}_sim_raw.fits", args.half,
                           gt=(float(row["gt_x"]), float(row["gt_y"])))
    real_patch = load_patch(Path(args.raw_dir) / f"{args.stem}_raw.fits", args.half, gt=None)

    fig = plt.figure(figsize=(15 / 2.54, 12 / 2.54))
    ax = fig.add_subplot(2, 2, 1); image2d(ax, sim_patch, "(a) Simulated image")
    ax = fig.add_subplot(2, 2, 2, projection="3d"); surface(ax, sim_patch, "(b) Simulated surface")
    ax = fig.add_subplot(2, 2, 3); image2d(ax, real_patch, "(c) Real DART image")
    ax = fig.add_subplot(2, 2, 4, projection="3d"); surface(ax, real_patch, "(d) Real DART surface")
    fig.tight_layout(h_pad=1.2, w_pad=0.8)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg", "pdf"):
        fig.savefig(f"{args.out}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[fig] stem={args.stem}  sim peak={sim_patch.max():.1f} DN  real peak={real_patch.max():.1f} DN")
    print(f"[fig] saved {args.out}.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
