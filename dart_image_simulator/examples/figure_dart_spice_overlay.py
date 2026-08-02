"""DART SPICE-geometry overlay: project Didymos with reconstructed SPK+CK and
compare to the real DRACO frame's onboard target pixel.

Uses the local meta-kernel (output/spice_kernels/dart_local.tm, now with the
reconstructed attitude CK). For each in-coverage day-269 calibrated frame it
projects Didymos (SPK position -> DART_DRACO via CK -> -Z boresight pixel) and
compares to the onboard DID_X/DID_Y. Writes an overlay on the best-matching
(locked-tracking, near-boresight) frame plus the error distribution.

Run (needs E: DART data + local kernels):
    python examples/figure_dart_spice_overlay.py
Writes output/backend_showcase/dart_spice_overlay.png
"""

from __future__ import annotations

import glob
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import spiceypy as sp
from astropy.io import fits

PKG = Path(__file__).resolve().parents[1]
REPO = PKG.parent
for _fp in (r"C:\Windows\Fonts\simhei.ttf", r"C:\Windows\Fonts\msyh.ttc"):
    if Path(_fp).exists():
        font_manager.fontManager.addfont(_fp)
        plt.rcParams["font.sans-serif"] = [font_manager.FontProperties(fname=_fp).get_name()]
        break
plt.rcParams["axes.unicode_minus"] = False

META = REPO / "output" / "spice_kernels" / "dart_local.tm"
CAL_DIR = r"E:\Datasets\DART\data_dracocal\terminal\2022\269"
PIX, FOC, C = 13e-6, 2.6283343, (1024 - 1) / 2.0  # 4.946 urad/px binned


def _fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _project(et):
    pos, _ = sp.spkpos("DIDYMOS", et, "J2000", "LT+S", "-135")
    u = np.array(pos) / np.linalg.norm(pos)
    cam = np.array(sp.pxform("J2000", "DART_DRACO", et)) @ u
    if cam[2] >= 0:
        return None
    return (C + FOC / PIX * (cam[0] / -cam[2]), C + FOC / PIX * (cam[1] / -cam[2]), u)


def main() -> Path:
    out = PKG / "output" / "backend_showcase" / "dart_spice_overlay.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    sp.furnsh(str(META))
    cell = sp.cell_double(2000)
    sp.spkcov(str(REPO / "output/spice_kernels/spk/dart_2022_269_2022_269_rec_v03.bsp"), -135, cell)
    a, b = sp.wnfetd(cell, 0)

    rows = []
    for f in sorted(glob.glob(CAL_DIR + r"\*_iof.fits")):
        h = fits.getheader(f)
        et = _fnum(h.get("ACQTM_ET"))
        dx, dy = _fnum(h.get("DID_X")) or 0.0, _fnum(h.get("DID_Y")) or 0.0
        rx, ry, rz = _fnum(h.get("REL_A_X")), _fnum(h.get("REL_A_Y")), _fnum(h.get("REL_A_Z"))
        if et is None or not (a <= et <= b) or not (dx or dy) or rx is None:
            continue
        pj = _project(et)
        if pj is None:
            continue
        px, py, u = pj
        rel = np.array([rx, ry, rz]); rel /= np.linalg.norm(rel)
        ang = math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(u, rel))))))
        rng = math.sqrt(rx * rx + ry * ry + rz * rz)
        rows.append((math.hypot(px - dx, py - dy), ang, rng, et, dx, dy, px, py, f))
    rows.sort()
    errs = [r[0] for r in rows]
    angs = [r[1] for r in rows]
    best = rows[0]
    print(f"frames projected: {len(rows)}")
    print(f"SPK-vs-REL_A: median {np.median(angs) * 3600:.2f} arcsec")
    print(f"DID pixel error: best {errs[0]:.2f}px  median {np.median(errs):.1f}px")
    err, ang, rng, et, dx, dy, px, py, f = best
    print(f"best: {sp.et2utc(et,'ISOC',0)} rng={rng:.0f}km err={err:.2f}px")

    hdul = fits.open(f)
    img = None
    for hdu in hdul:
        if hdu.data is not None and getattr(hdu.data, "ndim", 0) == 2:
            img = np.asarray(hdu.data, dtype=float); break
    hdul.close()

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(13, 6.6))
    lo, hi = np.percentile(img, [30, 99.9])
    for ax in (axL, axR):
        ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, origin="upper")
    axL.scatter([dx], [dy], s=160, marker="x", c="#c54f36", linewidths=2.0,
                label=f"星上目标像素 DID ({dx:.0f},{dy:.0f})")
    axL.scatter([px], [py], s=160, marker="+", c="#1f9d55", linewidths=2.0,
                label=f"SPICE 投影 ({px:.1f},{py:.1f})")
    axL.legend(loc="upper right", fontsize=9, framealpha=0.9)
    axL.set_title(
        f"真实 DRACO 帧 @ {sp.et2utc(et,'ISOC',0)} · 距离 {rng:,.0f} km", fontsize=11
    )
    axL.set_xlabel("x / pixel"); axL.set_ylabel("y / pixel")

    # zoom inset around the target
    cxp, cyp = (dx + px) / 2, (dy + py) / 2
    w = 40
    axR.scatter([dx], [dy], s=220, marker="x", c="#c54f36", linewidths=2.5)
    axR.scatter([px], [py], s=220, marker="+", c="#1f9d55", linewidths=2.5)
    axR.set_xlim(cxp - w, cxp + w); axR.set_ylim(cyp + w, cyp - w)
    axR.set_title(f"放大：星历+姿态投影 vs 星上像素，误差 {err:.2f} px", fontsize=11)
    axR.set_xlabel("x / pixel")

    fig.suptitle(
        "DART/DRACO 星历+姿态(SPICE) 目标投影与真实帧对比 ·  "
        f"星历对真值 {np.median(angs)*3600:.1f}″，锁定跟踪帧投影误差≈{err:.1f}px",
        fontsize=12.5,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")
    return out


if __name__ == "__main__":
    main()
