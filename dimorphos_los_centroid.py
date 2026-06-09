#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Line-of-sight (angular) measurement of Dimorphos: ephemeris vs image, with a
comparison of multiple sub-pixel centroiding algorithms.

Terminal-phase window (~18,200 km), Dimorphos a dim point source ~9 px from the
bright Didymos.  Detection uses the clutter-suppression pipeline from
dimorphos_detect.py (Didymos-centred cutout -> azimuthal PSF subtraction).

Two angular references (both independent of the missing reconstructed-attitude CK):
  * Ground-truth pixel  = SMART-Nav DIM_X/DIM_Y header centroid (pointing/ephemeris
    derived onboard) -> per-method pixel & angular error.
  * Independent ephemeris angle = SPICE Didymos<->Dimorphos angular separation,
    compared to the image centroid separation (attitude-free).

Centroiding algorithms compared:
  IWC  - intensity-weighted centroid (1st moment of bkg-subtracted intensity)
  THR  - threshold-weighted centroid (intensity-weighted above bkg+3sigma)
  MOM  - moment/binary centroid (geometric centroid of the thresholded blob)
  GAU  - 2-D Gaussian fit (free width)
  PSF  - PSF-template fit (2-D Moffat, beta fixed) -- models DRACO PSF wings

Outputs: dimorphos_out/centroid/frame_*.png (annotated),
         dimorphos_los_results.csv, dimorphos_out/stats_*.png, console stats.
"""
import os, glob, time, csv
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from scipy.optimize import curve_fit
from astropy.io import fits
import spiceypy as sp
import dimorphos_detect as D

BASE = r"E:/Datasets/DART"; AUX = os.path.join(BASE, "spice_aux")
OUTC = "dimorphos_out/centroid"; os.makedirs(OUTC, exist_ok=True)
IFOV_URAD = 4.946                      # microrad / pixel (binned mode, from DRACO IK)
ARCSEC_PX = IFOV_URAD * 0.2062648      # arcsec / pixel  (~1.020)
CUT = D.CUT; STAMP = 6                  # half-size of centroiding stamp

for k in ["naif0012.tls", "dart_sclk_0204.tsc", "de432s.bsp",
          "didymos_barycenter_s205_v01.bsp", "didymos_system_008.tf", "didymos_system_15.tpc"]:
    sp.furnsh(os.path.join(AUX, k))
for k in ["dart_2022_231_2022_269_rec_v03.bsp", "dart_2022_269_2022_269_rec_v03.bsp",
          "didymos_system_s542_v01.bsp"]:
    sp.furnsh(os.path.join(BASE, k))


# ----------------------- centroiding algorithms ----------------------- #
def _grids(s):
    h, w = s.shape
    yy, xx = np.mgrid[0:h, 0:w]
    return xx, yy


def c_iwc(s, bg, sig=None):
    xx, yy = _grids(s); w = np.clip(s - bg, 0, None)
    t = w.sum()
    return (np.nan, np.nan) if t <= 0 else ((xx * w).sum() / t, (yy * w).sum() / t)


def c_thr(s, bg, sig):
    xx, yy = _grids(s); w = np.clip(s - bg, 0, None); w[w < 3 * sig] = 0
    t = w.sum()
    return (np.nan, np.nan) if t <= 0 else ((xx * w).sum() / t, (yy * w).sum() / t)


def c_mom(s, bg, sig):
    xx, yy = _grids(s); m = (s - bg) > 3 * sig
    t = m.sum()
    return (np.nan, np.nan) if t == 0 else ((xx[m]).mean(), (yy[m]).mean())


def _gauss2d(xy, a, x0, y0, sx, sy, off):
    x, y = xy
    return (a * np.exp(-((x - x0) ** 2 / (2 * sx ** 2) + (y - y0) ** 2 / (2 * sy ** 2))) + off).ravel()


def c_gau(s, bg, sig):
    xx, yy = _grids(s); h, w = s.shape
    p0 = [s.max() - bg, w / 2, h / 2, 1.5, 1.5, bg]
    try:
        p, _ = curve_fit(_gauss2d, (xx, yy), s.ravel(), p0=p0, maxfev=4000)
        return p[1], p[2]
    except Exception:
        return np.nan, np.nan


def _moffat2d(xy, a, x0, y0, alpha, off, beta=2.5):
    x, y = xy
    r2 = (x - x0) ** 2 + (y - y0) ** 2
    return (a * (1 + r2 / alpha ** 2) ** (-beta) + off).ravel()


def c_psf(s, bg, sig):
    xx, yy = _grids(s); h, w = s.shape
    p0 = [s.max() - bg, w / 2, h / 2, 1.5, bg]
    try:
        p, _ = curve_fit(_moffat2d, (xx, yy), s.ravel(), p0=p0, maxfev=4000)
        return p[1], p[2]
    except Exception:
        return np.nan, np.nan


METHODS = [("IWC", c_iwc, False), ("THR", c_thr, True), ("MOM", c_mom, True),
           ("GAU", c_gau, True), ("PSF", c_psf, True)]


# ----------------------------- main ----------------------------- #
def main():
    fr = D.load_window(); n = len(fr)
    raw_lookup = {f: f for f in glob.glob(BASE + "/data_dracoraw/terminal/2022/269/*_raw.fits")}
    rows = []
    times = {m: 0.0 for m, _, _ in METHODS}; counts = {m: 0 for m, _, _ in METHODS}
    interbody = []                                  # (sep_eph, sep_img) arcsec

    for fobj in fr:
        img = fobj["img"]; cx, cy = D.didymos_centroid(img)
        cut = D.cutout(img, cx, cy)
        az = D.azimuthal_subtract(cut)
        mf = ndi.gaussian_filter(D.highpass(az), D.PSF_SIGMA)
        px, py, peak, scr = D.detect_companion(mf)
        # SNR vs random background of the high-passed image (away from sources)
        yy, xx = np.mgrid[0:mf.shape[0], 0:mf.shape[1]]
        far = (np.hypot(xx - CUT, yy - CUT) > 25)
        snr = (peak - np.median(mf[far])) / (np.std(mf[far]) + 1e-12)

        # centroiding stamp on the clutter-subtracted intensity image
        x0, y0 = px - STAMP, py - STAMP
        s = az[y0:y0 + 2 * STAMP + 1, x0:x0 + 2 * STAMP + 1].astype(float)
        border = np.concatenate([s[0], s[-1], s[:, 0], s[:, -1]])
        bg = np.median(border); sig = np.std(border) + 1e-12

        # ground truth (SMART-Nav DIM_X/Y) in cutout coords
        gt_x = CUT + (fobj["dimx"] - cx); gt_y = CUT + (fobj["dimy"] - cy)

        # SPICE inter-body angular separation
        h = fits.getheader([f for f in raw_lookup if fobj["core"] in f][0])
        utc = str(h.get("ACQ_UTC", "")).strip()
        c1, c2 = str(h["ACQTMSOC"]).strip().split(":")
        et = sp.scs2e(-135, "%s:%s" % (c1, c2))
        did = sp.spkpos("920065803", et, "J2000", "LT+S", "-135")[0]
        dim = sp.spkpos("120065803", et, "J2000", "LT+S", "-135")[0]
        sep_eph = np.degrees(sp.vsep(did, dim)) * 3600.0

        method_cents = {}
        for name, fn, needs_sig in METHODS:
            t0 = time.perf_counter()
            cxy = fn(s, bg, sig)
            times[name] += time.perf_counter() - t0; counts[name] += 1
            mx, my = cxy
            if not np.isfinite(mx):
                method_cents[name] = (np.nan, np.nan); continue
            # stamp -> cutout coords
            cutx, cuty = x0 + mx, y0 + my
            method_cents[name] = (cutx, cuty)
            err_px = np.hypot(cutx - gt_x, cuty - gt_y)
            sep_img = np.hypot(cutx - CUT, cuty - CUT) * ARCSEC_PX
            rows.append(dict(utc=utc, core=fobj["core"], method=name,
                             gt_x=round(cx + (gt_x - CUT), 2), gt_y=round(cy + (gt_y - CUT), 2),
                             det_x=round(cx + (cutx - CUT), 2), det_y=round(cy + (cuty - CUT), 2),
                             pix_err=round(err_px, 3),
                             ang_err_arcsec=round(err_px * ARCSEC_PX, 3),
                             interbody_sep_img_arcsec=round(sep_img, 3),
                             interbody_sep_eph_arcsec=round(sep_eph, 3),
                             interbody_ang_err_arcsec=round(sep_img - sep_eph, 3),
                             snr=round(snr, 1), scr=round(scr, 1)))
        interbody.append((sep_eph, np.hypot(method_cents["GAU"][0] - CUT,
                                            method_cents["GAU"][1] - CUT) * ARCSEC_PX
                          if np.isfinite(method_cents["GAU"][0]) else np.nan))

        # ---- annotated figure ----
        fig, a = plt.subplots(figsize=(5.2, 5))
        v = np.nanpercentile(az, [20, 99.7])
        a.imshow(az, origin="lower", vmin=v[0], vmax=v[1], cmap="inferno")
        a.plot(CUT, CUT, "c+", ms=13, mew=2, label="Didymos")
        a.plot(gt_x, gt_y, "x", color="yellow", ms=12, mew=2, label="GT Dimorphos (DIM_X/Y)")
        marks = {"IWC": ("o", "cyan"), "THR": ("s", "lime"), "MOM": ("^", "white"),
                 "GAU": ("D", "red"), "PSF": ("v", "magenta")}
        for name in marks:
            mc = method_cents.get(name)
            if mc and np.isfinite(mc[0]):
                a.plot(mc[0], mc[1], marks[name][0], mfc="none", mec=marks[name][1],
                       ms=10, mew=1.6, label=name)
        gerr = np.hypot(method_cents["GAU"][0] - gt_x, method_cents["GAU"][1] - gt_y) \
            if np.isfinite(method_cents["GAU"][0]) else np.nan
        a.set_xlim(gt_x - 14, gt_x + 14); a.set_ylim(gt_y - 14, gt_y + 14)
        a.set_title("%s  (~%.0f km)\nGAU err=%.2f px = %.2f arcsec  SNR=%.0f"
                    % (fobj["core"], fobj["rng"], gerr, gerr * ARCSEC_PX, snr), fontsize=9)
        a.legend(loc="upper right", fontsize=7, framealpha=0.5)
        fig.tight_layout(); fig.savefig("%s/frame_%s.png" % (OUTC, fobj["core"]), dpi=120)
        plt.close(fig)

    # ---- results table ----
    cols = ["utc", "core", "method", "gt_x", "gt_y", "det_x", "det_y", "pix_err",
            "ang_err_arcsec", "interbody_sep_img_arcsec", "interbody_sep_eph_arcsec",
            "interbody_ang_err_arcsec", "snr", "scr"]
    with open("dimorphos_los_results.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(rows)

    # ---- statistics per method ----
    def arr(method, key):
        return np.array([r[key] for r in rows if r["method"] == method], float)

    print("\n===== Centroiding accuracy vs SMART-Nav DIM_X/Y (%d frames) =====" % n)
    print("%-5s %8s %8s %9s %9s %8s %8s %9s" %
          ("meth", "meanPx", "rmsPx", "meanArc", "rmsArc", "maxPx", "minPx", "ms/cent"))
    summary = {}
    for name, _, _ in METHODS:
        pe = arr(name, "pix_err"); ae = arr(name, "ang_err_arcsec")
        pe = pe[np.isfinite(pe)]; ae = ae[np.isfinite(ae)]
        ms = 1000 * times[name] / max(counts[name], 1)
        summary[name] = (pe.mean(), np.sqrt((pe**2).mean()), ae.mean(),
                         np.sqrt((ae**2).mean()), pe.max(), pe.min(), pe.std(), ms)
        print("%-5s %8.3f %8.3f %9.3f %9.3f %8.3f %8.3f %9.4f" %
              (name, pe.mean(), np.sqrt((pe**2).mean()), ae.mean(),
               np.sqrt((ae**2).mean()), pe.max(), pe.min(), ms))

    ib = np.array(interbody, float); ib = ib[np.isfinite(ib[:, 1])]
    d = ib[:, 1] - ib[:, 0]
    print("\nIndependent ephemeris check (SPICE Didymos-Dimorphos separation):")
    print("  image sep = %.2f+/-%.2f arcsec ; ephemeris = %.2f arcsec ; mean diff = %.2f, RMS = %.2f arcsec"
          % (ib[:, 1].mean(), ib[:, 1].std(), ib[:, 0].mean(), d.mean(), np.sqrt((d**2).mean())))

    # ---- stats plots ----
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    for name, _, _ in METHODS:
        pe = arr(name, "pix_err"); pe = pe[np.isfinite(pe)]
        ax[0].hist(pe, bins=np.linspace(0, 3, 25), histtype="step", lw=1.8, label=name)
    ax[0].set_xlabel("pixel error vs DIM_X/Y"); ax[0].set_ylabel("count"); ax[0].legend(); ax[0].set_title("Centroid error distribution")
    names = [m for m, _, _ in METHODS]
    means = [summary[m][0] for m in names]; stds = [summary[m][6] for m in names]
    costs = [summary[m][7] for m in names]
    ax2 = ax[1]; b = ax2.bar(names, means, yerr=stds, capsize=4, color="steelblue", alpha=.8)
    ax2.set_ylabel("mean pixel error (+/- std)"); ax2.set_title("Accuracy & cost by method")
    ax3 = ax2.twinx(); ax3.plot(names, costs, color="r", marker="o", linestyle="-", label="ms/centroid"); ax3.set_ylabel("ms / centroid", color="r")
    fig.tight_layout(); fig.savefig("dimorphos_out/stats_centroid_methods.png", dpi=130); plt.close(fig)

    fig, a = plt.subplots(figsize=(6, 4.2))
    a.hist(d, bins=15, color="darkorange", alpha=.85)
    a.axvline(d.mean(), color="k", ls="--", label="mean=%.2f arcsec" % d.mean())
    a.set_xlabel("image - ephemeris inter-body separation (arcsec)"); a.set_ylabel("count")
    a.set_title("Ephemeris vs image angular residual"); a.legend()
    fig.tight_layout(); fig.savefig("dimorphos_out/stats_ephemeris_residual.png", dpi=130); plt.close(fig)

    print("\nannotated frames -> %s/   results -> dimorphos_los_results.csv" % OUTC)
    print("stats plots -> dimorphos_out/stats_centroid_methods.png , stats_ephemeris_residual.png")


if __name__ == "__main__":
    main()
