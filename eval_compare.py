#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Compare our calibrated output vs the official _rad products: background noise,
star detections (DAOStarFinder), per-star SNR, and detection cross-match."""
import glob, os, re, sys, argparse
import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from photutils.detection import DAOStarFinder

CORE_RE = re.compile(r"dart_(\d+_\d+_\d+)_", re.IGNORECASE)


def core_of(path):
    m = re.search(r"(\d{10}_\d+_\d+)", os.path.basename(path))
    return m.group(1) if m else None


def sci(path):
    with fits.open(path) as h:
        if "SCI" in [hd.name for hd in h]:
            return h["SCI"].data.astype(float)
        return h[0].data.astype(float)


def analyze(data, fwhm=3.0, nsigma=5.0):
    d = data.copy()
    d[~np.isfinite(d)] = np.nan
    mean, med, std = sigma_clipped_stats(d[np.isfinite(d)], sigma=3.0)
    frac_zero = np.mean(d == 0.0)
    res = {"bkg_med": med, "bkg_std": std, "frac_zero": frac_zero, "n_det": 0,
           "snr_med": np.nan, "sources": None}
    if std <= 0 or not np.isfinite(std):
        return res
    finder = DAOStarFinder(fwhm=fwhm, threshold=nsigma * std)
    tbl = finder(np.nan_to_num(d - med))
    if tbl is None or len(tbl) == 0:
        return res
    peak = np.asarray(tbl["peak"])
    snr = peak / std                       # scale-invariant peak SNR
    res["n_det"] = len(tbl)
    res["snr_med"] = float(np.median(snr))
    res["sources"] = np.column_stack([np.asarray(tbl["xcentroid"]),
                                      np.asarray(tbl["ycentroid"]), snr])
    return res


def crossmatch(a, b, tol=2.0):
    """count matched sources within tol px between two Nx3 arrays (x,y,snr)."""
    if a is None or b is None:
        return 0
    nb = 0
    bx, by = b[:, 0], b[:, 1]
    for x, y, _ in a:
        if np.any((bx - x) ** 2 + (by - y) ** 2 <= tol * tol):
            nb += 1
    return nb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", default="calibrated_239")
    ap.add_argument("--official", default=r"E:/Datasets/DART/data_dracocal/approach/2022/239")
    ap.add_argument("--sample", type=int, default=30)
    ap.add_argument("--nsigma", type=float, default=5.0)
    args = ap.parse_args()

    ours = {core_of(f): f for f in glob.glob(os.path.join(args.ours, "*_cal.fits"))}
    offs = {core_of(f): f for f in glob.glob(os.path.join(args.official, "*_rad.fits"))}
    cores = sorted(set(ours) & set(offs))
    if args.sample and len(cores) > args.sample:
        idx = np.linspace(0, len(cores) - 1, args.sample).astype(int)
        cores = [cores[i] for i in idx]
    print("paired acquisitions evaluated: %d\n" % len(cores))

    rows = []
    for c in cores:
        ro = analyze(sci(ours[c]))
        rr = analyze(sci(offs[c]))
        matched = crossmatch(ro["sources"], rr["sources"])
        rows.append((c, ro, rr, matched))

    def agg(key, which):
        vals = [ (r[1] if which=="ours" else r[2])[key] for r in rows ]
        vals = [v for v in vals if v is not None and np.isfinite(v)]
        return np.median(vals) if vals else float("nan")

    print("%-22s %14s %14s" % ("METRIC (median)", "OURS _cal", "OFFICIAL _rad"))
    print("-"*52)
    print("%-22s %14.3e %14.3e" % ("bkg noise (std)", agg("bkg_std","ours"), agg("bkg_std","off")))
    print("%-22s %14.3f %14.3f" % ("frac pixels ==0", agg("frac_zero","ours"), agg("frac_zero","off")))
    print("%-22s %14.1f %14.1f" % ("star detections (N)", agg("n_det","ours"), agg("n_det","off")))
    print("%-22s %14.1f %14.1f" % ("median star SNR", agg("snr_med","ours"), agg("snr_med","off")))
    mt = np.median([r[3] for r in rows])
    no = np.median([r[1]["n_det"] for r in rows]); nf = np.median([r[2]["n_det"] for r in rows])
    print("%-22s %14.1f" % ("cross-matched stars", mt))
    print("\nper-frame detail (first 8):")
    print("%-20s %8s %8s %8s %8s %6s" % ("core","ours_N","off_N","ours_SNR","off_SNR","match"))
    for c, ro, rr, m in rows[:8]:
        print("%-20s %8d %8d %8.1f %8.1f %6d" % (c, ro["n_det"], rr["n_det"],
              ro["snr_med"], rr["snr_med"], m))


if __name__ == "__main__":
    main()
