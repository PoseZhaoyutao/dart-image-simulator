#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
draco_calibrate_terminal.py
===========================
Faithful reproduction of the JHUAPL DART/DRACO SOC calibration pipeline
(raw -> calibrated I/F) for the Terminal-phase data set, following
"DRACO Calibration Pipeline Description" v2 (Daly/Ernst 2023).

Target: E:/Datasets/DART/data_dracoraw/terminal/2022/269  (*_raw.fits)
Match : E:/Datasets/DART/data_dracocal/terminal/2022/269  (*_iof.fits)

All 13399 calibrated frames in this set share one configuration:
    IMGMOD=GLOBAL  GAIN=1X  CALIB=ON  TRUNC=MSB  OBSTYPE=TERMINAL  TARGET=Didymos
so a single code path is exercised.  The one extra raw frame
(dart_0401914835_32124_02, BADIMAGE=TRUE / OBSTYPE=PARTIAL_HDR) is not
calibrated by the SOC and is skipped here too.

Pipeline steps (Sec. 4.4 of the description), in order:
  1. add back the on-board calibration table   (CALIB=ON)        [DN]
  2. subtract bias            (global 1x bias = all zeros)        [DN]
  3. subtract dark*EXPTIME    (dark = all zeros)                  [DN]
  4. divide by flat field                                        [DN]
  5. DN -> electrons via row-segmented look-up table (MSB):
         x = output4 / 2 ;  e = LUT[x] * 4
         global-shutter special case: output4 == 0  ->  0 e
         flag saturated (>=4094 -> SATPXVAL) / out-of-LUT (-> OORADLUT)
  6. electrons -> radiance :  output6 = e / EXPTIME / RDIDYMOS
  7. radiance -> I/F       :  output7 = output6 * pi * PHDIST^2 / F_SUN622
         negative I/F -> IOVRFLAG
  8. raw DN == 4095 -> BADMASKV
  9. out-of-window (raw==PXOUTWIN) -> -1E10 ; missing (raw==MISPXVAL) -> +1E10

Validated bit-exact (float32) against the archived _iof products.
"""
import argparse
import glob
import logging
import os
from datetime import datetime, timezone

import numpy as np
from astropy.io import fits

try:
    from PIL import Image
except Exception:
    Image = None

log = logging.getLogger("draco_term")

SENTINELS = (1e9, -1e9, 1e8, -1e8, 1e10, -1e10)

CALIB_DIR = "D:/Project/SmallTargetDetect/calib"

# --- reference files (resolved per the cal-product headers for GLOBAL/1x, n20c) -----
REF = {
    "onboard": "draco_onboardcaltable_20220429.fits",
    "bias":    "draco_bias_global_1x_n20c_20210225.fits",
    "dark":    "draco_dark_global_1x_n20c_20210225.fits",
    "flat":    "draco_flat_20220912.fits",
    "badpx":   "draco_bad_pixels_20220429.fits",
    "lut":     "draco_lookup_global_1x_20230210.csv",
}
# scalar calibration constants (added by the pipeline; not in raw header)
RDIDYMOS = 4.11e8     # (e-/s)/[W/(m^2 nm sr)]
F_SUN622 = 1.6784     # solar flux at 1 AU at 622 nm, W/(m^2 nm)
PIVOTWL  = "622"

# sentinel values assigned by the pipeline
SATPXVAL = 1e9     # fully saturated (raw binned DN ceiling = 4094)
OORADLUT = 1e8     # output4 exceeds LUT domain (but < 4094)
IOVRFLAG = -1e8    # negative value before I/F conversion
BADMASKV = -1e9    # raw DN == 4095
OOW_VAL  = -1e10   # out-of-window pixel (was PXOUTWIN)
MISS_VAL = 1e10    # missing pixel (was MISPXVAL)
RAW_SAT_DN = 4094.0
RAW_BAD_DN = 4095.0

# header cards added by the pipeline, inserted right after SSSOLLON, in this order.
# (value, comment).  Dynamic values are filled at runtime.
ADDED_CARDS_ORDER = [
    "ONBRDCAL", "BIAS_SUB", "DARK_SUB", "REFDARK1", "REFDARK2", "FLATFILE",
    "RADIANCE", "IOVERF", "REFBADPX", "BADMASKV", "REFBIAS", "REFFLAT",
    "LUPTABLE", "SATPXVAL", "PIVOTWL", "RDIDYMOS", "F_SUN622", "OORADLUT",
    "IOVRFLAG",
]


def _f(header, key, default=None):
    if key not in header:
        return default
    try:
        return float(header[key])
    except (TypeError, ValueError):
        return default


def load_lut(path):
    """4-column row-segmented LUT -> {(row_lo,row_hi): (dn_array, e_array)}."""
    rows = []
    for line in open(path, "r", encoding="utf-8"):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        try:
            rows.append([float(x) for x in s.split(",")])
        except ValueError:
            continue
    a = np.asarray(rows)
    reg = {}
    for lo, hi in sorted(set((int(x), int(y)) for x, y in a[:, :2])):
        m = (a[:, 0] == lo) & (a[:, 1] == hi)
        sub = a[m]
        reg[(lo, hi)] = (sub[:, 2], sub[:, 3])
    return reg


def load_refs():
    p = lambda n: os.path.join(CALIB_DIR, REF[n])
    refs = {
        "onboard": fits.getdata(p("onboard")).astype(np.float64),
        "bias":    fits.getdata(p("bias")).astype(np.float64),
        "dark":    fits.getdata(p("dark")).astype(np.float64),
        "flat":    fits.getdata(p("flat")).astype(np.float64),
        "badpx":   fits.getdata(p("badpx")).astype(np.float64),
        "lut":     load_lut(p("lut")),
    }
    return refs


def calibrate(raw, header, refs):
    """Return calibrated float32 image (I/F) for one GLOBAL/1x/CALIB=ON frame."""
    raw = raw.astype(np.float64)
    EXPTIME = _f(header, "EXPTIME")
    PHDIST  = _f(header, "PHDIST")
    MISPX   = _f(header, "MISPXVAL", -32768.0)
    PXOUT   = _f(header, "PXOUTWIN", 32767.0)

    # raw-domain masks (captured before arithmetic mutates values)
    oow_mask  = raw == PXOUT
    miss_mask = raw == MISPX
    bad_mask  = raw == RAW_BAD_DN

    # steps 1-4 (DN domain); bias & dark are all-zero for this config
    o1 = raw + refs["onboard"]                       # [1] add back on-board cal table
    o2 = o1 - refs["bias"]                            # [2] subtract bias
    o3 = o2 - refs["dark"] * EXPTIME                  # [3] subtract dark
    o4 = o3 / refs["flat"]                            # [4] flat field

    # step 5: DN -> electrons, MSB truncation, per detector half (rows)
    x = o4 / 2.0
    e = np.empty_like(o4)
    sat_mask = o4 >= RAW_SAT_DN
    oor_mask = np.zeros(o4.shape, dtype=bool)
    for (lo, hi), (dn, el) in refs["lut"].items():
        sl = slice(lo, hi + 1)
        e[sl, :] = np.interp(x[sl, :], dn, el) * 4.0
        oor_mask[sl, :] = (x[sl, :] > dn.max()) & (o4[sl, :] < RAW_SAT_DN)
    e[o4 == 0] = 0.0                                  # global-shutter special case

    # steps 6-7: radiance then I/F
    o6 = e / EXPTIME / RDIDYMOS                       # [6]
    o7 = o6 * np.pi * PHDIST ** 2 / F_SUN622          # [7]

    iovr_mask = (o7 < 0) & ~sat_mask & ~oor_mask      # [7] negative -> IOVRFLAG

    # assemble final image; later assignments take precedence
    out = o7
    out[iovr_mask] = IOVRFLAG
    out[oor_mask]  = OORADLUT
    out[sat_mask]  = SATPXVAL
    out[bad_mask]  = BADMASKV                         # [8]
    out[oow_mask]  = OOW_VAL                          # [9]
    out[miss_mask] = MISS_VAL                         # [9]
    return out.astype(np.float32)


def build_header(raw_header):
    """Copy raw header and apply the pipeline's keyword additions/edits."""
    h = raw_header.copy()
    vals = {
        "ONBRDCAL": ("UNDONE",                                 "On-board cal table status"),
        "BIAS_SUB": ("PERFORM",                                "Bias subtraction"),
        "DARK_SUB": ("PERFORM",                                "Dark subtraction"),
        "REFDARK1": (REF["dark"],                              "ref dark file"),
        "REFDARK2": (REF["dark"],                              "ref dark file"),
        "FLATFILE": ("PERFORM",                                "Flat fielding"),
        "RADIANCE": ("PERFORM",                                "Conversion to radiance"),
        "IOVERF":   ("PERFORM",                                "Conversion to I/F"),
        "REFBADPX": (REF["badpx"],                             "bad pixel map file"),
        "BADMASKV": ("-1E09",                                  "Value assigned to bad pixels"),
        "REFBIAS":  (REF["bias"],                              "ref bias file"),
        "REFFLAT":  (REF["flat"],                              "Flat field file"),
        "LUPTABLE": ("DRACO_lookup_GLOBAL_1x_20230210.csv",   "Look-up table"),
        "SATPXVAL": ("1E09",                                   "Value assigned to saturated pixels"),
        "PIVOTWL":  (PIVOTWL,                                  "pivot wavelength, nm"),
        "RDIDYMOS": ("4.11E8",                                 "(e-/s)/[W/(m^2 nm sr)]"),
        "F_SUN622": ("1.6784",                                 "solar flux at 1 AU at 622 nm, W/(m^2 nm)"),
        "OORADLUT": ("1E08",                                   "Out of range of lookup table"),
        "IOVRFLAG": ("-1E08",                                  "Negative before conversion to I/F"),
    }
    after = "SSSOLLON" if "SSSOLLON" in h else None
    for key in ADDED_CARDS_ORDER:
        v, c = vals[key]
        if after and after in h:
            h.insert(after, (key, v, c), after=True)
            after = key
        else:
            h[key] = (v, c)
    # updated sentinel keywords (Sec. 4.4.9) and processing date
    h["MISPXVAL"] = "1E10"
    h["PXOUTWIN"] = "-1E10"
    h["DATE"] = (datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S"),
                 "FITS header creation date YYYY-MM-DDTHH:MM:SS")
    return h


def render_browse_png(image):
    """Reproduce the archived `_iof.png` browse image (verified bit-exact).

    Algorithm (reverse-engineered from the PDS products):
      * flip vertically (FITS bottom-origin -> PNG top-origin)
      * sentinel pixels (|v| in {1e8,1e9,1e10}) -> black (0)
      * linear stretch  0 .. max(valid)  ->  floor(x*255), clipped to [0,255]
    """
    df = np.flipud(image.astype(np.float64))
    sent = np.isin(df, SENTINELS)
    valid = (~sent) & np.isfinite(df)
    out = np.zeros(df.shape, dtype=np.uint8)
    if valid.any():
        vmax = df[valid].max()
        if vmax > 0:
            x = np.clip(df / vmax, 0.0, 1.0)
            v = np.floor(x * 255.0)
            v[sent | ~np.isfinite(df)] = 0
            out = v.astype(np.uint8)
    return out


def should_calibrate(header):
    if str(header.get("BADIMAGE", "")).upper() == "TRUE":
        return False, "BADIMAGE"
    obst = str(header.get("OBSTYPE", "")).upper()
    if obst in ("DARK", "BIAS", "PARTIAL_HDR", ""):
        return False, "OBSTYPE=%s" % (obst or "EMPTY")
    if str(header.get("TSTPTTRN", "dis")).lower() not in ("dis", "disabled", ""):
        return False, "TESTPATTERN"
    return True, ""


def process_one(raw_path, out_dir, refs, validate_root=None, write_png=True):
    with fits.open(raw_path) as hdul:
        header = hdul[0].header.copy()
        raw = hdul[0].data
    ok, why = should_calibrate(header)
    if not ok:
        log.info("SKIP (%s): %s", why, os.path.basename(raw_path))
        return "skip", None, None

    out = calibrate(raw, header, refs)
    out_header = build_header(header)

    stem = os.path.basename(raw_path).replace("_raw.fits", "")
    out_path = os.path.join(out_dir, stem + "_iof.fits")
    hdu = fits.PrimaryHDU(data=out, header=out_header)
    # The archived product keeps the standard EXTEND card even as a single HDU;
    # astropy strips it on a single-HDU write, so restore it (after NAXIS2).
    if "EXTEND" not in hdu.header:
        hdu.header.insert("NAXIS2", ("EXTEND", True, "FITS dataset may contain extensions"),
                          after=True)
    hdu.writeto(out_path, overwrite=True, output_verify="silentfix")

    png = None
    if write_png and Image is not None:
        png = render_browse_png(out)
        Image.fromarray(png, mode="L").save(os.path.join(out_dir, stem + "_iof.png"))

    fits_diff = png_diff = None
    if validate_root:
        cand = os.path.join(validate_root, stem + "_iof.fits")
        if os.path.isfile(cand):
            ref = fits.getdata(cand).astype(np.float64)
            fits_diff = float(np.abs(out.astype(np.float64) - ref).max())
        pcand = os.path.join(validate_root, stem + "_iof.png")
        if png is not None and os.path.isfile(pcand):
            pref = np.array(Image.open(pcand))
            pref = pref if pref.ndim == 2 else pref[..., 0]
            png_diff = int(np.abs(png.astype(int) - pref.astype(int)).max())
    return "ok", fits_diff, png_diff


def main():
    ap = argparse.ArgumentParser(description="DART DRACO terminal-phase raw->I/F calibration")
    ap.add_argument("--input-dir",  default="E:/Datasets/DART/data_dracoraw/terminal/2022/269")
    ap.add_argument("--output-dir", default="D:/Project/SmallTargetDetect/output/dracocal_terminal_2022_269")
    ap.add_argument("--validate-against", default=None,
                    help="root dir of official _iof products to compare against")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--sample", type=int, default=0,
                    help="process only N evenly-spaced frames spanning the timeline")
    ap.add_argument("--no-png", action="store_true", help="do not write browse PNGs")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args()

    logging.basicConfig(level=getattr(logging, args.log_level),
                        format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")
    os.makedirs(args.output_dir, exist_ok=True)
    refs = load_refs()

    files = sorted(glob.glob(os.path.join(args.input_dir, "*_raw.fits")))
    if args.sample and args.sample < len(files):
        idx = np.linspace(0, len(files) - 1, args.sample).round().astype(int)
        files = [files[i] for i in sorted(set(idx.tolist()))]
        log.info("Sampling %d evenly-spaced frames spanning the timeline", len(files))
    if args.limit:
        files = files[:args.limit]
    log.info("Processing %d raw frames", len(files))

    n_ok = n_skip = n_err = 0
    worst = 0.0; worst_file = None
    worst_png = 0; worst_png_file = None
    for i, fp in enumerate(files):
        try:
            status, maxdiff, pngdiff = process_one(
                fp, args.output_dir, refs, args.validate_against, write_png=not args.no_png)
            if status == "skip":
                n_skip += 1
                continue
            n_ok += 1
            if maxdiff is not None and maxdiff > worst:
                worst, worst_file = maxdiff, os.path.basename(fp)
            if pngdiff is not None and pngdiff > worst_png:
                worst_png, worst_png_file = pngdiff, os.path.basename(fp)
        except Exception as e:
            log.exception("FAILED %s: %s", os.path.basename(fp), e)
            n_err += 1
        if (i + 1) % 500 == 0:
            log.info("...%d/%d  (ok=%d skip=%d err=%d, worst|diff|=%.3g)",
                     i + 1, len(files), n_ok, n_skip, n_err, worst)

    log.info("DONE  calibrated=%d  skipped=%d  errors=%d", n_ok, n_skip, n_err)
    if args.validate_against:
        log.info("VALIDATION FITS worst max|diff| = %.6g  (%s)", worst, worst_file)
        log.info("VALIDATION PNG  worst max|diff| = %d DN  (%s)", worst_png, worst_png_file)


if __name__ == "__main__":
    main()
