#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
draco_calibrate.py
==================
Configurable ground calibration pipeline for NASA DART / DRACO raw FITS images
-> science-ready calibrated images (for astrometry / centroiding).

Handles both ROLLING shutter (OpNav / approach) and GLOBAL shutter
(terminal / final) modes, routing each through the correct branch.
Every step is togglable from a YAML config file.

  python draco_calibrate.py --config draco_pipeline_config.yaml
  python draco_calibrate.py --config draco_pipeline_config.yaml --validate-against E:/.../data_dracocal

------------------------------------------------------------------------------
IMPORTANT — this implementation is grounded in the ACTUAL DART PDS4 FITS
headers and the real calibration reference files (PDS collection
urn:nasa:pds:dart:data_dracocal::3.0, calibration/ directory), which differ
from many secondary write-ups.  Key real-data facts baked in below:

  * Shutter mode keyword is  IMGMOD  ('ROLLING' | 'GLOBAL')   (not 'SHUTTER')
  * Onboard-cal flag keyword is  CALIB  ('ON' | 'OFF')        (not TRUE/FALSE)
  * Raw images are 32-bit float (BITPIX -32), values in DN.
  * RDIDYMOS (radiance constant) is NOT in the raw header; it lives in the
    calibrated product / is a calibration constant -> supplied via config
    (default 4.11e8) or read from header if present.
  * Missing-pixel sentinel  = MISPXVAL (-32768); out-of-window = PXOUTWIN (32767).
  * DN->electron LUTs are 4-column, segmented into TWO detector halves
    (index 0-511 and 512-1023): columns = [half_lo, half_hi, DN, electrons].
  * Dark frames are effectively all-zero (DRACO dark current unmeasurable);
    the step is implemented for completeness as the docs require.
  * Numeric header values are stored as STRINGS and are cast on read.

The documented radiometric steps reproduce the official product only
approximately (R^2 ~ 0.75 on a sample frame) because the operational pipeline
also folds in a rolling-shutter row-time model and other in-flight effects not
covered by the public step list.  For astrometry/centroiding (relative photometry
on the native pixel grid) this pipeline is appropriate.
------------------------------------------------------------------------------
"""
import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import yaml
from astropy.io import fits

try:                       # optional, only for Step 8 full correction
    import scipy.ndimage as ndi
except Exception:
    ndi = None

log = logging.getLogger("draco_calibrate")

SATURATION_DN_DEFAULT = 4095.0      # 12-bit DRACO ADC ceiling (per SNAVFLAG/invalid const)
ROW_DELAY_US = 87.46666             # LINEREAD: per-row readout delay (microseconds)
PDS_CAL_URL = ("https://pds-smallbodies.astro.umd.edu/holdings/"
               "pds4-dart:data_dracocal-v3.0/calibration/")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _f(header, key, default=None):
    """Read a header keyword that may be stored as a string and cast to float."""
    if key not in header:
        return default
    v = header[key]
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _s(header, key, default=""):
    return str(header[key]).strip() if key in header else default


def load_config(config_path):
    with open(config_path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    logging.basicConfig(
        level=getattr(logging, cfg.get("pipeline", {}).get("log_level", "INFO")),
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    return cfg


def _require(path, what, step):
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(
            "Reference file for step '%s' not found: %s\n"
            "Download the DRACO calibration files from:\n  %s" % (step, path, PDS_CAL_URL)
        )
    return p


def load_lut(path):
    """Parse a 4-column region LUT -> dict {(lo,hi): (dn_array, e_array)}."""
    rows = []
    for line in open(path, "r", encoding="utf-8"):
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        try:
            rows.append([float(x) for x in s.split(",")])
        except ValueError:
            continue          # header / non-numeric line
    arr = np.asarray(rows)
    regions = {}
    for lo, hi in sorted(set((int(a), int(b)) for a, b in arr[:, :2])):
        m = (arr[:, 0] == lo) & (arr[:, 1] == hi)
        sub = arr[m]
        regions[(lo, hi)] = (sub[:, 2], sub[:, 3])
    return regions


# --------------------------------------------------------------------------- #
# Image classification / reference-file routing
# --------------------------------------------------------------------------- #
def classify_image(header):
    mode = _s(header, "IMGMOD", _s(header, "SHUTTER", "ROLLING")).upper()
    gain = _s(header, "GAIN", "1X").upper()
    calib = _s(header, "CALIB", "OFF").upper()         # ON / OFF
    meta = {
        "mode": "GLOBAL" if "GLOB" in mode else "ROLLING",
        "gain": gain,                                  # e.g. '30X'
        "calib_on": calib in ("ON", "TRUE", "1"),
        "calfile": _s(header, "CALFILE"),
        "dettemp": _f(header, "DETTEMP1"),
        "exptime": _f(header, "EXPTIME"),
        "pxoutwin": _f(header, "PXOUTWIN", 32767.0),
        "mispxval": _f(header, "MISPXVAL", -32768.0),
        "rdidymos": _f(header, "RDIDYMOS"),            # usually absent in raw
        "obstype": _s(header, "OBSTYPE", "OPNAV"),
        "badimage": _s(header, "BADIMAGE", "FALSE").upper() == "TRUE",
        "windowh": _f(header, "WINDOWH", 1024),
        "linehz": _f(header, "LINEREAD", ROW_DELAY_US),
        "smeary": _f(header, "SMEARINY", _f(header, "SMERSINY", 0.0)),
    }
    return meta


def ref_for(cfg, role, meta):
    """Resolve a reference file path from config for role + mode/gain."""
    refs = cfg["reference_files"]
    mode = meta["mode"].lower()
    gain = meta["gain"].lower()
    for key in ("%s_%s_%s" % (role, mode, gain), "%s_%s" % (role, mode), role):
        if key in refs and refs[key]:
            return refs[key]
    return None


# --------------------------------------------------------------------------- #
# Calibration steps  (each returns the modified data array; updates prov dict)
# --------------------------------------------------------------------------- #
def step_onboard_reversal(data, meta, cfg, refs_cache, prov):
    if not (cfg["steps"].get("onboard_table_reversal") and
            meta["mode"] == "GLOBAL" and meta["calib_on"]):
        prov["CAL_ONBD"] = "SKIPPED"
        return data
    path = _require(cfg["reference_files"].get("onboard_calib_table"),
                    "onboard calib table", "onboard_table_reversal")
    tbl = fits.getdata(path).astype(np.float64)
    prov["CAL_ONBD"] = "APPLIED"
    log.info("  [1] onboard calibration table re-added (GLOBAL, CALIB=ON)")
    return data + tbl


def step_bias(data, meta, cfg, refs_cache, prov):
    if not cfg["steps"].get("bias_subtraction") or meta["mode"] != "ROLLING":
        prov["CAL_BIAS"] = "SKIPPED"
        if meta["mode"] == "GLOBAL":
            log.info("  [2] bias subtraction SKIPPED (GLOBAL: CQS reset done onboard)")
        return data
    path = _require(ref_for(cfg, "bias", meta), "bias frame", "bias_subtraction")
    bias = fits.getdata(path).astype(np.float64)
    prov["CAL_BIAS"] = "APPLIED"
    log.info("  [2] bias subtracted (%s)", Path(path).name)
    return data - bias


def step_dark(data, meta, cfg, refs_cache, prov):
    if not cfg["steps"].get("dark_subtraction"):
        prov["CAL_DARK"] = "SKIPPED"
        return data
    path = ref_for(cfg, "dark", meta)
    if not path or not Path(path).is_file():
        prov["CAL_DARK"] = "SKIPPED(no-ref)"
        log.warning("  [3] dark frame missing; skipped")
        return data
    dark = fits.getdata(path).astype(np.float64)
    prov["CAL_DARK"] = "APPLIED"
    log.info("  [3] dark subtracted (%s; ~no-op, DRACO dark ~0)", Path(path).name)
    return data - dark


def step_flat(data, meta, cfg, refs_cache, prov, mask):
    if not cfg["steps"].get("flat_field_correction"):
        prov["CAL_FLAT"] = "SKIPPED"
        return data
    path = _require(ref_for(cfg, "flat", meta), "flat field", "flat_field_correction")
    flat = fits.getdata(path).astype(np.float64)
    bad = flat <= 0
    if bad.any():
        flat = flat.copy()
        flat[bad] = np.nan
        mask |= bad
    prov["CAL_FLAT"] = "APPLIED"
    log.info("  [4] flat-field divided (%s)", Path(path).name)
    with np.errstate(invalid="ignore", divide="ignore"):
        return data / flat


def lut_apply(data, meta, cfg, refs_cache, extrapolate=False):
    """Region-segmented DN->electron LUT interpolation (no provenance side-effects).

    extrapolate=True linearly extrapolates beyond the LUT DN domain instead of
    clamping (np.interp default clamps to the end values).  This matters when the
    LUT is applied to bias-subtracted data whose background dips below DN=0 -
    clamping would zero the whole background and destroy its noise statistics.
    """
    path = _require(ref_for(cfg, "lut", meta), "DN->e LUT", "dn_to_electrons")
    regions = refs_cache.setdefault("lut:" + str(path), load_lut(path))
    axis = cfg["steps"].get("lut_region_axis", "sample")
    out = np.array(data, dtype=np.float64)
    for (lo, hi), (xp, fp) in regions.items():
        sl = (slice(None), slice(lo, hi + 1)) if axis == "sample" else (slice(lo, hi + 1), slice(None))
        seg = data[sl]
        vals = np.interp(seg, xp, fp)
        if extrapolate:
            # linear extension using the LUT end slopes
            lo_slope = (fp[1] - fp[0]) / (xp[1] - xp[0])
            hi_slope = (fp[-1] - fp[-2]) / (xp[-1] - xp[-2])
            below = seg < xp[0]; above = seg > xp[-1]
            vals[below] = fp[0] + (seg[below] - xp[0]) * lo_slope
            vals[above] = fp[-1] + (seg[above] - xp[-1]) * hi_slope
        out[sl] = vals
    return out


def step_dn_to_e(data, meta, cfg, refs_cache, prov):
    if not cfg["steps"].get("dn_to_electrons"):
        prov["CAL_LUT"] = "SKIPPED"
        return data
    path = ref_for(cfg, "lut", meta)
    out = lut_apply(data, meta, cfg, refs_cache)
    dn_in = data
    if meta["mode"] == "GLOBAL":          # special-case: exact DN==0 -> 0 electrons
        out[dn_in == 0] = 0.0
    prov["CAL_LUT"] = "APPLIED"
    log.info("  [5] DN->electrons via region LUT (%s, axis=%s)", Path(path).name,
             cfg["steps"].get("lut_region_axis", "sample"))
    return out


def step_radiance(data, meta, cfg, prov):
    if not cfg["steps"].get("electrons_to_radiance"):
        prov["CAL_RAD"] = "SKIPPED"
        return data
    rd = meta["rdidymos"] or _f({"x": cfg.get("constants", {}).get("rdidymos")}, "x") \
         or cfg.get("constants", {}).get("rdidymos", 4.11e8)
    exp = meta["exptime"] or 1.0
    prov["CAL_RAD"] = "APPLIED"
    prov["RDIDYMOS"] = rd
    prov["EXPTIME"] = exp
    log.info("  [6] electrons->radiance (RDIDYMOS=%.3g, EXPTIME=%.5g)", rd, exp)
    with np.errstate(invalid="ignore", divide="ignore"):
        return data / (rd * exp)


def build_mask(raw, meta, cfg, refs_cache):
    """Sentinel + saturation + reference bad-pixel mask (computed from RAW DN)."""
    mask = np.zeros(raw.shape, dtype=bool)
    if not cfg["steps"].get("bad_pixel_masking"):
        return mask
    mask |= (raw == meta["pxoutwin"])     # out-of-window padding
    mask |= (raw == meta["mispxval"])     # missing pixels
    sat = cfg.get("constants", {}).get("saturation_dn", SATURATION_DN_DEFAULT)
    mask |= (raw >= sat)                   # saturated
    bp = cfg["reference_files"].get("bad_pixels")
    if bp and Path(bp).is_file():
        bpm = fits.getdata(bp)
        mask |= (bpm != 0)
    return mask


# --------------------------------------------------------------------------- #
# Optional Step 8 — rolling-shutter distortion (approximation)
# --------------------------------------------------------------------------- #
def step_rolling_shutter(data, meta, cfg, prov):
    if not (cfg["steps"].get("rolling_shutter_correction") and meta["mode"] == "ROLLING"):
        prov["CAL_RS"] = "SKIPPED"
        return data
    if ndi is None:
        log.warning("  [8] scipy unavailable; rolling-shutter correction skipped")
        prov["CAL_RS"] = "SKIPPED(no-scipy)"
        return data
    nrows = data.shape[0]
    smear = meta["smeary"]                       # approx total smear in rows (pixels)
    # per-row shift grows linearly with row readout order
    shifts = (np.arange(nrows) / max(nrows - 1, 1)) * smear
    out = data.copy()
    for i in range(nrows):
        if shifts[i]:
            out[i, :] = ndi.shift(data[i, :], -shifts[i], order=1, mode="nearest")
    prov["CAL_RS"] = "APPLIED(approx,SMEARINY=%.3g)" % smear
    log.warning("  [8] rolling-shutter approx applied (header smear; SPICE not used)")
    return out


# --------------------------------------------------------------------------- #
# Per-file pipeline
# --------------------------------------------------------------------------- #
def run_pipeline(raw_path, cfg, refs_cache):
    with fits.open(raw_path) as hdul:
        header = hdul[0].header.copy()
        raw = hdul[0].data.astype(np.float64)
    meta = classify_image(header)

    if meta["obstype"] in ("DARK", "BIAS"):
        log.info("SKIP (calibration frame OBSTYPE=%s): %s", meta["obstype"], raw_path.name)
        return None
    if meta["badimage"]:
        log.warning("BADIMAGE=TRUE flagged: %s (processing anyway)", raw_path.name)

    log.info("Calibrating %s  [mode=%s gain=%s calib=%s]",
             raw_path.name, meta["mode"], meta["gain"], "ON" if meta["calib_on"] else "OFF")

    prov = {}
    mask = build_mask(raw, meta, cfg, refs_cache)
    lut_stage = cfg["steps"].get("lut_stage", "raw")   # 'raw' (correct) | 'post_bias' (legacy)

    data = raw
    data = step_onboard_reversal(data, meta, cfg, refs_cache, prov)   # DN domain

    if lut_stage == "raw" and cfg["steps"].get("dn_to_electrons"):
        # CORRECT ORDER: linearize raw DN -> electrons first (within LUT domain),
        # then subtract bias/dark in ELECTRON space. Avoids clamping the
        # sub-bias background to zero.
        data = lut_apply(data, meta, cfg, refs_cache)
        if meta["mode"] == "GLOBAL":
            data[raw == 0] = 0.0
        prov["CAL_LUT"] = "APPLIED(raw-stage)"
        log.info("  [5] DN->electrons (raw-stage linearization)")
        # bias (ROLLING only), converted to electrons via the same LUT
        if cfg["steps"].get("bias_subtraction") and meta["mode"] == "ROLLING":
            bpath = _require(ref_for(cfg, "bias", meta), "bias frame", "bias_subtraction")
            bias_e = lut_apply(fits.getdata(bpath).astype(np.float64), meta, cfg, refs_cache,
                               extrapolate=True)
            data = data - bias_e
            prov["CAL_BIAS"] = "APPLIED(electrons)"
            log.info("  [2] bias subtracted in electron space (%s)", Path(bpath).name)
        else:
            prov["CAL_BIAS"] = "SKIPPED"
            if meta["mode"] == "GLOBAL":
                log.info("  [2] bias SKIPPED (GLOBAL: CQS reset done onboard)")
        # dark (electrons; ~0 for DRACO)
        dpath = ref_for(cfg, "dark", meta)
        if cfg["steps"].get("dark_subtraction") and dpath and Path(dpath).is_file():
            dark_e = lut_apply(fits.getdata(dpath).astype(np.float64), meta, cfg, refs_cache,
                               extrapolate=True)
            data = data - dark_e
            prov["CAL_DARK"] = "APPLIED(electrons)"
        else:
            prov["CAL_DARK"] = "SKIPPED"
        data = step_flat(data, meta, cfg, refs_cache, prov, mask)
        data = step_radiance(data, meta, cfg, prov)
    else:
        # LEGACY ORDER: bias/dark/flat in DN, then LUT (clamps sub-bias to 0).
        data = step_bias(data, meta, cfg, refs_cache, prov)
        data = step_dark(data, meta, cfg, refs_cache, prov)
        data = step_flat(data, meta, cfg, refs_cache, prov, mask)
        data = step_dn_to_e(data, meta, cfg, refs_cache, prov)
        data = step_radiance(data, meta, cfg, prov)
    data = step_rolling_shutter(data, meta, cfg, prov)

    return data.astype(np.float32), mask.astype(np.uint8), header, prov, meta


def write_output(out_dir, raw_path, data, mask, header, prov, cfg):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / (raw_path.stem + "_cal.fits")
    if out_path.exists() and not cfg["output"].get("overwrite_existing", False):
        log.warning("exists, skipping (overwrite_existing=false): %s", out_path.name)
        return out_path

    hdr = header.copy()
    for k, v in prov.items():
        try:
            hdr[k[:8]] = v
        except Exception:
            pass
    hdr["BUNIT"] = "W/(m2 sr)" if prov.get("CAL_RAD") == "APPLIED" else "electron"
    hdr["PIPELINE"] = "draco_calibrate.py"
    hdr["PY_VER"] = sys.version.split()[0]

    if cfg["output"].get("write_mask_extension", True):
        # Multi-extension FITS: empty primary + named 'SCI' image + 'MASK'.
        # (Many FITS readers require the science HDU of a multi-image file to
        #  be named 'SCI'.)
        _STRUCT = {"SIMPLE", "BITPIX", "NAXIS", "NAXIS1", "NAXIS2", "EXTEND",
                   "PCOUNT", "GCOUNT", "XTENSION", "EXTNAME", "BSCALE", "BZERO"}
        primary = fits.PrimaryHDU()
        for card in hdr.cards:
            if card.keyword and card.keyword not in _STRUCT:
                try:
                    primary.header[card.keyword] = (card.value, card.comment)
                except Exception:
                    pass
        sci = fits.ImageHDU(data=data, name="SCI")
        for card in hdr.cards:
            if card.keyword and card.keyword not in _STRUCT:
                try:
                    sci.header[card.keyword] = (card.value, card.comment)
                except Exception:
                    pass
        mhdu = fits.ImageHDU(data=mask, name="MASK")
        hdus = [primary, sci, mhdu]
    else:
        # Single-image file: science image in the primary HDU (no SCI needed).
        hdus = [fits.PrimaryHDU(data=data, header=hdr)]
    fits.HDUList(hdus).writeto(out_path, overwrite=True)
    log.info("  -> wrote %s  (%d bad px)", out_path.name, int(mask.sum()))
    return out_path


def validate(out_data, mask, raw_path, cal_root):
    """Compare to official _rad/_iof product if present (correlation + scale)."""
    stem = raw_path.stem.replace("_raw", "")
    cands = list(Path(cal_root).rglob(stem + "_rad.fits")) + \
            list(Path(cal_root).rglob(stem + "_iof.fits"))
    if not cands:
        log.info("  validate: no official product found for %s", stem)
        return
    off = fits.getdata(cands[0]).astype(np.float64)
    good = (mask == 0) & np.isfinite(out_data) & np.isfinite(off)
    x = out_data[good].ravel(); y = off[good].ravel()
    if x.std() > 0 and y.std() > 0:
        r = np.corrcoef(x, y)[0, 1]
        a = np.polyfit(x, y, 1)[0]
        log.info("  validate vs %s : corr=%.4f  scale(official/mine)=%.4g",
                 cands[0].name, r, a)


def main():
    ap = argparse.ArgumentParser(description="DART DRACO raw->calibrated pipeline")
    ap.add_argument("--config", required=True)
    ap.add_argument("--limit", type=int, default=0, help="process at most N files")
    ap.add_argument("--validate-against", default=None,
                    help="root dir of official data_dracocal products to compare against")
    args = ap.parse_args()

    cfg = load_config(args.config)
    in_dir = Path(cfg["pipeline"]["input_dir"])
    out_dir = Path(cfg["pipeline"]["output_dir"])
    refs_cache = {}

    files = sorted(in_dir.rglob("*_raw.fits")) or sorted(in_dir.rglob("*.fits"))
    if args.limit:
        files = files[:args.limit]
    log.info("Found %d raw FITS under %s", len(files), in_dir)

    n_ok = n_skip = n_err = 0
    for fp in files:
        try:
            result = run_pipeline(fp, cfg, refs_cache)
            if result is None:
                n_skip += 1
                continue
            data, mask, header, prov, meta = result
            write_output(out_dir, fp, data, mask, header, prov, cfg)
            if args.validate_against:
                validate(data, mask, fp, args.validate_against)
            n_ok += 1
        except FileNotFoundError as e:
            log.error("%s\n%s", fp.name, e)
            n_err += 1
        except Exception as e:
            log.exception("FAILED %s: %s", fp.name, e)
            n_err += 1

    log.info("Done. calibrated=%d  skipped=%d  errors=%d", n_ok, n_skip, n_err)


if __name__ == "__main__":
    main()
