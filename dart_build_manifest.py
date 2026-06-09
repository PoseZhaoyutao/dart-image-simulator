#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
DART DRACO image organizer / manifest builder.

For every raw (data_dracoraw, *_raw) and calibrated (data_dracocal, *_rad) image
triple (.fits/.png/.xml), this:
  * reads the spacecraft-clock acquisition time (soc_acquisition_time) from the
    PDS4 XML label  -- this is the canonical, label-bug-independent time source,
  * converts SCLK -> ET -> UTC via the DART SCLK + leapsecond kernels,
  * computes, from the SPICE ephemeris kernels, at that epoch:
        - DART position relative to EARTH in the J2000 frame (x,y,z, km)
        - range from DART to DIMORPHOS (km)
        - range from DART to DIDYMOS   (km)
        - sub-spacecraft point on DIDYMOS  (planetocentric lat/lon, deg)
  * builds a new, timestamp+position encoded file name,
  * writes one row per image to a manifest CSV (dry run -- no files touched).

Usage:
    python dart_build_manifest.py --out manifest.csv [--limit N] [--dataset raw|cal|both]
"""
import os, re, csv, sys, argparse, math
import spiceypy as sp

BASE = r"E:/Datasets/DART"
AUX  = os.path.join(BASE, "spice_aux")

KERNELS = [
    os.path.join(AUX, "naif0012.tls"),                       # LSK leapseconds
    os.path.join(AUX, "dart_sclk_0204.tsc"),                 # SCLK
    os.path.join(AUX, "de432s.bsp"),                         # planets (Sun, Earth, SSB)
    os.path.join(AUX, "didymos_barycenter_s205_v01.bsp"),    # Didymos barycenter -> SSB
    os.path.join(AUX, "didymos_system_008.tf"),              # body-fixed frames
    os.path.join(AUX, "didymos_system_15.tpc"),              # radii / rotation
    os.path.join(BASE, "dart_2022_231_2022_269_rec_v03.bsp"),# DART trajectory
    os.path.join(BASE, "dart_2022_269_2022_269_rec_v03.bsp"),# DART impact day
    os.path.join(BASE, "didymos_system_s542_v01.bsp"),       # Didymos/Dimorphos
]

DART     = "-135"
EARTH    = "399"
DIDYMOS  = "920065803"
DIMORPHOS= "120065803"

# Fast regex extraction (avoids full XML parse over 113k files)
RE_SOC  = re.compile(r"<dart:soc_acquisition_time>\s*([0-9]+):([0-9]+)\s*</dart:soc_acquisition_time>")
RE_ACQ  = re.compile(r"<dart:acquisition_time>\s*([0-9]+):([0-9]+)\s*</dart:acquisition_time>")
RE_PHASE= re.compile(r"<dart:mission_phase>\s*([^<]+?)\s*</dart:mission_phase>")
RE_FITS = re.compile(r"<file_name>\s*([^<]+?\.fits)\s*</file_name>")


def furnish():
    for k in KERNELS:
        if not os.path.isfile(k):
            sys.exit("Missing kernel: %s" % k)
        sp.furnsh(k)


def read_label(xml_path):
    """Return (sclk_string, mission_phase, fits_filename) or None."""
    with open(xml_path, "r", encoding="utf-8", errors="replace") as fh:
        txt = fh.read()
    m = RE_SOC.search(txt) or RE_ACQ.search(txt)
    if not m:
        return None
    sclk = "%s:%s" % (m.group(1), m.group(2))
    phase = (RE_PHASE.search(txt) or [None, ""]) [1] if RE_PHASE.search(txt) else ""
    mf = RE_FITS.search(txt)
    fits = mf.group(1) if mf else None
    return sclk, phase, fits


def fmt_num(v):
    """Compact signed integer km, no plus sign, e.g. 11352115 or -6842505."""
    return "%d" % round(v)


def build_newname(utc_compact, x, y, z, dx, dy, dz, rdim, lat, lon, core, suffix, ext):
    # EJ2000   = DART position rel. EARTH    in J2000 (km)
    # DimRel   = DART position rel. DIMORPHOS in J2000 (km)   <- relative position vector
    # rDim     = |DimRel| range to Dimorphos (km)
    return (
        "%s__EJ2000_x%s_y%s_z%s__DimRel_x%s_y%s_z%s_km__rDim%skm__lat%.2f_lon%.2f__%s_%s.%s"
        % (utc_compact, fmt_num(x), fmt_num(y), fmt_num(z),
           fmt_num(dx), fmt_num(dy), fmt_num(dz),
           fmt_num(rdim), lat, lon, core, suffix, ext)
    )


def utc_compact(et):
    # 2022-08-27T20:14:01.340 -> 20220827T201401_340
    s = sp.et2utc(et, "ISOC", 3)            # YYYY-MM-DDTHH:MM:SS.mmm
    d, t = s.split("T")
    t, ms = t.split(".")
    return "%sT%s_%s" % (d.replace("-", ""), t.replace(":", ""), ms)


def process(dataset_dir, suffixes, limit, rows):
    """Walk one dataset dir, append rows. suffixes = e.g. ('raw',) or ('rad','iof')."""
    n = 0
    for root, _dirs, files in os.walk(dataset_dir):
        for fn in files:
            if not fn.endswith(".xml"):
                continue
            suffix = next((s for s in suffixes if fn.endswith("_%s.xml" % s)), None)
            if suffix is None:
                continue
            xml_path = os.path.join(root, fn)
            core = fn[5:-(len("_%s.xml" % suffix))] if fn.startswith("dart_") else fn[:-4]
            # core like 0399327230_13828_02
            rel = os.path.relpath(root, BASE).replace("\\", "/")
            parts = rel.split("/")
            phase = parts[1] if len(parts) > 1 else ""
            year  = parts[2] if len(parts) > 2 else ""
            doy   = parts[3] if len(parts) > 3 else ""

            info = read_label(xml_path)
            status = "ok"
            sclk = utc = ""
            x = y = z = dx = dy = dz = rdim = rdid = lat = lon = None
            newbase = ""
            if info is None:
                status = "no_sclk_in_label"
            else:
                sclk, _phase_lbl, _fits = info
                try:
                    et = sp.scs2e(int(DART), sclk)
                    utc = sp.et2utc(et, "ISOC", 3)
                    pe, _ = sp.spkpos(DART, et, "J2000", "NONE", EARTH)
                    x, y, z = pe[0], pe[1], pe[2]
                    pdim, _ = sp.spkpos(DART, et, "J2000", "LT+S", DIMORPHOS)
                    dx, dy, dz = pdim[0], pdim[1], pdim[2]    # rel. position vector
                    rdim = sp.vnorm(pdim)
                    pdid, _ = sp.spkpos(DART, et, "J2000", "LT+S", DIDYMOS)
                    rdid = sp.vnorm(pdid)
                    try:
                        spoint, _te, _sv = sp.subpnt("INTERCEPT/ELLIPSOID", "DIDYMOS",
                                                     et, "DIDYMOS_FIXED", "LT+S", DART)
                        _r, lonr, latr = sp.reclat(spoint)
                        lat = latr * sp.dpr()
                        lon = lonr * sp.dpr()
                    except Exception:
                        lat = lon = None
                    if None not in (x, y, z, dx, dy, dz, rdim, lat, lon):
                        uc = utc_compact(et)
                        newbase = build_newname(uc, x, y, z, dx, dy, dz,
                                                rdim, lat, lon, core, suffix, "")
                        newbase = newbase[:-1]  # strip trailing '.'
                    else:
                        status = "no_subpoint" if (x is not None) else "spice_partial"
                        if x is not None and lat is None:
                            uc = utc_compact(et)
                            newbase = ("%s__EJ2000_x%s_y%s_z%s__DimRel_x%s_y%s_z%s_km__rDim%skm__latNA_lonNA__%s_%s"
                                       % (uc, fmt_num(x), fmt_num(y), fmt_num(z),
                                          fmt_num(dx), fmt_num(dy), fmt_num(dz),
                                          fmt_num(rdim), core, suffix))
                except Exception as e:
                    status = "spice_err:" + str(e).strip().split("\n")[0][:60]

            rows.append({
                "dataset": os.path.basename(dataset_dir),
                "suffix": suffix, "phase": phase, "year": year, "doy": doy,
                "dir": root, "core": core, "old_base": fn[:-4],
                "sclk": sclk, "utc": utc,
                "earth_j2000_x_km": ("%.3f" % x) if x is not None else "",
                "earth_j2000_y_km": ("%.3f" % y) if y is not None else "",
                "earth_j2000_z_km": ("%.3f" % z) if z is not None else "",
                "dim_rel_x_km": ("%.3f" % dx) if dx is not None else "",
                "dim_rel_y_km": ("%.3f" % dy) if dy is not None else "",
                "dim_rel_z_km": ("%.3f" % dz) if dz is not None else "",
                "range_dimorphos_km": ("%.3f" % rdim) if rdim is not None else "",
                "range_didymos_km": ("%.3f" % rdid) if rdid is not None else "",
                "subsc_lat_deg": ("%.4f" % lat) if lat is not None else "",
                "subsc_lon_deg": ("%.4f" % lon) if lon is not None else "",
                "new_base": newbase,
                "status": status,
            })
            n += 1
            if n % 5000 == 0:
                sys.stderr.write("  %s: %d images\n" % (suffix, n)); sys.stderr.flush()
            if limit and n >= limit:
                return n
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="dart_manifest.csv")
    ap.add_argument("--limit", type=int, default=0, help="max images per dataset (0=all)")
    ap.add_argument("--dataset", choices=["raw", "cal", "both"], default="both")
    args = ap.parse_args()

    furnish()
    rows = []
    if args.dataset in ("raw", "both"):
        sys.stderr.write("Scanning RAW...\n")
        process(os.path.join(BASE, "data_dracoraw"), ("raw",), args.limit, rows)
    if args.dataset in ("cal", "both"):
        sys.stderr.write("Scanning CAL...\n")
        process(os.path.join(BASE, "data_dracocal"), ("rad", "iof"), args.limit, rows)

    cols = ["dataset", "suffix", "phase", "year", "doy", "dir", "core", "old_base",
            "sclk", "utc", "earth_j2000_x_km", "earth_j2000_y_km", "earth_j2000_z_km",
            "dim_rel_x_km", "dim_rel_y_km", "dim_rel_z_km",
            "range_dimorphos_km", "range_didymos_km", "subsc_lat_deg", "subsc_lon_deg",
            "new_base", "status"]
    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    ok = sum(1 for r in rows if r["status"] == "ok")
    sys.stderr.write("\nTotal images: %d  ok: %d  flagged: %d\n" % (len(rows), ok, len(rows) - ok))
    sys.stderr.write("Manifest -> %s\n" % os.path.abspath(args.out))


if __name__ == "__main__":
    main()
