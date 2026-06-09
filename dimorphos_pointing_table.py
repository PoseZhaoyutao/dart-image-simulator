#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Extract DRACO pointing / Dimorphos-targeting metadata from a representative set
of FITS files and compile a table (CSV + Markdown), cross-checked against SPICE.

Pointing-relevant FITS keywords (verified to exist in DART DRACO headers):
  TARGET, SECTAR  : primary / secondary target names (Didymos / Dimorphos)
  OBSTYPE, MPHASE : observation type / mission phase
  BORERA, BOREDEC : camera boresight RA/Dec (deg, J2000)
  PXARCS          : pixel scale (arcsec/px)
  SOCQUAT{A,X,Y,Z}: instrument attitude quaternion (J2000->camera)
  DIM_X, DIM_Y    : SMART Nav Dimorphos centroid pixel (ground truth, when locked)
  DID_X, DID_Y    : SMART Nav Didymos centroid pixel
  SSCRNG, PSCRNG  : range to secondary (Dimorphos) / primary (Didymos) [km]
  SSUBLAT/LON     : sub-spacecraft lat/lon on the secondary
  REL_B_{X,Y,Z}   : relative position vector to secondary body
"""
import glob, os, re, csv
import numpy as np
import spiceypy as sp
from astropy.io import fits

BASE = r"E:/Datasets/DART"; AUX = os.path.join(BASE, "spice_aux")
for k in ["naif0012.tls", "dart_sclk_0204.tsc", "de432s.bsp",
          "didymos_barycenter_s205_v01.bsp", "didymos_system_008.tf", "didymos_system_15.tpc"]:
    sp.furnsh(os.path.join(AUX, k))
for k in ["dart_2022_231_2022_269_rec_v03.bsp", "dart_2022_269_2022_269_rec_v03.bsp",
          "didymos_system_s542_v01.bsp"]:
    sp.furnsh(os.path.join(BASE, k))

DART, DIDYMOS, DIMORPHOS = "-135", "920065803", "120065803"


def angsep_deg(ra1, d1, ra2, d2):
    v1 = sp.radrec(1, np.radians(ra1), np.radians(d1))
    v2 = sp.radrec(1, np.radians(ra2), np.radians(d2))
    return np.degrees(sp.vsep(v1, v2))


def radec(tgt, et):
    pos, _ = sp.spkpos(tgt, et, "J2000", "LT+S", DART)
    _, ra, dec = sp.recrad(pos)
    return np.degrees(ra), np.degrees(dec)


def collect():
    picks = []
    picks += sorted(glob.glob(BASE + "/data_dracoraw/approach/2022/239/*_raw.fits"))[:1]
    picks += sorted(glob.glob(BASE + "/data_dracoraw/approach/2022/260/*_raw.fits"))[:1]
    term = sorted(glob.glob(BASE + "/data_dracoraw/terminal/2022/269/*_raw.fits"))
    for idx in [0, 4000, 8000, 10980, 11500, 12180, 13399]:
        if idx < len(term):
            picks.append(term[idx])
    return picks


def main():
    rows = []
    for f in collect():
        h = fits.getheader(f)
        sclk = str(h.get("ACQTMSOC", "")).strip()
        try:
            c, s = sclk.split(":"); et = sp.scs2e(-135, "%s:%s" % (c, s))
            utc = sp.et2utc(et, "ISOC", 3)
        except Exception:
            et = None; utc = ""
        px = float(h.get("PXARCS", 1.02))
        bra = h.get("BORERA"); bdec = h.get("BOREDEC")
        sep_bore = sep_dimdid = ra_dim = dec_dim = None
        if et is not None and bra not in (None, ""):
            try:
                ra_did, dec_did = radec(DIDYMOS, et); ra_dim, dec_dim = radec(DIMORPHOS, et)
                sep_bore = angsep_deg(ra_did, dec_did, float(bra), float(bdec)) * 3600
                sep_dimdid = angsep_deg(ra_dim, dec_dim, ra_did, dec_did) * 3600
            except Exception:
                pass
        rng = h.get("SSCRNG")
        try: rng = float(rng)
        except Exception: rng = None
        rows.append({
            "file": os.path.basename(f),
            "utc": utc,
            "phase": h.get("MPHASE"), "obstype": h.get("OBSTYPE"),
            "secondary_target": h.get("SECTAR"),
            "range_dimorphos_km": ("%.1f" % rng) if rng and rng > 0 else "",
            "bore_ra_deg": bra, "bore_dec_deg": bdec, "pxscale_arcsec": px,
            "dim_x_px": h.get("DIM_X"), "dim_y_px": h.get("DIM_Y"),
            "did_x_px": h.get("DID_X"), "did_y_px": h.get("DID_Y"),
            "quat_a": h.get("SOCQUATA"), "quat_x": h.get("SOCQUATX"),
            "quat_y": h.get("SOCQUATY"), "quat_z": h.get("SOCQUATZ"),
            "spice_bore_target_sep_arcsec": ("%.1f" % sep_bore) if sep_bore is not None else "",
            "dimorphos_didymos_sep_arcsec": ("%.3f" % sep_dimdid) if sep_dimdid is not None else "",
            "dimorphos_didymos_sep_px": ("%.2f" % (sep_dimdid / px)) if sep_dimdid is not None else "",
            "dimorphos_separable": ("yes" if (sep_dimdid and sep_dimdid / px > 2) else "no(blended)")
                if sep_dimdid is not None else "",
            "groundtruth_dim_px": "yes" if str(h.get("DIM_X")) not in ("0", "", "None") else "no",
        })

    cols = list(rows[0].keys())
    with open("dimorphos_pointing_table.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(rows)

    # compact Markdown
    show = ["utc", "phase", "range_dimorphos_km", "dimorphos_didymos_sep_px",
            "dimorphos_separable", "dim_x_px", "dim_y_px", "groundtruth_dim_px",
            "spice_bore_target_sep_arcsec"]
    with open("dimorphos_pointing_table.md", "w", encoding="utf-8") as fh:
        fh.write("# DRACO pointing / Dimorphos-targeting metadata (representative frames)\n\n")
        fh.write("| " + " | ".join(show) + " |\n")
        fh.write("|" + "---|" * len(show) + "\n")
        for r in rows:
            fh.write("| " + " | ".join(str(r[k]) for k in show) + " |\n")
    print("wrote dimorphos_pointing_table.csv / .md  (%d frames)" % len(rows))
    for r in rows:
        print("  %-10s rng=%8s km  sep=%6s px  %-12s  DIM=(%s,%s) gt=%s" % (
            r["phase"], r["range_dimorphos_km"], r["dimorphos_didymos_sep_px"],
            r["dimorphos_separable"], r["dim_x_px"], r["dim_y_px"], r["groundtruth_dim_px"]))


if __name__ == "__main__":
    main()
