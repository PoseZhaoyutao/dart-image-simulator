#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Build time-aligned indices from the manifest:
  1. dart_timeline.csv  -- ALL images (raw + cal) sorted by acquisition time,
     one row per image, with UTC, ranges, sub-spacecraft point, phase, new name.
  2. dart_raw_cal_pairs.csv -- raw & cal images of the SAME acquisition (matched
     on the SCLK 'core' id) placed side by side, sorted by time. Shows which raw
     frames have a calibrated counterpart and vice-versa.
"""
import csv, argparse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="dart_manifest.csv")
    ap.add_argument("--timeline", default="dart_timeline.csv")
    ap.add_argument("--pairs", default="dart_raw_cal_pairs.csv")
    args = ap.parse_args()

    with open(args.manifest, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    # ---- timeline (all images by UTC) ----
    tl = [r for r in rows if r["utc"]]
    tl.sort(key=lambda r: (r["utc"], r["suffix"]))
    cols = ["utc", "suffix", "phase", "core", "range_dimorphos_km", "range_didymos_km",
            "subsc_lat_deg", "subsc_lon_deg", "earth_j2000_x_km", "earth_j2000_y_km",
            "earth_j2000_z_km", "new_base", "old_base", "dir", "status"]
    with open(args.timeline, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader(); w.writerows(tl)

    # ---- raw/cal pairing on core ----
    by_core = {}
    for r in rows:
        by_core.setdefault(r["core"], {})[r["suffix"]] = r
    paired = []
    for core, d in by_core.items():
        raw = d.get("raw"); cal = d.get("rad") or d.get("iof")
        ref = raw or cal
        paired.append({
            "core": core,
            "utc": ref["utc"],
            "phase": ref["phase"],
            "has_raw": "Y" if raw else "",
            "has_cal": ("Y(%s)" % cal["suffix"]) if cal else "",
            "range_dimorphos_km": ref["range_dimorphos_km"],
            "subsc_lat_deg": ref["subsc_lat_deg"],
            "subsc_lon_deg": ref["subsc_lon_deg"],
            "raw_new_base": raw["new_base"] if raw else "",
            "cal_new_base": cal["new_base"] if cal else "",
        })
    paired.sort(key=lambda r: r["utc"])
    pcols = ["utc", "phase", "core", "has_raw", "has_cal", "range_dimorphos_km",
             "subsc_lat_deg", "subsc_lon_deg", "raw_new_base", "cal_new_base"]
    with open(args.pairs, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=pcols)
        w.writeheader(); w.writerows(paired)

    both = sum(1 for r in paired if r["has_raw"] and r["has_cal"])
    only_raw = sum(1 for r in paired if r["has_raw"] and not r["has_cal"])
    only_cal = sum(1 for r in paired if r["has_cal"] and not r["has_raw"])
    print("timeline rows: %d -> %s" % (len(tl), args.timeline))
    print("unique acquisitions: %d  (raw+cal: %d, raw-only: %d, cal-only: %d) -> %s"
          % (len(paired), both, only_raw, only_cal, args.pairs))


if __name__ == "__main__":
    main()
