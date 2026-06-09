#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Wire draco_calibrate.py output (`<dart_core>_raw_cal.fits`) into the
timestamp+position naming scheme from dart_build_manifest.py.

Each calibrated FITS is matched to the RAW row in the manifest by its SCLK
'core' id; the raw row's `new_base` is reused with the trailing `_raw`
replaced by a calibrated label (default `_cal`), so the calibrated product
gets the SAME timestamp+position stem as its raw/rad/iof siblings, e.g.:

  dart_0399327230_13828_02_raw_cal.fits
    -> 20220827T201401_340__EJ2000_..._DimRel_..._rDim..._lat.._lon.._0399327230_13828_02_cal.fits

Default is a DRY RUN. Use --apply to rename in place, or --copy-to DIR to copy.

  python dart_rename_calibrated.py --manifest dart_manifest.csv --cal-dir calibrated_239
  python dart_rename_calibrated.py --manifest dart_manifest.csv --cal-dir calibrated_239 --apply
"""
import argparse, csv, os, re, sys, shutil

RAW_CAL_RE = re.compile(r"^dart_(?P<core>.+)_raw_cal\.fits$", re.IGNORECASE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--cal-dir", required=True, help="dir with *_raw_cal.fits outputs")
    ap.add_argument("--label", default="cal", help="suffix label for calibrated products")
    ap.add_argument("--apply", action="store_true", help="rename in place (default: dry run)")
    ap.add_argument("--copy-to", default=None, help="copy renamed files here instead of renaming")
    ap.add_argument("--reverse-map", default="dart_cal_rename_reverse_map.csv")
    args = ap.parse_args()
    if args.copy_to:
        args.apply = True

    # core -> raw new_base
    raw_new = {}
    with open(args.manifest, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["suffix"] == "raw" and r["new_base"]:
                raw_new[r["core"]] = r["new_base"]

    renamed = missing = collisions = 0
    rev = []
    out_dir = args.copy_to or args.cal_dir
    if args.copy_to:
        os.makedirs(args.copy_to, exist_ok=True)

    for fn in sorted(os.listdir(args.cal_dir)):
        m = RAW_CAL_RE.match(fn)
        if not m:
            continue
        core = m.group("core")
        base = raw_new.get(core)
        if not base:
            missing += 1
            sys.stderr.write("NO_MANIFEST_MATCH core=%s (%s)\n" % (core, fn))
            continue
        new_name = base[:-4] + "_" + args.label + ".fits" if base.endswith("_raw") \
            else base + "_" + args.label + ".fits"
        src = os.path.join(args.cal_dir, fn)
        dst = os.path.join(out_dir, new_name)
        if os.path.exists(dst):
            collisions += 1
            sys.stderr.write("COLLISION %s -> %s\n" % (fn, new_name))
            continue
        if args.apply:
            if args.copy_to:
                shutil.copy2(src, dst)
            else:
                os.rename(src, dst)
        rev.append((new_name, fn, out_dir))
        renamed += 1

    with open(args.reverse_map, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["new_name", "old_name", "dir"]); w.writerows(rev)

    mode = "APPLIED" if args.apply else "DRY-RUN"
    sys.stderr.write("[%s] calibrated renamed:%d  no-match:%d  collisions:%d  (reverse map: %s)\n"
                     % (mode, renamed, missing, collisions, args.reverse_map))
    if not args.apply:
        sys.stderr.write("Dry run. Re-run with --apply (in place) or --copy-to DIR.\n")
    if rev:
        sys.stderr.write("e.g. %s\n  -> %s\n" % (rev[0][1], rev[0][0]))


if __name__ == "__main__":
    main()
