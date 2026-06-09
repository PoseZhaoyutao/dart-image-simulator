#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Apply the renames described in the manifest CSV produced by dart_build_manifest.py.

For each image row with status == 'ok' and a non-empty new_base, this renames the
three files of the triple in place:
        <old_base>.fits -> <new_base>.fits
        <old_base>.png  -> <new_base>.png
        <old_base>.xml  -> <new_base>.xml
and updates the <file_name> references INSIDE the (renamed) XML label so the PDS4
label stays internally consistent.

Safety:
  * default is --dry-run (prints what would happen, touches nothing).
  * pass --apply to actually rename.
  * refuses to overwrite an existing destination; logs collisions.
  * a reverse map (new -> old) is written so the operation is fully reversible.

Usage:
    python dart_apply_rename.py --manifest dart_manifest.csv            # dry run
    python dart_apply_rename.py --manifest dart_manifest.csv --apply    # do it
"""
import os, csv, sys, argparse, shutil

EXTS = ("fits", "png", "xml")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--apply", action="store_true", help="perform renames (default: dry run)")
    ap.add_argument("--reverse-map", default="dart_rename_reverse_map.csv")
    ap.add_argument("--log", default="dart_rename.log")
    ap.add_argument("--filter-dir", default=None,
                    help="only process rows whose source dir matches this path")
    ap.add_argument("--copy-to", default=None,
                    help="non-destructive: COPY renamed files into this base dir "
                         "(mirroring the source tree) instead of renaming originals in place")
    ap.add_argument("--exts", default="fits,png,xml",
                    help="comma-separated extensions to rename (e.g. 'png' for browse images only)")
    args = ap.parse_args()
    if args.copy_to:
        args.apply = True  # copy mode always performs the copy
    exts = tuple(e.strip().lower() for e in args.exts.split(",") if e.strip())

    with open(args.manifest, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    renamed = skipped = collisions = missing = 0
    rev = []
    logf = open(args.log, "w", encoding="utf-8")

    def log(msg):
        logf.write(msg + "\n")

    filt = os.path.normpath(args.filter_dir) if args.filter_dir else None
    for r in rows:
        if r["status"] != "ok" or not r["new_base"]:
            skipped += 1
            log("SKIP(status=%s) %s" % (r["status"], r["old_base"]))
            continue
        d = r["dir"]; old = r["old_base"]; new = r["new_base"]
        if filt and os.path.normpath(d) != filt:
            continue
        if old == new:
            skipped += 1
            continue
        # destination dir: same dir (rename) or mirrored under --copy-to
        if args.copy_to:
            # mirror the source path under copy_to, dropping the drive prefix
            drive, tail = os.path.splitdrive(d)
            dest_dir = os.path.join(args.copy_to, tail.lstrip("\\/"))
            os.makedirs(dest_dir, exist_ok=True)
        else:
            dest_dir = d
        # verify selected-ext sources exist and none of the destinations exist
        srcs = {e: os.path.join(d, "%s.%s" % (old, e)) for e in exts}
        dsts = {e: os.path.join(dest_dir, "%s.%s" % (new, e)) for e in exts}
        missing_here = [e for e in exts if not os.path.isfile(srcs[e])]
        if missing_here:
            missing += 1
            log("MISSING %s : %s" % (old, missing_here))
            continue
        collide = [e for e in exts if os.path.exists(dsts[e])]
        if collide:
            collisions += 1
            log("COLLISION %s -> %s : %s" % (old, new, collide))
            continue

        if args.apply:
            for e in exts:
                if e == "xml":
                    # XML carries internal <file_name> refs -> rewrite them for the
                    # extensions that are actually being renamed.
                    with open(srcs["xml"], "r", encoding="utf-8", errors="replace") as xfh:
                        txt = xfh.read()
                    for ee in exts:
                        if ee != "xml":
                            txt = txt.replace("%s.%s" % (old, ee), "%s.%s" % (new, ee))
                    with open(dsts["xml"] if args.copy_to else srcs["xml"], "w",
                              encoding="utf-8") as xfh:
                        xfh.write(txt)
                    if not args.copy_to:
                        os.rename(srcs["xml"], dsts["xml"])
                else:
                    if args.copy_to:
                        shutil.copy2(srcs[e], dsts[e])
                    else:
                        os.rename(srcs[e], dsts[e])
        renamed += 1
        for e in exts:
            rev.append(("%s.%s" % (new, e), "%s.%s" % (old, e), d))
        if renamed % 5000 == 0:
            sys.stderr.write("  renamed %d images\n" % renamed); sys.stderr.flush()

    with open(args.reverse_map, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["new_name", "old_name", "dir"]); w.writerows(rev)
    logf.close()

    mode = "APPLIED" if args.apply else "DRY-RUN"
    sys.stderr.write(
        "\n[%s] images renamed: %d  skipped: %d  missing: %d  collisions: %d\n"
        % (mode, renamed, skipped, missing, collisions))
    sys.stderr.write("reverse map -> %s   log -> %s\n"
                     % (os.path.abspath(args.reverse_map), os.path.abspath(args.log)))
    if not args.apply:
        sys.stderr.write("This was a DRY RUN. Re-run with --apply to perform renames.\n")


if __name__ == "__main__":
    main()
