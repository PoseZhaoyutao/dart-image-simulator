"""Experiment 5: quantify the attitude error of the roll=0 fallback against the
onboard star-tracker quaternion and the ground-reconstructed CK attitude.

The current simulator projects the star catalog with the header boresight
(BORERA/BOREDEC) and roll = 0 (a documented fallback). But every DART/DRACO raw
header also carries SOCQUAT (the onboard cam->J2000 attitude quaternion, full
orientation including roll), and NAIF publishes a reconstructed CK. This script
turns the paper's hand-wavy "roll=0 is only a prototype" caveat into numbers:

  1. roll the fallback discards: extract the residual roll about the boresight
     from SOCQUAT, and the resulting Tycho-2 star pixel displacement when the
     same in-FOV stars are projected at roll=0 vs roll=phi (reusing the exact
     simulator projection `project_icrs_to_detector`).
  2. onboard star-tracker error: for the frames inside the impact-day CK coverage
     (last ~48 s), compare the onboard SOCQUAT attitude to the reconstructed CK
     attitude (pxform DART_DRACO->J2000) -> arcsec-level pointing/total error.

Pixel-residual magnitude is robust to the roll sign convention. Outputs under
--output-dir: per_frame.csv, summary.json, fig_roll_and_shift.(png|svg).
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from astropy.io import fits  # noqa: E402

from adsunet.tycho2_catalog import (  # noqa: E402
    load_tycho2_catalog,
    project_icrs_to_detector,
    query_tycho2_in_dart_fov,
)
from adsunet.dart_raw_simulator import image_shape_from_header  # noqa: E402

AUX = Path(r"E:/Datasets/DART/spice_aux")
DEFAULT_CK = PROJECT_ROOT / "output" / "spice_kernels" / "ck" / "dart_2022_269_2022_269_spc_v04.bc"


def radec_to_unit(ra_deg: float, dec_deg: float) -> np.ndarray:
    ra, dec = math.radians(ra_deg), math.radians(dec_deg)
    return np.array([math.cos(dec) * math.cos(ra), math.cos(dec) * math.sin(ra), math.sin(dec)])


def unit_to_radec(v: np.ndarray) -> tuple[float, float]:
    ra = math.degrees(math.atan2(v[1], v[0])) % 360.0
    dec = math.degrees(math.asin(max(-1.0, min(1.0, v[2]))))
    return ra, dec


def rollzero_cam_to_j2000(bore_ra: float, bore_dec: float) -> np.ndarray:
    """Camera->J2000 matrix for the roll=0 tangent-plane convention (boresight = -Z)."""
    b = radec_to_unit(bore_ra, bore_dec)
    ra, dec = math.radians(bore_ra), math.radians(bore_dec)
    east = np.array([-math.sin(ra), math.cos(ra), 0.0])
    north = np.array([-math.sin(dec) * math.cos(ra), -math.sin(dec) * math.sin(ra), math.cos(dec)])
    x_cam, y_cam, z_cam = -east, -north, -b  # matches x=cx-xi, y=cy-eta with -Z boresight
    return np.column_stack([x_cam, y_cam, z_cam])


def align_rotation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Rotation matrix taking unit vector a onto unit vector b (Rodrigues)."""
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    s = float(np.linalg.norm(v))
    if s < 1e-12:
        return np.eye(3) if c > 0 else -np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / (s * s))


def rotation_angle_deg(R: np.ndarray) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(R) - 1.0) / 2.0))))


def roll_from_socquat(M_soc: np.ndarray, bore_ra: float, bore_dec: float) -> float:
    """Residual roll (deg) about the boresight after aligning SOCQUAT boresight to header boresight."""
    M_A = rollzero_cam_to_j2000(bore_ra, bore_dec)
    b_A = radec_to_unit(bore_ra, bore_dec)
    b_soc = -M_soc[:, 2]
    R_align = align_rotation(b_soc, b_A)
    resid = M_A.T @ (R_align @ M_soc)
    return math.degrees(math.atan2(resid[1, 0], resid[0, 0]))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-dir", default=r"E:/Datasets/DART/data_dracoraw/terminal/2022/269")
    p.add_argument("--glob", default="*_raw.fits")
    p.add_argument("--max-frames", type=int, default=900)
    p.add_argument("--tail", type=int, default=0, help="if >0, use the last N frames (near impact, CK coverage)")
    p.add_argument("--ck", type=Path, default=DEFAULT_CK)
    p.add_argument("--tycho2-cache", default=str(PROJECT_ROOT / "output/tycho2_cache/tycho2_main_catalog.npz"))
    p.add_argument("--tycho2-mag-limit", type=float, default=12.5)
    p.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "output" / "exp5_spice_attitude_compare")
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    import spiceypy as sp
    for k in ["naif0012.tls", "dart_sclk_0204.tsc", "dart_009.tf"]:
        sp.furnsh(str(AUX / k))
    sp.furnsh(str(args.ck))
    # CK coverage window.
    ck_lo = ck_hi = None
    for cid in sp.ckobj(str(args.ck)):
        cov = sp.ckcov(str(args.ck), cid, False, "INTERVAL", 0.0, "TDB")
        for i in range(sp.wncard(cov)):
            a, b = sp.wnfetd(cov, i)
            ck_lo = a if ck_lo is None else min(ck_lo, a)
            ck_hi = b if ck_hi is None else max(ck_hi, b)
    print(f"[exp5] CK coverage ET {ck_lo} .. {ck_hi}")

    catalog = load_tycho2_catalog(cache_path=args.tycho2_cache, mag_limit=args.tycho2_mag_limit)

    all_paths = sorted(glob.glob(str(Path(args.raw_dir) / args.glob)))
    if int(args.tail) > 0:
        paths = all_paths[-int(args.tail):]
    else:
        paths = all_paths[: max(1, int(args.max_frames))]
    rows = []
    for path in paths:
        h = fits.getheader(path)
        try:
            et = float(h["ACQTM_ET"])
            soc = [float(h["SOCQUATA"]), float(h["SOCQUATX"]), float(h["SOCQUATY"]), float(h["SOCQUATZ"])]
            bore_ra, bore_dec = float(h["BORERA"]), float(h["BOREDEC"])
        except (KeyError, ValueError, TypeError):
            continue
        M_soc = np.array(sp.q2m(soc))
        roll_deg = roll_from_socquat(M_soc, bore_ra, bore_dec)
        # onboard SOCQUAT boresight vs header boresight (the documented ~0.3 deg offset).
        bore_off_deg = rotation_angle_deg(
            align_rotation(-M_soc[:, 2], radec_to_unit(bore_ra, bore_dec))
        )

        # Tycho-2 in-FOV star pixel displacement: roll=0 vs roll=phi (real stars).
        shape = image_shape_from_header(h)
        star_med = star_max = float("nan")
        n_stars = 0
        try:
            stars = query_tycho2_in_dart_fov(catalog, h, mag_limit=args.tycho2_mag_limit, roll_deg=0.0)
            if stars:
                ra = np.array([s.ra_deg for s in stars])
                dec = np.array([s.dec_deg for s in stars])
                x0, y0 = project_icrs_to_detector(ra, dec, h, shape, roll_deg=0.0)
                xr, yr = project_icrs_to_detector(ra, dec, h, shape, roll_deg=roll_deg)
                d = np.hypot(xr - x0, yr - y0)
                star_med, star_max, n_stars = float(np.median(d)), float(np.max(d)), int(d.size)
        except Exception:
            pass

        # Onboard vs reconstructed CK (only inside CK coverage).
        ck_total = ck_bore = float("nan")
        in_ck = ck_lo is not None and ck_lo <= et <= ck_hi
        if in_ck:
            try:
                M_ck = np.array(sp.pxform("DART_DRACO", "J2000", et))
                ck_total = rotation_angle_deg(M_soc.T @ M_ck) * 3600.0  # arcsec
                ck_bore = rotation_angle_deg(align_rotation(-M_soc[:, 2], -M_ck[:, 2])) * 3600.0
            except Exception:
                in_ck = False

        rows.append({
            "stem": Path(path).name,
            "et": et,
            "roll_deg": roll_deg,
            "boresight_offset_deg": bore_off_deg,
            "star_shift_median_px": star_med,
            "star_shift_max_px": star_max,
            "n_stars": n_stars,
            "in_ck": int(in_ck),
            "ck_total_err_arcsec": ck_total,
            "ck_boresight_err_arcsec": ck_bore,
        })
    sp.kclear()

    import csv
    cols = list(rows[0].keys())
    with (out_dir / "per_frame.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    roll = np.array([r["roll_deg"] for r in rows])
    shift = np.array([r["star_shift_median_px"] for r in rows if r["n_stars"] > 0])
    shift_max = np.array([r["star_shift_max_px"] for r in rows if r["n_stars"] > 0])
    ck_rows = [r for r in rows if r["in_ck"]]
    summary = {
        "n_frames": len(rows),
        "roll_deg": {"median_abs": float(np.median(np.abs(roll))), "p95_abs": float(np.percentile(np.abs(roll), 95)),
                     "max_abs": float(np.max(np.abs(roll)))},
        "boresight_offset_deg_median": float(np.median([r["boresight_offset_deg"] for r in rows])),
        "tycho2_star_shift_px_rollzero_vs_onboard": {
            "frames_with_stars": int(shift.size),
            "median_of_frame_median": float(np.median(shift)) if shift.size else None,
            "median_of_frame_max": float(np.median(shift_max)) if shift_max.size else None,
            "overall_max": float(np.max(shift_max)) if shift_max.size else None,
        },
        "onboard_vs_ck_arcsec": {
            "n_ck_frames": len(ck_rows),
            "total_err_median": float(np.median([r["ck_total_err_arcsec"] for r in ck_rows])) if ck_rows else None,
            "boresight_err_median": float(np.median([r["ck_boresight_err_arcsec"] for r in ck_rows])) if ck_rows else None,
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        et0 = np.array([r["et"] for r in rows])
        order = np.argsort(et0)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        axes[0].plot((et0[order] - et0.min()) / 60.0, roll[order], lw=1.2, color="#2E4780")
        axes[0].set_xlabel("Minutes into terminal sequence")
        axes[0].set_ylabel("Onboard roll about boresight (deg)")
        axes[0].set_title("Roll discarded by the roll=0 fallback")
        axes[0].grid(True, alpha=0.25)
        if shift_max.size:
            axes[1].hist(shift_max, bins=40, color="#1B8A8F", alpha=0.85)
            axes[1].set_xlabel("Per-frame max Tycho-2 star shift, roll=0 vs onboard (px)")
            axes[1].set_ylabel("Frames")
            axes[1].set_title("Star displacement from ignoring roll")
            axes[1].grid(True, alpha=0.25)
        fig.tight_layout()
        for ext in ("png", "svg"):
            fig.savefig(out_dir / f"fig_roll_and_shift.{ext}", dpi=160, bbox_inches="tight")
        plt.close(fig)
    except Exception as exc:
        print(f"[warn] figure skipped: {exc}")

    print("[exp5] summary:")
    print(json.dumps(summary, indent=2))
    print(f"[exp5] artifacts in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
