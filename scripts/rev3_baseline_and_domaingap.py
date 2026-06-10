"""Rev-3: (a) classical constrained-PSF baseline on real_269 test (reviewer R1#4),
(b) empirical sim-vs-real domain-gap attribution.

(a) runs the candidate-constrained iterative PSF (the paper's classical method) on
the matched real-269 test patches and reports median/RMSE/p95 centroid error.

(b) fits an elliptical Gaussian to the target in matched sim and real test patches
and compares: PSF width (sigma), elongation (smear proxy), and background noise.
This converts the qualitative domain-gap attribution into numbers — quantifying PSF
shape mismatch and intra-frame smear as candidate sources of the residual gap.
"""
from __future__ import annotations
import json, math, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from astropy.io import fits
from adsunet.raw_centroid_benchmark import traditional_centroids_for_detection

OUT = ROOT / "output" / "rev3_baseline_domaingap"
SENT = (4095.0, 32767.0, -32768.0)


def clean(a):
    a = np.asarray(a, float); bad = ~np.isfinite(a)
    for s in SENT: bad |= np.isclose(a, s, atol=1e-6)
    m = float(np.median(a[~bad])) if (~bad).any() else 0.0
    a = a.copy(); a[bad] = m; return a


def fit_gauss(patch, cx, cy, half=8):
    """Fit elliptical Gaussian in a window; return (sigma_major, sigma_minor, bg_mad)."""
    h, w = patch.shape
    x0i, y0i = int(round(cx)), int(round(cy))
    xa, xb = max(0, x0i - half), min(w, x0i + half + 1)
    ya, yb = max(0, y0i - half), min(h, y0i + half + 1)
    sub = patch[ya:yb, xa:xb].astype(float)
    bg = float(np.median(sub)); mad = 1.4826 * float(np.median(np.abs(sub - bg)))
    yy, xx = np.mgrid[ya:yb, xa:xb]
    vals = sub.ravel()
    def resid(p):
        base, amp, mx, my, sx, sy = p
        model = base + amp * np.exp(-0.5 * (((xx - mx) / sx) ** 2 + ((yy - my) / sy) ** 2))
        return model.ravel() - vals
    amp0 = max(float(sub.max() - bg), mad)
    p0 = [bg, amp0, cx, cy, 1.2, 1.2]
    lo = [-np.inf, 0, xa, ya, 0.4, 0.4]; hi = [np.inf, np.inf, xb, yb, 6, 6]
    try:
        f = least_squares(resid, p0, bounds=(lo, hi), loss="soft_l1", f_scale=max(mad, 1.0), max_nfev=200)
        sx, sy = float(f.x[4]), float(f.x[5])
        return max(sx, sy), min(sx, sy), mad
    except Exception:
        return float("nan"), float("nan"), mad


def load_patches(manifest, n):
    d = pd.read_csv(manifest)
    d = d.sample(min(n, len(d)), random_state=1).reset_index(drop=True)
    out = []
    for _, r in d.iterrows():
        try:
            p = clean(fits.getdata(r["image_fits"]))
        except Exception:
            continue
        gx, gy = float(r["label_x"]), float(r["label_y"])
        cx, cy = float(r["candidate_local_x"]), float(r["candidate_local_y"])
        out.append((p, gx, gy, cx, cy))
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sim = load_patches(ROOT / "output/dart_sim_did_only_3000_clean_candidate_patches/test_manifest.csv", 400)
    real = load_patches(ROOT / "output/real_269_candidate_patches/test_manifest.csv", 400)

    # (a) constrained-PSF baseline on real
    errs = []
    for p, gx, gy, cx, cy in real:
        cen = traditional_centroids_for_detection(p, (cx, cy), mask_radius_px=12.0)
        ex, ey = cen["constrained_iterative_psf"]
        errs.append(math.hypot(ex - gx, ey - gy))
    errs = np.array(errs)
    baseline = {"n": int(errs.size), "median_px": float(np.median(errs)),
                "rmse_px": float(np.sqrt(np.mean(errs ** 2))), "p95_px": float(np.percentile(errs, 95))}

    # (b) domain-gap attribution: PSF width / elongation / noise
    def psf_stats(patches):
        smaj, smin, elong, noise = [], [], [], []
        for p, gx, gy, cx, cy in patches:
            a, b, mad = fit_gauss(p, gx, gy)
            if np.isfinite(a) and np.isfinite(b) and b > 0:
                smaj.append(a); smin.append(b); elong.append(a / b)
            # noise relative to peak
            pk = float(np.max(np.clip(p - np.median(p), 0, None)))
            if pk > 0 and mad > 0:
                noise.append(mad / pk)
        m = lambda v: float(np.median(v)) if v else float("nan")
        return {"sigma_major_px": m(smaj), "sigma_minor_px": m(smin),
                "elongation": m(elong), "noise_over_peak": m(noise)}
    gap = {"sim": psf_stats(sim), "real": psf_stats(real)}

    res = {
        "constrained_psf_on_real_269": baseline,
        "domain_gap_attribution": gap,
        "notes": {
            "psf_width": "sim renders sigma=1.15; real fitted sigma quantifies PSF-model mismatch",
            "elongation": ">1 indicates intra-frame smear / anisotropy (real vs ~circular sim)",
            "noise_over_peak": "relative background noise; detector/calibration residual proxy",
        },
    }
    (OUT / "rev3_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))
    print(f"[rev3] artifacts in {OUT}")


if __name__ == "__main__":
    main()
