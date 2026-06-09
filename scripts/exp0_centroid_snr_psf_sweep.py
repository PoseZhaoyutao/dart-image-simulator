"""Experiment 0: centroid error vs SNR, candidate offset, and PSF-shape mismatch.

This is the robustness sweep that turns the headline 0.0015 px constrained-PSF
number from a single best case into a degradation curve. It reuses the *same*
pixel-integrated Gaussian renderer (`render_integrated_gaussian`) and the *same*
classical centroid algorithms (`traditional_centroids_for_detection`) used by the
paper pipeline, so the numbers are directly comparable. No science module is
modified.

What it controls, per trial:
  - true subpixel centroid (continuous, the float ground truth);
  - target aperture SNR (by inverting the simulator's `target_snr` model to set
    the signal electrons for a chosen SNR), with Poisson shot noise + Gaussian
    read noise;
  - candidate/detection offset (Gaussian, the "large mask, imperfect candidate"
    regime);
  - PSF shape: matched Gaussian, or a Moffat profile centroided with a Gaussian
    model (model mismatch).

Outputs (under --output-dir):
  - sweep_results.csv     long-form: condition, method, snr, median/rmse/p95 px
  - summary.json          headline numbers
  - fig_error_vs_snr.(png|svg)              methods vs SNR, matched Gaussian
  - fig_constrained_conditions.(png|svg)    constrained PSF across conditions
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from adsunet.dart_raw_simulator import SimulationConfig, render_integrated_gaussian  # noqa: E402
from adsunet.raw_centroid_benchmark import traditional_centroids_for_detection  # noqa: E402

# Methods we report (subset of traditional_centroids_for_detection keys).
REPORT_METHODS = [
    "mask_center",
    "masked_iwc",
    "masked_quadratic",
    "single_gaussian_psf",
    "constrained_iterative_psf",
]
METHOD_LABELS = {
    "mask_center": "Mask center (candidate)",
    "masked_iwc": "Masked IWC",
    "masked_quadratic": "Quadratic peak",
    "single_gaussian_psf": "Single-frame PSF",
    "constrained_iterative_psf": "Constrained iterative PSF",
}


def required_signal_for_snr(snr: float, aperture_pixels: float, read_noise_e: float) -> float:
    """Invert SNR = S / sqrt(S + n_pix*read^2) for the signal electrons S.

    Matches `target_snr` with sky/dark backgrounds set to zero (the simulator's
    DRACO short-exposure default), so the controlled axis is the analytical
    aperture SNR.
    """
    c = float(aperture_pixels) * float(read_noise_e) ** 2
    t2 = float(snr) ** 2
    return float(0.5 * (t2 + math.sqrt(t2 * t2 + 4.0 * t2 * c)))


def render_moffat(
    shape: tuple[int, int],
    x: float,
    y: float,
    total_electrons: float,
    fwhm_px: float,
    beta: float,
    oversample: int = 5,
) -> np.ndarray:
    """Render a Moffat profile by supersampling each pixel, normalised to total flux."""
    height, width = shape
    alpha = float(fwhm_px) / (2.0 * math.sqrt(2.0 ** (1.0 / float(beta)) - 1.0))
    # Supersample grid centres.
    off = (np.arange(oversample) + 0.5) / oversample - 0.5
    gy, gx = np.mgrid[0:height, 0:width].astype(np.float64)
    acc = np.zeros(shape, dtype=np.float64)
    for dy in off:
        for dx in off:
            r2 = (gx + dx - float(x)) ** 2 + (gy + dy - float(y)) ** 2
            acc += (1.0 + r2 / (alpha * alpha)) ** (-float(beta))
    norm = float(acc.sum())
    if norm <= 0.0:
        return np.zeros(shape, dtype=np.float64)
    return acc / norm * float(total_electrons)


def run_trial(
    rng: np.random.Generator,
    *,
    snr: float,
    psf: str,
    true_sigma_px: float,
    moffat_beta: float,
    candidate_sigma_px: float,
    patch: int,
    mask_radius_px: float,
    aperture_pixels: float,
    read_noise_e: float,
    noise_model: str = "poisson_read",
) -> dict[str, float]:
    """One trial: render -> noise -> centroid -> per-method Euclidean error (px)."""
    signal = required_signal_for_snr(snr, aperture_pixels, read_noise_e)
    # True subpixel centre near patch middle (+/- 0.5 px jitter on integer centre).
    cx = (patch - 1) / 2.0 + float(rng.uniform(-0.5, 0.5))
    cy = (patch - 1) / 2.0 + float(rng.uniform(-0.5, 0.5))

    if psf == "gaussian":
        clean = render_integrated_gaussian((patch, patch), cx, cy, signal, true_sigma_px)
    elif psf == "moffat":
        fwhm = 2.0 * math.sqrt(2.0 * math.log(2.0)) * float(true_sigma_px)
        clean = render_moffat((patch, patch), cx, cy, signal, fwhm, moffat_beta)
    else:
        raise ValueError(f"unknown psf={psf!r}")

    # Noise: read-only reproduces the paper's idealized renderer-self-consistency
    # floor; poisson_read adds realistic shot noise (the honest default).
    if noise_model == "read_only":
        noisy = clean + rng.normal(0.0, float(read_noise_e), size=clean.shape)
    elif noise_model == "poisson_read":
        noisy = rng.poisson(np.clip(clean, 0.0, None)).astype(np.float64)
        noisy += rng.normal(0.0, float(read_noise_e), size=clean.shape)
    else:
        raise ValueError(f"unknown noise_model={noise_model!r}")

    # Detection candidate = true centre + Gaussian offset (imperfect detector).
    det_x = cx + float(rng.normal(0.0, candidate_sigma_px))
    det_y = cy + float(rng.normal(0.0, candidate_sigma_px))

    centroids = traditional_centroids_for_detection(
        noisy, (det_x, det_y), mask_radius_px=mask_radius_px, mask_shape="circle"
    )
    out: dict[str, float] = {}
    for m in REPORT_METHODS:
        ex, ey = centroids[m]
        out[m] = math.hypot(float(ex) - cx, float(ey) - cy)
    return out


def aggregate(errors: dict[str, list[float]]) -> dict[str, dict[str, float]]:
    stats: dict[str, dict[str, float]] = {}
    for m, vals in errors.items():
        a = np.asarray(vals, dtype=np.float64)
        stats[m] = {
            "median_px": float(np.median(a)),
            "rmse_px": float(np.sqrt(np.mean(a * a))),
            "p95_px": float(np.percentile(a, 95.0)),
            "n": int(a.size),
        }
    return stats


def sweep_condition(
    rng: np.random.Generator,
    snr_grid: list[float],
    trials: int,
    *,
    psf: str,
    candidate_sigma_px: float,
    true_sigma_px: float,
    moffat_beta: float,
    patch: int,
    mask_radius_px: float,
    aperture_pixels: float,
    read_noise_e: float,
    noise_model: str = "poisson_read",
) -> dict[float, dict[str, dict[str, float]]]:
    result: dict[float, dict[str, dict[str, float]]] = {}
    for snr in snr_grid:
        errs: dict[str, list[float]] = {m: [] for m in REPORT_METHODS}
        for _ in range(trials):
            row = run_trial(
                rng,
                snr=snr,
                psf=psf,
                true_sigma_px=true_sigma_px,
                moffat_beta=moffat_beta,
                candidate_sigma_px=candidate_sigma_px,
                patch=patch,
                mask_radius_px=mask_radius_px,
                aperture_pixels=aperture_pixels,
                read_noise_e=read_noise_e,
                noise_model=noise_model,
            )
            for m in REPORT_METHODS:
                errs[m].append(row[m])
        result[snr] = aggregate(errs)
    return result


def write_csv(path: Path, conditions: dict[str, dict]) -> None:
    import csv

    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["condition", "snr", "method", "median_px", "rmse_px", "p95_px", "n"])
        for cond_name, grid in conditions.items():
            for snr in sorted(grid):
                for m in REPORT_METHODS:
                    s = grid[snr][m]
                    w.writerow(
                        [cond_name, snr, m, f"{s['median_px']:.6f}", f"{s['rmse_px']:.6f}",
                         f"{s['p95_px']:.6f}", s["n"]]
                    )


def make_figures(out_dir: Path, conditions: dict[str, dict], snr_grid: list[float]) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        print(f"[warn] matplotlib unavailable, skipping figures: {exc}")
        return

    colors = {
        "mask_center": "#9aa0b4",
        "masked_iwc": "#B8A037",
        "masked_quadratic": "#BD569B",
        "single_gaussian_psf": "#5477C4",
        "constrained_iterative_psf": "#1B8A8F",
    }

    # Figure A: all methods vs SNR (matched Gaussian, realistic candidate offset).
    grid = conditions["gaussian_cand2"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, stat in zip(axes, ("median_px", "p95_px")):
        for m in REPORT_METHODS:
            y = [grid[s][m][stat] for s in snr_grid]
            ax.plot(snr_grid, y, "-o", ms=4, lw=1.6, color=colors[m], label=METHOD_LABELS[m])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Aperture SNR")
        ax.set_ylabel(f"Centroid error {stat.replace('_px',' (px)')}")
        ax.grid(True, which="both", alpha=0.25)
        ax.set_title("Median" if stat == "median_px" else "p95")
    axes[0].legend(fontsize=7, loc="upper right")
    fig.suptitle("Centroid error vs SNR (matched Gaussian PSF, candidate sigma = 2 px)")
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"fig_error_vs_snr.{ext}", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Figure B: constrained PSF across conditions (clean candidate / realistic / Moffat mismatch).
    cond_styles = [
        ("gaussian_cand0", "Matched PSF, perfect candidate", "#1B8A8F", "-"),
        ("gaussian_cand2", "Matched PSF, candidate sigma=2px", "#2E4780", "-"),
        ("moffat_cand2", "Moffat PSF (model mismatch), candidate sigma=2px", "#CC6F47", "--"),
    ]
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for cond_name, label, color, ls in cond_styles:
        grid = conditions[cond_name]
        y = [grid[s]["constrained_iterative_psf"]["median_px"] for s in snr_grid]
        p95 = [grid[s]["constrained_iterative_psf"]["p95_px"] for s in snr_grid]
        ax.plot(snr_grid, y, ls, marker="o", ms=4, lw=1.8, color=color, label=label)
        ax.fill_between(snr_grid, y, p95, color=color, alpha=0.12)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Aperture SNR")
    ax.set_ylabel("Constrained-PSF centroid error (px), median..p95 band")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8)
    ax.set_title("Constrained iterative PSF: degradation with SNR, candidate offset, PSF mismatch")
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"fig_constrained_conditions.{ext}", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "output" / "exp0_centroid_snr_psf_sweep")
    p.add_argument("--trials", type=int, default=300, help="trials per (condition, SNR) cell")
    p.add_argument("--patch", type=int, default=25)
    p.add_argument("--mask-radius-px", type=float, default=12.0)
    p.add_argument("--true-sigma-px", type=float, default=SimulationConfig.psf_sigma_px)
    p.add_argument("--moffat-beta", type=float, default=2.5)
    p.add_argument("--read-noise-e", type=float, default=SimulationConfig.read_noise_e)
    p.add_argument("--aperture-pixels", type=float, default=SimulationConfig.aperture_pixels)
    p.add_argument("--seed", type=int, default=20260609)
    p.add_argument(
        "--snr-grid",
        type=float,
        nargs="+",
        default=[2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 30.0, 50.0, 80.0, 120.0, 200.0],
    )
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    snr_grid = [float(s) for s in args.snr_grid]

    common = dict(
        true_sigma_px=float(args.true_sigma_px),
        moffat_beta=float(args.moffat_beta),
        patch=int(args.patch),
        mask_radius_px=float(args.mask_radius_px),
        aperture_pixels=float(args.aperture_pixels),
        read_noise_e=float(args.read_noise_e),
    )

    conditions: dict[str, dict] = {}
    plan = [
        ("gaussian_cand0_readonly", dict(psf="gaussian", candidate_sigma_px=0.0, noise_model="read_only")),
        ("gaussian_cand0", dict(psf="gaussian", candidate_sigma_px=0.0, noise_model="poisson_read")),
        ("gaussian_cand2", dict(psf="gaussian", candidate_sigma_px=2.0, noise_model="poisson_read")),
        ("moffat_cand2", dict(psf="moffat", candidate_sigma_px=2.0, noise_model="poisson_read")),
    ]
    for name, kw in plan:
        print(f"[exp0] sweeping condition={name} ({args.trials} trials x {len(snr_grid)} SNR)...")
        rng = np.random.default_rng(args.seed)  # same seed per condition -> paired comparison
        conditions[name] = sweep_condition(rng, snr_grid, int(args.trials), **kw, **common)

    write_csv(out_dir / "sweep_results.csv", conditions)
    make_figures(out_dir, conditions, snr_grid)

    # Headline numbers for the manuscript.
    g2 = conditions["gaussian_cand2"]
    g0 = conditions["gaussian_cand0"]
    gro = conditions["gaussian_cand0_readonly"]
    hi = max(snr_grid)
    summary = {
        "config": {
            "trials_per_cell": int(args.trials),
            "patch": int(args.patch),
            "mask_radius_px": float(args.mask_radius_px),
            "true_sigma_px": float(args.true_sigma_px),
            "read_noise_e": float(args.read_noise_e),
            "aperture_pixels": float(args.aperture_pixels),
            "snr_grid": snr_grid,
            "seed": int(args.seed),
        },
        "constrained_psf": {
            "readonly_clean_limit_high_snr": {
                "_note": "matched PSF, perfect candidate, read-noise-only: reconciles the paper's 0.0015 px idealized floor",
                "snr": hi,
                "median_px": gro[hi]["constrained_iterative_psf"]["median_px"],
                "rmse_px": gro[hi]["constrained_iterative_psf"]["rmse_px"],
            },
            "clean_limit_high_snr": {
                "_note": "matched PSF, perfect candidate, realistic Poisson+read noise",
                "snr": hi,
                "median_px": g0[hi]["constrained_iterative_psf"]["median_px"],
                "rmse_px": g0[hi]["constrained_iterative_psf"]["rmse_px"],
            },
            "realistic_candidate_snr5": {
                "snr": 5.0,
                "median_px": g2[5.0]["constrained_iterative_psf"]["median_px"] if 5.0 in g2 else None,
                "p95_px": g2[5.0]["constrained_iterative_psf"]["p95_px"] if 5.0 in g2 else None,
            },
            "realistic_candidate_snr30": {
                "snr": 30.0,
                "median_px": g2[30.0]["constrained_iterative_psf"]["median_px"] if 30.0 in g2 else None,
                "p95_px": g2[30.0]["constrained_iterative_psf"]["p95_px"] if 30.0 in g2 else None,
            },
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n[exp0] done. Headline constrained-PSF numbers:")
    print(json.dumps(summary["constrained_psf"], indent=2))
    print(f"[exp0] artifacts in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
