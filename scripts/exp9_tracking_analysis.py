"""Experiment 9: temporal (tracking) analysis of subpixel centroiding over a
DART/DRACO terminal-approach sequence.

The point-target centroid benchmark already produced per-frame results for the
DID-only 3000-frame simulation. This script treats those frames as the time
ordered terminal approach (ordered by the spacecraft-clock field embedded in the
stem) and reports tracking-relevant metrics for each centroid method:

  - per-frame centroid error over time (stability, not just a static median);
  - track-held fraction (error < 1 px) and loss events (error > mask radius);
  - candidate (mask-center) jitter vs the recovered centroid (does the method
    keep a stable subpixel track despite a wandering detection candidate?);
  - error vs target range / SNR as the spacecraft approaches.

It does not recompute centroids; it re-reads the benchmark's per-frame CSV. This
keeps the experiment cheap and exactly consistent with the paper's pipeline.

Outputs (under --output-dir):
  - tracking_summary.csv   one row per method (median/rmse/p95 px+urad, held %, losses)
  - summary.json           headline numbers
  - fig_track_error_vs_time.(png|svg)
  - fig_track_error_vs_snr.(png|svg)
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

FOCUS_METHODS = [
    "mask_center",
    "masked_iwc",
    "single_gaussian_psf",
    "constrained_iterative_psf",
]
METHOD_LABELS = {
    "mask_center": "Mask center (candidate)",
    "masked_iwc": "Masked IWC",
    "single_gaussian_psf": "Single-frame PSF",
    "constrained_iterative_psf": "Constrained iterative PSF",
}


def met_from_stem(stem: str) -> float:
    """Extract the leading spacecraft-clock seconds field for time ordering."""
    m = re.search(r"dart_(\d+)_", str(stem))
    return float(m.group(1)) if m else float("nan")


def summarize(df: pd.DataFrame, mask_radius_px: float) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for method, g in df.groupby("method"):
        err = g["err_px"].to_numpy(dtype=float)
        err = err[np.isfinite(err)]
        if err.size == 0:
            continue
        urad = g["err_urad"].to_numpy(dtype=float)
        urad = urad[np.isfinite(urad)]
        held = float(np.mean(err < 1.0))
        losses = int(np.sum(err > float(mask_radius_px)))
        out[method] = {
            "n_frames": int(err.size),
            "median_px": float(np.median(err)),
            "rmse_px": float(np.sqrt(np.mean(err * err))),
            "p95_px": float(np.percentile(err, 95.0)),
            "median_urad": float(np.median(urad)) if urad.size else None,
            "p95_urad": float(np.percentile(urad, 95.0)) if urad.size else None,
            "track_held_frac_lt1px": held,
            "loss_events_gt_maskradius": losses,
        }
    return out


def make_figures(out_dir: Path, df: pd.DataFrame) -> None:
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
        "single_gaussian_psf": "#5477C4",
        "constrained_iterative_psf": "#1B8A8F",
    }

    # Error vs time (frame order).
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    for method in FOCUS_METHODS:
        g = df[df["method"] == method].sort_values("met")
        if g.empty:
            continue
        ax.plot(np.arange(len(g)), g["err_px"], lw=1.0, alpha=0.85,
                color=colors[method], label=METHOD_LABELS[method])
    ax.set_yscale("log")
    ax.set_xlabel("Frame index (terminal approach, time-ordered)")
    ax.set_ylabel("Per-frame centroid error (px)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8, ncol=2)
    ax.set_title("Tracking: per-frame centroid error over the terminal approach")
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"fig_track_error_vs_time.{ext}", dpi=160, bbox_inches="tight")
    plt.close(fig)

    # Error vs SNR scatter (constrained vs candidate).
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    for method in ("mask_center", "constrained_iterative_psf"):
        g = df[df["method"] == method]
        ax.scatter(g["eval_snr"], g["err_px"], s=8, alpha=0.4,
                   color=colors[method], label=METHOD_LABELS[method])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Per-frame SNR")
    ax.set_ylabel("Centroid error (px)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(fontsize=8)
    ax.set_title("Tracking: error vs SNR (candidate jitter vs recovered centroid)")
    fig.tight_layout()
    for ext in ("png", "svg"):
        fig.savefig(out_dir / f"fig_track_error_vs_snr.{ext}", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--per-frame-csv",
        type=Path,
        default=PROJECT_ROOT / "output" / "dart_sim_did_only_3000_clean_centroid_benchmark"
        / "raw_mask_centroid_per_frame.csv",
    )
    p.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "output" / "exp9_tracking_analysis")
    p.add_argument("--mask-radius-px", type=float, default=12.0)
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.per_frame_csv)
    df = df[df["method"].isin(FOCUS_METHODS)].copy()
    df["met"] = df["stem"].map(met_from_stem)
    df = df.sort_values(["method", "met"]).reset_index(drop=True)

    stats = summarize(df, float(args.mask_radius_px))

    # Tabular output.
    rows = []
    for method in FOCUS_METHODS:
        if method not in stats:
            continue
        s = stats[method]
        rows.append({"method": method, "label": METHOD_LABELS[method], **s})
    pd.DataFrame(rows).to_csv(out_dir / "tracking_summary.csv", index=False)

    # Headline improvement of constrained PSF over the raw candidate.
    cand = stats.get("mask_center", {})
    con = stats.get("constrained_iterative_psf", {})
    improvement = (
        cand.get("median_px", float("nan")) / con["median_px"]
        if con.get("median_px") else None
    )
    summary = {
        "per_frame_csv": str(args.per_frame_csv),
        "n_frames_per_method": con.get("n_frames"),
        "methods": stats,
        "constrained_vs_candidate_median_improvement_x": improvement,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    make_figures(out_dir, df)

    print("[exp9] tracking summary (median px / p95 px / held<1px / losses):")
    for method in FOCUS_METHODS:
        if method not in stats:
            continue
        s = stats[method]
        print(f"  {method:30s} median={s['median_px']:.4f}  p95={s['p95_px']:.4f}  "
              f"held={s['track_held_frac_lt1px']*100:.1f}%  losses={s['loss_events_gt_maskradius']}")
    if improvement:
        print(f"[exp9] constrained PSF median is {improvement:.1f}x better than the raw candidate")
    print(f"[exp9] artifacts in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
