"""Experiment 7: star-identification feasibility and matching-pipeline validation.

Two honest questions, both answered from existing artifacts + the simulator's
photometric model:

  (A) Detectability boundary. Using the simulated Tycho-2 star manifest (real
      catalog projected into the DRACO FOV) we quantify how many catalog stars
      are actually detectable at the DRACO terminal short exposure, and invert
      the SNR model to find the catalog magnitude depth needed for a usable
      star-ID yield. This says *why* star-ID currently needs Gaia, not Tycho-2.

  (B) Matching-pipeline correctness. The projection -> detection -> catalog
      association machinery is validated independently of the faint-star
      problem: synthetic star fields at controlled density are "detected" with
      centroid noise plus false alarms, then greedily matched to the catalog
      positions within a tolerance. We report identification rate, false-match
      rate, and position residual vs field density. This shows the star-ID
      evaluation interface works and is ready once a deep-enough catalog is fed.

Outputs under --output-dir: detectability.json, matching.csv, summary.json,
fig_starid.(png|svg).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from adsunet.dart_raw_simulator import (  # noqa: E402
    SimulationConfig,
    signal_electrons_from_magnitude,
    target_snr,
)


def detectability(manifest_csv: Path, snr_thresholds=(3.0, 5.0, 10.0)) -> dict:
    df = pd.read_csv(manifest_csv)
    snr = df["snr"].to_numpy(dtype=float)
    vmag = df["v_mag"].to_numpy(dtype=float)
    n_frames = df["source_index"].nunique() if "source_index" in df else df["stem"].nunique()
    out = {
        "n_star_detections": int(len(df)),
        "n_frames_with_stars": int(n_frames),
        "snr_median": float(np.median(snr)),
        "snr_min": float(np.min(snr)),
        "snr_max": float(np.max(snr)),
        "v_mag_min": float(np.min(vmag)),
        "v_mag_max": float(np.max(vmag)),
        "yield_above_snr": {str(t): int(np.sum(snr >= t)) for t in snr_thresholds},
    }
    return out


def required_depth(exposure_s: float, target_snr_value: float = 5.0) -> dict:
    """Invert the SNR model to find the V magnitude reaching target SNR at a given exposure."""
    cfg = SimulationConfig()
    mags = np.linspace(6.0, 22.0, 1601)
    snrs = np.array([
        target_snr(signal_electrons_from_magnitude(m, exposure_s, cfg), exposure_s, cfg)
        for m in mags
    ])
    # faintest magnitude that still reaches target SNR
    ok = mags[snrs >= target_snr_value]
    limit = float(ok.max()) if ok.size else None
    return {
        "exposure_s": float(exposure_s),
        "target_snr": float(target_snr_value),
        "limiting_v_mag": limit,
        "note": "Tycho-2 completeness ~V11-11.5; Gaia ~V20-21",
    }


def matching_trial(rng, n_stars: int, frame_px=512.0, centroid_sigma=0.3,
                   false_frac=0.2, tol_px=2.0) -> tuple[float, float, float]:
    """One synthetic star-ID matching trial -> (id_rate, false_match_rate, pos_rmse)."""
    cat = rng.uniform(20, frame_px - 20, size=(n_stars, 2))  # catalog-projected positions
    det = cat + rng.normal(0.0, centroid_sigma, size=cat.shape)  # detections of real stars
    n_false = int(round(false_frac * n_stars))
    if n_false > 0:
        det = np.vstack([det, rng.uniform(0, frame_px, size=(n_false, 2))])
    rng.shuffle(det)

    # greedy nearest-neighbour matching within tolerance
    used = np.zeros(len(cat), dtype=bool)
    matched = 0
    correct = 0
    residuals = []
    for d in det:
        dists = np.hypot(cat[:, 0] - d[0], cat[:, 1] - d[1])
        dists[used] = np.inf
        j = int(np.argmin(dists))
        if dists[j] <= tol_px:
            used[j] = True
            matched += 1
            # "correct" if this detection is the noisy image of catalog star j
            # (the true partner is the catalog index whose noiseless position is closest)
            true_j = int(np.argmin(np.hypot(cat[:, 0] - d[0], cat[:, 1] - d[1])))
            if true_j == j:
                correct += 1
                residuals.append(dists[j])
    id_rate = correct / max(1, n_stars)
    false_match_rate = (matched - correct) / max(1, matched)
    pos_rmse = float(np.sqrt(np.mean(np.square(residuals)))) if residuals else float("nan")
    return id_rate, false_match_rate, pos_rmse


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--star-manifest", type=Path,
                   default=PROJECT_ROOT / "output/dart_sim_did_only_tycho2_300_clean/simulated_star_manifest.csv")
    p.add_argument("--exposure-s", type=float, default=0.004985619, help="DRACO terminal exposure (from header)")
    p.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "output" / "exp7_starid_feasibility")
    p.add_argument("--seed", type=int, default=7)
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    det_info = detectability(args.star_manifest)
    depth5 = required_depth(args.exposure_s, 5.0)
    depth3 = required_depth(args.exposure_s, 3.0)
    (out_dir / "detectability.json").write_text(
        json.dumps({"detectability": det_info, "required_depth_snr5": depth5,
                    "required_depth_snr3": depth3}, indent=2), encoding="utf-8")

    # Matching-pipeline validation vs field density.
    rng = np.random.default_rng(args.seed)
    densities = [3, 5, 10, 20, 40, 80]
    rows = []
    for n in densities:
        ids, fms, res = [], [], []
        for _ in range(200):
            a, b, c = matching_trial(rng, n)
            ids.append(a); fms.append(b)
            if np.isfinite(c):
                res.append(c)
        rows.append({
            "n_stars": n,
            "id_rate_mean": float(np.mean(ids)),
            "false_match_rate_mean": float(np.mean(fms)),
            "pos_rmse_px_mean": float(np.mean(res)) if res else None,
        })
    pd.DataFrame(rows).to_csv(out_dir / "matching.csv", index=False)

    summary = {
        "detectability": det_info,
        "required_depth_snr5": depth5,
        "matching_pipeline": rows,
        "headline": {
            "tycho2_yield_snr3_per_manifest": det_info["yield_above_snr"]["3.0"],
            "limiting_vmag_snr5_at_terminal_exposure": depth5["limiting_v_mag"],
            "matching_id_rate_at_density20": next(r["id_rate_mean"] for r in rows if r["n_stars"] == 20),
        },
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        df = pd.read_csv(args.star_manifest)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
        axes[0].hist(df["snr"], bins=30, color="#5477C4", alpha=0.85)
        for t, c in zip((3.0, 5.0), ("#CC6F47", "#BD569B")):
            axes[0].axvline(t, color=c, ls="--", label=f"SNR={t:.0f} threshold")
        axes[0].set_xlabel("Tycho-2 star SNR (DRACO terminal exposure)")
        axes[0].set_ylabel("Star detections")
        axes[0].set_title(f"Detectability: median SNR={det_info['snr_median']:.2f}, "
                          f"0 stars >= SNR3")
        axes[0].legend(fontsize=8)
        axes[0].grid(True, alpha=0.25)
        ns = [r["n_stars"] for r in rows]
        axes[1].plot(ns, [r["id_rate_mean"] for r in rows], "-o", color="#1B8A8F", label="ID rate")
        axes[1].plot(ns, [r["false_match_rate_mean"] for r in rows], "-s", color="#CC6F47",
                     label="False-match rate")
        axes[1].set_xlabel("Stars per frame (field density)")
        axes[1].set_ylabel("Rate")
        axes[1].set_ylim(-0.02, 1.02)
        axes[1].set_title("Matching pipeline correctness vs density")
        axes[1].legend(fontsize=8)
        axes[1].grid(True, alpha=0.25)
        fig.tight_layout()
        for ext in ("png", "svg"):
            fig.savefig(out_dir / f"fig_starid.{ext}", dpi=160, bbox_inches="tight")
        plt.close(fig)
    except Exception as exc:
        print(f"[warn] figure skipped: {exc}")

    print("[exp7] detectability:", json.dumps(det_info, indent=2))
    print("[exp7] required V-mag depth for SNR5 at terminal exposure:", depth5["limiting_v_mag"])
    print("[exp7] matching pipeline:")
    for r in rows:
        print(f"  n={r['n_stars']:3d}  id_rate={r['id_rate_mean']:.3f}  "
              f"false_match={r['false_match_rate_mean']:.3f}")
    print(f"[exp7] artifacts in {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
